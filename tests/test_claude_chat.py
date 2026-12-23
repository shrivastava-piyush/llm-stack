"""Claude chats end to end below the Matrix layer: real queue, real service loop, a fake `claude` process that
speaks the same stream-json as the CLI (event order copied from a live probe of 2.1.348, 2026-12-16)."""
import json
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from agent import audit, claude_chat, jobs, usage_guard
from chat import claude_mode, commands, memory

FAKE = r'''
import json, queue, sys, threading, time
args = sys.argv[1:]
sid = args[args.index("--session-id") + 1] if "--session-id" in args else args[args.index("--resume") + 1]
open(LOG, "a").write(json.dumps(args) + "\n")
def out(**e): print(json.dumps(e), flush=True)
q = queue.Queue()
def read():
    for line in sys.stdin: q.put(json.loads(line))
    q.put(None)
threading.Thread(target=read, daemon=True).start()
cost = 0.0
def result(text, **k):
    global cost
    cost += 0.5
    out(type="result", subtype=k.get("subtype", "success"), is_error=bool(k), result=text, total_cost_usd=cost,
        num_turns=1, duration_ms=5, usage={"input_tokens": 3, "output_tokens": 2})
if "GONE" in sid:
    print("No conversation found with session ID: " + sid, flush=True); sys.exit(1)
while (m := q.get()) is not None:
    if m["type"] != "user": continue
    text = m["message"]["content"]
    out(type="system", subtype="init", session_id=sid)
    out(type="user", isReplay=True, uuid=m["uuid"], message=m["message"])
    out(type="rate_limit_event", rate_limit_info={"status": "allowed", "unifiedWindows": {
        "five_hour": {"utilization": 0.1, "resetsAt": 4e9}, "seven_day": {"utilization": 0.2, "resetsAt": 4e9}}})
    if "crash" in text: print("boom: out of cheese", flush=True); sys.exit(3)
    if "BLOCK" in text:
        cat = text.split("BLOCK ")[1].split()[0]
        out(type="system", subtype="model_refusal_no_fallback", original_model="next-opus", api_refusal_category=cat)
        result("API Error: refused"); continue
    if "SWITCH" in text:
        out(type="system", subtype="model_refusal_fallback", direction="retry", scope="session",
            original_model="next-opus", fallback_model="older-opus", api_refusal_category="frontier_llm")
    out(type="assistant", message={"content": [{"type": "tool_use", "name": "Bash", "input": {"description": "Look around"}}]})
    stopped, extra = False, []
    while "long" in text and not extra:
        try: n = q.get(timeout=0.05)
        except queue.Empty: continue
        if n is None: sys.exit(0)
        if n["type"] == "control_request": stopped = True; break
        out(type="user", isReplay=True, uuid=n["uuid"], message=n["message"]); extra.append(n["message"]["content"])
    if stopped: result("", subtype="error_during_execution"); continue
    result("echo: " + " + ".join([text, *extra]))
    if "background" in text: time.sleep(0.2); result("the background work ended")
'''


def wait(check, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if got := check():
            return got
        time.sleep(0.02)
    raise AssertionError("timed out")


class Service:
    def __init__(self, tmp):
        self.tmp, self.db, self.adb = tmp, tmp / "jobs.db", tmp / "audit.db"
        self.log = tmp / "starts"
        (tmp / "fake.py").write_text(f"LOG = {str(self.log)!r}\n" + FAKE)
        self.con = sqlite3.connect(self.db)
        commands.init(self.con)
        for room in ("!a", "!b"):
            commands.set_claude_mode(self.con, room, True)
        self.start()

    def spawn(self, cmd):
        return subprocess.Popen([sys.executable, str(self.tmp / "fake.py"), *cmd[1:]], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    def start(self):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=claude_chat.run_forever, daemon=True, args=(
            self.db, self.adb, lambda room: self.tmp / "out" / room.strip("!"), self.stop, self.spawn))
        self.thread.start()

    def halt(self):
        self.stop.set()
        self.thread.join(timeout=15)
        assert not self.thread.is_alive()

    def say(self, text, room="!a"):
        return commands.handle(self.con, text, room, "$e", status=lambda: "", health=lambda a: "ok")

    def job(self, i):
        return jobs.get(self.con, i)

    def done(self, i):
        return wait(lambda: (j := self.job(i)).status not in ("queued", "running") and j)

    def starts(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_chat, "POLL_S", 0.02)
    monkeypatch.setattr(claude_chat, "claude_bin", lambda: "claude")
    s = Service(tmp_path)
    yield s
    s.halt()


def test_conversation_continues_in_one_process_and_across_a_restart(svc):
    assert svc.done(svc.say("hello").job_id).result == "echo: hello"
    assert svc.done(svc.say("again").job_id).result == "echo: again"
    sid = claude_chat.session(svc.con, "!a").session_id
    assert len(svc.starts()) == 1 and svc.starts()[0][-2:] == ["--session-id", sid]
    svc.halt()
    svc.start()
    assert svc.done(svc.say("after").job_id).result == "echo: after"
    assert svc.starts()[1][-2:] == ["--resume", sid]


def test_a_message_sent_while_working_joins_the_same_task(svc):
    first = svc.say("long task").job_id
    wait(lambda: svc.con.execute("SELECT steps FROM claude_progress WHERE job_id = ?", (first,)).fetchone() == (1,))
    second = svc.say("also this").job_id
    assert svc.done(second).result == "echo: long task + also this"
    svc.done(first)
    assert [f.job_id for f in commands.finished(svc.con)] == [second]  # one answer, not two


def test_stop_interrupts_and_the_chat_goes_on(svc):
    first = svc.say("long task").job_id
    wait(lambda: svc.con.execute("SELECT steps FROM claude_progress WHERE job_id = ?", (first,)).fetchone() == (1,))
    assert "Stopped" in svc.say("stop").text and svc.job(first).status == "cancelled"
    assert svc.done(svc.say("next").job_id).result == "echo: next"
    assert len(svc.starts()) == 1 and commands.finished(svc.con)[0].text == "echo: next"
    assert svc.say("stop").text == "Nothing is running."


def test_two_chats_work_at_the_same_time(svc):
    slow = svc.say("long task", "!a").job_id
    assert svc.done(svc.say("quick", "!b").job_id).result == "echo: quick"
    assert svc.job(slow).status == "running"


def test_a_task_cut_off_by_a_restart_runs_again_with_a_note(svc):
    i = svc.say("long task").job_id
    steps = lambda: svc.con.execute("SELECT job_id, steps, event_id FROM claude_progress").fetchall()  # noqa: E731
    wait(lambda: steps() == [(i, 1, None)])
    svc.con.execute("UPDATE claude_progress SET event_id = '$live'")
    svc.con.commit()
    svc.halt()
    assert svc.job(i).status == "running"
    svc.start()
    wait(lambda: svc.job(i).attempts == 2)
    more = svc.say("go").job_id
    assert svc.done(more).result.startswith("echo: [Automatic note: the service restarted")
    assert steps() == [(i, 1, "$live"), (more, 0, None)]  # one live message for the whole task, edited further


def test_a_crash_is_reported_with_its_reason_and_the_next_message_works(svc):
    assert "out of cheese" in svc.done(svc.say("crash now").job_id).error
    assert commands.finished(svc.con)[0].text.startswith("⚠️ boom")
    assert svc.done(svc.say("hello").job_id).result == "echo: hello"


def test_lost_history_starts_a_new_conversation(svc):
    claude_chat.session(svc.con, "!a")
    svc.con.execute("UPDATE claude_sessions SET session_id = 'GONE', started = 1")
    svc.con.commit()
    assert svc.done(svc.say("hello").job_id).result == "echo: hello"


def test_background_results_and_files_reach_the_chat(svc):
    svc.done(svc.say("background please").job_id)
    get = lambda: svc.con.execute("SELECT kind, body FROM claude_outgoing").fetchall()  # noqa: E731
    assert wait(get) == [("text", "the background work ended")]
    (svc.tmp / "out/a/plot.png").write_bytes(b"x")
    svc.done(svc.say("hello").job_id)
    kind, path = get()[1]
    assert kind == "file" and path.endswith("-plot.png") and "/sent/" in path


def test_new_conversation_and_model_apply_from_the_next_message(svc):
    svc.done(svc.say("one").job_id)
    old = claude_chat.session(svc.con, "!a").session_id
    svc.say("claude new")
    assert "opus" in svc.say("claude model opus").text
    svc.done(svc.say("two").job_id)
    last = svc.starts()[-1]
    assert old not in last and last[last.index("--model") + 1] == "opus" and "--session-id" in last


def test_usage_is_recorded_per_turn_and_the_cap_is_explained(svc, monkeypatch):
    for text in ("one", "two"):
        svc.done(svc.say(text).job_id)
    with audit.connect(svc.adb) as a:
        assert a.execute("SELECT cost_usd, caller LIKE 'chat:%' FROM claude_calls").fetchall() == [(0.5, 1), (0.5, 1)]
        assert usage_guard.latest(a)[1].week == 0.2
    monkeypatch.setattr(usage_guard, "allowed", lambda con, owner_asked: (False, "week at 90%"))
    svc.done(svc.say("three").job_id)
    assert commands.finished(svc.con)[-1].text == "⚠️ Claude is not available now: week at 90%"


def test_the_owners_own_messages_never_trip_the_loop_guard(tmp_path):
    with audit.connect(tmp_path / "a.db") as a:
        usage_guard.init(a)
        r = usage_guard.ClaudeResult(True, "x", 0, 0, 0, 1, 0)
        for _ in range(60):
            usage_guard.record(a, usage_guard.CHAT + "!a", r)
        assert usage_guard.hard_block(a) == ""
        for _ in range(30):
            usage_guard.record(a, "senior", r)
        assert "loop guard" in usage_guard.hard_block(a)


def test_only_exact_phrases_are_commands(svc):
    svc.halt()
    for text in ("help me fix the bot", "new idea: a garden", "status of my trip?", "cancel my flight", "yes", "ok",
                 "stop using tabs", "claude, /compact"):
        out = svc.say(text)
        assert out.job_id and not out.new_room, text
    assert svc.job(out.job_id).prompt == "/compact"  # Element swallows messages that start with "/"
    assert svc.say("Help").text == claude_mode.HELP and svc.say("claude off").job_id is None
    assert not commands.claude_mode(svc.con, "!a")


def test_open_a_copy_of_a_terminal_conversation(svc, tmp_path, monkeypatch):
    monkeypatch.setattr(claude_mode, "TRANSCRIPTS", tmp_path)
    monkeypatch.setattr(claude_chat, "CWD", tmp_path / "home")
    folder = tmp_path / str(tmp_path / "home").replace("/", "-").replace("_", "-")
    folder.mkdir()
    (folder / "abcdef12-0.jsonl").write_text('{"type":"ai-title","aiTitle":"Garden plan"}\n')
    assert "`abcdef` Garden plan" in svc.say("claude chats").text
    assert "can't find" in svc.say("claude open 9999").text
    assert "Garden plan" in svc.say("claude open abcdef").text
    svc.done(svc.say("go on").job_id)
    a = svc.starts()[-1]
    assert a[a.index("--resume") + 1] == "abcdef12-0" and "--fork-session" in a
    svc.done(svc.say("more").job_id)
    assert len(svc.starts()) == 1


def test_a_blocked_llm_research_message_goes_to_the_gpu_and_the_chat_is_told(svc, tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "ROOMS", tmp_path / "rooms")
    svc.done(svc.say("we predict the next app").job_id)
    data = tmp_path / "apps.csv"
    data.write_text("x")
    commands.add_file(svc.con, "!a", data)
    old = svc.done(svc.say("BLOCK frontier_llm write the training loop").job_id)
    assert old.status == "failed" and "GPU model took over" in old.error
    gpu = jobs.get(svc.con, old.id + 1)
    assert (gpu.agent, gpu.status, gpu.local_only, gpu.senior, gpu.tools) == ("gpu", "queued", True, False, True)
    assert "write the training loop" in gpu.prompt and "we predict the next app" in gpu.prompt
    assert "hand_to_claude" not in gpu.system and (memory.room_folder("!a") / "apps.csv").is_file()
    (note,) = svc.con.execute("SELECT body FROM claude_outgoing").fetchone()
    assert "next-opus blocked this (LLM research)" in note
    jobs.finish(svc.con, gpu.id, "def train(): ...")
    last = commands.finished(svc.con)[-1]
    assert last.job_id == gpu.id and last.text.startswith("🖥️ _From your GPU model") and "def train" in last.text
    assert old.id not in [f.job_id for f in commands.finished(svc.con)]
    assert svc.done(svc.say("hello").job_id).result == "echo: hello"  # the block does not stick to later turns


def test_other_blocks_are_reported_and_a_switch_to_an_older_claude_is_said(svc):
    j = svc.done(svc.say("BLOCK bio something").job_id)
    assert j.status == "failed" and "next-opus blocked this (bio)" in j.error
    assert svc.con.execute("SELECT COUNT(*) FROM jobs WHERE agent = 'gpu'").fetchone() == (0,)
    r = svc.done(svc.say("SWITCH please").job_id).result
    assert "next-opus blocked this (LLM research); older-opus answered instead" in r and "echo: SWITCH" in r
