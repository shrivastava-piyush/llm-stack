import sqlite3
import threading

from agent import audit, jobs
from agent.backends import Backend
from agent.worker import run_forever, run_once
from tests.conftest import LLAMA_REPLY, FakeLlama

DOWN = Backend("gpu", "http://127.0.0.1:9")


def queue(tmp_path):
    con = sqlite3.connect(tmp_path / "jobs.db")
    jobs.init(con)
    return con


def test_run_once_finishes_job_and_audits(backend, tmp_path):
    con, acon = queue(tmp_path), audit.connect(tmp_path / "audit.db")
    jid = jobs.submit(con, "gpu", "hi", system="brief", max_tokens=9)
    assert run_once(con, backend, acon) == jid
    job = jobs.get(con, jid)
    assert (job.status, job.result, job.attempts) == ("done", "hello", 1)
    assert FakeLlama.seen[0]["max_tokens"] == 9 and FakeLlama.seen[0]["messages"][0]["role"] == "system"
    assert acon.execute("SELECT caller, ok FROM model_calls").fetchall() == [(f"job:{jid}", 1)]
    assert run_once(con, backend, acon) is None


def test_run_once_retries_then_fails_when_backend_down(tmp_path):
    con, acon = queue(tmp_path), audit.connect(tmp_path / "audit.db")
    jid = jobs.submit(con, "gpu", "hi")
    run_once(con, DOWN, acon)
    assert jobs.get(con, jid).status == "queued"  # first failure: retried
    run_once(con, DOWN, acon)
    assert jobs.get(con, jid).status == "failed"  # max_attempts = 2
    assert [r[0] for r in acon.execute("SELECT ok FROM model_calls")] == [0, 0]


def test_run_once_only_takes_its_agents_jobs(backend, tmp_path):
    con = queue(tmp_path)
    jobs.submit(con, "cpu", "not mine")
    assert run_once(con, backend) is None


def test_run_forever_drains_queue_and_stops(backend, tmp_path):
    db, adb = tmp_path / "jobs.db", tmp_path / "audit.db"
    con = queue(tmp_path)
    ids = [jobs.submit(con, "gpu", f"q{i}") for i in range(3)]
    stop = threading.Event()
    t = threading.Thread(target=run_forever, args=(db, backend, adb), kwargs={"poll_s": 0.05, "stop": stop})
    t.start()
    for _ in range(100):
        if jobs.counts(con).get("done") == 3:
            break
        stop.wait(0.05)
    stop.set()
    t.join(5)
    assert not t.is_alive()
    assert [jobs.get(con, i).status for i in ids] == ["done"] * 3


def test_run_forever_leaves_jobs_queued_while_model_down(tmp_path):
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "hi")
    stop = threading.Event()
    t = threading.Thread(target=run_forever, args=(tmp_path / "jobs.db", DOWN, tmp_path / "audit.db"),
                         kwargs={"poll_s": 0.05, "stop": stop})
    t.start()
    stop.wait(0.3)
    stop.set()
    t.join(5)
    job = jobs.get(con, jid)
    assert (job.status, job.attempts) == ("queued", 0)


def test_empty_reply_fails_job(backend, tmp_path):
    FakeLlama.reply = {**LLAMA_REPLY, "choices": [{"message": {"content": "", "reasoning_content": "..."}}]}
    con, acon = queue(tmp_path), audit.connect(tmp_path / "audit.db")
    jid = jobs.submit(con, "gpu", "hi")
    run_once(con, backend, acon)
    job = jobs.get(con, jid)
    assert job.status == "failed" and "empty reply" in job.error
    assert acon.execute("SELECT ok FROM model_calls").fetchone() == (0,)


def tool_turn(name, arguments, content=""):
    call = {"type": "function", "id": "t1", "function": {"name": name, "arguments": arguments}}
    return {**LLAMA_REPLY, "choices": [{"message": {"content": content, "tool_calls": [call]}}]}


def test_tool_job_runs_in_its_workspace(backend, tmp_path):
    con, acon = queue(tmp_path), audit.connect(tmp_path / "audit.db")
    jid = jobs.submit(con, "gpu", "write a note", tools=True, max_tokens=100)
    FakeLlama.queue = [tool_turn("write_file", '{"path": "note.txt", "content": "ok"}')]  # then "hello"
    assert run_once(con, backend, acon, workspaces=tmp_path / "ws") == jid
    job = jobs.get(con, jid)
    assert (job.status, job.result, job.tools) == ("done", "hello", True)
    ws = tmp_path / "ws" / str(jid)
    assert (ws / "note.txt").read_text() == "ok" and (ws / f".agent/job-{jid}-transcript.json").exists()
    assert FakeLlama.seen[0]["max_tokens"] == 4096  # raised to cover the thinking budget
    assert FakeLlama.seen[0]["tools"] and acon.execute("SELECT count(*) FROM model_calls").fetchone() == (2,)


def test_tool_job_without_answer_fails_without_retry(backend, tmp_path, monkeypatch):
    from tools import escalate
    monkeypatch.setattr(escalate, "hand_to_claude", lambda a, c: "Claude is not available (test)")
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "loop", tools=True)
    FakeLlama.reply = tool_turn("list_files", "{}")
    run_once(con, backend, None, workspaces=tmp_path / "ws")
    job = jobs.get(con, jid)
    assert job.status == "failed" and job.error.startswith("no final answer after 20 steps (Claude unavailable:")


def test_init_migrates_old_database(tmp_path):
    con = sqlite3.connect(tmp_path / "old.db")
    con.executescript(jobs.SCHEMA.replace(",\n    tools       INTEGER NOT NULL DEFAULT 0", ""))
    con.execute("INSERT INTO jobs (created, updated, agent, status, prompt, system, max_tokens) "
                "VALUES (0, 0, 'gpu', 'queued', 'p', '', 10)")
    jobs.init(con)
    assert jobs.get(con, 1).tools is False
    assert jobs.get(con, jobs.submit(con, "cpu", "x", tools=True)).tools is True


def test_failed_local_run_is_taken_over_by_claude(backend, tmp_path, monkeypatch):
    from tools import escalate
    from tools.base import FinalAnswer
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "hard", tools=True)
    FakeLlama.reply = tool_turn("list_files", "{}")  # never answers -> step limit
    def claude(args, ctx):
        assert "no final answer" in args["reason"]
        raise FinalAnswer("Claude's answer")
    monkeypatch.setattr(escalate, "hand_to_claude", claude)
    run_once(con, backend, None, workspaces=tmp_path / "ws")
    assert (jobs.get(con, jid).status, jobs.get(con, jid).result) == ("done", "Claude's answer")
    monkeypatch.setattr(escalate, "hand_to_claude", lambda a, c: "Claude is not available (cap)")
    jid2 = jobs.submit(con, "gpu", "hard", tools=True)
    run_once(con, backend, None, workspaces=tmp_path / "ws")
    assert jobs.get(con, jid2).status == "failed"


def test_no_access_answer_goes_to_claude(backend, tmp_path, monkeypatch):
    from tools import escalate
    from tools.base import FinalAnswer
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "why is CCL down today?", tools=True)
    FakeLlama.queue = [{**LLAMA_REPLY, "choices": [{"message": {
        "content": "I don't have access to real-time stock data."}}]}]
    def claude(args, ctx):
        assert "no access" in args["reason"]
        raise FinalAnswer("CCL fell 3% after ...")
    monkeypatch.setattr(escalate, "hand_to_claude", claude)
    run_once(con, backend, None, workspaces=tmp_path / "ws")
    assert jobs.get(con, jid).result == "CCL fell 3% after ..."


def test_senior_job_goes_to_claude_first(backend, tmp_path, monkeypatch):
    from tools import escalate
    from tools.base import FinalAnswer
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "dig deeper", tools=True, senior=True)
    seen = {}
    def claude(args, ctx):
        seen["reason"] = args["reason"]
        raise FinalAnswer("checked answer")
    monkeypatch.setattr(escalate, "hand_to_claude", claude)
    FakeLlama.reply = None  # the GPU must not be called
    run_once(con, backend, None, workspaces=tmp_path / "ws")
    assert jobs.get(con, jid).result == "checked answer" and "not satisfied" in seen["reason"]


def test_senior_job_says_when_claude_was_unavailable(backend, tmp_path, monkeypatch):
    from tools import escalate
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "Owner: what is 2+2?", tools=True, senior=True)
    FakeLlama.queue = [{**LLAMA_REPLY, "choices": [{"message": {"content": "4"}}]}]
    monkeypatch.setattr(escalate, "hand_to_claude", lambda a, c: "Claude usage cap reached (test)")
    run_once(con, backend, None, workspaces=tmp_path / "ws")
    result = jobs.get(con, jid).result
    assert result.startswith("⚠️ _Claude was not available (Claude usage cap reached (test)); the local model")
    assert result.endswith("4")


def test_unverified_analysis_is_not_delivered(backend, tmp_path, monkeypatch):
    from tools import escalate
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "Owner: backtest CCL earnings", tools=True)
    FakeLlama.queue = [{**LLAMA_REPLY, "choices": [{"message": {"content": "CCL rises 13.4% after earnings."}}]}]
    monkeypatch.setattr(escalate, "hand_to_claude", lambda a, c: "Claude is not available (test)")
    run_once(con, backend, None, workspaces=tmp_path / "ws")
    result = jobs.get(con, jid).result
    assert result.startswith("⚠️ **I could not produce a verified result**") and "13.4%" in result  # named, not claimed
    assert "no real data" in result


def test_a_job_that_crashes_does_not_take_the_worker_down(backend, tmp_path, monkeypatch):
    from agent import worker
    con = queue(tmp_path)
    audit.connect(tmp_path / "audit.db").close()
    bad, good = jobs.submit(con, "gpu", "bad"), jobs.submit(con, "gpu", "good")
    real = worker.audit.audited_chat

    def chat(acon, caller, *a, **k):
        if caller == f"job:{bad}":
            raise sqlite3.OperationalError("database is locked")
        return real(acon, caller, *a, **k)
    monkeypatch.setattr(worker.audit, "audited_chat", chat)
    stop = threading.Event()
    t = threading.Thread(target=run_forever, args=(tmp_path / "jobs.db", backend, tmp_path / "audit.db"),
                         kwargs={"poll_s": 0.02, "stop": stop})
    t.start()
    for _ in range(200):
        if jobs.get(con, good).status == "done" and jobs.get(con, bad).status == "failed":
            break
        threading.Event().wait(0.02)
    alive = t.is_alive()
    stop.set()
    t.join(5)
    job = jobs.get(con, bad)
    assert alive and jobs.get(con, good).status == "done"
    assert (job.status, job.attempts) == ("failed", 2) and "database is locked" in job.error


def test_a_job_that_keeps_getting_cut_off_is_given_up(tmp_path):
    con = queue(tmp_path)
    jid = jobs.submit(con, "gpu", "poison")
    for _ in range(jobs.MAX_RUNS):
        assert jobs.claim(con, "gpu").id == jid
        jobs.requeue_orphans(con, "gpu")  # the worker crashed and started again
    assert jobs.claim(con, "gpu") is None
    assert jobs.get(con, jid).status == "failed" and "3 tries" in jobs.get(con, jid).error


def test_claude_answer_survives_a_locked_audit_db(tmp_path):
    from agent import usage_guard
    from agent.claude_cli import ClaudeResult
    a = audit.connect(tmp_path / "a.db")
    usage_guard.init(a)
    a.execute("PRAGMA busy_timeout = 10")
    other = sqlite3.connect(tmp_path / "a.db")
    other.execute("BEGIN IMMEDIATE")
    usage_guard.record(a, "handoff:1", ClaudeResult(True, "hi", 0.1, 1, 1, 1, 1.0))  # used to raise
    other.rollback()
    assert a.execute("SELECT COUNT(*) FROM claude_calls").fetchone() == (0,)


def test_a_failed_local_only_job_stays_local(backend, tmp_path, monkeypatch):
    from tools import escalate
    monkeypatch.setattr(escalate, "AUDIT_DB", tmp_path / "a.db")
    monkeypatch.setattr(escalate.hand_to_claude, "__defaults__", (lambda *a, **k: 1 / 0, None))
    con = queue(tmp_path)
    FakeLlama.queue = [{**LLAMA_REPLY, "choices": [{"message": {"content": ""}}]}]  # empty reply: normally Claude's turn
    jid = jobs.submit(con, "gpu", "my idea", tools=True, senior=True, local_only=True)
    run_once(con, backend, None, tmp_path / "ws")
    job = jobs.get(con, jid)
    assert job.status == "failed" and "Claude is not used" in job.error


def test_a_hard_local_chat_answer_is_put_in_plain_words(backend, tmp_path, monkeypatch):
    from agent import plain
    from agent.front import front_system
    monkeypatch.setattr(plain, "simplify", lambda text, *a: "plain: " + text)
    con = queue(tmp_path)
    chat = jobs.submit(con, "gpu", "explain attention", system=front_system(claude=False), tools=True, local_only=True)
    other = jobs.submit(con, "gpu", "summarise", system="brief", tools=True, local_only=True)
    run_once(con, backend, None, tmp_path / "ws")
    run_once(con, backend, None, tmp_path / "ws")
    assert jobs.get(con, chat).result == "plain: hello" and jobs.get(con, other).result == "hello"
