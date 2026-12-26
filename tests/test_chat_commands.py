import sqlite3

import pytest

from agent import jobs
from agent.front import FRONT_SYSTEM, Route, route
from agent.routing import CPU_MAX_INPUT_TOKENS
from chat import commands as c

UP = {"gpu": "ok", "cpu": "ok"}


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    c.init(con)
    return con


def h(con, text, now=1000.0, states=UP):
    return c.handle(con, text, "!room", "$ev", status=lambda: "gpu: ok", health=states.get, now=now)


def test_help_status_and_not_yet(con):
    assert h(con, "help").text == c.HELP and h(con, "").text == c.HELP
    assert h(con, "Status").text == "gpu: ok"
    assert "not built yet" in h(con, "power quiet").text


def test_every_message_goes_to_the_front_agent(con):
    out = h(con, "hi")
    job = jobs.get(con, out.job_id)
    assert out.quiet and out.text == "" and (job.agent, job.system, job.tools) == ("gpu", FRONT_SYSTEM, True)
    out = h(con, "job: old prefix is just text now")
    assert out.quiet and jobs.get(con, out.job_id).prompt == "job: old prefix is just text now"
    row = con.execute("SELECT route, route_reason FROM chat_jobs WHERE job_id = ?", (out.job_id,)).fetchone()
    assert row == ("gpu", "default")


def test_gpu_down_falls_back_to_cpu_and_logs_why(con):
    out = h(con, "hi", states={"gpu": "loading", "cpu": "ok"})
    assert jobs.get(con, out.job_id).agent == "cpu"
    assert con.execute("SELECT route_reason FROM chat_jobs").fetchone() == ("gpu loading; cpu fallback",)


def test_route_rules():
    long_chars = 4 * CPU_MAX_INPUT_TOKENS + 1
    assert route(10, UP.get) == Route("gpu", "default")
    assert route(10, {"gpu": "down", "cpu": "ok"}.get) == Route("cpu", "gpu down; cpu fallback")
    assert route(long_chars, {"gpu": "down", "cpu": "ok"}.get) == \
        Route("gpu", "gpu down; input too long for cpu, waits for gpu")
    assert route(10, {"gpu": "down", "cpu": "down"}.get) == Route("gpu", "gpu down, cpu down; waits for gpu")


def test_chat_carries_recent_turns(con):
    first = h(con, "my name is Sam").job_id
    jobs.claim(con, "gpu")
    jobs.finish(con, first, "Nice to meet you, Sam.")
    prompt = jobs.get(con, h(con, "what is my name?").job_id).prompt
    assert prompt.startswith("Recent conversation:") and "Owner: my name is Sam" in prompt
    assert "Assistant: Nice to meet you, Sam." in prompt and prompt.endswith("Owner: what is my name?")


def test_init_migrates_old_table():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE chat_jobs (job_id INTEGER PRIMARY KEY, room_id TEXT NOT NULL, event_id TEXT NOT NULL,"
                " created REAL NOT NULL, notified INTEGER NOT NULL DEFAULT 0)")
    c.init(con)
    assert {r[1] for r in con.execute("PRAGMA table_info(chat_jobs)")} >= {"threaded", "user_text", "route",
                                                                           "route_reason"}


def test_jobs_and_cancel(con):
    assert h(con, "jobs").text == "no jobs yet"
    h(con, "task one")
    assert "1  gpu  queued  " in h(con, "jobs").text
    assert h(con, "cancel 1").text == "job 1 cancelled"
    assert h(con, "cancel 1").text == "job 1: nothing to cancel"
    assert h(con, "cancel x").text.startswith("usage")


def test_rate_limit(con):
    limit, window = c.CHAT_RATE_LIMIT
    for i in range(limit):
        assert h(con, f"t{i}", now=1000.0).job_id is not None
    assert h(con, "one more", now=1000.0).text.startswith("rate limit")
    assert h(con, "later", now=1000.0 + window + 1).job_id is not None


def test_finished_reports_once_and_truncates(con):
    a = h(con, "a").job_id
    b = h(con, "b").job_id
    assert c.finished(con) == []
    jobs.claim(con, "gpu")
    jobs.finish(con, a, "x" * (c.MAX_REPLY_CHARS + 5))
    jobs.cancel(con, b)
    done = c.finished(con)
    assert [f.job_id for f in done] == [a, b]
    assert done[0].text.endswith("characters]") and done[0].event_id == "$ev"
    assert not done[0].threaded and not done[1].threaded
    assert done[1].text == f"job {b} cancelled"
    c.mark_notified(con, a)
    assert [f.job_id for f in c.finished(con)] == [b]


def test_yes_no_settle_pending_approvals_only(con):
    from agent import approvals
    assert h(con, "yes").quiet  # nothing pending: an ordinary chat message
    approvals.request(con, 1, "rm -rf ~/.cache/pip", "frees space")
    assert h(con, "ok").quiet   # "ok" never approves
    assert h(con, "Yes.").text == "Approved, running: rm -rf ~/.cache/pip"
    approvals.request(con, 2, "rm x", "r")
    assert h(con, "no").text == "Denied, not running: rm x"


def test_approval_prompt_says_what_changes_first(con):
    from agent import approvals
    p = c.approval_prompt(approvals._get(con, approvals.request(con, 1, "kill 42", "the old server hangs")))
    assert p.startswith("🔐 **OK to do this?** Stop a running program\n\n**Why:** the old server hangs")
    assert "covers the rest of this task" in p and p.endswith("```\nkill 42\n```")
    risky = c.approval_prompt(approvals._get(con, approvals.request(con, 1, "rm ~/x", "space")))
    assert "Delete files for good" in risky and "each time" in risky


def test_files_go_with_the_next_message(con, tmp_path, monkeypatch):
    from chat import memory
    monkeypatch.setattr(memory, "ROOMS", tmp_path / "rooms")
    photo = tmp_path / "inbox" / "photo.jpg"
    photo.parent.mkdir()
    photo.write_bytes(b"jpg")
    assert c.add_file(con, "!room", photo, now=1000.0) == "Got it: photo.jpg. What should I do with it?"
    out = h(con, "what is in this picture?", now=1100.0)
    job = jobs.get(con, out.job_id)
    assert job.prompt.endswith("(The owner sent these files; they are in your workspace: photo.jpg)")
    assert (memory.room_folder("!room") / "photo.jpg").read_bytes() == b"jpg"  # the chat's project folder
    assert job.workspace == str(memory.room_folder("!room"))
    assert "photo.jpg" not in jobs.get(con, h(con, "thanks", now=1200.0).job_id).prompt  # used once


def test_old_files_are_not_attached(con, tmp_path):
    old = tmp_path / "old.pdf"
    old.write_bytes(b"%PDF")
    c.add_file(con, "!room", old, now=1000.0)
    assert "old.pdf" not in jobs.get(con, h(con, "hi", now=1000.0 + c.FILE_WINDOW_S + 1).job_id).prompt


def test_yes_all(con):
    from agent import approvals
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded) VALUES (3, '!room', '$e', 0, 0)")
    approvals.request(con, 3, "rm ~/a.log", "space")
    assert h(con, "yes all").text == "Approved, running: rm ~/a.log (and the rest of this job)"
    assert approvals._get(con, approvals.request(con, 3, "rm ~/b.log", "space")).status == "approved"


def test_yes_only_answers_this_chats_requests(con):
    from agent import approvals
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded) VALUES (7, '!other', '$e', 0, 0)")
    a = approvals.request(con, 7, "rm ~/x", "r")
    assert h(con, "yes").quiet  # no request in this chat: "yes" is just a message
    assert approvals._get(con, a).status == "pending"
    assert c.job_room(con, 7) == "!other" and c.job_room(con, 99) is None


def test_new_chat_command(con):
    assert h(con, "new Tax 2026").new_room == "Tax 2026"
    assert h(con, "new").text == "usage: new <name>"


def answer_last(con, text):
    jid = con.execute("SELECT MAX(job_id) FROM chat_jobs").fetchone()[0]
    con.execute("UPDATE jobs SET status = 'done', result = ? WHERE id = ?", (text, jid))


def test_pushback_goes_to_claude(con):
    assert not jobs.get(con, h(con, "try again").job_id).senior  # nothing to push back on yet
    answer_last(con, "CCL fell on fuel costs.")
    out = h(con, "Try to dig deeper")
    assert jobs.get(con, out.job_id).senior
    assert con.execute("SELECT route, route_reason FROM chat_jobs WHERE job_id = ?", (out.job_id,)).fetchone() \
        == ("claude", "analysis or pushback")


def test_admitted_mistake_sends_the_next_message_to_claude(con):
    h(con, "why is CCL down?")
    answer_last(con, "You're right - I apologize for the confusion. Oil prices fell.")
    assert jobs.get(con, h(con, "so what is it then").job_id).senior


def test_normal_follow_ups_stay_local(con):
    h(con, "GPU temp?")
    answer_last(con, "47 °C")
    assert not jobs.get(con, h(con, "thanks, and the CPU?").job_id).senior


@pytest.mark.parametrize("msg", ["Do some back testing on CCL earnings", "Real backtrst", "write code and backtest",
                                 "build a portfolio strategy"])
def test_analysis_goes_to_claude_even_first_message(con, msg):
    assert jobs.get(con, h(con, msg).job_id).senior


def test_is_this_real_is_pushback(con):
    h(con, "x")
    answer_last(con, "a table of numbers")
    assert jobs.get(con, h(con, "How is this real?").job_id).senior


@pytest.mark.parametrize("msg", ["Claude, what is 2+2?", "claude: hi", "@claude hi", "Ask Claude why CCL fell",
                                 "hey claude what's new"])
def test_owner_can_ask_claude_directly(con, msg):
    out = h(con, msg)
    assert jobs.get(con, out.job_id).senior
    assert con.execute("SELECT route, route_reason FROM chat_jobs WHERE job_id = ?", (out.job_id,)).fetchone() \
        == ("claude", "owner asked for Claude")


def test_claude_prefix_is_stripped_and_plain_mentions_stay_local(con):
    out = h(con, "Claude, what is 2+2?")
    assert con.execute("SELECT user_text FROM chat_jobs WHERE job_id = ?", (out.job_id,)).fetchone()[0] \
        == "what is 2+2?"
    assert not jobs.get(con, h(con, "Claude Code is a CLI, right?").job_id).senior
    assert not jobs.get(con, h(con, "Claudette's recipe").job_id).senior


def test_claude_mode_is_per_chat(con):
    assert "on" in h(con, "Claude on").text
    assert jobs.get(con, h(con, "GPU temp?").job_id).agent == "claude"  # a full Claude Code session
    other = c.handle(con, "GPU temp?", "!other", "$e", status=lambda: "", health=UP.get, now=1000.0)
    assert jobs.get(con, other.job_id).agent == "gpu"  # another chat is unaffected
    assert "off" in h(con, "claude off").text
    assert jobs.get(con, h(con, "GPU temp?").job_id).agent == "gpu"


def test_claude_budget_command(con, tmp_path, monkeypatch):
    from agent import audit, usage_guard
    monkeypatch.setattr(audit, "connect", lambda path=tmp_path / "a.db", _c=audit.connect: _c(path))
    assert "Claude budget" in h(con, "claude budget").text
    out = h(con, "Claude budget week 90%").text
    assert "updated" in out and usage_guard.load_budget().week_max == 0.9
    assert h(con, "claude budget week 120").text.startswith("usage:")
    assert h(con, "claude budget soon").text.startswith("usage:")


def test_owner_asks_are_marked_for_the_guard(con):
    assert jobs.get(con, h(con, "claude, hi").job_id).owner_claude
    assert not jobs.get(con, h(con, "backtest CCL").job_id).owner_claude  # automatic route: paced


def test_a_private_chat_never_goes_to_claude(con):
    assert "Private on" in h(con, "private on").text
    for text in ("run a backtest on CCL", "that's wrong, try again", "hi"):
        job = jobs.get(con, h(con, text).job_id)
        assert (job.agent, job.local_only, job.senior) == ("gpu", True, False), text
        assert "hand_to_claude" not in job.system
    for text in ("claude, look at this", "claude on"):
        out = h(con, text)
        assert out.job_id is None and "private" in out.text
    assert not c.claude_mode(con, "!room")
    assert "Private off" in h(con, "private off").text
    job = jobs.get(con, h(con, "run a backtest on CCL").job_id)
    assert job.senior and not job.local_only
    c.set_claude_mode(con, "!room", True)
    assert "can't be private" in h(con, "private on").text and not c.private(con, "!room")


def test_the_gpu_chat_stays_private(con):
    c.set_private(con, "!room", True, locked=True)
    assert "stays private" in h(con, "private off").text and c.private(con, "!room")
    assert "private" in h(con, "claude, hi").text and "private" in h(con, "claude on").text
    first = h(con, "run a backtest on CCL").job_id
    job = jobs.get(con, first)
    assert (job.local_only, job.senior) == (True, False)
    jobs.claim(con, "gpu")
    jobs.finish(con, first, "done: +3%")
    assert jobs.get(con, h(con, "now do KO").job_id).prompt == "now do KO"  # one-off: no earlier turns
