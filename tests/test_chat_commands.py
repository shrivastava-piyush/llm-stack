import sqlite3

import pytest

from agent import jobs
from chat import commands as c


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    c.init(con)
    return con


def h(con, text, now=1000.0):
    return c.handle(con, text, "!room", "$ev", status=lambda: "gpu: ok", now=now)


def test_help_status_and_not_yet(con):
    assert h(con, "help").text == c.HELP and h(con, "").text == c.HELP
    assert h(con, "Status").text == "gpu: ok"
    assert "not built yet" in h(con, "power quiet").text


def test_plain_text_is_quiet_chat_and_prefixes_are_threaded_jobs(con):
    out = h(con, "hi")
    assert out.quiet and out.text == "" and jobs.get(con, out.job_id).system == c.CHAT_SYSTEM
    job = h(con, "job: summarize the logs")
    assert not job.quiet and "GPU" in job.text and jobs.get(con, job.job_id).prompt == "summarize the logs"
    assert jobs.get(con, h(con, "cpu: classify this").job_id).agent == "cpu"
    assert jobs.get(con, h(con, "local: draft a test").job_id).prompt == "draft a test"
    assert h(con, "cpu:   ").text == "empty task"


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
    assert {r[1] for r in con.execute("PRAGMA table_info(chat_jobs)")} >= {"threaded", "user_text"}


def test_jobs_and_cancel(con):
    assert h(con, "jobs").text == "no jobs yet"
    h(con, "job: task one")
    assert "1  gpu  queued  task one" in h(con, "jobs").text
    assert h(con, "cancel 1").text == "job 1 cancelled"
    assert h(con, "cancel 1").text == "job 1: nothing to cancel"
    assert h(con, "cancel x").text.startswith("usage")


def test_rate_limit(con):
    limit, window = c.RATE_LIMIT
    for i in range(limit):
        assert h(con, f"job: t{i}", now=1000.0).job_id is not None
    assert h(con, "job: one more", now=1000.0).text.startswith("rate limit")
    assert h(con, "chat still works", now=1000.0).quiet  # chat has its own, larger limit
    assert h(con, "job: later", now=1000.0 + window + 1).job_id is not None


def test_finished_reports_once_and_truncates(con):
    a = h(con, "job: a").job_id
    b = h(con, "b").job_id  # chat
    assert c.finished(con) == []
    jobs.claim(con, "gpu")
    jobs.finish(con, a, "x" * (c.MAX_REPLY_CHARS + 5))
    jobs.cancel(con, b)
    done = c.finished(con)
    assert [f.job_id for f in done] == [a, b]
    assert done[0].text.endswith("characters]") and done[0].event_id == "$ev"
    assert done[0].threaded and not done[1].threaded
    assert done[1].text == f"job {b} cancelled"
    c.mark_notified(con, a)
    assert [f.job_id for f in c.finished(con)] == [b]
