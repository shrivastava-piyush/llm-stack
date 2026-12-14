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


def test_plain_text_and_prefixes_queue_jobs(con):
    out = h(con, "summarize the logs")
    assert out.job_id == 1 and "GPU" in out.text
    assert jobs.get(con, 1).agent == "gpu" and jobs.get(con, 1).prompt == "summarize the logs"
    assert jobs.get(con, h(con, "cpu: classify this").job_id).agent == "cpu"
    assert jobs.get(con, h(con, "local: draft a test").job_id).prompt == "draft a test"
    assert h(con, "cpu:   ").text == "empty task"


def test_jobs_and_cancel(con):
    assert h(con, "jobs").text == "no jobs yet"
    h(con, "task one")
    assert "1  gpu  queued  task one" in h(con, "jobs").text
    assert h(con, "cancel 1").text == "job 1 cancelled"
    assert h(con, "cancel 1").text == "job 1: nothing to cancel"
    assert h(con, "cancel x").text.startswith("usage")


def test_rate_limit(con):
    limit, window = c.RATE_LIMIT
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
    assert done[1].text == f"job {b} cancelled"
    c.mark_notified(con, a)
    assert [f.job_id for f in c.finished(con)] == [b]
