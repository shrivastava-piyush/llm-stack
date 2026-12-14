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
