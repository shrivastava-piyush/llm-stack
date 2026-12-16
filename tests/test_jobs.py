import sqlite3
import time

import pytest

from agent.jobs import (
    init,
    submit,
    get,
    claim,
    finish,
    fail,
    cancel,
    requeue_stale,
    counts,
    MAX_DEPTH,
)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "jobs.db"
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    init(con)
    yield con
    con.close()


def test_submit_get_roundtrip_and_defaults(db):
    job_id = submit(db, agent="gpu", prompt="hello")
    job = get(db, job_id)
    assert job is not None
    assert job.agent == "gpu"
    assert job.prompt == "hello"
    assert job.system == ""
    assert job.max_tokens == 4096
    assert job.status == "queued"
    assert job.attempts == 0
    assert job.parent_id is None
    assert job.depth == 0


def test_invalid_agent_raises(db):
    with pytest.raises(ValueError):
        submit(db, agent="invalid", prompt="x")


def test_depth_and_parent(db):
    parent_id = submit(db, agent="cpu", prompt="parent")
    child_id = submit(db, agent="cpu", prompt="child", parent_id=parent_id)
    child = get(db, child_id)
    assert child.depth == 1
    # Exceed MAX_DEPTH
    cur_id = child_id
    for _ in range(MAX_DEPTH - 1):  # depths 2..MAX_DEPTH are allowed
        cur_id = submit(db, agent="cpu", prompt="next", parent_id=cur_id)
    with pytest.raises(ValueError):
        submit(db, agent="cpu", prompt="too deep", parent_id=cur_id)


def test_missing_parent_raises(db):
    with pytest.raises(ValueError):
        submit(db, agent="gpu", prompt="orphan", parent_id=9999)


def test_claim_and_attempts(db):
    job_id = submit(db, agent="gpu", prompt="claim me")
    job = claim(db, "gpu")
    assert job is not None
    assert job.id == job_id
    assert job.status == "running"
    assert job.attempts == 1
    # Claim again should return None
    assert claim(db, "gpu") is None


def test_two_connections_cannot_claim_same_job(tmp_path):
    path = tmp_path / "jobs.db"
    con1 = sqlite3.connect(str(path))
    con1.row_factory = sqlite3.Row
    init(con1)
    submit(con1, agent="cpu", prompt="shared")
    con2 = sqlite3.connect(str(path))
    con2.row_factory = sqlite3.Row
    # First connection claims
    job1 = claim(con1, "cpu")
    assert job1 is not None
    # Second connection should see no queued job
    assert claim(con2, "cpu") is None
    con1.close()
    con2.close()


def test_finish(db):
    job_id = submit(db, agent="gpu", prompt="finish me")
    claim(db, "gpu")
    finish(db, job_id, result="ok")
    job = get(db, job_id)
    assert job.status == "done"
    assert job.result == "ok"


def test_fail_without_retry_and_with_retry(db):
    job_id = submit(db, agent="gpu", prompt="fail me")
    claim(db, "gpu")
    # Fail without retry
    fail(db, job_id, error="oops")
    job = get(db, job_id)
    assert job.status == "failed"
    # Submit again and fail with retry
    job_id2 = submit(db, agent="gpu", prompt="retry me")
    claim(db, "gpu")
    fail(db, job_id2, error="again", retry=True, max_attempts=2)
    job2 = get(db, job_id2)
    assert job2.status == "queued"
    # Fail again with retry but attempts already 1 < max_attempts
    fail(db, job_id2, error="again", retry=True, max_attempts=2)
    job2 = get(db, job_id2)
    assert job2.status == "queued"
    # Fail without retry to force failure
    fail(db, job_id2, error="final", retry=False)
    job2 = get(db, job_id2)
    assert job2.status == "failed"


def test_cancel(db):
    queued_id = submit(db, agent="gpu", prompt="queued")
    running_id = submit(db, agent="gpu", prompt="running")
    claim(db, "gpu")  # claim queued_id
    claim(db, "gpu")  # claim running_id
    # Cancel queued
    assert cancel(db, queued_id) is True
    assert get(db, queued_id).status == "cancelled"
    # Cancel running
    assert cancel(db, running_id) is True
    assert get(db, running_id).status == "cancelled"
    # Cancel done
    done_id = submit(db, agent="gpu", prompt="done")
    claim(db, "gpu")
    finish(db, done_id, result="ok")
    assert cancel(db, done_id) is False
    assert get(db, done_id).status == "done"


def test_requeue_stale(db):
    """Only running jobs idle longer than the threshold go back to the queue."""
    stale = submit(db, agent="gpu", prompt="stale")
    claim(db, "gpu")
    fresh = submit(db, agent="gpu", prompt="fresh")
    claim(db, "gpu")
    db.execute("UPDATE jobs SET updated = ? WHERE id = ?", (time.time() - 1000, stale))
    db.commit()
    assert requeue_stale(db, older_than_s=2000, agent="gpu") == 0
    assert requeue_stale(db, older_than_s=500, agent="cpu") == 0  # never another worker's job (ran twice)
    assert get(db, stale).status == "running"
    assert requeue_stale(db, older_than_s=500, agent="gpu") == 1
    assert get(db, stale).status == "queued"
    assert get(db, fresh).status == "running"


def test_counts(db):
    # Initially empty
    assert counts(db) == {}
    # Add jobs
    ids = [submit(db, agent="gpu", prompt=f"job{i}") for i in range(3)]
    # Claim one
    claim(db, "gpu")
    # Finish one
    finish(db, ids[0], result="ok")
    # Fail one
    claim(db, "gpu")
    fail(db, ids[1], error="bad")
    # Cancel one
    cancel(db, ids[2])
    c = counts(db)
    assert c["done"] == 1
    assert c["failed"] == 1
    assert c["cancelled"] == 1



@pytest.mark.parametrize("bad", [("missing.csv",), ("a.csv", "a.csv")])
def test_submit_copies_files_or_rolls_back(tmp_path, bad):
    con = sqlite3.connect(tmp_path / "j.db")
    init(con)
    (tmp_path / "a.csv").write_text("x\n1\n")
    ws_root = tmp_path / "ws"
    jid = submit(con, "gpu", "p", files=(tmp_path / "a.csv",), workspaces=ws_root)
    assert (ws_root / str(jid) / "a.csv").read_text() == "x\n1\n"
    with pytest.raises((OSError, ValueError)):
        submit(con, "gpu", "p", files=tuple(tmp_path / b for b in bad), workspaces=ws_root)
    assert con.execute("SELECT count(*) FROM jobs").fetchone() == (1,)
    assert not (ws_root / str(jid + 1)).exists()


def test_requeue_orphans_only_for_this_agent(tmp_path):
    from agent.jobs import requeue_orphans
    con = sqlite3.connect(tmp_path / "j.db")
    init(con)
    g, c = submit(con, "gpu", "a"), submit(con, "cpu", "b")
    claim(con, "gpu"), claim(con, "cpu")
    assert requeue_orphans(con, "gpu") == 1
    assert (get(con, g).status, get(con, c).status) == ("queued", "running")


def test_init_tolerates_a_concurrent_migration(tmp_path):
    """Two workers start together: the second sees the column missing, the first adds it first."""
    import sqlite3
    db = tmp_path / "j.db"
    a, b = sqlite3.connect(db), sqlite3.connect(db)
    a.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, created REAL, updated REAL, agent TEXT, status TEXT,"
              " prompt TEXT, system TEXT, max_tokens INTEGER, result TEXT, error TEXT, attempts INTEGER,"
              " parent_id INTEGER, depth INTEGER)")
    a.commit()
    real = b.execute
    class Racy:  # b reads the old column list, then a migrates before b's ALTERs
        def __getattr__(self, name):
            return getattr(b, name)
        def execute(self, sql, *args):
            cur = real(sql, *args)
            if sql.startswith("PRAGMA table_info"):
                rows = cur.fetchall()
                init(a)
                return iter(rows)
            return cur
    init(Racy())
    assert "owner_claude" in {r[1] for r in a.execute("PRAGMA table_info(jobs)")}
