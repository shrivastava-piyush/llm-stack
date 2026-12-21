import sqlite3
from collections import namedtuple

import pytest

from agent import anomalies as an
from agent import telemetry

NOW = 1_000_000.0


@pytest.fixture
def con():
    c = sqlite3.connect(":memory:")
    telemetry.init(c)
    an.init(c)
    return c


def temps(con, values):
    for i, t in enumerate(reversed(values)):
        telemetry.record(con, [(0, t, 300.0, 90.0, 1.0)], now=NOW - 60 * i)


def test_gpu_hot_needs_three_hot_minutes(con):
    temps(con, [70, 84, 85])
    assert an.gpu_hot(con, NOW) == []
    temps(con, [84, 85, 86])
    [f] = an.gpu_hot(con, NOW)
    assert f.key == "gpu_hot:0" and "86 °C" in f.message


def test_model_down_needs_ten_minutes(con):
    for i in range(10):
        con.execute("INSERT INTO health_samples VALUES (?, 'gpu', 0)", (NOW - 60 * i,))
        con.execute("INSERT INTO health_samples VALUES (?, 'cpu', ?)", (NOW - 60 * i, int(i == 3)))
    assert [f.key for f in an.model_down(con, NOW)] == ["model_down:gpu"]


def test_crash_loop(con):
    for i, n in enumerate([5, 6, 7, 8]):
        con.execute("INSERT INTO unit_samples VALUES (?, 'llm-chat-bot', ?)", (NOW - 600 * (3 - i), n))
    con.execute("INSERT INTO unit_samples VALUES (?, 'llm-gpu-worker', 2)", (NOW,))
    assert [f.key for f in an.crash_loop(con, NOW)] == ["crash_loop:llm-chat-bot"]


def test_disk_low():
    U = namedtuple("U", "total used free")
    assert an.disk_low(usage=lambda p: U(1000, 960, 40))[0].key == "disk_low"
    assert an.disk_low(usage=lambda p: U(1000, 900, 100)) == []


def test_jobs_failing():
    j = sqlite3.connect(":memory:")
    j.execute("CREATE TABLE jobs (status TEXT, updated REAL)")
    j.executemany("INSERT INTO jobs VALUES ('failed', ?)", [(NOW - 60,)] * 5)
    assert an.jobs_failing(j, NOW)[0].key == "jobs_failing"
    assert an.jobs_failing(j, NOW + 7200) == []


def test_alert_opens_once_resolves_and_is_announced_once(con):
    f = an.Finding("disk_low", "💾 Disk almost full")
    an.update(con, [f], NOW)
    an.update(con, [f], NOW + 60)  # still true: no second alert
    [(aid, text, res)] = an.to_announce(con)
    assert text == "🚨 **Alert:** 💾 Disk almost full" and not res
    an.mark_announced(con, aid, False)
    assert an.to_announce(con) == []
    an.update(con, [], NOW + 1200)  # cleared
    [(aid2, text2, res2)] = an.to_announce(con)
    assert aid2 == aid and res2 and text2.startswith("✅ **Resolved** after 20 min")
    an.mark_announced(con, aid2, True)
    assert an.to_announce(con) == []


def test_evaluate_runs_all_rules_without_hardware(con, tmp_path, monkeypatch):
    monkeypatch.setattr(an, "sample", lambda c, now: None)
    U = namedtuple("U", "total used free")
    monkeypatch.setattr(an.shutil, "disk_usage", lambda p: U(1000, 100, 900))
    an.evaluate(con, NOW, jobs_db=tmp_path / "missing.db")
    assert an.to_announce(con) == []


def test_checks_leave_no_open_connections(tmp_path, monkeypatch):
    """2026-12-20: one connection leaked per minute until the sampler hit its limit and locked audit.db."""
    import gc
    import os
    from agent import jobs
    monkeypatch.setattr(an, "sample", lambda con, now: None)
    con = sqlite3.connect(tmp_path / "audit.db")
    telemetry.init(con)
    path = tmp_path / "jobs.db"
    j = sqlite3.connect(path)
    jobs.init(j)
    j.close()
    gc.disable()
    try:
        for _ in range(3):
            an.evaluate(con, 1000.0, path)
        links = [os.path.realpath(f"/proc/self/fd/{f}") for f in os.listdir("/proc/self/fd")]
        assert str(path) not in links
    finally:
        gc.enable()


def test_a_locked_audit_db_does_not_break_answers(tmp_path):
    from agent import audit
    a = audit.connect(tmp_path / "a.db")
    a.commit()
    a.execute("PRAGMA busy_timeout = 10")
    other = sqlite3.connect(tmp_path / "a.db")
    other.execute("BEGIN IMMEDIATE")
    audit.log_call(a, "job:1", "gpu")  # used to raise and crash the worker
    other.rollback()
    audit.log_call(a, "job:2", "gpu")
    assert a.execute("SELECT caller FROM model_calls").fetchall() == [("job:2",)]


def test_owner_is_told_once_when_the_sampler_goes_silent_and_when_it_is_back(tmp_path, monkeypatch):
    import asyncio
    import json
    import time
    from agent import audit
    from chat import bot as botmod
    db = tmp_path / "audit.db"
    monkeypatch.setattr(audit, "DEFAULT_DB", db)
    monkeypatch.setattr(botmod, "DIR", tmp_path)
    con = sqlite3.connect(db)
    telemetry.init(con)
    b, sent = object.__new__(botmod.Bot), []
    b.state = {"stats_room": "!s"}

    async def send(room, kind, content):
        sent.append(content["body"])
        return type("R", (), {"event_id": "$1"})()
    b.send = send
    check = lambda: asyncio.run(b.check_sampler())  # noqa: E731
    row = (0, 40.0, 20.0, 0.0, 1.0)
    telemetry.record(con, [row], time.time() - 60)
    check()
    assert sent == []
    con.execute("UPDATE gpu_samples SET ts = ts - 3600")
    con.commit()
    con.execute("BEGIN IMMEDIATE")  # also while another service holds the write lock
    check(), check()
    con.rollback()
    assert len(sent) == 1 and "Alert" in sent[0]
    assert json.loads((tmp_path / "state.json").read_text())["sampler_silent"] is True
    telemetry.record(con, [row], time.time())
    check(), check()
    assert len(sent) == 2 and "Resolved" in sent[1]


def test_sampler_exits_after_repeated_failures(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["telemetry", "--db", str(tmp_path / "a.db"), "--interval", "0"])
    monkeypatch.setattr(telemetry, "read_gpus", lambda: [])
    monkeypatch.setattr(an, "evaluate", lambda con, now: None)
    monkeypatch.setattr(telemetry.signal, "signal", lambda *a: None)
    with pytest.raises(SystemExit, match="5 rounds"):
        telemetry.main()
