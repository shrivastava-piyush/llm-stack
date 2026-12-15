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
