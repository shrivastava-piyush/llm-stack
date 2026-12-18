import datetime as dt
import sqlite3

from agent import approvals, jobs, telemetry, usage_guard
from chat import commands, stats


def test_last_week_is_monday_to_monday():
    now = dt.datetime(2026, 12, 21, 9, 30).timestamp()  # a Monday
    p = stats.last_week(now)
    assert dt.datetime.fromtimestamp(p.start) == dt.datetime(2026, 12, 14)
    assert dt.datetime.fromtimestamp(p.end) == dt.datetime(2026, 12, 21) and p.label() == "Dec 14 – Dec 20"


def test_report_condenses_everything(tmp_path):
    from agent import audit
    a = audit.connect(tmp_path / "audit.db")
    usage_guard.init(a)
    j = sqlite3.connect(":memory:")
    commands.init(j)
    p = stats.Period(1000.0, 1000.0 + 7 * 86400)
    a.execute("INSERT INTO model_calls (ts, caller, backend, model, prompt_tokens, completion_tokens, ok) "
              "VALUES (2000, 'job:1', 'gpu', 'q', 1000000, 100000, 1)")
    a.execute("INSERT INTO claude_calls (ts, caller, ok, cost_usd, input_tokens, output_tokens, turns, duration_s) "
              "VALUES (2000, 'handoff:1', 1, 0.2, 50000, 2000, 3, 40)")
    telemetry.init(a)
    for i in range(60):
        telemetry.record(a, [(0, 50.0 + (i == 7) * 20, 200.0, 40.0, 1.0)], now=2000.0 + 60 * i)
    jid = jobs.submit(j, "gpu", "x")
    jobs.claim(j, "gpu")
    jobs.finish(j, jid, "ok")
    j.execute("UPDATE jobs SET updated = 3000")
    text = stats.report(a, j, p)
    assert text.startswith("📊 **Weekly report**")
    assert "**1 calls**, 1.0M in / 100K out (≈ **$4.50**" in text
    assert "Claude: **1 calls**" in text
    assert "max **70 °C**" in text and "200 W avg" in text and "≈0.2 kWh" in text
    assert "**1 done**" in text and "🚨 **Alerts:** none ✅" in text


def test_report_survives_chats_logged_before_routes(tmp_path):
    from agent import audit
    a = audit.connect(tmp_path / "audit.db")
    usage_guard.init(a)
    telemetry.init(a)
    j = sqlite3.connect(":memory:")
    commands.init(j)
    for jid, route in ((1, None), (2, "gpu")):  # the first chats (2026-12-14) have no route
        j.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, route) VALUES (?, 'r', 'e', 2000, ?)",
                  (jid, route))
    text = stats.report(a, j, stats.Period(1000.0, 1000.0 + 7 * 86400))
    assert "chat routes: gpu 1 · unrecorded 1" in text
