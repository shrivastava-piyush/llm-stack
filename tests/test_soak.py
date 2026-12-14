import itertools
import sqlite3

from trials.soak import Call, analyze, render, run_soak, verdict

OK_STATE = {"NRestarts": "0", "MainPID": "42", "ActiveState": "active"}


def call(t, tps, ok=True, error=""):
    return Call(t, 0, ok, tps, 5.0, 300, error)


def test_analyze_compares_first_and_last_window_medians():
    calls = [call(0, 100), call(100, 110), call(500, 90),        # first 10 min: median 100
             call(1200, 95),                                     # middle: ignored
             call(3100, 80), call(3300, 99), call(3500, 81)]     # last 10 min: median 81
    s = analyze(calls, duration_s=3600)
    assert (s["n_first"], s["n_last"], s["median_tps_first"], s["median_tps_last"]) == (3, 3, 100, 81)
    assert abs(s["slowdown"] - 0.19) < 1e-12
    assert (s["min_tps"], s["max_tps"], s["failed"]) == (80, 110, 0)


def test_analyze_short_run_halves_window_and_counts_failures():
    calls = [call(0, 50), call(20, 0, ok=False, error="HTTP 500"), call(40, 50)]
    s = analyze(calls, duration_s=60)
    assert s["window_s"] == 30 and s["failed"] == 1 and s["errors"] == ["HTTP 500"]
    assert s["slowdown"] == 0


def test_verdict_pass_and_each_failure():
    good = analyze([call(0, 100), call(3500, 95)], 3600)
    assert verdict(good, OK_STATE, OK_STATE, 65) == []
    slow = analyze([call(0, 100), call(3500, 89)], 3600)
    assert verdict(slow, OK_STATE, OK_STATE, 65) == ["slowdown 11.0% > 10%"]
    restarted = {**OK_STATE, "NRestarts": "1", "MainPID": "77"}
    assert "server restarted" in verdict(good, OK_STATE, restarted, 65)[0]
    assert verdict(good, OK_STATE, OK_STATE, 75) == ["GPU reached 75 °C > 72 °C"]
    assert verdict(good, {}, {}, None) == []  # no systemd, no GPU: those checks are skipped
    assert verdict(analyze([], 3600), {}, {}, None)[0] == "no calls completed"


def test_run_soak_against_fake_server_logs_every_call(backend, tmp_path):
    ticks = itertools.count(0, 10)  # each clock read advances 10 s: t0=0, calls start at 10 and 20
    db = tmp_path / "audit.db"
    seen = []
    calls = run_soak(backend, duration_s=30, audit_db=db, caller="soak:test",
                     clock=lambda: next(ticks), progress=seen.append)
    assert [c.t_s for c in calls] == [10, 20] and all(c.ok for c in calls) and seen == calls
    rows = sqlite3.connect(db).execute("SELECT caller, error FROM model_calls").fetchall()
    assert rows == [("soak:test", None)] * 2


def test_render_mentions_failures():
    s = analyze([call(0, 100), call(3500, 50)], 3600)
    cfg = {"name": "t", "agent": "gpu", "duration_s": 3600, "workers": 1}
    out = render(s, None, verdict(s, {}, {}, None), cfg)
    assert out.startswith("# Soak t: FAIL") and "slowdown 50.0%" in out
