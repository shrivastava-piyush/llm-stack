"""The Claude usage guard paces on the subscription's real usage reports (agent/usage_guard.py)."""
import json

import pytest

from agent import audit, usage_guard as ug
from agent.claude_cli import ClaudeResult, Limits, parse_result

B = ug.Budget(week_max=0.80, five_hour_max=0.90, burst=0.20)
RESET = 2_000_000.0                      # week resets here
START = RESET - ug.WEEK_S                # week started here


def con_with(tmp_path, week, five=0.1, at=START, status="allowed"):
    con = audit.connect(tmp_path / f"a{len(list(tmp_path.glob('a*.db')))}.db")  # a fresh database each time
    ug.init(con)
    ug.record_limits(con, "call:t", Limits(five, at + 5 * 3600, week, RESET, status), at)
    con.commit()
    return con


def test_parse_stream_json_with_usage_report():
    lines = [{"type": "system", "subtype": "init"},
             {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "unifiedWindows": {
                 "five_hour": {"utilization": 0.05, "resetsAt": 1797399000},
                 "seven_day": {"utilization": 0.37, "resetsAt": 1797638400}}}},
             {"type": "result", "subtype": "success", "result": "ok", "is_error": False, "usage": {}}]
    r = parse_result("\n".join(json.dumps(x) for x in lines))
    assert r.ok and r.text == "ok" and r.limits == Limits(0.05, 1797399000, 0.37, 1797638400, "allowed")


def test_record_stores_the_report(tmp_path):
    con = audit.connect(tmp_path / "a.db")
    ug.init(con)
    ug.record(con, "handoff:1", ClaudeResult(True, "x", 0, 0, 0, 1, 1.0, "", Limits(0.1, 5.0, 0.4, 9.0)), now=1.0)
    assert ug.latest(con)[1] == Limits(0.1, 5.0, 0.4, 9.0, "allowed")


@pytest.mark.parametrize("elapsed,line", [(0.0, 0.20), (0.5, 0.60), (0.75, 0.80), (0.99, 0.80)])
def test_pace_line_unlocks_evenly_plus_burst(elapsed, line):
    lim = Limits(0, 0, 0, RESET)
    assert ug.pace_line(lim, B, START + elapsed * ug.WEEK_S) == pytest.approx(line)


def test_heavy_day_is_allowed_up_to_burst_then_held_until_pace_catches_up(tmp_path):
    day1 = START + 86400                     # 1/7 of the week: line = 0.8/7 + 0.2 = 0.314
    assert ug.allowed(con_with(tmp_path, 0.30, at=day1), now=day1, budget=B)[0]
    con = con_with(tmp_path, 0.40, at=day1)  # spent ahead
    ok, why = ug.allowed(con, now=day1, budget=B)
    assert not ok and why.startswith("ahead of pace: week at 40%")
    # resumes when 0.8*elapsed + 0.2 = 0.4 -> elapsed = 0.25 of the week
    assert not ug.allowed(con, now=START + 0.24 * ug.WEEK_S, budget=B)[0]
    assert ug.allowed(con, now=START + 0.26 * ug.WEEK_S, budget=B)[0]


def test_owner_asks_skip_pacing_but_not_the_caps(tmp_path):
    day1 = START + 86400
    assert ug.allowed(con_with(tmp_path, 0.40, at=day1), now=day1, owner_asked=True, budget=B) == (True, "")
    con = con_with(tmp_path, 0.81, at=day1)
    ok, why = ug.allowed(con, now=day1, owner_asked=True, budget=B)
    assert not ok and why.startswith("week at 81% (cap 80%")
    ok, why = ug.allowed(con_with(tmp_path, 0.1, five=0.95, at=day1), now=day1, owner_asked=True, budget=B)
    assert not ok and why.startswith("5-hour window at 95%")


def test_windows_reset_and_rejection_blocks_until_reset(tmp_path):
    con = con_with(tmp_path, 0.1, five=0.95)
    assert not ug.allowed(con, now=START + 60, owner_asked=True, budget=B)[0]
    assert ug.allowed(con, now=START + 5 * 3600 + 1, owner_asked=True, budget=B)[0]  # 5-hour window reset
    con = con_with(tmp_path, 0.5, five=0.5, status="rejected")
    assert "refused" in ug.allowed(con, now=START + 60, owner_asked=True, budget=B)[1]
    assert ug.allowed(con, now=START + 5 * 3600 + 1, owner_asked=True, budget=B)[0]


def test_claude_code_cache_is_used_when_fresher(tmp_path):
    con = con_with(tmp_path, 0.10, at=START)
    state = tmp_path / "claude.json"
    state.write_text(json.dumps({"emailAddress": "x", "cachedUsageUtilization": {
        "fetchedAtMs": (START + 3600) * 1000, "utilization": {
            "five_hour": {"utilization": 50, "resets_at": "2033-05-18T03:33:20+00:00"},
            "seven_day": {"utilization": 79, "resets_at": "2033-05-18T03:33:20+00:00"}}}}))
    ts, lim = ug.latest(con, claude_state=state)
    assert ts == START + 3600 and (lim.five_hour, lim.week) == (0.5, 0.79)
    assert ug.latest(con, claude_state=tmp_path / "missing.json")[1].week == 0.10


def test_budget_round_trip_and_bad_file(tmp_path):
    p = tmp_path / "b.json"
    ug.save_budget(ug.Budget(0.9, 0.95, 0.3), p)
    assert ug.load_budget(p) == ug.Budget(0.9, 0.95, 0.3) and (p.stat().st_mode & 0o777) == 0o600
    p.write_text("not json")
    assert ug.load_budget(p) == ug.Budget()


def test_summary_reads_like_a_status_line(tmp_path):
    con = con_with(tmp_path, 0.37, five=0.05, at=START + 4 * 86400)
    s = ug.summary(con, now=START + 4 * 86400, budget=B)
    assert s.startswith("claude: 5 h 5% (cap 90%) · week 37% of 80% cap, pace allows 66% now (+20% burst)")
