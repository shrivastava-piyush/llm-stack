"""Usage guard for Claude calls: pace them against the subscription's real usage, not a call count.

Every Claude call reports the subscription's usage: the fraction used of the rolling 5-hour window and of
the 7-day window, with reset times (agent/claude_cli.py: Limits). The owner's own Claude use (apps, Claude
Code) draws on the same pool, so these numbers are the only true measure; a call count is not (one call can
cost 100x another).

Rules (the owner adjusts the three numbers in chat: `claude budget ...`, stored in ~/llm-data):
- hard caps, for every call: stop at `week_max` of the week and `five_hour_max` of the 5-hour window, so the
  owner always keeps the rest; a refused call ("rejected") blocks until that window resets.
- pacing, for automatic hand-offs only (not when the owner asked for Claude): the week's allowance unlocks
  evenly over the week, plus `burst` that may be spent early. A heavy day spends ahead; afterwards the guard
  holds back until the even line catches up. This is a token bucket on the week's budget.
- a loop guard (not a budget): at most LOOP_PER_HOUR calls an hour, against runaway retries.
Before the first report there is nothing to pace on: the call is allowed and its report fills the table.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from agent.claude_cli import ClaudeResult, Limits

WEEK_S = 7 * 86400.0
HOUR_S = 3600.0
LOOP_PER_HOUR = 30
BUDGET_FILE = Path(os.environ.get("LLM_CLAUDE_BUDGET", Path.home() / "llm-data/claude_budget.json"))
CLAUDE_STATE = Path.home() / ".claude.json"  # Claude Code's cache of the same usage (owner's sessions)
CHAT = "chat:"  # caller prefix of the owner's own Claude chats: they type each message, so no loop to guard
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "out of extra usage")


@dataclass(frozen=True)
class Budget:
    """Owner's settings (fractions 0-1). Defaults are choices, not estimates; change them in chat."""
    week_max: float = 0.85       # automation stops at 85 % of the week: 15 % is always the owner's
    five_hour_max: float = 0.90  # and at 90 % of a 5-hour window
    burst: float = 0.20          # how far ahead of the even weekly line automation may spend


SCHEMA = """
CREATE TABLE IF NOT EXISTS claude_calls (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    caller TEXT NOT NULL,
    ok INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    turns INTEGER NOT NULL,
    duration_s REAL NOT NULL,
    error TEXT
)"""
LIMITS_SCHEMA = """
CREATE TABLE IF NOT EXISTS claude_limits (
    ts REAL NOT NULL,
    source TEXT NOT NULL,        -- call:<caller> or claude-code (the owner's sessions)
    five_hour REAL NOT NULL, five_hour_reset REAL NOT NULL,
    week REAL NOT NULL, week_reset REAL NOT NULL,
    status TEXT NOT NULL
)"""


def init(con: sqlite3.Connection) -> None:
    con.execute(SCHEMA)
    con.execute(LIMITS_SCHEMA)
    con.commit()


def load_budget(path: Path | None = None) -> Budget:
    try:
        d = json.loads((path or BUDGET_FILE).read_text())
        return Budget(**{k: float(v) for k, v in d.items() if k in Budget.__dataclass_fields__})
    except (OSError, ValueError, TypeError):
        return Budget()


def save_budget(b: Budget, path: Path | None = None) -> None:
    path = path or BUDGET_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(b), indent=1))
    path.chmod(0o600)


def record(con: sqlite3.Connection, caller: str, r: ClaudeResult, now: float | None = None) -> None:
    """Count one Claude call. A locked database loses the row (logged), never Claude's answer."""
    try:
        _insert(con, caller, r, now)
    except sqlite3.OperationalError as e:
        con.rollback()
        logging.getLogger("agent.usage_guard").error("Claude call by %s not counted: %s", caller, e)


def _insert(con: sqlite3.Connection, caller: str, r: ClaudeResult, now: float | None) -> None:
    now = time.time() if now is None else now
    con.execute("INSERT INTO claude_calls (ts, caller, ok, cost_usd, input_tokens, output_tokens, turns, duration_s,"
                " error) VALUES (?,?,?,?,?,?,?,?,?)",
                (now, caller, int(r.ok), r.cost_usd, r.input_tokens, r.output_tokens, r.turns, r.duration_s,
                 r.error or None))
    if r.limits:
        record_limits(con, f"call:{caller}", r.limits, now)
    con.commit()


def record_limits(con: sqlite3.Connection, source: str, lim: Limits, now: float) -> None:
    con.execute("INSERT INTO claude_limits VALUES (?,?,?,?,?,?,?)", (now, source, lim.five_hour, lim.five_hour_reset,
                                                                    lim.week, lim.week_reset, lim.status))


def _iso(s: str) -> float:
    return dt.datetime.fromisoformat(s).timestamp()


def from_claude_code(path: Path | None = None) -> tuple[float, Limits] | None:
    """The usage Claude Code last fetched for the owner's own sessions (only the usage numbers are read)."""
    try:
        u = json.loads((path or CLAUDE_STATE).read_text())["cachedUsageUtilization"]
        five, week = u["utilization"]["five_hour"], u["utilization"]["seven_day"]
        return u["fetchedAtMs"] / 1000, Limits(five["utilization"] / 100, _iso(five["resets_at"]),
                                               week["utilization"] / 100, _iso(week["resets_at"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def latest(con: sqlite3.Connection, claude_state: Path | None = None) -> tuple[float, Limits] | None:
    """The freshest usage report: from our own calls or from the owner's Claude Code sessions."""
    row = con.execute("SELECT ts, five_hour, five_hour_reset, week, week_reset, status FROM claude_limits"
                      " ORDER BY ts DESC LIMIT 1").fetchone()
    ours = (row[0], Limits(*row[1:])) if row else None
    theirs = from_claude_code(claude_state)
    found = [x for x in (ours, theirs) if x]
    return max(found, key=lambda x: x[0]) if found else None


def current(lim: Limits, now: float) -> tuple[float, float]:
    """Usage now: a window whose reset time has passed starts again from zero."""
    return (lim.five_hour if now < lim.five_hour_reset else 0.0), (lim.week if now < lim.week_reset else 0.0)


def pace_line(lim: Limits, b: Budget, now: float) -> float:
    """Share of the week automation may have used by now: the cap unlocked evenly over the week, plus burst."""
    if now >= lim.week_reset:
        return b.burst
    elapsed = min(1.0, max(0.0, 1 - (lim.week_reset - now) / WEEK_S))
    return min(b.week_max, b.week_max * elapsed + b.burst)


def _when(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%a %H:%M")


def hard_block(con: sqlite3.Connection, now: float | None = None, budget: Budget | None = None,
               claude_state: Path | None = None) -> str:
    """Why no Claude call is possible at all right now ('' if one is)."""
    now = time.time() if now is None else now
    b = budget or load_budget()
    for err, in con.execute("SELECT error FROM claude_calls WHERE ts >= ? AND error IS NOT NULL", (now - HOUR_S,)):
        if any(w in err.lower() for w in LIMIT_WORDS):
            return "Claude reported its usage limit in the last hour"
    n, = con.execute("SELECT COUNT(*) FROM claude_calls WHERE ts >= ? AND caller NOT LIKE ?",
                     (now - HOUR_S, CHAT + "%")).fetchone()
    if n >= LOOP_PER_HOUR:
        return f"loop guard: {n} Claude calls in the last hour"
    got = latest(con, claude_state)
    if not got:
        return ""
    _, lim = got
    five, week = current(lim, now)
    if lim.status == "rejected" and now < min(lim.five_hour_reset, lim.week_reset):
        return f"the subscription refused the last call (until {_when(min(lim.five_hour_reset, lim.week_reset))})"
    if five >= b.five_hour_max:
        return f"5-hour window at {five:.0%} (cap {b.five_hour_max:.0%}, resets {_when(lim.five_hour_reset)})"
    if week >= b.week_max:
        return f"week at {week:.0%} (cap {b.week_max:.0%}, resets {_when(lim.week_reset)})"
    return ""


def allowed(con: sqlite3.Connection, now: float | None = None, owner_asked: bool = False,
            budget: Budget | None = None, claude_state: Path | None = None) -> tuple[bool, str]:
    """(may call Claude now, reason if not). Pacing applies to automatic hand-offs, not to the owner's asks."""
    now = time.time() if now is None else now
    b = budget or load_budget()
    why = hard_block(con, now, b, claude_state)
    if why or owner_asked:
        return not why, why
    got = latest(con, claude_state)
    if not got:
        return True, ""
    _, lim = got
    _, week = current(lim, now)
    line = pace_line(lim, b, now)
    if week > line:
        catch_up = lim.week_reset - WEEK_S + (week - b.burst) / b.week_max * WEEK_S if b.week_max else lim.week_reset
        return False, (f"ahead of pace: week at {week:.0%}, allowed {line:.0%} by now "
                       f"(automatic hand-offs resume {_when(catch_up)}; asking Claude directly still works)")
    return True, ""


def summary(con: sqlite3.Connection, now: float | None = None, budget: Budget | None = None,
            claude_state: Path | None = None) -> str:
    now = time.time() if now is None else now
    b = budget or load_budget()
    nday, = con.execute("SELECT COUNT(*) FROM claude_calls WHERE ts >= ?", (now - 86400,)).fetchone()
    got = latest(con, claude_state)
    if not got:
        return f"claude: {nday} calls today; no usage report yet"
    ts, lim = got
    five, week = current(lim, now)
    return (f"claude: 5 h {five:.0%} (cap {b.five_hour_max:.0%}) · week {week:.0%} of {b.week_max:.0%} cap, "
            f"pace allows {pace_line(lim, b, now):.0%} now (+{b.burst:.0%} burst) · {nday} calls today "
            f"· report {(now - ts) / 60:.0f} min old")
