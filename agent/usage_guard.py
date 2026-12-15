"""Usage guard for automated Claude calls (plan §4b): protect the owner's Pro subscription.

Counts every automated call in the audit database. Caps are estimates for a Pro plan, meant to keep
automated use to a small share and leave the rest for the owner; adjust with LLM_CLAUDE_CAP_5H / _DAY.
A "limit reached" error from Claude blocks automated calls until that 5-hour window has passed.
"""
from __future__ import annotations

import os
import sqlite3
import time

from agent.claude_cli import ClaudeResult

CAP_5H = int(os.environ.get("LLM_CLAUDE_CAP_5H", "6"))     # estimate: hand-offs per 5-hour window
CAP_DAY = int(os.environ.get("LLM_CLAUDE_CAP_DAY", "20"))  # estimate: hand-offs per day
WINDOW_S = 5 * 3600.0
DAY_S = 24 * 3600.0
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "out of extra usage")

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


def init(con: sqlite3.Connection) -> None:
    con.execute(SCHEMA)
    con.commit()


def record(con: sqlite3.Connection, caller: str, r: ClaudeResult, now: float | None = None) -> None:
    con.execute("INSERT INTO claude_calls (ts, caller, ok, cost_usd, input_tokens, output_tokens, turns, duration_s,"
                " error) VALUES (?,?,?,?,?,?,?,?,?)",
                (time.time() if now is None else now, caller, int(r.ok), r.cost_usd, r.input_tokens,
                 r.output_tokens, r.turns, r.duration_s, r.error or None))
    con.commit()


def allowed(con: sqlite3.Connection, now: float | None = None) -> tuple[bool, str]:
    """(may call Claude now, reason if not)."""
    now = time.time() if now is None else now
    n5, = con.execute("SELECT COUNT(*) FROM claude_calls WHERE ts >= ?", (now - WINDOW_S,)).fetchone()
    nday, = con.execute("SELECT COUNT(*) FROM claude_calls WHERE ts >= ?", (now - DAY_S,)).fetchone()
    if n5 >= CAP_5H:
        return False, f"{n5} automated Claude calls in the last 5 hours (cap {CAP_5H})"
    if nday >= CAP_DAY:
        return False, f"{nday} automated Claude calls today (cap {CAP_DAY})"
    for err, in con.execute("SELECT error FROM claude_calls WHERE ts >= ? AND error IS NOT NULL",
                            (now - WINDOW_S,)):
        if any(w in err.lower() for w in LIMIT_WORDS):
            return False, "Claude reported its usage limit in the last 5 hours"
    return True, ""


def summary(con: sqlite3.Connection, now: float | None = None) -> str:
    now = time.time() if now is None else now
    n5, = con.execute("SELECT COUNT(*) FROM claude_calls WHERE ts >= ?", (now - WINDOW_S,)).fetchone()
    nday, tin, tout = con.execute("SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0)"
                                  " FROM claude_calls WHERE ts >= ?", (now - DAY_S,)).fetchone()
    return f"claude: {n5}/{CAP_5H} calls in 5 h, {nday}/{CAP_DAY} today ({tin} in / {tout} out tokens)"
