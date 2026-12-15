"""Owner approval for actions that change the PC (plan §4: the agent never acts alone on these).

A tool asks (request), the chat bot shows the exact command to the owner (pending_unannounced), the owner's
"yes"/"no" settles the oldest open request (decide_oldest), and the tool runs or not (wait).
Stored in the jobs database so the worker and the bot (separate processes) share it.
"""
from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY,
    job_id INTEGER,
    command TEXT NOT NULL,
    reason TEXT NOT NULL,
    created REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | approved | denied | expired
    announced INTEGER NOT NULL DEFAULT 0,
    decided REAL
)"""
WAIT_S = 600.0  # estimate: how long a tool waits for the owner before giving up


@dataclass(frozen=True)
class Approval:
    id: int
    job_id: int | None
    command: str
    reason: str
    status: str


def init(con: sqlite3.Connection) -> None:
    con.execute(SCHEMA)
    con.commit()


def _get(con: sqlite3.Connection, approval_id: int) -> Approval:
    return Approval(*con.execute("SELECT id, job_id, command, reason, status FROM approvals WHERE id = ?",
                                 (approval_id,)).fetchone())


def request(con: sqlite3.Connection, job_id: int | None, command: str, reason: str,
            now: float | None = None) -> int:
    cur = con.execute("INSERT INTO approvals (job_id, command, reason, created) VALUES (?, ?, ?, ?)",
                      (job_id, command, reason, time.time() if now is None else now))
    con.commit()
    return cur.lastrowid


def wait(con: sqlite3.Connection, approval_id: int, timeout_s: float = WAIT_S, poll_s: float = 2.0,
         clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> str:
    """Block until the owner decides; after `timeout_s` the request expires. Returns the final status."""
    end = clock() + timeout_s
    while True:
        status = _get(con, approval_id).status
        if status != "pending":
            return status
        if clock() >= end:
            con.execute("UPDATE approvals SET status = 'expired', decided = ? WHERE id = ? AND status = 'pending'",
                        (time.time(), approval_id))
            con.commit()
            return _get(con, approval_id).status  # the owner may have answered at the last moment
        sleep(poll_s)


def pending_unannounced(con: sqlite3.Connection) -> list[Approval]:
    rows = con.execute("SELECT id FROM approvals WHERE status = 'pending' AND announced = 0 ORDER BY id").fetchall()
    return [_get(con, r[0]) for r in rows]


def mark_announced(con: sqlite3.Connection, approval_id: int) -> None:
    con.execute("UPDATE approvals SET announced = 1 WHERE id = ?", (approval_id,))
    con.commit()


def has_pending(con: sqlite3.Connection) -> bool:
    return con.execute("SELECT 1 FROM approvals WHERE status = 'pending' LIMIT 1").fetchone() is not None


def decide_oldest(con: sqlite3.Connection, approve: bool) -> Approval | None:
    """Settle the oldest pending request (the one the owner saw first)."""
    row = con.execute("SELECT id FROM approvals WHERE status = 'pending' ORDER BY id LIMIT 1").fetchone()
    if row is None:
        return None
    con.execute("UPDATE approvals SET status = ?, decided = ? WHERE id = ? AND status = 'pending'",
                ("approved" if approve else "denied", time.time(), row[0]))
    con.commit()
    return _get(con, row[0])
