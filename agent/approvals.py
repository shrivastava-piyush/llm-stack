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
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | approved | denied | expired | skipped (not asked again) | auto (policy, logged)
    announced INTEGER NOT NULL DEFAULT 0,
    decided REAL
)"""
GRANTS = """
CREATE TABLE IF NOT EXISTS approval_grants (
    job_id INTEGER PRIMARY KEY,   -- the owner said yes once: the rest of this job runs without asking
    created REAL NOT NULL,
    everything INTEGER NOT NULL DEFAULT 1   -- 1 "yes all"; 0 plain "yes": risky commands still ask
)"""
WAIT_S = 600.0  # estimate: how long a tool waits for the owner before giving up
MAX_NO = 2      # after this many "no" answers in a job, it stops asking

REFUSED = {
    "denied": "the owner said no",
    "expired": f"the owner did not answer within {WAIT_S / 60:.0f} minutes, so they are away",
    "skipped": "the owner already said no or did not answer earlier in this task, so they were not asked again"}


def refusal(status: str) -> str:
    """What the model is told when a command may not run."""
    return (f"not run: {REFUSED.get(status, status)}. Do not try this again in another form. Finish the task without "
            "it as well as you can, and tell the owner in one line what was left out and why.")


@dataclass(frozen=True)
class Approval:
    id: int
    job_id: int | None
    command: str
    reason: str
    status: str


def init(con: sqlite3.Connection) -> None:
    con.execute(SCHEMA)
    con.execute(GRANTS)
    if "everything" not in {r[1] for r in con.execute("PRAGMA table_info(approval_grants)")}:
        try:
            con.execute("ALTER TABLE approval_grants ADD COLUMN everything INTEGER NOT NULL DEFAULT 1")
        except sqlite3.OperationalError as e:  # bot and workers start together: another one added it
            if "duplicate column" not in str(e):
                raise
    con.commit()


def log_auto(con: sqlite3.Connection, job_id: int | None, command: str, reason: str) -> None:
    """A command the policy let run without asking: kept for the record (never announced)."""
    now = time.time()
    con.execute("INSERT INTO approvals (job_id, command, reason, created, status, announced, decided)"
                " VALUES (?, ?, ?, ?, 'auto', 1, ?)", (job_id, command, reason, now, now))
    con.commit()


def _get(con: sqlite3.Connection, approval_id: int) -> Approval:
    return Approval(*con.execute("SELECT id, job_id, command, reason, status FROM approvals WHERE id = ?",
                                 (approval_id,)).fetchone())


def _settled(con: sqlite3.Connection, job_id: int, command: str) -> bool:
    """True if asking again is pointless: the owner is away (one request expired), said no MAX_NO times, or said
    no to this very command. Each unanswered request costs WAIT_S (2026-12-19: three in a row ate a whole task)."""
    rows = con.execute("SELECT status, command FROM approvals WHERE job_id = ? AND status IN ('denied', 'expired')",
                       (job_id,)).fetchall()
    return (any(s == "expired" for s, _ in rows) or len(rows) >= MAX_NO
            or " ".join(command.split()) in {" ".join(c.split()) for _, c in rows})


def request(con: sqlite3.Connection, job_id: int, command: str, reason: str, now: float | None = None,
            risky: bool = False) -> int:
    """Ask the owner about a command in one of their jobs; approved at once (not announced) if they already
    said yes in that job. Risky commands (tools/policy.py) are covered only by "yes all". Only jobs can ask: anything without a job id (tests, trials) is refused. After an unanswered request or repeated noes the job gets "skipped" at once instead."""
    if job_id is None:
        raise ValueError("approval requests need the owner's job id")
    now = time.time() if now is None else now
    grant = con.execute("SELECT everything FROM approval_grants WHERE job_id = ?", (job_id,)).fetchone()
    granted = grant is not None and (bool(grant[0]) or not risky)
    status = "approved" if granted else "skipped" if _settled(con, job_id, command) else "pending"
    asks = status == "pending"
    cur = con.execute("INSERT INTO approvals (job_id, command, reason, created, status, announced, decided)"
                      " VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (job_id, command, reason, now, status, int(not asks), None if asks else now))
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


def decide_oldest(con: sqlite3.Connection, approve: bool, rest_of_job: bool = False,
                  job_ids: list[int] | None = None) -> Approval | None:
    """Settle the oldest pending request (the one the owner saw first), among `job_ids` if given (one chat's
    jobs). A yes also covers the job's later ordinary changes; `rest_of_job` ("yes all") covers everything,
    risky ones included, and settles the job's other pending requests."""
    scope = "" if job_ids is None else f" AND job_id IN ({','.join('?' * len(job_ids)) or 'NULL'})"
    row = con.execute(f"SELECT id, job_id FROM approvals WHERE status = 'pending'{scope} ORDER BY id LIMIT 1",
                      job_ids or ()).fetchone()
    if row is None:
        return None
    if approve and rest_of_job:
        con.execute("INSERT OR REPLACE INTO approval_grants (job_id, created, everything) VALUES (?, ?, 1)",
                    (row[1], time.time()))
        con.execute("UPDATE approvals SET status = 'approved', decided = ? WHERE status = 'pending' AND job_id = ?",
                    (time.time(), row[1]))
    con.execute("UPDATE approvals SET status = ?, decided = ? WHERE id = ? AND status = 'pending'",
                ("approved" if approve else "denied", time.time(), row[0]))
    if approve:
        con.execute("INSERT OR IGNORE INTO approval_grants (job_id, created, everything) VALUES (?, ?, 0)",
                    (row[1], time.time()))
    con.commit()
    return _get(con, row[0])
