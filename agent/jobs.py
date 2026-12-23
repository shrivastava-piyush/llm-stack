"""
A durable job queue backed by SQLite.

All functions expect an open :class:`sqlite3.Connection` passed as the first
argument. Stdlib only. Drafted by the local gpt-oss-20b via ask_local, reviewed and fixed by Claude.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Schema and constants
# --------------------------------------------------------------------------- #

SCHEMA: str = """
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY,
    created     REAL NOT NULL,
    updated     REAL NOT NULL,
    agent       TEXT NOT NULL,
    status      TEXT NOT NULL,
    prompt      TEXT NOT NULL,
    system      TEXT NOT NULL,
    max_tokens  INTEGER NOT NULL,
    result      TEXT,
    error       TEXT,
    attempts    INTEGER NOT NULL DEFAULT 0,
    parent_id   INTEGER,
    depth       INTEGER NOT NULL DEFAULT 0,
    tools       INTEGER NOT NULL DEFAULT 0,
    workspace   TEXT,
    senior      INTEGER NOT NULL DEFAULT 0,
    owner_claude INTEGER NOT NULL DEFAULT 0,
    local_only  INTEGER NOT NULL DEFAULT 0
);
"""
# columns added after the first release: name -> DDL, applied by init() to older databases
MIGRATIONS: dict[str, str] = {"tools": "ALTER TABLE jobs ADD COLUMN tools INTEGER NOT NULL DEFAULT 0",
                               "workspace": "ALTER TABLE jobs ADD COLUMN workspace TEXT",
                               "senior": "ALTER TABLE jobs ADD COLUMN senior INTEGER NOT NULL DEFAULT 0",
                               "owner_claude": "ALTER TABLE jobs ADD COLUMN owner_claude INTEGER NOT NULL DEFAULT 0",
                               "local_only": "ALTER TABLE jobs ADD COLUMN local_only INTEGER NOT NULL DEFAULT 0"}

# Index to speed up common queries
INDEX: str = """
CREATE INDEX IF NOT EXISTS idx_jobs_status_agent_id
ON jobs(status, agent, id);
"""

MAX_DEPTH: int = 3
DEFAULT_DB = Path(os.environ.get("LLM_JOBS_DB", Path.home() / "llm-data/jobs.db"))
WORKSPACES = Path(os.environ.get("LLM_JOBS_DIR", Path.home() / "llm-data/jobs"))

# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Job:
    """Represents a row in the jobs table."""
    id: int
    created: float
    updated: float
    agent: str
    status: str
    prompt: str
    system: str
    max_tokens: int
    result: str | None
    error: str | None
    attempts: int
    parent_id: int | None
    depth: int
    tools: bool = False  # run with the tool loop in a workspace
    workspace: str | None = None  # shared folder (a chat's project folder); None = the job's own folder
    senior: bool = False          # start with Claude (owner corrected or retried the local answer)
    owner_claude: bool = False    # the owner asked for Claude by name: no pacing, only the hard caps
    local_only: bool = False      # never goes to Claude (private chat, or Claude blocked it)

    @staticmethod
    def from_row(row: dict) -> "Job":
        """Create a :class:`Job` from a column-name -> value mapping."""
        return Job(**{**row, "tools": bool(row["tools"]), "senior": bool(row["senior"]),
                       "owner_claude": bool(row.get("owner_claude", 0)),
                       "local_only": bool(row.get("local_only", 0))})


# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

def _now() -> float:
    """Return the current time as a float timestamp."""
    return time.time()


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def init(con: sqlite3.Connection) -> None:
    """Create the jobs table and index; add columns missing from an older database."""
    con.executescript(SCHEMA + INDEX)
    have = {r[1] for r in con.execute("PRAGMA table_info(jobs)")}
    for column, ddl in MIGRATIONS.items():
        if column not in have:
            try:
                con.execute(ddl)
            except sqlite3.OperationalError as e:  # another worker added it a moment ago (both start together)
                if "duplicate column" not in str(e):
                    raise
    con.commit()


def workspace(job_id: int, root: Path | None = None, shared: str | None = None) -> Path:
    """The job's folder: its shared project folder if it has one, else its own (inputs, outputs, transcript)."""
    return Path(shared) if shared else (root or WORKSPACES) / str(job_id)


def submit(
    con: sqlite3.Connection,
    agent: str,
    prompt: str,
    system: str = "",
    max_tokens: int = 4096,
    parent_id: int | None = None,
    tools: bool = False,
    files: tuple[Path, ...] = (),
    workspaces: Path | None = None,
    shared_workspace: Path | None = None,
    senior: bool = False,
    owner_claude: bool = False,
    local_only: bool = False,
) -> int:
    """
    Insert a new job into the queue.

    `files` are copied into the job's workspace before the insert commits, so a worker
    never claims a job whose inputs are missing; a failed copy rolls the job back.
    Returns the new job's id.
    Raises :class:`ValueError` if the agent is invalid or the depth exceeds
    :data:`MAX_DEPTH`.
    """
    if agent not in ("gpu", "cpu", "claude"):  # claude: a chat's Claude Code session (agent/claude_chat.py)
        raise ValueError("agent must be 'gpu', 'cpu' or 'claude'")

    depth = 0
    if parent_id is not None:
        parent = get(con, parent_id)
        if parent is None:
            raise ValueError(f"parent job {parent_id} does not exist")
        depth = parent.depth + 1
        if depth > MAX_DEPTH:
            raise ValueError(f"job depth {depth} exceeds MAX_DEPTH {MAX_DEPTH}")

    now = _now()
    cur = con.execute(
        """
        INSERT INTO jobs
        (created, updated, agent, status, prompt, system, max_tokens,
         parent_id, depth, tools, workspace, senior, owner_claude, local_only)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now,
            now,
            agent,
            "queued",
            prompt,
            system,
            max_tokens,
            parent_id,
            depth,
            int(tools),
            str(shared_workspace) if shared_workspace else None,
            int(senior or owner_claude),
            int(owner_claude),
            int(local_only),
        ),
    )
    job_id = cur.lastrowid
    ws = workspace(job_id, workspaces, str(shared_workspace) if shared_workspace else None)
    try:
        if files:
            if len({Path(f).name for f in files}) != len(files):
                raise ValueError("input files must have distinct names")
            ws.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, ws / Path(f).name)
    except BaseException:
        con.rollback()
        if files and not shared_workspace:  # the id is reused after a rollback: no half-made folder
            shutil.rmtree(ws, ignore_errors=True)
        raise
    con.commit()
    return job_id


def get(con: sqlite3.Connection, job_id: int) -> Job | None:
    """Return the job with the given id, or ``None`` if it does not exist."""
    cur = con.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
    row = cur.fetchone()
    return Job.from_row(dict(zip([d[0] for d in cur.description], row))) if row else None


def claim(con: sqlite3.Connection, agent: str) -> Job | None:
    """
    Atomically claim the oldest queued job for *agent*.

    Returns the claimed :class:`Job` or ``None`` if no job is available.
    """
    con.execute("BEGIN IMMEDIATE")
    try:
        row = con.execute(
            "SELECT id FROM jobs WHERE status = 'queued' AND agent = ? ORDER BY id LIMIT 1",
            (agent,),
        ).fetchone()
        if row is not None:
            con.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated = ? WHERE id = ?",
                (_now(), row[0]),
            )
        con.commit()
    except BaseException:
        con.rollback()
        raise
    return get(con, row[0]) if row is not None else None


def finish(con: sqlite3.Connection, job_id: int, result: str) -> None:
    """Mark the job as finished and store its result."""
    now = _now()
    con.execute(
        """
        UPDATE jobs
        SET status = ?, result = ?, updated = ?
        WHERE id = ?
        """,
        ("done", result, now, job_id),
    )
    con.commit()


def fail(
    con: sqlite3.Connection,
    job_id: int,
    error: str,
    retry: bool = False,
    max_attempts: int = 2,
) -> None:
    """
    Mark the job as failed.

    If *retry* is ``True`` and the job has not exceeded *max_attempts*,
    it is returned to the queue; otherwise it is marked as failed.
    """
    now = _now()
    job = get(con, job_id)
    if job is None:
        return  # silently ignore unknown job

    new_status = "queued" if retry and job.attempts < max_attempts else "failed"
    con.execute(
        """
        UPDATE jobs
        SET status = ?, error = ?, updated = ?
        WHERE id = ?
        """,
        (new_status, error, now, job_id),
    )
    con.commit()


def cancel(con: sqlite3.Connection, job_id: int) -> bool:
    """
    Cancel a queued or running job.

    Returns ``True`` if the job was cancelled, ``False`` otherwise.
    """
    job = get(con, job_id)
    if job is None or job.status not in ("queued", "running"):
        return False

    now = _now()
    con.execute(
        """
        UPDATE jobs
        SET status = ?, updated = ?
        WHERE id = ?
        """,
        ("cancelled", now, job_id),
    )
    con.commit()
    return True


def requeue_stale(con: sqlite3.Connection, older_than_s: float, agent: str) -> int:
    """
    Requeue this agent's jobs marked running for longer than *older_than_s*.

    Only the agent's own jobs: a worker checks between its jobs, so any of its jobs still "running" then was
    cut off. Without the agent filter the idle CPU worker requeued the GPU's long jobs while they ran, and
    they ran twice (found 2026-12-15). Returns the number of jobs requeued.
    """
    threshold = _now() - older_than_s
    cur = con.execute(
        """
        UPDATE jobs
        SET status = ?, updated = ?
        WHERE status = ? AND updated < ? AND agent = ?
        """,
        ("queued", _now(), "running", threshold, agent),
    )
    con.commit()
    return cur.rowcount


MAX_RUNS = 3


def requeue_orphans(con: sqlite3.Connection, agent: str) -> int:
    """At worker start: jobs of this agent still marked running were cut off by a restart (one worker
    per agent), so queue them again. Returns the number requeued. One that was cut off MAX_RUNS times fails
    instead: it is probably what crashes the worker (2026-12-20: one job crash-looped it 600 times)."""
    con.execute("UPDATE jobs SET status = 'failed', error = ?, updated = ? WHERE status = 'running' AND agent = ?"
                " AND attempts >= ?", (f"stopped after {MAX_RUNS} tries that were all cut off", _now(), agent, MAX_RUNS))
    cur = con.execute("UPDATE jobs SET status = 'queued', updated = ? WHERE status = 'running' AND agent = ?",
                      (_now(), agent))
    con.commit()
    return cur.rowcount


def counts(con: sqlite3.Connection) -> dict[str, int]:
    """Return a mapping of status to the number of jobs in that status."""
    cur = con.execute(
        """
        SELECT status, COUNT(*) FROM jobs GROUP BY status
        """
    )
    return {row[0]: row[1] for row in cur}
