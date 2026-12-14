"""Chat commands for the Matrix bot (plan §8): pure logic, no Matrix code, so it is testable.

Messages from the owner:
  help | status | jobs | cancel <id> | cpu: <task> | local: <task> | anything else -> a GPU job
Jobs created from chat are tracked in `chat_jobs` (same SQLite file as the job queue), so the bot can
answer in the job's thread when it finishes, even after a restart.
"""
from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass

from agent import jobs

HELP = """Commands:
  status         local models and today's use
  jobs           recent jobs
  cancel <id>    cancel a queued or running job
  cpu: <task>    run on the small CPU model
  local: <task>  run on the GPU model (same as plain text)
Anything else becomes a job for the GPU model; the answer comes back in a thread."""

NOT_YET = {"review", "power"}  # planned commands (§8), not built yet
MAX_REPLY_CHARS = 30_000       # Matrix events are limited to 64 KiB
RATE_LIMIT = (10, 600.0)       # at most 10 new jobs per 10 minutes

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_jobs (
    job_id INTEGER PRIMARY KEY,
    room_id TEXT NOT NULL,
    event_id TEXT NOT NULL,      -- the owner's message: answers go in its thread
    created REAL NOT NULL,
    notified INTEGER NOT NULL DEFAULT 0
)"""


@dataclass(frozen=True)
class Outgoing:
    text: str
    job_id: int | None = None    # set when the message created a job


def init(con: sqlite3.Connection) -> None:
    jobs.init(con)
    con.execute(SCHEMA)
    con.commit()


def recent_job_count(con: sqlite3.Connection, now: float, window_s: float) -> int:
    return con.execute("SELECT COUNT(*) FROM chat_jobs WHERE created >= ?", (now - window_s,)).fetchone()[0]


def handle(con: sqlite3.Connection, text: str, room_id: str, event_id: str,
           status: Callable[[], str], now: float | None = None) -> Outgoing:
    """Reply to one owner message; may queue a job (tracked for the thread answer)."""
    now = time.time() if now is None else now
    msg = text.strip()
    word = msg.split(maxsplit=1)[0].lower() if msg else ""
    if word in ("", "help", "?"):
        return Outgoing(HELP)
    if word == "status":
        return Outgoing(status())
    if word == "jobs":
        return Outgoing(job_list(con))
    if word == "cancel":
        arg = msg.split(maxsplit=1)[1:] or [""]
        if not arg[0].isdigit():
            return Outgoing("usage: cancel <job id>")
        return Outgoing(f"job {arg[0]} cancelled" if jobs.cancel(con, int(arg[0]))
                        else f"job {arg[0]}: nothing to cancel")
    if word in NOT_YET:
        return Outgoing(f"'{word}' is planned but not built yet")
    agent, prompt = "gpu", msg
    for prefix, a in (("cpu:", "cpu"), ("local:", "gpu")):
        if msg.lower().startswith(prefix):
            agent, prompt = a, msg[len(prefix):].strip()
    if not prompt:
        return Outgoing("empty task")
    limit, window = RATE_LIMIT
    if recent_job_count(con, now, window) >= limit:
        return Outgoing(f"rate limit: at most {limit} jobs per {window / 60:.0f} minutes")
    job_id = jobs.submit(con, agent, prompt)
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created) VALUES (?,?,?,?)",
                (job_id, room_id, event_id, now))
    con.commit()
    return Outgoing(f"job {job_id} queued on the {agent.upper()} model", job_id)


def job_list(con: sqlite3.Connection, n: int = 10) -> str:
    rows = con.execute("SELECT id, agent, status, substr(prompt, 1, 60) FROM jobs ORDER BY id DESC LIMIT ?",
                       (n,)).fetchall()
    if not rows:
        return "no jobs yet"
    return "\n".join(f"{i}  {a}  {s}  {p.replace(chr(10), ' ')}" for i, a, s, p in rows)


@dataclass(frozen=True)
class Finished:
    job_id: int
    room_id: str
    event_id: str
    text: str


def finished(con: sqlite3.Connection) -> list[Finished]:
    """Chat jobs that ended (done / failed / cancelled) and are not reported yet."""
    rows = con.execute(
        "SELECT c.job_id, c.room_id, c.event_id FROM chat_jobs c JOIN jobs j ON j.id = c.job_id"
        " WHERE c.notified = 0 AND j.status IN ('done', 'failed', 'cancelled') ORDER BY c.job_id").fetchall()
    out = []
    for job_id, room_id, event_id in rows:
        job = jobs.get(con, job_id)
        if job.status == "done":
            text = job.result or ""
            if len(text) > MAX_REPLY_CHARS:
                text = text[:MAX_REPLY_CHARS] + f"\n\n[cut at {MAX_REPLY_CHARS} characters]"
        else:
            text = f"job {job_id} {job.status}" + (f": {job.error}" if job.error else "")
        out.append(Finished(job_id, room_id, event_id, text))
    return out


def mark_notified(con: sqlite3.Connection, job_id: int) -> None:
    con.execute("UPDATE chat_jobs SET notified = 1 WHERE job_id = ?", (job_id,))
    con.commit()
