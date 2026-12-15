"""Chat commands for the Matrix bot (plan §8): pure logic, no Matrix code, so it is testable.

Messages from the owner:
  help | status | jobs | cancel <id>
  anything else: goes to the front agent (agent/front.py), which picks the model itself; direct reply,
  recent turns as context, tools available. The owner never chooses a model.
Messages run through the job queue (one audited path) and are tracked in `chat_jobs` (same SQLite file),
with the route and its reason, so the bot can answer after a restart and the routing can be checked.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from collections.abc import Callable
from dataclasses import dataclass

from agent import approvals, jobs
from agent.front import FRONT_SYSTEM, route

HELP = """Just type: the assistant picks the right model and tools itself.
Commands:
  status         local models and today's use
  jobs           recent jobs
  cancel <id>    cancel a queued or running job"""

CHAT_HISTORY_TURNS = 4

NOT_YET = {"review", "power"}  # planned commands (§8), not built yet
MAX_REPLY_CHARS = 30_000       # Matrix events are limited to 64 KiB
CHAT_RATE_LIMIT = (30, 600.0)  # messages: at most 30 per 10 minutes

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_jobs (
    job_id INTEGER PRIMARY KEY,
    room_id TEXT NOT NULL,
    event_id TEXT NOT NULL,      -- the owner's message: answers go in its thread
    created REAL NOT NULL,
    notified INTEGER NOT NULL DEFAULT 0,
    threaded INTEGER NOT NULL DEFAULT 1,  -- 1: background job (thread answer), 0: chat (direct reply)
    user_text TEXT,                        -- the owner's message as typed (chat history)
    route TEXT,                            -- agent the front router chose
    route_reason TEXT                      -- why (agent/front.py)
)"""
FILES_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_files (
    id INTEGER PRIMARY KEY,
    room_id TEXT NOT NULL,
    path TEXT NOT NULL,     -- saved copy in the bot's inbox
    created REAL NOT NULL,
    job_id INTEGER          -- set when a message used it
)"""
FILE_WINDOW_S = 3600.0  # files sent in the last hour go with the next message
COLUMNS = {"threaded": "INTEGER NOT NULL DEFAULT 1", "user_text": "TEXT",  # added after the first version
           "route": "TEXT", "route_reason": "TEXT"}


@dataclass(frozen=True)
class Outgoing:
    text: str
    job_id: int | None = None    # set when the message created a job
    quiet: bool = False          # nothing to send now (chat: the answer comes when the job ends)


YES, NO = {"yes", "y", "approve"}, {"no", "n", "deny"}  # not "ok": the owner says it in passing
YES_ALL = {"yes all", "yes to all", "approve all"}       # approve the rest of that job too


def init(con: sqlite3.Connection) -> None:
    jobs.init(con)
    approvals.init(con)
    con.execute(FILES_SCHEMA)
    con.execute(SCHEMA)
    have = {row[1] for row in con.execute("PRAGMA table_info(chat_jobs)")}
    for col, decl in COLUMNS.items():
        if col not in have:
            con.execute(f"ALTER TABLE chat_jobs ADD COLUMN {col} {decl}")
    con.commit()


def recent_message_count(con: sqlite3.Connection, now: float, window_s: float) -> int:
    return con.execute("SELECT COUNT(*) FROM chat_jobs WHERE created >= ?", (now - window_s,)).fetchone()[0]


def chat_prompt(con: sqlite3.Connection, room_id: str, text: str) -> str:
    """The new message, preceded by the last few finished chat turns in this room."""
    rows = con.execute(
        "SELECT c.user_text, j.result FROM chat_jobs c JOIN jobs j ON j.id = c.job_id WHERE c.room_id = ?"
        " AND c.threaded = 0 AND j.status = 'done' ORDER BY c.job_id DESC LIMIT ?",
        (room_id, CHAT_HISTORY_TURNS)).fetchall()
    if not rows:
        return text
    turns = "\n\n".join(f"Owner: {u}\nAssistant: {r}" for u, r in reversed(rows))
    return f"Recent conversation:\n\n{turns}\n\nOwner: {text}"


def handle(con: sqlite3.Connection, text: str, room_id: str, event_id: str,
           status: Callable[[], str], health: Callable[[str], str], now: float | None = None) -> Outgoing:
    """Reply to one owner message: a command, or a front-agent job (answered when it ends)."""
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
    answer = msg.lower().rstrip(".!")
    if answer in YES | NO | YES_ALL and approvals.has_pending(con):
        a = approvals.decide_oldest(con, answer in YES | YES_ALL, rest_of_job=answer in YES_ALL)
        extra = " (and the rest of this job)" if answer in YES_ALL and a.status == "approved" else ""
        return Outgoing(f"{'Approved, running' if a.status == 'approved' else 'Denied, not running'}: "
                        f"{a.command}{extra}")
    if word in NOT_YET:
        return Outgoing(f"'{word}' is planned but not built yet")
    limit, window = CHAT_RATE_LIMIT
    if recent_message_count(con, now, window) >= limit:
        return Outgoing(f"rate limit: at most {limit} messages per {window / 60:.0f} minutes")
    prompt = chat_prompt(con, room_id, msg)
    files = pending_files(con, room_id, now)
    if files:
        prompt += "\n\n(The owner sent these files; they are in your workspace: " + \
            ", ".join(p.name for _, p in files) + ")"
    r = route(len(prompt), health)
    try:
        job_id = jobs.submit(con, r.agent, prompt, system=FRONT_SYSTEM, tools=True,
                             files=tuple(p for _, p in files))
    except (OSError, ValueError) as e:
        return Outgoing(f"could not attach the files: {e}")
    con.executemany("UPDATE chat_files SET job_id = ? WHERE id = ?", [(job_id, i) for i, _ in files])
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded, user_text, route, route_reason)"
                " VALUES (?,?,?,?,0,?,?,?)", (job_id, room_id, event_id, now, msg, r.agent, r.reason))
    con.commit()
    return Outgoing("", job_id, quiet=True)


def add_file(con: sqlite3.Connection, room_id: str, path: Path, now: float | None = None) -> str:
    """A file the owner sent: kept for their next message."""
    con.execute("INSERT INTO chat_files (room_id, path, created) VALUES (?, ?, ?)",
                (room_id, str(path), time.time() if now is None else now))
    con.commit()
    return f"Got it: {path.name}. What should I do with it?"


def pending_files(con: sqlite3.Connection, room_id: str, now: float) -> list[tuple[int, Path]]:
    rows = con.execute("SELECT id, path FROM chat_files WHERE room_id = ? AND job_id IS NULL AND created >= ?"
                       " ORDER BY id", (room_id, now - FILE_WINDOW_S)).fetchall()
    return [(i, Path(p)) for i, p in rows if Path(p).is_file()]


def approval_prompt(a: approvals.Approval) -> str:
    return (f"The assistant wants to run this on the PC:\n\n{a.command}\n\nWhy: {a.reason}\n\n"
            f"Reply yes, no, or \"yes all\" to allow the rest of this task (expires in "
            f"{approvals.WAIT_S / 60:.0f} min).")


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
    threaded: bool


def finished(con: sqlite3.Connection) -> list[Finished]:
    """Chat jobs that ended (done / failed / cancelled) and are not reported yet."""
    rows = con.execute(
        "SELECT c.job_id, c.room_id, c.event_id, c.threaded FROM chat_jobs c JOIN jobs j ON j.id = c.job_id"
        " WHERE c.notified = 0 AND j.status IN ('done', 'failed', 'cancelled') ORDER BY c.job_id").fetchall()
    out = []
    for job_id, room_id, event_id, threaded in rows:
        job = jobs.get(con, job_id)
        if job.status == "done":
            text = job.result or ""
            if len(text) > MAX_REPLY_CHARS:
                text = text[:MAX_REPLY_CHARS] + f"\n\n[cut at {MAX_REPLY_CHARS} characters]"
        else:
            text = f"job {job_id} {job.status}" + (f": {job.error}" if job.error else "")
        out.append(Finished(job_id, room_id, event_id, text, bool(threaded)))
    return out


def mark_notified(con: sqlite3.Connection, job_id: int) -> None:
    con.execute("UPDATE chat_jobs SET notified = 1 WHERE job_id = ?", (job_id,))
    con.commit()
