"""Per-chat memory, so a chat can pause for days and resume with its context (no session kept alive).

Each message is answered by a fresh agent run whose prompt is rebuilt from:
  - the chat's running summary (older turns, condensed by the CPU model in the background),
  - the last RECENT_TURNS exchanges verbatim,
  - the chat's project folder (files persist across messages).
Turns that fall out of the recent window are folded into the summary in batches of at least BATCH.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path

from agent import jobs

RECENT_TURNS = 8       # estimate: verbatim exchanges kept in every prompt
BATCH = 4              # fold old turns into the summary once this many have left the window
MAX_TURN_CHARS = 2000  # per answer inside the summary prompt
ROOMS = Path(os.environ.get("LLM_ROOMS_DIR", Path.home() / "llm-data/rooms"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS room_memory (
    room_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL DEFAULT '',
    upto_job INTEGER NOT NULL DEFAULT 0,   -- turns with job_id <= this are in the summary
    pending_job INTEGER,                   -- summary job running
    pending_upto INTEGER
)"""
SUMMARY_SYSTEM = ("You keep the running notes of a long chat between the owner and their assistant. Merge the "
                  "new exchanges into the notes: keep goals, decisions, facts, numbers, file names, open "
                  "questions and the owner's preferences; drop small talk. At most 400 words, plain bullet "
                  "points. Reply with the updated notes only.")


def init(con: sqlite3.Connection) -> None:
    con.execute(SCHEMA)
    con.commit()


def room_folder(room_id: str, root: Path | None = None) -> Path:
    """The chat's project folder (files persist across its messages)."""
    return (root or ROOMS) / hashlib.sha256(room_id.encode()).hexdigest()[:16]


def _memory(con: sqlite3.Connection, room_id: str) -> tuple[str, int, int | None, int | None]:
    row = con.execute("SELECT summary, upto_job, pending_job, pending_upto FROM room_memory WHERE room_id = ?",
                      (room_id,)).fetchone()
    return row or ("", 0, None, None)


def _done_turns(con: sqlite3.Connection, room_id: str) -> list[tuple[int, str, str]]:
    return con.execute(
        "SELECT c.job_id, c.user_text, j.result FROM chat_jobs c JOIN jobs j ON j.id = c.job_id"
        " WHERE c.room_id = ? AND j.status = 'done' AND c.user_text IS NOT NULL ORDER BY c.job_id",
        (room_id,)).fetchall()


def prompt(con: sqlite3.Connection, room_id: str, text: str) -> str:
    """The new message with the chat's notes and recent exchanges in front of it."""
    summary, upto, _, _ = _memory(con, room_id)
    recent = [t for t in _done_turns(con, room_id) if t[0] > upto][-RECENT_TURNS:]
    parts = []
    if summary:
        parts.append(f"Notes on this chat so far:\n{summary}")
    if recent:
        parts.append("Recent conversation:\n\n" + "\n\n".join(f"Owner: {u}\nAssistant: {r}" for _, u, r in recent))
    return "\n\n".join(parts + [f"Owner: {text}"]) if parts else text


def due(con: sqlite3.Connection, room_id: str) -> list[tuple[int, str, str]]:
    """Old turns to fold into the summary now (empty if not enough yet or a summary job is running)."""
    _, upto, pending, _ = _memory(con, room_id)
    if pending is not None:
        return []
    old = [t for t in _done_turns(con, room_id) if t[0] > upto][:-RECENT_TURNS]
    return old if len(old) >= BATCH else []


def start(con: sqlite3.Connection, room_id: str, turns: list[tuple[int, str, str]]) -> int:
    """Queue a summary job on the CPU agent (cheap, local) for these turns."""
    summary, upto, _, _ = _memory(con, room_id)
    body = "\n\n".join(f"Owner: {u}\nAssistant: {(r or '')[:MAX_TURN_CHARS]}" for _, u, r in turns)
    job_id = jobs.submit(con, "cpu", f"Current notes:\n{summary or '(none yet)'}\n\nNew exchanges:\n\n{body}",
                         system=SUMMARY_SYSTEM, max_tokens=1500)
    con.execute("INSERT INTO room_memory (room_id, upto_job, pending_job, pending_upto) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(room_id) DO UPDATE SET pending_job = excluded.pending_job,"
                " pending_upto = excluded.pending_upto", (room_id, upto, job_id, turns[-1][0]))
    con.commit()
    return job_id


def collect(con: sqlite3.Connection) -> int:
    """Store finished summary jobs; a failed one is dropped and retried later. Returns summaries stored."""
    stored = 0
    for room_id, job_id, upto in con.execute(
            "SELECT room_id, pending_job, pending_upto FROM room_memory WHERE pending_job IS NOT NULL").fetchall():
        job = jobs.get(con, job_id)
        if job is not None and job.status in ("queued", "running"):
            continue
        if job is None or job.status != "done" or not (job.result or "").strip():  # retried on the next pass
            con.execute("UPDATE room_memory SET pending_job = NULL, pending_upto = NULL WHERE room_id = ?",
                        (room_id,))
        else:
            con.execute("UPDATE room_memory SET summary = ?, upto_job = ?, pending_job = NULL, pending_upto = NULL"
                        " WHERE room_id = ?", (job.result.strip(), upto, room_id))
            stored += 1
    con.commit()
    return stored


def maintain(con: sqlite3.Connection) -> None:
    """One housekeeping pass for every chat: store finished summaries, start due ones."""
    collect(con)
    one_off = {r for (r,) in con.execute("SELECT room_id FROM chat_modes WHERE private = 2")} \
        if con.execute("SELECT 1 FROM sqlite_master WHERE name = 'chat_modes'").fetchone() else set()
    for (room_id,) in con.execute("SELECT DISTINCT room_id FROM chat_jobs").fetchall():
        if room_id in one_off:  # one-off tasks (chat/commands.py): no notes needed
            continue
        if turns := due(con, room_id):
            start(con, room_id, turns)
