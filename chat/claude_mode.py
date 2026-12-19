"""Commands in a chat where every message goes to a full Claude Code session (agent/claude_chat.py).

Only these exact phrases are commands; everything else, also "help me with ..." or "status of my trip", is a
message for Claude.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

from agent import claude_chat, jobs

HELP = """🟣 **This chat is Claude Code on your PC**, with the same abilities as in its terminal.

Just type. You can write again while it works, and send photos or files.

- **stop** – interrupt the current work
- **claude new** – start a fresh conversation
- **claude chats** – recent conversations, including the PC's terminal
- **claude open <id>** – continue a copy of one of them here
- **claude model opus | sonnet | haiku | default**
- **claude budget** – usage and limits
- **claude, /compact** – Claude Code's own slash commands
- **voice on | off** – long answers as voice messages
- **text** – the last answer in writing
- **status** – is the PC healthy"""
MODELS = ("opus", "sonnet", "haiku", "fable")
NEW = {"claude new", "new chat", "/new", "/clear", "claude, /clear", "claude /clear"}
STOP = {"stop", "cancel", "claude stop", "claude, stop"}
TRANSCRIPTS = Path.home() / ".claude/projects"
LISTED = 8
TAIL_BYTES = 400_000  # titles are repeated through a transcript: the end is enough


def stop(con: sqlite3.Connection, room_id: str) -> int:
    """Cancel the chat's waiting and running messages (the service then interrupts Claude)."""
    ids = [i for (i,) in con.execute(
        "SELECT j.id FROM jobs j JOIN chat_jobs c ON c.job_id = j.id WHERE c.room_id = ? AND j.agent = ?"
        " AND j.status IN ('queued', 'running')", (room_id, claude_chat.AGENT))]
    stopped = sum(jobs.cancel(con, i) for i in ids)
    con.executemany("UPDATE chat_jobs SET notified = 1 WHERE job_id = ?", [(i,) for i in ids])  # the reply says it
    con.commit()
    return stopped


def transcripts() -> list[Path]:
    """Claude Code conversations started in the chats' folder, newest first."""
    folder = TRANSCRIPTS / re.sub(r"[^A-Za-z0-9]", "-", str(claude_chat.CWD))
    return sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)


def title(path: Path) -> str:
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - TAIL_BYTES))
        lines = f.read().decode(errors="replace").splitlines()
    found = {}
    for line in lines:
        if '"ai-title"' in line or '"custom-title"' in line or '"last-prompt"' in line:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            found[e.get("type")] = e.get("customTitle") or e.get("aiTitle") or e.get("lastPrompt")
    text = found.get("custom-title") or found.get("ai-title") or found.get("last-prompt") or "(no title)"
    return " ".join(str(text).split())[:70]


def list_chats(current: str, now: float) -> str:
    lines = []
    for p in transcripts()[:LISTED]:
        age_h = (now - p.stat().st_mtime) / 3600
        age = f"{age_h * 60:.0f} min" if age_h < 1 else f"{age_h:.0f} h" if age_h < 48 else f"{age_h / 24:.0f} days"
        here = " ← this chat" if p.stem == current else ""
        lines.append(f"- `{p.stem[:6]}` {title(p)} · {age} ago{here}")
    if not lines:
        return "No saved conversations yet."
    return "🗂️ **Recent conversations**\n\n" + "\n".join(lines) + "\n\nContinue a copy of one here: **claude open <id>**"


def open_chat(con: sqlite3.Connection, room_id: str, prefix: str) -> str:
    found = [p for p in transcripts() if len(prefix) >= 4 and p.stem.startswith(prefix)]
    if len(found) != 1:
        return "I can't find that one. Type **claude chats** for the list, then **claude open** and its id."
    stop(con, room_id)
    claude_chat.new_session(con, room_id, fork_from=found[0].stem)
    return f"📂 Opened a copy of **{title(found[0])}**. Your next message continues it; the original stays as it is."


def command(con: sqlite3.Connection, room_id: str, msg: str, now: float | None = None) -> str | None:
    """The reply to a command, or None if this is a message for Claude."""
    text = " ".join(msg.lower().split()).rstrip(".!")
    if text in ("", "help", "?", "claude help"):
        return HELP
    if text in STOP:
        return "✋ Stopped. Tell me what to do instead." if stop(con, room_id) else "Nothing is running."
    if text in NEW:
        stop(con, room_id)
        claude_chat.new_session(con, room_id)
        return "✨ Fresh conversation. The old one stays in **claude chats**."
    if text == "claude chats":
        return list_chats(claude_chat.session(con, room_id).session_id, time.time() if now is None else now)
    if m := re.fullmatch(r"claude open `?([0-9a-f-]+)`?", text):
        return open_chat(con, room_id, m[1])
    if m := re.fullmatch(r"claude model(?: (\S+))?", text):
        if m[1] not in (*MODELS, "default"):
            return f"Now: **{claude_chat.session(con, room_id).model or 'default'}**. Change with: claude model " + \
                " | ".join((*MODELS, "default"))
        claude_chat.set_model(con, room_id, None if m[1] == "default" else m[1])
        return f"🧠 Model for this chat: **{m[1]}**, from the next message on."
    return None
