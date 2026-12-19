"""What a Claude chat shows besides the answers: one live progress message per task, and Claude's own messages
and files (tables written by agent/claude_chat.py). Called from the bot's poll loop."""
from __future__ import annotations

import asyncio
import io
import json
import logging
import mimetypes
import sqlite3
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from nio import AsyncClient, UploadResponse

from chat import audio
from chat.formatting import rich

SHOW_AFTER_S = 8.0   # quick answers need no progress message
TYPING_MS = 30_000
log = logging.getLogger("chat.claude_live")
Send = Callable[[str, str, dict], Awaitable[object]]


def progress_text(status: str, seconds: float, steps: int, recent: list[str]) -> str:
    took = f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"
    n = f"{steps} step{'' if steps == 1 else 's'}"
    if status != "running":
        return f"{'✅ Done' if status == 'done' else '✋ Ended'} · {took} · {n}"
    minutes = int(seconds // 60)  # whole minutes, so the message is edited only when something changed
    return f"⏳ **Working** · {n}" + (f" · {minutes} min" if minutes else "") + "\n\n" + \
        "\n".join(f"- {line}" for line in recent)


def notice(text: str, replaces: str | None = None) -> dict:
    """m.notice: shown in the chat, no sound on the phone."""
    content = {**rich(text), "msgtype": "m.notice"}
    if replaces:
        return {**content, "m.new_content": dict(content), "m.relates_to": {"rel_type": "m.replace", "event_id": replaces}}
    return content


async def progress(client: AsyncClient, send: Send, con: sqlite3.Connection, now: float) -> None:
    rows = con.execute(
        "SELECT p.job_id, c.room_id, j.status, p.started, j.updated, p.steps, p.recent, p.event_id, p.shown"
        " FROM claude_progress p JOIN jobs j ON j.id = p.job_id JOIN chat_jobs c ON c.job_id = p.job_id"
        " WHERE j.status = 'running' OR p.event_id IS NOT NULL").fetchall()
    for job_id, room, status, started, updated, steps, recent, event_id, shown in rows:
        running = status in ("running", "queued")  # queued again: cut off by a restart, about to continue
        if running:
            await client.room_typing(room, True, timeout=TYPING_MS)
            if now - started < SHOW_AFTER_S or not steps:
                continue
        text = progress_text("running" if running else status, (now if running else updated) - started, steps,
                             json.loads(recent))
        if text != shown:
            r = await send(room, "m.room.message", notice(text, event_id))
            if not getattr(r, "event_id", None):
                continue
            con.execute("UPDATE claude_progress SET event_id = COALESCE(event_id, ?), shown = ? WHERE job_id = ?",
                        (r.event_id, text, job_id))
        if not running:
            con.execute("DELETE FROM claude_progress WHERE job_id = ?", (job_id,))
        con.commit()


async def send_file(client: AsyncClient, send: Send, room: str, path: Path, reply: dict | None = None) -> bool:
    """Upload (encrypted) and post one file; pictures show inline, audio gets a player. `reply`: relation fields."""
    data = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    r, keys = await client.upload(io.BytesIO(data), content_type="application/octet-stream", encrypt=True,
                                  filesize=len(data))
    if not isinstance(r, UploadResponse):
        log.error("upload of %s failed: %s", path.name, r)
        return False
    name = path.name.split("-", 2)[-1]  # without the time stamp of the sent/ folder
    kind = "m.image" if mime in ("image/png", "image/jpeg", "image/gif", "image/webp") else "m.file"
    extra = (await asyncio.to_thread(audio.fields, path) if mime.startswith("audio/") else None) or {}
    info = {"mimetype": mime, "size": len(data), **extra.pop("info", {})}
    sent = await send(room, "m.room.message", {
        "msgtype": kind, "body": name, "filename": name, "file": {**keys, "url": r.content_uri}, **extra, "info": info, **(reply or {})})
    return bool(getattr(sent, "event_id", None))


async def outgoing(client: AsyncClient, send: Send, con: sqlite3.Connection,
                   speak: Callable[[str, str, str], bool] = lambda key, room, text: False) -> None:
    """`speak(key, room, text)` -> True if the bot takes a long message over as voice (and marks it sent)."""
    for i, room, kind, body in con.execute(
            "SELECT id, room_id, kind, body FROM claude_outgoing WHERE sent = 0 ORDER BY id").fetchall():
        if kind == "file":
            ok = Path(body).is_file() and await send_file(client, send, room, Path(body))
            if not ok:
                await send(room, "m.room.message", rich(f"⚠️ I could not send the file {Path(body).name}; it is on the PC."))
        elif speak(f"out:{i}", room, body):
            continue
        else:
            r = await send(room, "m.room.message", rich(body))
            if not getattr(r, "event_id", None):
                continue  # try again at the next poll
        con.execute("UPDATE claude_outgoing SET sent = 1 WHERE id = ?", (i,))
        con.commit()


async def update(client: AsyncClient, send: Send, con: sqlite3.Connection, speak=lambda key, room, text: False) -> None:
    await progress(client, send, con, time.time())
    await outgoing(client, send, con, speak)
