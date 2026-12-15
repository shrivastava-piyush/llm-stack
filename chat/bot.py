"""Matrix bot (plan §8): the owner's chat <-> the job queue. Thin transport around chat/commands.py.

- Talks to the local Tuwunel over 127.0.0.1 (no TLS needed on the same host).
- Accepts messages only from the owner account, only in its direct room; ignores history from before start.
- Plain messages are a chat (typing indicator, direct reply); `job:` / `cpu:` tasks answer in a thread.
Secrets/state in ~/llm-data/matrix/: accounts.json (from setup), session.json, state.json.

Run: .venv/bin/python -m chat.bot   (service: deploy/systemd-user/llm-chat-bot.service)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from nio import (AsyncClient, DownloadError, InviteMemberEvent, LoginResponse, MatrixRoom, RoomCreateResponse,
                 RoomMessageMedia, RoomMessageText)
from nio.api import RoomPreset, RoomVisibility

from agent import approvals, audit, jobs
from agent.backends import default_backends
from agent.mcp_server import status as model_status
from chat import commands

HOMESERVER = os.environ.get("LLM_MATRIX_URL", "http://127.0.0.1:8008")
DIR = Path.home() / "llm-data/matrix"
POLL_S = 3.0
INBOX = DIR / "inbox"          # files the owner sends; copied into a job's workspace when used
MAX_FILE_BYTES = 50 * 2**20    # estimate: enough for photos and documents
log = logging.getLogger("chat.bot")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def write_private(path: Path, data: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)


def safe_name(name: str) -> str:
    """A plain file name from whatever the client sent (no folders, no hidden files)."""
    name = Path(name or "file").name.lstrip(".").strip() or "file"
    return "".join(c if c.isalnum() or c in "._- " else "_" for c in name)[:120]


def direct_reply(event_id: str, text: str) -> dict:
    return {"msgtype": "m.text", "body": text, "m.relates_to": {"m.in_reply_to": {"event_id": event_id}}}


def thread_reply(root_event_id: str, text: str) -> dict:
    return {"msgtype": "m.text", "body": text,
            "m.relates_to": {"rel_type": "m.thread", "event_id": root_event_id, "is_falling_back": True,
                             "m.in_reply_to": {"event_id": root_event_id}}}


class Bot:
    def __init__(self, db: Path = jobs.DEFAULT_DB):
        accounts = read_json(DIR / "accounts.json")
        self.owner = accounts["owner"]["user_id"]
        self.me = accounts["llmbot"]
        self.client = AsyncClient(HOMESERVER, self.me["user_id"])
        self.con = sqlite3.connect(db)
        commands.init(self.con)
        self.state = read_json(DIR / "state.json")

    async def login(self) -> None:
        s = read_json(DIR / "session.json")
        if s:
            self.client.restore_login(s["user_id"], s["device_id"], s["access_token"])
            return
        r = await self.client.login(self.me["password"], device_name="llm-stack bot")
        if not isinstance(r, LoginResponse):
            raise SystemExit(f"login failed: {r}")
        write_private(DIR / "session.json",
                      {"user_id": r.user_id, "device_id": r.device_id, "access_token": r.access_token})

    async def ensure_room(self) -> str:
        if room := self.state.get("room_id"):
            return room
        r = await self.client.room_create(visibility=RoomVisibility.private, is_direct=True, invite=[self.owner],
                                          preset=RoomPreset.trusted_private_chat, name="llm-stack")
        if not isinstance(r, RoomCreateResponse):
            raise SystemExit(f"room creation failed: {r}")
        self.state["room_id"] = r.room_id
        write_private(DIR / "state.json", self.state)
        return r.room_id

    def status_text(self) -> str:
        with closing(audit.connect()) as acon:
            text = model_status(default_backends(), acon)
        c = jobs.counts(self.con)
        return text + "\njobs: " + (", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "none")

    async def on_message(self, room: MatrixRoom, event: RoomMessageText) -> None:
        if event.sender != self.owner or room.room_id != self.state.get("room_id"):
            return
        backends = default_backends()
        states = dict(zip(backends, await asyncio.gather(
            *(asyncio.to_thread(b.health) for b in backends.values()))))  # off the event loop
        out = commands.handle(self.con, event.body, room.room_id, event.event_id, self.status_text,
                              health=lambda agent: states.get(agent, "unknown"))
        if out.quiet:  # chat: show "typing" until the answer is posted
            await self.client.room_typing(room.room_id, True, timeout=120_000)
        else:
            await self.client.room_send(room.room_id, "m.room.message", thread_reply(event.event_id, out.text))

    async def on_media(self, room: MatrixRoom, event: RoomMessageMedia) -> None:
        """A photo or file from the owner: save it; the next message can use it."""
        if event.sender != self.owner or room.room_id != self.state.get("room_id"):
            return
        content = event.source.get("content", {})
        name = safe_name(content.get("filename") or event.body)
        size = (content.get("info") or {}).get("size") or 0
        if size > MAX_FILE_BYTES:
            text = f"{name} is too large ({size / 2**20:.0f} MiB; limit {MAX_FILE_BYTES // 2**20} MiB)"
        else:
            r = await self.client.download(mxc=event.url)
            if isinstance(r, DownloadError) or len(r.body) > MAX_FILE_BYTES:
                text = f"could not download {name}: {getattr(r, 'message', 'too large')}"
            else:
                path = INBOX / event.event_id.strip("$").replace("/", "_") / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.body)
                text = commands.add_file(self.con, room.room_id, path)
        await self.client.room_send(room.room_id, "m.room.message", direct_reply(event.event_id, text))

    async def on_invite(self, room: MatrixRoom, event: InviteMemberEvent) -> None:
        if event.sender == self.owner and event.state_key == self.me["user_id"]:
            await self.client.join(room.room_id)

    async def report_finished(self) -> None:
        while True:
            for a in approvals.pending_unannounced(self.con):
                r = await self.client.room_send(self.state["room_id"], "m.room.message",
                                                {"msgtype": "m.text", "body": commands.approval_prompt(a)})
                if getattr(r, "event_id", None):
                    approvals.mark_announced(self.con, a.id)
            for f in commands.finished(self.con):
                content = (thread_reply if f.threaded else direct_reply)(f.event_id, f.text)
                r = await self.client.room_send(f.room_id, "m.room.message", content)
                if not f.threaded:
                    await self.client.room_typing(f.room_id, False)
                if getattr(r, "event_id", None):
                    commands.mark_notified(self.con, f.job_id)
            await asyncio.sleep(POLL_S)

    async def run(self) -> None:
        await self.login()
        room = await self.ensure_room()
        await self.client.sync(timeout=0, full_state=True)  # skip history: callbacks only see new events
        self.client.add_event_callback(self.on_message, RoomMessageText)
        self.client.add_event_callback(self.on_media, RoomMessageMedia)
        self.client.add_event_callback(self.on_invite, InviteMemberEvent)
        log.info("bot ready in %s", room)
        await asyncio.gather(self.client.sync_forever(timeout=30_000), self.report_finished())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("nio").setLevel(logging.WARNING)  # nio logs every state event at INFO
    asyncio.run(Bot().run())


if __name__ == "__main__":
    main()
