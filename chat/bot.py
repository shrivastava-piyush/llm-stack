"""Matrix bot (plan §8): the owner's chat <-> the job queue. Thin transport around chat/commands.py.

- Talks to the local Tuwunel over 127.0.0.1 (no TLS needed on the same host).
- Accepts messages only from the owner account, in the owner's chats with the bot; ignores older history.
- End-to-end encryption: Element encrypts the chats the owner creates, so the bot has its own device keys
  (store in ~/llm-data/matrix/crypto) and decrypts; a message it cannot decrypt gets a visible reply.
- Plain messages are a chat (typing indicator, direct reply); `job:` / `cpu:` tasks answer in a thread.
Secrets/state in ~/llm-data/matrix/: accounts.json (from setup), session.json, state.json.

Run: .venv/bin/python -m chat.bot   (service: deploy/systemd-user/llm-chat-bot.service)
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import sqlite3
import tempfile
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from nio import (AsyncClient, AsyncClientConfig, DownloadError, InviteMemberEvent, LoginResponse, MatrixRoom,
                 MegolmEvent, RoomCreateResponse, RoomEncryptedMedia, RoomMessageMedia, RoomMessageText)
from nio.crypto.attachments import decrypt_attachment
from nio.api import RoomPreset, RoomVisibility

from agent import anomalies, approvals, audit, jobs, usage_guard
from agent.backends import default_backends
from agent.mcp_server import status as model_status
from chat import claude_live, commands, memory, stats, voice
from chat.formatting import rich

HOMESERVER = os.environ.get("LLM_MATRIX_URL", "http://127.0.0.1:8008")
DIR = Path(os.environ.get("LLM_MATRIX_DIR", Path.home() / "llm-data/matrix"))  # another one: a test bot
POLL_S = 3.0
REPORT_HOUR = 9               # weekly report: Monday from 09:00 local time
CRYPTO = DIR / "crypto"        # the bot device's encryption keys (secret)
INBOX = DIR / "inbox"          # files the owner sends; copied into a job's workspace when used
MAX_FILE_BYTES = 50 * 2**20    # estimate: enough for photos and documents
ENCRYPTED = {"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}}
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


def status_markdown(model_text: str, counts: dict[str, int]) -> str:
    """The status reply as a short formatted card."""
    icon = {"ok": "✅", "down": "🔴", "loading": "⏳"}
    lines = []
    for line in model_text.splitlines():
        name, _, rest = line.partition(": ")
        state = rest.split(" ", 1)[0]
        if name in ("gpu", "cpu"):
            lines.append(f"- **{name.upper()} model:** {icon.get(state, '⚠️')} {state}")
        elif line.strip():
            lines.append(f"- {line.strip()}")
    jobs_line = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"
    return "🖥️ **Status**\n\n" + "\n".join(lines) + f"\n- **Jobs:** {jobs_line}"


def direct_reply(event_id: str, text: str) -> dict:
    return {**rich(text), "m.relates_to": {"m.in_reply_to": {"event_id": event_id}}}


def thread_reply(root_event_id: str, text: str) -> dict:
    return {**rich(text),
            "m.relates_to": {"rel_type": "m.thread", "event_id": root_event_id, "is_falling_back": True,
                             "m.in_reply_to": {"event_id": root_event_id}}}


class Bot:
    def __init__(self, db: Path = jobs.DEFAULT_DB):
        accounts = read_json(DIR / "accounts.json")
        self.owner = accounts["owner"]["user_id"]
        self.me = accounts["llmbot"]
        CRYPTO.mkdir(mode=0o700, exist_ok=True)
        self.client = AsyncClient(HOMESERVER, self.me["user_id"], store_path=str(CRYPTO),
                                  config=AsyncClientConfig(encryption_enabled=True, store_sync_tokens=True))
        self.db = db
        self.con = sqlite3.connect(db)
        commands.init(self.con)
        self.state = read_json(DIR / "state.json")
        self.state.setdefault("rooms", [])
        self.speaking: dict[str, asyncio.Task] = {}  # voice messages being made (key: job or outgoing message)
        self.voice_lock = asyncio.Lock()             # one at a time: each needs about 1.4 GB

    async def send(self, room_id: str, event_type: str, content: dict):
        """Send to a chat, encrypted if the chat is (the owner's own devices need no verification here)."""
        return await self.client.room_send(room_id, event_type, content, ignore_unverified_devices=True)

    def speak_once(self, key: str, room: str, text: str, relation: dict, done: Callable[[], None]) -> None:
        """Make and send a voice message in the background (text if that fails), then call done()."""
        if key not in self.speaking:
            task = self.speaking[key] = asyncio.create_task(self.speak(room, text, relation, done))
            task.add_done_callback(lambda t: (self.speaking.pop(key, None), t.cancelled() or t.exception() is None
                                              or log.error("voice reply %s failed: %s", key, t.exception())))

    async def speak(self, room: str, text: str, relation: dict, done: Callable[[], None]) -> None:
        sent = False
        try:
            await self.client.room_typing(room, True, timeout=120_000)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "Voice message.ogg"
                async with self.voice_lock:
                    made = await asyncio.to_thread(voice.make, text, path)
                sent = made and await claude_live.send_file(self.client, self.send, room, path, relation)
        except Exception:  # noqa: BLE001 - whatever goes wrong, the owner gets the text
            log.exception("voice message failed")
        if not sent:
            r = await self.send(room, "m.room.message", {**rich(text), **relation})
            sent = bool(getattr(r, "event_id", None))
        await self.client.room_typing(room, False)
        if sent:  # else: the next poll tries again
            done()

    def speak_outgoing(self, key: str, room: str, text: str) -> bool:
        """Claude's own long messages (background work that ended), spoken like its answers."""
        if commands.voice_setting(self.con, room) is False or not voice.wanted(text, ""):
            return False

        def done() -> None:
            self.con.execute("UPDATE claude_outgoing SET sent = 1 WHERE id = ?", (int(key.split(":")[1]),))
            self.con.commit()
        self.speak_once(key, room, text, {}, done)
        return True

    async def ensure_stats_room(self) -> str:
        """The audit dashboard chat (weekly report and extreme-anomaly alerts), created once."""
        if room := self.state.get("stats_room"):
            return room
        r = await self.client.room_create(visibility=RoomVisibility.private, invite=[self.owner],
                                          preset=RoomPreset.trusted_private_chat, name="📊 Savings & stats",
                                          topic="Weekly audit report (Mondays 09:00) and extreme-anomaly alerts. "
                                                "Type 'stats' for a report now.")
        if not isinstance(r, RoomCreateResponse):
            log.error("stats room creation failed: %s", r)
            return ""
        self.state["stats_room"] = r.room_id
        write_private(DIR / "state.json", self.state)
        return r.room_id

    async def ensure_claude_room(self) -> None:
        """The chat that is a full Claude Code session (agent/claude_chat.py), created once."""
        if self.state.get("claude_room"):
            return
        r = await self.client.room_create(visibility=RoomVisibility.private, invite=[self.owner],
                                          preset=RoomPreset.trusted_private_chat, name="🟣 Claude",
                                          topic="Claude Code on the PC. Type 'help' for commands.",
                                          initial_state=[ENCRYPTED])
        if not isinstance(r, RoomCreateResponse):
            log.error("Claude room creation failed: %s", r)
            return
        commands.set_claude_mode(self.con, r.room_id, True)
        self.state["claude_room"] = r.room_id
        self.add_chat(r.room_id)
        write_private(DIR / "state.json", self.state)

    async def ensure_gpu_room(self) -> None:
        """One-off tasks for the models on this PC, never Claude (owner, 2026-12-26), created once."""
        if self.state.get("gpu_room"):
            return
        r = await self.client.room_create(visibility=RoomVisibility.private, invite=[self.owner],
                                          preset=RoomPreset.trusted_private_chat, name="🟢 GPU tasks",
                                          topic="One-off tasks for the models on this PC (each message stands alone). "
                                                "Never Claude.",
                                          initial_state=[ENCRYPTED])
        if not isinstance(r, RoomCreateResponse):
            log.error("GPU room creation failed: %s", r)
            return
        commands.set_private(self.con, r.room_id, True, locked=True)
        self.state["gpu_room"] = r.room_id
        self.add_chat(r.room_id)
        write_private(DIR / "state.json", self.state)

    def stats_now(self, period: stats.Period) -> str:
        """Runs in a worker thread (asyncio.to_thread): its own connections, since SQLite ones are per-thread."""
        with closing(audit.connect()) as acon, closing(sqlite3.connect(self.db)) as jcon:
            return stats.report(acon, jcon, period)

    async def check_sampler(self) -> None:
        """Tell the owner once when the GPU sampler (which sends all other alerts) goes silent, and once when it is
        back. Kept in state.json, not in audit.db: that file may be what is broken."""
        room = self.state.get("stats_room")
        if not room:
            return
        with closing(sqlite3.connect(f"file:{audit.DEFAULT_DB}?mode=ro", uri=True)) as con:
            silent = anomalies.sampler_silent(con, time.time())
        if silent == self.state.get("sampler_silent", False):
            return
        text = (f"🚨 **Alert:** the GPU sampler has recorded nothing for {anomalies.SILENT_MINUTES} minutes. Until it is "
                "back there are no temperature or crash alerts." if silent else "✅ **Resolved:** the GPU sampler is recording again.")
        if getattr(await self.send(room, "m.room.message", rich(text)), "event_id", None):
            self.state["sampler_silent"] = silent
            write_private(DIR / "state.json", self.state)

    async def post_dashboard(self) -> None:
        """Alerts as they happen; the weekly report on Monday from 09:00 (once per week, caught up if missed)."""
        room = self.state.get("stats_room")
        if not room:
            return
        with closing(audit.connect()) as acon:
            for alert_id, text, resolution in anomalies.to_announce(acon):
                r = await self.send(room, "m.room.message", rich(text))
                if getattr(r, "event_id", None):
                    anomalies.mark_announced(acon, alert_id, resolution)
        now = time.time()
        week = stats.last_week(now)
        if dt.datetime.fromtimestamp(now).hour >= REPORT_HOUR or now - week.end >= 86400:
            if self.state.get("stats_last", 0) < week.end:
                r = await self.send(room, "m.room.message", rich(await asyncio.to_thread(self.stats_now, week)))
                if getattr(r, "event_id", None):
                    self.state["stats_last"] = week.end
                    write_private(DIR / "state.json", self.state)

    def is_chat(self, room_id: str) -> bool:
        """The owner's chats with the bot: the first one plus every one made with 'new' or by invitation."""
        return room_id in (self.state.get("room_id"), self.state.get("claude_room")) or room_id in self.state["rooms"]

    def add_chat(self, room_id: str) -> None:
        if not self.is_chat(room_id):
            self.state["rooms"].append(room_id)
            write_private(DIR / "state.json", self.state)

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
            usage_guard.init(acon)
            text += "\n" + usage_guard.summary(acon)
        c = jobs.counts(self.con)
        return status_markdown(text, c)

    async def new_chat(self, name: str, event: RoomMessageText, room: MatrixRoom) -> None:
        r = await self.client.room_create(visibility=RoomVisibility.private, is_direct=True, invite=[self.owner],
                                          preset=RoomPreset.trusted_private_chat, name=name)
        if isinstance(r, RoomCreateResponse):
            self.add_chat(r.room_id)
            text = f"New chat '{name}' created: accept the invitation to open it."
        else:
            text = f"could not create the chat: {getattr(r, 'message', r)}"
        await self.send(room.room_id, "m.room.message", direct_reply(event.event_id, text))

    async def on_message(self, room: MatrixRoom, event: RoomMessageText) -> None:
        if event.sender == self.owner and room.room_id == self.state.get("stats_room"):
            text = (await asyncio.to_thread(self.stats_now, stats.Period(time.time() - 7 * 86400, time.time()))
                    if event.body.strip().lower() in ("stats", "report", "status") else
                    "This chat is the dashboard. Type **stats** for a report of the last 7 days; ask questions in "
                    "your other chats.")
            await self.send(room.room_id, "m.room.message", direct_reply(event.event_id, text))
            return
        if event.sender != self.owner or not self.is_chat(room.room_id):
            return
        backends = default_backends()
        states = dict(zip(backends, await asyncio.gather(
            *(asyncio.to_thread(b.health) for b in backends.values()))))  # off the event loop
        out = commands.handle(self.con, event.body, room.room_id, event.event_id, self.status_text,
                              health=lambda agent: states.get(agent, "unknown"))
        if out.new_room:
            await self.new_chat(out.new_room, event, room)
        elif out.quiet:  # chat: show "typing" until the answer is posted
            await self.client.room_typing(room.room_id, True, timeout=120_000)
        else:
            await self.send(room.room_id, "m.room.message", thread_reply(event.event_id, out.text))

    async def on_undecryptable(self, room: MatrixRoom, event: MegolmEvent) -> None:
        """Never stay silent: say so, and ask the owner's devices for the missing key."""
        if event.sender != self.owner or not self.is_chat(room.room_id):
            return
        log.warning("cannot decrypt %s in %s (session %s)", event.event_id, room.room_id, event.session_id)
        try:
            await self.client.request_room_key(event)
        except Exception as e:  # noqa: BLE001 - asking for the key is best effort; the reply below matters
            log.warning("room key request failed: %s", e)
        await self.send(room.room_id, "m.room.message", direct_reply(
            event.event_id, "I could not decrypt this message (my keys for it are missing). Please send it again."))

    async def on_media(self, room: MatrixRoom, event: RoomMessageMedia | RoomEncryptedMedia) -> None:
        """A photo or file from the owner: save it; the next message can use it."""
        if event.sender != self.owner or not self.is_chat(room.room_id):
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
                body = r.body
                if isinstance(event, RoomEncryptedMedia):
                    body = decrypt_attachment(body, event.key["k"], event.hashes["sha256"], event.iv)
                path = INBOX / event.event_id.strip("$").replace("/", "_") / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
                text = commands.add_file(self.con, room.room_id, path)
        await self.send(room.room_id, "m.room.message", direct_reply(event.event_id, text))

    async def on_invite(self, room: MatrixRoom, event: InviteMemberEvent) -> None:
        if event.sender == self.owner and event.state_key == self.me["user_id"]:
            await self.client.join(room.room_id)
            self.add_chat(room.room_id)  # a chat the owner made: its own project

    async def report_finished(self) -> None:
        while True:
            memory.maintain(self.con)  # keep each chat's notes up to date (CPU model)
            try:
                await self.check_sampler()
            except Exception:  # noqa: BLE001
                log.exception("sampler check failed")
            try:
                await self.post_dashboard()
            except Exception:  # noqa: BLE001 - the dashboard must never stop answering chats
                log.exception("dashboard post failed")
            for a in approvals.pending_unannounced(self.con):
                room = commands.job_room(self.con, a.job_id) or self.state["room_id"]
                r = await self.send(room, "m.room.message",
                                                rich(commands.approval_prompt(a)))
                if getattr(r, "event_id", None):
                    approvals.mark_announced(self.con, a.id)
            try:
                await claude_live.update(self.client, self.send, self.con, self.speak_outgoing)
            except Exception:  # noqa: BLE001 - live progress must never stop the answers
                log.exception("Claude progress update failed")
            for f in commands.finished(self.con):
                content = (thread_reply if f.threaded else direct_reply)(f.event_id, f.text)
                if f.speak:
                    self.speak_once(f"job:{f.job_id}", f.room_id, f.text, {"m.relates_to": content["m.relates_to"]},
                                    lambda j=f.job_id: commands.mark_notified(self.con, j))
                    continue
                r = await self.send(f.room_id, "m.room.message", content)
                if not f.threaded:
                    await self.client.room_typing(f.room_id, False)
                if getattr(r, "event_id", None):
                    commands.mark_notified(self.con, f.job_id)
            await asyncio.sleep(POLL_S)

    async def run(self) -> None:
        await self.login()
        room = await self.ensure_room()
        await self.ensure_stats_room()
        await self.ensure_claude_room()
        await self.ensure_gpu_room()
        if (claude := self.state.get("claude_room")) and commands.voice_setting(self.con, claude) is None:
            commands.set_voice(self.con, claude, False)  # owner: voice in all the other chats, not this one
        await self.client.sync(timeout=0, full_state=True)  # skip history: callbacks only see new events
        self.state["rooms"] = [rid for rid, r in self.client.rooms.items()  # chats shared with the owner now
                               if self.owner in r.users and rid not in (self.state.get("room_id"), self.state.get("stats_room"))]
        write_private(DIR / "state.json", self.state)
        for rid, r in self.client.invited_rooms.items():  # invitations sent while the bot was down
            if self.owner in r.users or r.inviter == self.owner:
                await self.client.join(rid)
                self.add_chat(rid)
        self.client.add_event_callback(self.on_message, RoomMessageText)
        self.client.add_event_callback(self.on_media, (RoomMessageMedia, RoomEncryptedMedia))
        self.client.add_event_callback(self.on_undecryptable, MegolmEvent)
        self.client.add_event_callback(self.on_invite, InviteMemberEvent)
        log.info("bot ready in %s", room)
        await asyncio.gather(self.client.sync_forever(timeout=30_000), self.report_finished())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("nio").setLevel(logging.WARNING)  # nio logs every state event at INFO
    asyncio.run(Bot().run())


if __name__ == "__main__":
    main()
