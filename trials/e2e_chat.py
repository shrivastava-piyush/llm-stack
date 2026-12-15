"""End-to-end check of the live chat bot, the way the owner uses it (Element), without the owner.

Element creates chats with end-to-end encryption, so this check does the same: as a separate TESTER account
(never the owner's: an extra unverified device on the owner's account makes Element X refuse to send;
learned 2026-12-14) with a saved session (~/llm-data/matrix/tester-session.json) it creates an ENCRYPTED chat,
invites the bot, sends an encrypted 'status' (no model call) and requires a decrypted reply from the bot.
The chat is removed for both accounts afterwards.
Run: .venv/bin/python -m trials.e2e_chat
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

from nio import AsyncClient, AsyncClientConfig, RoomCreateResponse, RoomMessageText, WhoamiResponse

DIR = Path.home() / "llm-data/matrix"
HOMESERVER = "http://127.0.0.1:8008"
JOIN_WAIT_S = 30
REPLY_WAIT_S = 60
ENCRYPTED = [{"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}}]


async def until(client: AsyncClient, check, seconds: float) -> float | None:
    """Sync until check() is true; seconds taken, or None after the limit."""
    t0 = time.time()
    while time.time() - t0 < seconds:
        await client.sync(timeout=1000)
        if client.should_upload_keys:
            await client.keys_upload()
        if client.should_query_keys:
            await client.keys_query()
        if check():
            return time.time() - t0
    return None


async def run() -> list[tuple[str, bool, str]]:
    session = DIR / "tester-session.json"
    if not session.exists():
        sys.exit("needs a tester account session (tester-session.json); the owner's account must never be used")
    s = json.loads(session.read_text())
    bot = json.loads((DIR / "session.json").read_text())
    bot_id = bot["user_id"]
    store = DIR / "tester-crypto"
    store.mkdir(mode=0o700, exist_ok=True)
    client = AsyncClient(HOMESERVER, s["user_id"], store_path=str(store),
                         config=AsyncClientConfig(encryption_enabled=True, store_sync_tokens=True))
    client.access_token = s["access_token"]
    who = await client.whoami()  # the saved session's device
    assert isinstance(who, WhoamiResponse), who
    client.restore_login(s["user_id"], who.device_id, s["access_token"])
    await client.sync(timeout=0, full_state=True)
    if client.should_upload_keys:
        await client.keys_upload()
    r = await client.room_create(name="e2e test chat", invite=[bot_id], is_direct=True, initial_state=ENCRYPTED)
    assert isinstance(r, RoomCreateResponse), r
    room = r.room_id
    replies: list[str] = []

    def on_text(rm, ev: RoomMessageText) -> None:
        if rm.room_id == room and ev.sender == bot_id:
            replies.append(ev.body)
    client.add_event_callback(on_text, RoomMessageText)
    results = []
    try:
        joined = await until(client, lambda: room in client.rooms and bot_id in client.rooms[room].users,
                             JOIN_WAIT_S)
        results.append(("bot joins a new encrypted chat by itself", joined is not None, f"{joined or 0:.0f} s"))
        if client.should_query_keys:  # the bot's device keys, so the message is encrypted for it
            await client.keys_query()
        sent = await client.room_send(room, "m.room.message", {"msgtype": "m.text", "body": "status"},
                                      ignore_unverified_devices=True)
        results.append(("owner's message is encrypted", client.rooms[room].encrypted, type(sent).__name__))
        answered = await until(client, lambda: any(b.startswith("gpu:") for b in replies), REPLY_WAIT_S)
        results.append(("bot decrypts it and answers (decrypted reply)", answered is not None,
                        f"{answered or 0:.0f} s, replies: {[b[:50] for b in replies]}"))
    finally:
        await client.room_leave(room)
        await client.room_forget(room)
        client.access_token = bot["access_token"]  # the bot leaves too, so the test chat is gone
        await client.room_leave(room)
        await client.room_forget(room)
        await client.close()
    return results


def main() -> None:
    results = asyncio.run(run())
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name} ({detail})")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
