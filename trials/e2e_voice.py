"""End-to-end check of spoken replies on a THROWAWAY chat server (Docker, deleted afterwards) with test accounts.

The real bot code runs against a temporary job database; a test "owner" with encryption sends a message, the
answer is put in the queue by this script (no model call), and the owner must receive: one voice message that
decrypts to playable Opus and no text for a long answer, text for a short one, and text after the command "text".
Needs Docker and the voice model. Run: .venv/bin/python -m trials.e2e_voice
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT, NAME = 18008, "tuwunel-e2e-voice"
REPO = Path(__file__).resolve().parents[1]
URL = f"http://127.0.0.1:{PORT}"
LONG = "**It works.** " + "This is a long answer that should arrive as a voice message and not as text. " * 4
SHORT = "Yes, it works."


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=10))
    except urllib.error.HTTPError as e:
        return json.load(e)


def register(name: str) -> dict:
    body = {"username": name, "password": "e2e-test-only", "initial_device_display_name": "e2e"}
    r = post("/_matrix/client/v3/register", body)
    if "session" in r:
        r = post("/_matrix/client/v3/register", {**body, "auth": {
            "type": "m.login.registration_token", "token": "e2e", "session": r["session"]}})
    return {"user_id": r["user_id"], "password": body["password"], "token": r["access_token"], "device": r["device_id"]}


async def check(tmp: Path) -> list[tuple[str, bool]]:
    from nio import AsyncClient, AsyncClientConfig, RoomEncryptedAudio, RoomMessageText
    from nio.crypto.attachments import decrypt_attachment

    from agent import jobs
    from chat import audio
    from chat.bot import ENCRYPTED, Bot
    owner, me = register("owner"), register("llmbot")
    (tmp / "accounts.json").write_text(json.dumps({"owner": {"user_id": owner["user_id"]}, "llmbot": me}))
    bot = Bot(db=tmp / "jobs.db")
    running = asyncio.create_task(bot.run())
    (tmp / "owner").mkdir()
    c = AsyncClient(URL, owner["user_id"], store_path=str(tmp / "owner"),
                    config=AsyncClientConfig(encryption_enabled=True))
    c.restore_login(owner["user_id"], owner["device"], owner["token"])
    got: list = []
    c.add_event_callback(lambda room, e: got.append(e) if e.sender == me["user_id"] else None,
                         (RoomMessageText, RoomEncryptedAudio))

    async def until(test, seconds: float = 90) -> bool:
        end = time.time() + seconds
        while time.time() < end:
            if running.done():
                running.result()
            await c.sync(timeout=500)
            if c.should_upload_keys:
                await c.keys_upload()
            if c.should_query_keys:
                await c.keys_query()
            if test():
                return True
        return False

    async def ask(text: str, answer: str | None) -> list:
        """Send a message; give its job this answer; the bot's new messages."""
        got.clear()
        await c.room_send(room, "m.room.message", {"msgtype": "m.text", "body": text}, ignore_unverified_devices=True)
        if answer is not None:
            row: list = []
            await until(lambda: row.extend(bot.con.execute("SELECT id FROM jobs WHERE status = 'queued'")) or row)
            jobs.claim(bot.con, "gpu") or jobs.claim(bot.con, "cpu")
            jobs.finish(bot.con, row[0][0], answer)
        await until(lambda: got)
        await until(lambda: False, 5)  # anything extra (text next to the voice) would come now
        return list(got)

    try:
        await until(lambda: False, 2)
        room = (await c.room_create(name="e2e", invite=[me["user_id"]], initial_state=[ENCRYPTED])).room_id
        results = [("bot joins", await until(lambda: room in c.rooms and me["user_id"] in c.rooms[room].users))]
        long = await ask("a question", LONG)
        voice = long[0] if long and isinstance(long[0], RoomEncryptedAudio) else None
        results.append(("long answer: one voice message, no text", len(long) == 1 and voice is not None))
        if voice:
            content = voice.source["content"]
            data = (await c.download(mxc=voice.url)).body
            path = tmp / "got.ogg"
            path.write_bytes(decrypt_attachment(data, voice.key["k"], voice.hashes["sha256"], voice.iv))
            results.append(("it decrypts to playable Opus", audio.is_opus(path) and len(audio.samples(path)) > 0))
            results.append(("marked as a voice message, with length and waveform",
                            "org.matrix.msc3245.voice" in content and content["info"]["duration"] > 5000
                            and len(content["org.matrix.msc1767.audio"]["waveform"]) == 100))
            results.append(("it answers the question's message", "m.relates_to" in content))
        short = await ask("another question", SHORT)
        results.append(("short answer: text", [getattr(e, "body", "") for e in short] == [SHORT]))
        asked = await ask("explain it in text", LONG)
        results.append(("long answer asked for in text: text", len(asked) == 1 and isinstance(asked[0], RoomMessageText)))
        again = await ask("text", None)
        results.append(("command 'text': the last answer in writing",
                        len(again) == 1 and getattr(again[0], "body", "").strip() == LONG.strip()))
        return results
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await bot.client.close()
        await c.close()


def main() -> None:
    image = subprocess.run(["docker", "inspect", "tuwunel", "--format", "{{.Config.Image}}"], capture_output=True,
                           text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        os.environ.update(LLM_MATRIX_URL=URL, LLM_MATRIX_DIR=d, LLM_ROOMS_DIR=str(tmp / "rooms"))
        server = tmp / "server"
        server.mkdir()
        (server / "registration-token").write_text("e2e")
        config = (REPO / "deploy/tuwunel/tuwunel.example.toml").read_text().replace("@SERVER_NAME@", "e2e.test")
        (server / "tuwunel.toml").write_text(config.replace(
            "[global.registration]\nenable = false", "[global.registration]\nenable = true"))
        subprocess.run(["docker", "run", "-d", "--name", NAME, "--user", f"{os.getuid()}:{os.getgid()}",
                        "-e", "TUWUNEL_CONFIG=/data/tuwunel.toml", "-p", f"127.0.0.1:{PORT}:8008",
                        "-v", f"{server}:/data", image], check=True, stdout=subprocess.DEVNULL)
        try:
            for _ in range(60):
                try:
                    urllib.request.urlopen(URL + "/_matrix/client/versions", timeout=1)
                    break
                except OSError:
                    time.sleep(0.5)
            results = asyncio.run(check(tmp))
        except BaseException:
            subprocess.run(["docker", "logs", "--tail", "15", NAME])
            raise
        finally:
            subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    sys.exit(0 if all(ok for _, ok in results) else 1)


if __name__ == "__main__":
    main()
