"""End-to-end check of the live chat bot, without the owner: a new chat must work with no setup.

Acts as the owner through a saved test session (~/llm-data/matrix/owner-test-session.json, 0600; made once
so repeated checks do not hit the server's login rate limit). Creates a chat, invites the bot, checks that
the bot joins by itself and answers 'status' (no model call), then removes the chat for both accounts.
Run: .venv/bin/python -m trials.e2e_chat
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DIR = Path.home() / "llm-data/matrix"
BASE = "http://127.0.0.1:8008/_matrix/client/v3"
JOIN_WAIT_S = 30
REPLY_WAIT_S = 60


def call(method: str, path: str, token: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def wait(check, seconds: float) -> float | None:
    """Seconds until check() is true, or None after the limit."""
    t0 = time.time()
    while time.time() - t0 < seconds:
        if check():
            return time.time() - t0
        time.sleep(1)
    return None


def main() -> None:
    owner = json.loads((DIR / "owner-test-session.json").read_text())
    bot = json.loads((DIR / "session.json").read_text())
    tok, q = owner["access_token"], urllib.parse.quote
    room = call("POST", "/createRoom", tok, {"name": "e2e test chat", "preset": "trusted_private_chat",
                                             "invite": [bot["user_id"]], "is_direct": True})["room_id"]
    results = []
    try:
        joined = wait(lambda: bot["user_id"] in call("GET", f"/rooms/{q(room)}/joined_members", tok)["joined"],
                      JOIN_WAIT_S)
        results.append(("bot joins a new chat by itself", joined is not None, f"{joined or 0:.0f} s"))
        call("PUT", f"/rooms/{q(room)}/send/m.room.message/e2e{time.time_ns()}", tok,
             {"msgtype": "m.text", "body": "status"})

        def replied() -> bool:
            msgs = call("GET", f"/rooms/{q(room)}/messages?dir=b&limit=10", tok)["chunk"]
            return any(m["type"] == "m.room.message" and m["sender"] == bot["user_id"] for m in msgs)
        answered = wait(replied, REPLY_WAIT_S) if joined is not None else None
        results.append(("bot answers in the new chat", answered is not None, f"{answered or 0:.0f} s"))
    finally:
        for t in (tok, bot["access_token"]):
            try:
                call("POST", f"/rooms/{q(room)}/leave", t, {})
                call("POST", f"/rooms/{q(room)}/forget", t, {})
            except urllib.error.HTTPError:
                pass  # the bot never joined
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name} ({detail})")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
