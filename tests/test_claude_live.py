import asyncio
import json
import sqlite3
from types import SimpleNamespace

from nio import UploadResponse

from agent import claude_chat, jobs
from chat import claude_live, commands


class Client:
    async def room_typing(self, room, on, timeout):
        pass

    async def upload(self, data, **kw):
        assert kw["encrypt"]
        return UploadResponse("mxc://x/1"), {"key": {}, "iv": "i", "hashes": {}, "v": "v2"}


def setup():
    con = sqlite3.connect(":memory:")
    commands.init(con)
    commands.set_claude_mode(con, "!r", True)
    i = commands.handle(con, "do it", "!r", "$e", status=str, health=str).job_id
    claude_chat.claim(con, "!r")
    con.execute("INSERT INTO claude_progress (job_id, started, steps, recent) VALUES (?, 100, 2, ?)",
                (i, json.dumps(["⚙️ Run tests"])))
    sent = []

    async def send(room, kind, content):
        sent.append(content)
        return SimpleNamespace(event_id=f"$p{len(sent)}")
    return con, i, sent, send


def test_one_progress_message_is_edited_and_closed():
    con, i, sent, send = setup()
    step = lambda now: asyncio.run(claude_live.progress(Client(), send, con, now))  # noqa: E731
    step(103)
    assert sent == []                      # quick work: no message
    step(110), step(113)
    assert len(sent) == 1 and "Run tests" in sent[0]["body"] and sent[0]["msgtype"] == "m.notice"
    con.execute("UPDATE claude_progress SET steps = 3")
    step(116)
    assert sent[1]["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$p1"}
    jobs.finish(con, i, "ok")
    step(120), step(123)
    assert len(sent) == 3 and "Done" in sent[2]["m.new_content"]["body"]


def test_files_go_out_encrypted_once(tmp_path):
    con, _, sent, send = setup()
    f = tmp_path / "20261216-010101-my-plot.png"
    f.write_bytes(b"png")
    claude_chat.outgoing(con, "!r", "file", str(f))
    claude_chat.outgoing(con, "!r", "text", "background done")
    for _ in range(2):
        asyncio.run(claude_live.outgoing(Client(), send, con))
    assert len(sent) == 2 and sent[0]["msgtype"] == "m.image" and sent[0]["body"] == "my-plot.png"
    assert sent[0]["file"]["url"] == "mxc://x/1" and sent[1]["body"] == "background done"


def tone(path, *codec):
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", *codec, str(path)],
                   check=True)


def send_one(path):
    con, _, sent, send = setup()
    claude_chat.outgoing(con, "!r", "file", str(path))
    asyncio.run(claude_live.outgoing(Client(), send, con))
    assert len(sent) == 1
    return sent[0]


def test_opus_goes_out_as_a_voice_message(tmp_path):
    f = tmp_path / "20261219-010101-reply.ogg"
    tone(f, "-c:a", "libopus")
    m = send_one(f)
    assert m["msgtype"] == "m.audio" and m["org.matrix.msc3245.voice"] == {} and m["file"]["url"]
    assert m["info"]["mimetype"] == "audio/ogg" and abs(m["info"]["duration"] - 2000) < 100
    wave = m["org.matrix.msc1767.audio"]["waveform"]
    assert len(wave) == 100 and max(wave) == 1024 and min(wave) >= 0


def test_other_audio_gets_a_player_and_broken_audio_is_a_file(tmp_path):
    good, bad = tmp_path / "20261219-010101-a.wav", tmp_path / "20261219-010101-b.ogg"
    tone(good)
    bad.write_bytes(b"not audio")
    m = send_one(good)
    assert m["msgtype"] == "m.audio" and "org.matrix.msc3245.voice" not in m
    m = send_one(bad)
    assert m["msgtype"] == "m.file" and "duration" not in m["info"]
