import asyncio
import sqlite3

import pytest

from agent import jobs
from chat import bot as botmod
from chat import commands, voice

LONG = "**Done.** " + " ".join(["word"] * 40)


def test_markdown_becomes_sentences():
    say = voice.spoken("## 📈 Result\n- **CCL** is at `$28.68` (≈5% up)\n1. See [the filing](https://sec.gov/x)\n"
                       "```py\nprint(1)\n```\nhttps://www.example.com/a?b=c")
    assert say.splitlines() == ["Result.", "CCL is at $28.68 (about 5% up).", "1: See the filing.",
                                "There is a code block here. Type text to read it.", "example.com."]


def test_tables_are_read_row_by_row_and_numbers_kept():
    say = voice.spoken("| Model | Score | RAM |\n|---|---|---|\n| 4B | 50 | 4.4 GB |\n| 2B | 43 | 2 GB |")
    assert say == "4B: Score 50, RAM 4.4 GB.\n2B: Score 43, RAM 2 GB."
    assert voice.spoken("-18% to +29%, 10-12 days, 40 °C, 24GB+") == \
        "minus 18% to plus 29%, 10 to 12 days, 40 degrees Celsius, 24GB or more."


@pytest.mark.parametrize("answer, question, want", [
    (" ".join(["word"] * 30), "hi", False), (" ".join(["word"] * 31), "hi", True),
    (LONG, "explain it in text", False), (LONG, "text only please", False), (LONG, "no voice, what is RAM?", False),
    (LONG, "save it as text file", True), (LONG, "I got a text from Sam, what now?", True),
    (" ".join(["नमस्ते"] * 40), "hi", False)])
def test_when_an_answer_is_spoken(answer, question, want):
    assert voice.wanted(answer, question) is want


def chat(tmp_path, question="why?", answer=LONG):
    con = sqlite3.connect(tmp_path / "jobs.db")
    commands.init(con)
    job = jobs.submit(con, "gpu", question)
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded, user_text) "
                "VALUES (?, '!r', '$e', 1, 0, ?)", (job, question))
    con.commit()
    jobs.claim(con, "gpu")
    jobs.finish(con, job, answer)
    return con, job


def test_voice_setting_and_text_command(tmp_path):
    con, _ = chat(tmp_path)
    say = lambda t: commands.handle(con, t, "!r", "$x", str, lambda a: "ok").text  # noqa: E731
    assert commands.finished(con)[0].speak and say("Text") == LONG
    assert "Voice off" in say("voice off") and not commands.finished(con)[0].speak
    commands.set_claude_mode(con, "!r", True)
    assert commands.voice_setting(con, "!r") is False and say("text") == LONG
    assert "Voice on" in say("voice on") and commands.claude_mode(con, "!r") and commands.finished(con)[0].speak


def test_failed_jobs_stay_text(tmp_path):
    con, job = chat(tmp_path)
    con.execute("UPDATE jobs SET status = 'failed', error = ?", (LONG,))
    assert not commands.finished(con)[0].speak


@pytest.mark.parametrize("works", [True, False])
def test_one_voice_message_or_the_text(tmp_path, monkeypatch, works):
    con, job = chat(tmp_path)
    b = object.__new__(botmod.Bot)
    b.con, b.speaking, sent = con, {}, []

    class Client:
        async def room_typing(self, *a, **k): pass

    async def send(room, kind, content):
        sent.append(content)
        return type("R", (), {"event_id": "$1"})()

    async def send_file(client, send, room, path, relation):
        sent.append({"voice": path.name, **relation})
        return True
    b.client, b.send = Client(), send
    monkeypatch.setattr(voice, "make", lambda text, path: works)
    monkeypatch.setattr(botmod.claude_live, "send_file", send_file)

    async def run():
        b.voice_lock = asyncio.Lock()
        for _ in range(3):  # polled again while it is being made
            b.speak_once("job:1", "!r", LONG, {"m.relates_to": 1}, lambda: commands.mark_notified(con, job))
        await asyncio.gather(*b.speaking.values())
    asyncio.run(run())
    assert len(sent) == 1 and sent[0]["m.relates_to"] == 1 and commands.finished(con) == []
    assert ("voice" in sent[0]) is works and (sent[0].get("body") == LONG) is not works
