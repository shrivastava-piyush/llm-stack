import sqlite3

import pytest

from agent import jobs
from chat import commands, memory


@pytest.fixture
def con():
    con = sqlite3.connect(":memory:")
    commands.init(con)
    return con


def turn(con, room, user, answer):
    jid = jobs.submit(con, "gpu", user)
    jobs.claim(con, "gpu")
    jobs.finish(con, jid, answer)
    con.execute("INSERT INTO chat_jobs (job_id, room_id, event_id, created, threaded, user_text)"
                " VALUES (?, ?, '$e', 0, 0, ?)", (jid, room, user))
    return jid


def test_prompt_has_recent_turns_of_this_chat_only(con):
    assert memory.prompt(con, "!a", "hi") == "hi"
    turn(con, "!a", "budget is 5000", "noted")
    turn(con, "!b", "other project", "ok")
    p = memory.prompt(con, "!a", "what is my budget?")
    assert "budget is 5000" in p and "other project" not in p and p.endswith("Owner: what is my budget?")


def test_old_turns_are_folded_into_the_summary(con):
    ids = [turn(con, "!a", f"q{i}", f"a{i}") for i in range(memory.RECENT_TURNS + memory.BATCH)]
    assert memory.due(con, "!b") == []
    old = memory.due(con, "!a")
    assert [t[0] for t in old] == ids[:memory.BATCH]
    sid = memory.start(con, "!a", old)
    job = jobs.get(con, sid)
    assert job.agent == "cpu" and job.system == memory.SUMMARY_SYSTEM and "q0" in job.prompt
    assert memory.due(con, "!a") == []  # one summary job at a time
    jobs.claim(con, "cpu")
    jobs.finish(con, sid, "- owner asked q0..q3")
    assert memory.collect(con) == 1
    p = memory.prompt(con, "!a", "next")
    assert p.startswith("Notes on this chat so far:\n- owner asked q0..q3")
    assert "Owner: q0\n" not in p and f"Owner: q{memory.BATCH}\n" in p


def test_failed_summary_is_retried(con):
    for i in range(memory.RECENT_TURNS + memory.BATCH):
        turn(con, "!a", f"q{i}", f"a{i}")
    sid = memory.start(con, "!a", memory.due(con, "!a"))
    jobs.claim(con, "cpu")
    jobs.fail(con, sid, "boom", retry=False)
    assert memory.collect(con) == 0 and memory.due(con, "!a")


def test_room_folder_is_stable_and_private_name(tmp_path):
    assert memory.room_folder("!a:x", tmp_path) == memory.room_folder("!a:x", tmp_path)
    assert "!a" not in memory.room_folder("!a:x", tmp_path).name
