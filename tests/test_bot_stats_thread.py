"""Regression: the bot builds the stats report in a worker thread; SQLite connections are per-thread."""
import asyncio
import sqlite3

from agent import audit
from chat import bot as botmod
from chat import commands


def test_stats_report_runs_off_the_event_loop_thread(tmp_path, monkeypatch):
    db = tmp_path / "jobs.db"
    with sqlite3.connect(db) as con:
        commands.init(con)
    adb = tmp_path / "audit.db"
    monkeypatch.setattr(audit, "connect", lambda path=adb, _c=audit.connect: _c(path))
    b = object.__new__(botmod.Bot)  # no Matrix login: only the report path
    b.db, b.con = db, sqlite3.connect(db)
    period = botmod.stats.Period(0.0, 1.0)
    text = asyncio.run(asyncio.to_thread(b.stats_now, period))
    assert text  # used to raise sqlite3.ProgrammingError (connection from another thread)
