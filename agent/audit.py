"""Audit trail of model calls in SQLite (~/llm-data/audit.db; never in the repo)."""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from pathlib import Path

from agent.backends import Backend, BackendError, Reply, chat

DEFAULT_DB = Path(os.environ.get("LLM_AUDIT_DB", Path.home() / "llm-data/audit.db"))

log = logging.getLogger("agent.audit")

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_calls (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,             -- unix time at the end of the call
    caller TEXT NOT NULL,         -- who asked: claude-code, hub, job:<id>
    backend TEXT NOT NULL,        -- gpu / cpu / claude
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cached_tokens INTEGER,
    latency_s REAL,
    gen_tps REAL,
    ok INTEGER NOT NULL,
    error TEXT
)"""


def connect(path: Path = DEFAULT_DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    return con


def log_call(con: sqlite3.Connection, caller: str, backend: str,
             reply: Reply | None = None, error: str | None = None) -> None:
    """One audit row. A locked database loses the row (logged), never the answer or the service."""
    try:
        _insert(con, caller, backend, reply, error)
    except sqlite3.OperationalError as e:
        con.rollback()
        log.error("audit row for %s lost: %s", caller, e)


def _insert(con: sqlite3.Connection, caller: str, backend: str, r: Reply | None, error: str | None) -> None:
    con.execute(
        "INSERT INTO model_calls (ts, caller, backend, model, prompt_tokens, completion_tokens,"
        " cached_tokens, latency_s, gen_tps, ok, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (time.time(), caller, backend, r and r.model, r and r.prompt_tokens,
         r and r.completion_tokens, r and r.cached_tokens, r and r.latency_s,
         r and r.gen_tps, int(r is not None and error is None), error))
    con.commit()


def totals(con: sqlite3.Connection, since_ts: float = 0) -> dict[str, tuple[int, int, int]]:
    """backend -> (calls, prompt tokens, completion tokens) since a time."""
    rows = con.execute("SELECT backend, COUNT(*), COALESCE(SUM(prompt_tokens),0),"
                       " COALESCE(SUM(completion_tokens),0) FROM model_calls WHERE ts >= ?"
                       " GROUP BY backend", (since_ts,))
    return {b: (n, p, c) for b, n, p, c in rows}


def audited_chat(con: sqlite3.Connection | None, caller: str, backend: Backend,
                 messages: list[dict], **kwargs) -> Reply:
    """The one wrapper for model calls (plan §9b): chat() plus one audit row per call.

    Backend errors are logged and re-raised; an empty reply is logged as an error and returned
    (the caller decides what it means). con=None skips logging (tests, dry runs).
    """
    try:
        reply = chat(backend, messages, **kwargs)
    except BackendError as e:
        if con is not None:
            log_call(con, caller, backend.name, error=str(e))
        raise
    if con is not None:
        log_call(con, caller, backend.name, reply,
                 error=f"empty reply after {reply.completion_tokens} tokens" if reply.empty else None)
    return reply
