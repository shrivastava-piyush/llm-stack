"""Worker: runs queued jobs on one local model (claim -> chat -> finish/fail), audited.

Drafted by the local gpt-oss-20b via ask_local, reviewed and fixed by Claude.
Run: .venv/bin/python -m agent.worker --agent gpu
"""
from __future__ import annotations

import argparse
import logging
import signal
import sqlite3
import sys
import time
import threading
from pathlib import Path

import agent.backends as backends
import agent.audit as audit
import agent.jobs as jobs

def run_once(
    con: sqlite3.Connection,
    backend: backends.Backend,
    audit_con: sqlite3.Connection | None = None,
) -> int | None:
    """
    Claim the oldest queued job for *backend.name*, run it, and record the
    result.  Returns the job id or ``None`` if no job was available.
    """
    job = jobs.claim(con, backend.name)
    if job is None:
        return None

    messages: list[dict[str, str]] = []
    if job.system:
        messages.append({"role": "system", "content": job.system})
    messages.append({"role": "user", "content": job.prompt})

    try:
        reply = backends.chat(backend, messages, max_tokens=job.max_tokens)
    except backends.BackendError as e:
        jobs.fail(con, job.id, str(e), retry=True)
        if audit_con is not None:
            audit.log_call(audit_con, f"job:{job.id}", backend.name, error=str(e))
        logging.warning(f"Job {job.id} failed: {e}")
        return job.id

    if reply.empty:
        error = f"empty reply after {reply.completion_tokens} tokens (thinking used max_tokens?)"
        jobs.fail(con, job.id, error)
        if audit_con is not None:
            audit.log_call(audit_con, f"job:{job.id}", backend.name, reply=reply, error=error)
        logging.warning(f"Job {job.id} failed: {error}")
        return job.id

    jobs.finish(con, job.id, reply.text)
    if audit_con is not None:
        audit.log_call(audit_con, f"job:{job.id}", backend.name, reply=reply)
    logging.info(f"Job {job.id} finished")
    return job.id


def run_forever(
    db_path: Path,
    backend: backends.Backend,
    audit_db: Path,
    poll_s: float = 2.0,
    stale_s: float = 3600.0,
    stop: threading.Event | None = None,
) -> None:
    """
    Continuously claim and run jobs from *db_path* using *backend*.
    Requeues stale jobs at most once per minute.  Stops when *stop* is set.
    """
    if stop is None:
        stop = threading.Event()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    audit_con = audit.connect(audit_db)  # creates the audit table
    try:
        jobs.init(con)
        last_requeue = 0.0
        while not stop.is_set():
            now = time.time()
            if now - last_requeue >= 60.0:
                jobs.requeue_stale(con, stale_s)
                last_requeue = now

            if backend.health() != "ok":  # loading or restarting: don't burn job attempts
                stop.wait(poll_s)
                continue
            job_id = run_once(con, backend, audit_con)
            if job_id is None:
                stop.wait(poll_s)
    finally:
        con.close()
        audit_con.close()


def main(argv: list[str] | None = None) -> None:
    """
    CLI entry point.  Parses arguments, sets up signal handling, and starts
    the worker loop.
    """
    parser = argparse.ArgumentParser(description="LLM job worker")
    parser.add_argument("--agent", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--db", type=Path, default=jobs.DEFAULT_DB)
    parser.add_argument("--poll", type=float, default=2.0)
    args = parser.parse_args(argv)

    backend = backends.default_backends()[args.agent]
    audit_db = audit.DEFAULT_DB

    stop = threading.Event()

    def _handler(signum: int, frame: object) -> None:
        logging.info(f"Received signal {signum}, shutting down")
        stop.set()

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)

    run_forever(args.db, backend, audit_db, poll_s=args.poll, stop=stop)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    main()
