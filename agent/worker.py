"""Worker: runs queued jobs on one local model (claim -> chat -> finish/fail), audited.

Drafted by the local gpt-oss-20b via ask_local, reviewed and fixed by Claude.
Run: .venv/bin/python -m agent.worker --agent gpu
"""
from __future__ import annotations

import argparse
import logging
import re
import signal
import sqlite3
import sys
import time
import threading
from pathlib import Path

import agent.backends as backends
import agent.audit as audit
import agent.jobs as jobs
from agent import approvals
from agent.claude_cli import claude_bin
from agent.loop import BAD_CALL, TOOL_SYSTEM, AgentResult, run_agent, save_transcript
from tools import escalate
from tools.base import FinalAnswer
from tools.base import Context
from tools.registry import job_tools


NO_ACCESS = re.compile(r"\b(?:don'?t|do not|doesn'?t|cannot|can'?t|unable to)\b[^.\n]{0,40}"
                       r"\b(?:access|connect|browse|look up)\b[^.\n]{0,40}"
                       r"\b(?:real[- ]?time|internet|web|live|current|up[- ]to[- ]date)", re.I)


def claude_takeover(failed: AgentResult, ctx: Context) -> AgentResult:
    """Hand a failed local run to Claude (usage guard applies); keep the failure if Claude is unavailable."""
    try:
        why = failed.answer if failed.steps == 0 else f"the local agent failed: {failed.answer}"
        note = escalate.hand_to_claude({"reason": why[:300]}, ctx)
    except FinalAnswer as f:
        return AgentResult(True, f.text.strip(), failed.steps, failed.tool_calls + 1, failed.messages)
    logging.warning(f"Claude takeover not possible: {note[:200]}")
    return failed


def run_tool_job(con: sqlite3.Connection, job: jobs.Job, backend: backends.Backend,
                 audit_con: sqlite3.Connection | None, workspaces: Path | None) -> None:
    """Tool loop in the job's workspace; the transcript is saved there either way."""
    def approve(command: str, reason: str) -> str:  # asks the owner in chat (the bot announces it)
        approvals.init(con)
        return approvals.wait(con, approvals.request(con, job.id, command, reason))

    def log_auto(command: str, reason: str) -> None:
        approvals.init(con)
        approvals.log_auto(con, job.id, command, reason)

    ctx = Context(jobs.workspace(job.id, workspaces, job.workspace), approve=approve, log_auto=log_auto,
                  task=job.prompt, job_id=job.id)
    ctx.workspace.mkdir(parents=True, exist_ok=True)
    if job.senior:  # the owner corrected or retried the last answer: Claude handles it
        r = claude_takeover(AgentResult(False, "the owner was not satisfied with the previous answer "
                                        "(corrected it or asked to retry or dig deeper)", 0, 0, []), ctx)
        if r.ok:
            save_transcript(r, ctx)
            jobs.finish(con, job.id, r.answer)
            return
    try:
        r = run_agent(backend, job.prompt, job_tools(), ctx, system=job.system or TOOL_SYSTEM,
                      max_tokens=max(job.max_tokens, 4096), audit_con=audit_con, caller=f"job:{job.id}")
    except backends.BackendError as e:
        if BAD_CALL not in str(e):  # model down: retry the job later
            jobs.fail(con, job.id, str(e), retry=True)
            logging.warning(f"Job {job.id} failed: {e}")
            return
        r = AgentResult(False, f"repeated malformed tool calls ({e})"[:300], 0, 0, [])
    if r.ok and NO_ACCESS.search(r.answer):  # "I can't look that up" is a failure, not an answer
        r = AgentResult(False, f"answered that it had no access: {r.answer[:150]}", r.steps, r.tool_calls,
                        r.messages)
    if not r.ok:  # routing rule (owner decision): the local agent failed -> Claude takes the task over
        save_transcript(r, ctx, name="transcript-local.json")
        r = claude_takeover(r, ctx)
    save_transcript(r, ctx)
    if r.ok:
        jobs.finish(con, job.id, r.answer)
        logging.info(f"Job {job.id} finished ({r.steps} steps, {r.tool_calls} tool calls)")
    else:
        jobs.fail(con, job.id, r.answer)
        logging.warning(f"Job {job.id} failed: {r.answer}")


def run_once(
    con: sqlite3.Connection,
    backend: backends.Backend,
    audit_con: sqlite3.Connection | None = None,
    workspaces: Path | None = None,
) -> int | None:
    """
    Claim the oldest queued job for *backend.name*, run it, and record the
    result.  Returns the job id or ``None`` if no job was available.
    """
    job = jobs.claim(con, backend.name)
    if job is None:
        return None
    if job.tools:
        run_tool_job(con, job, backend, audit_con, workspaces)
        return job.id

    messages: list[dict[str, str]] = []
    if job.system:
        messages.append({"role": "system", "content": job.system})
    messages.append({"role": "user", "content": job.prompt})

    caller = f"job:{job.id}"
    try:
        reply = audit.audited_chat(audit_con, caller, backend, messages, max_tokens=job.max_tokens)
    except backends.BackendError as e:
        jobs.fail(con, job.id, str(e), retry=True)
        logging.warning(f"Job {job.id} failed: {e}")
        return job.id
    if reply.empty:
        error = f"empty reply after {reply.completion_tokens} tokens (thinking used max_tokens?)"
        jobs.fail(con, job.id, error)
        logging.warning(f"Job {job.id} failed: {error}")
        return job.id
    jobs.finish(con, job.id, reply.text)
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
        if n := jobs.requeue_orphans(con, backend.name):
            logging.info(f"requeued {n} job(s) cut off by the last restart")
        if not Path(claude_bin()).is_file():  # say it loudly: hand-offs would silently fall back to the GPU
            logging.error("claude CLI not found (set LLM_CLAUDE_BIN): Claude hand-offs will not work")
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
