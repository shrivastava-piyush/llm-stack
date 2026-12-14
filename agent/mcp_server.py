"""MCP server for Claude Code: hand work to the local GPU/CPU models (plan §4, §4b).

Tools:
  ask_local(prompt, system, agent, max_tokens)  one synchronous call to a local model
  local_status()                                 which local models are up, and usage today
  submit_job(prompt, system, agent, max_tokens)  queue a job for the worker (agent/worker.py); returns its id
  job_status(job_id)                             state, and the result once done
Every model call is logged to the audit DB.

Run (Claude Code starts it from .mcp.json): .venv/bin/python -m agent.mcp_server
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from agent import audit, jobs
from agent.backends import Backend, BackendError, chat, default_backends

INSTRUCTIONS = (
    "Local models on this PC (free, private, no Claude budget). Hand them bulk, well-specified work: "
    "drafting code or docs from a precise spec, summarizing files or logs, boilerplate, test cases, "
    "first-pass reviews. Give complete context in the prompt (they cannot see your files). "
    "Review what comes back before using it. agent='gpu' is the strong model; 'cpu' is small and slow."
)


def ask(backends: dict[str, Backend], con, prompt: str, system: str = "", agent: str = "gpu",
        max_tokens: int = 4096, caller: str = "claude-code") -> str:
    if agent not in backends:
        return f"error: unknown agent {agent!r}; use one of {sorted(backends)}"
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    try:
        reply = chat(backends[agent], messages, max_tokens=max_tokens)
    except BackendError as e:
        audit.log_call(con, caller, agent, error=str(e))
        return f"error: {e}"
    if reply.empty:
        error = f"empty reply after {reply.completion_tokens} tokens; raise max_tokens"
        audit.log_call(con, caller, agent, reply, error=error)
        return f"error: {error}"
    audit.log_call(con, caller, agent, reply)
    return f"{reply.text}\n\n{reply.footer()}"


def status(backends: dict[str, Backend], con) -> str:
    lines = [f"{name}: {b.health()} ({b.base_url})" for name, b in backends.items()]
    midnight = time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1))
    for b, (n, p, c) in sorted(audit.totals(con, midnight).items()):
        lines.append(f"today {b}: {n} calls, {p} prompt + {c} completion tokens")
    return "\n".join(lines)


def submit(con: sqlite3.Connection, prompt: str, system: str = "", agent: str = "gpu",
           max_tokens: int = 4096) -> str:
    try:
        return f"job {jobs.submit(con, agent, prompt, system, max_tokens)} queued for {agent}"
    except ValueError as e:
        return f"error: {e}"


def job_report(con: sqlite3.Connection, job_id: int) -> str:
    job = jobs.get(con, job_id)
    if job is None:
        return f"error: no job {job_id}"
    head = f"job {job.id} [{job.agent}] {job.status}, attempts {job.attempts}"
    if job.status == "done":
        return f"{head}\n\n{job.result}"
    return f"{head}\n{job.error}" if job.error else head


def open_jobs(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    jobs.init(con)
    return con


def build_server(backends: dict[str, Backend] | None = None, db: Path = audit.DEFAULT_DB,
                 jobs_db: Path = jobs.DEFAULT_DB) -> MCPServer:
    """Tools run in worker threads, so each call opens its own short-lived DB connection."""
    backends = backends or default_backends()
    server = MCPServer("local-llm", instructions=INSTRUCTIONS)

    @server.tool(description="Send one prompt to a local model and return its answer. "
                             "agent: 'gpu' (default, strong) or 'cpu' (small).")
    def ask_local(prompt: str, system: str = "", agent: str = "gpu", max_tokens: int = 4096) -> str:
        with closing(audit.connect(db)) as con:
            return ask(backends, con, prompt, system, agent, max_tokens)

    @server.tool(description="Health of the local models and today's local token use.")
    def local_status() -> str:
        with closing(audit.connect(db)) as con:
            return status(backends, con)

    @server.tool(description="Queue a job for a local model; a worker runs it in the background. "
                             "Returns the job id; poll with job_status. Use for long or many tasks.")
    def submit_job(prompt: str, system: str = "", agent: str = "gpu", max_tokens: int = 4096) -> str:
        with closing(open_jobs(jobs_db)) as con:
            return submit(con, prompt, system, agent, max_tokens)

    @server.tool(description="State of a queued job, with its result once done.")
    def job_status(job_id: int) -> str:
        with closing(open_jobs(jobs_db)) as con:
            return job_report(con, job_id)

    return server


if __name__ == "__main__":
    build_server().run("stdio")
