"""MCP server for Claude Code: hand work to the local GPU/CPU models (plan §4, §4b).

Tools:
  ask_local(prompt, system, agent, max_tokens)  one synchronous call to a local model
  local_status()                                 which local models are up, and usage today
Every call is logged to the audit DB. submit_job / job_status come with the hub's job queue.

Run (Claude Code starts it from .mcp.json): .venv/bin/python -m agent.mcp_server
"""
from __future__ import annotations

import time
from contextlib import closing
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from agent import audit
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
    audit.log_call(con, caller, agent, reply)
    return f"{reply.text}\n\n{reply.footer()}"


def status(backends: dict[str, Backend], con) -> str:
    lines = [f"{name}: {b.health()} ({b.base_url})" for name, b in backends.items()]
    midnight = time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1))
    for b, (n, p, c) in sorted(audit.totals(con, midnight).items()):
        lines.append(f"today {b}: {n} calls, {p} prompt + {c} completion tokens")
    return "\n".join(lines)


def build_server(backends: dict[str, Backend] | None = None, db: Path = audit.DEFAULT_DB) -> MCPServer:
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

    return server


if __name__ == "__main__":
    build_server().run("stdio")
