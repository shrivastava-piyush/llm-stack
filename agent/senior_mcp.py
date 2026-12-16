"""MCP server given to Claude when it takes a task over: hand steps back to the local agents.

Each `run_local_task` call is a fresh local agent run (new context: just that step) in the job's shared
workspace, so files and results carry over between steps while contexts stay small. The local agent
gets every local tool except the hand-off to Claude (no loops). Started by tools/escalate.py through
`claude -p --mcp-config`, with the job's workspace and id in the environment.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from agent import approvals, audit, jobs
from agent.backends import default_backends
from agent.front import route
from agent.loop import TOOL_SYSTEM, run_agent, save_transcript
from tools.base import Context
from tools.policy import classify
from tools.registry import local_tools

SERVER_NAME = "local-agents"
TOOL_NAMES = (f"mcp__{SERVER_NAME}__run_local_task",)


def run_step(task: str, workspace: Path, job_id: int | None, n: int) -> str:
    backends = default_backends()
    r = route(len(task), lambda a: backends[a].health())
    with closing(sqlite3.connect(jobs.DEFAULT_DB)) as con, closing(audit.connect()) as acon:
        approvals.init(con)

        def approve(command: str, reason: str) -> str:
            if job_id is None or os.environ.get("LLM_APPROVALS") == "deny":  # not an owner's job: never ask
                return "denied"
            return approvals.wait(con, approvals.request(con, job_id, command, reason,
                                                       risky=classify(command) == "risky"))

        ctx = Context(workspace, approve=approve, task=task, job_id=job_id, flags={"web"},  # Claude reads the
                      log_auto=lambda command, reason: approvals.log_auto(con, job_id, command, reason))  # web
        res = run_agent(backends[r.agent], task, local_tools(), ctx, system=TOOL_SYSTEM, audit_con=acon,
                        caller=f"senior-step:{job_id}")
    save_transcript(res, ctx, name=f"step-{n:02d}.json")
    head = "done" if res.ok else "FAILED"
    return f"{head} on the local {r.agent} agent ({res.steps} model turns, {res.tool_calls} tool calls):\n{res.answer}"


def build_server(workspace: Path, job_id: int | None) -> MCPServer:
    server = MCPServer(SERVER_NAME)
    counter = {"n": 0}

    @server.tool(description=(
        "Hand one self-contained step to the local worker agent (Qwen3.5-35B on this PC's GPU). It has: a python "
        "sandbox (numpy, pandas, no network), file tools in the shared job workspace, image viewing and "
        "PDF/Word/Excel reading, read-only web (search, pages, downloads of data files), real market data saved as "
        "CSV (price_history: daily prices about 10 years back; earnings_dates: SEC earnings dates and recent EPS), "
        "read-only PC status "
        "(GPU, CPU, RAM, disk, services), and shell commands (reading runs at once; changing the PC may interrupt "
        "the owner for a yes, so ask for changes only when the task needs them). It starts with a "
        "fresh context each call: say exactly what to do, which files to read or write, and what to return."))
    def run_local_task(task: str) -> str:
        counter["n"] += 1
        return run_step(task, workspace, job_id, counter["n"])

    return server


def main() -> None:
    ws = Path(os.environ["LLM_WORKSPACE"])
    job = os.environ.get("LLM_JOB_ID")
    build_server(ws, int(job) if job else None).run("stdio")


if __name__ == "__main__":
    main()
