"""`hand_to_claude`: the local front agent decides a task is too complex and hands it to Claude.

Claude then plans and checks, and hands hands-on steps back to the local agents (agent/senior_mcp.py,
a fresh local run per step in the shared workspace). Claude's reply becomes the job's answer.
The usage guard caps automated Claude calls; over the cap, the local agent carries on alone.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import closing
from pathlib import Path

from agent import audit, usage_guard
from agent.claude_cli import run_claude
from agent.senior_mcp import SERVER_NAME, TOOL_NAMES
from tools.base import Context, FinalAnswer, Tool, ToolError

REPO = Path(__file__).resolve().parents[1]
AUDIT_DB = audit.DEFAULT_DB  # where hand-offs are counted; trials point this at their own file
APPROVALS = "owner"          # "deny" in trials: steps Claude hands back never ask the owner
WEB_BUILTIN = ("WebSearch", "WebFetch")  # Claude's own read-only web tools
SENIOR_SYSTEM = (
    "You are the senior agent of the owner's local AI system (llm-stack). A local model handed you this task "
    "because it looked too complex for it, failed, or the owner was not satisfied with its answer. You have "
    "WebSearch and WebFetch for facts, news and prices: check claims yourself, prefer sources dated today for "
    "'today' questions, and cite them as Markdown links. You have no file or shell tools: files in the job "
    "workspace and anything on the PC can only be read or changed through run_local_task. "
    "Analyses and backtests are verified automatically before the owner sees them: the data must come from "
    "the local agent's data tools (price_history, earnings_dates, download_url, the owner's files), the "
    "numbers must be computed by its python tool from those files, and every number in your answer must "
    "appear in a tool output. So never paste numbers from web pages into code, and do not add figures you "
    "computed in your head. "
    "The owner's Claude budget is limited: do the planning, judgement "
    "and checking yourself, and hand hands-on steps (calculations, reading or writing files, running code, "
    "checking or changing the PC) to the local agent with run_local_task. Each call starts with a fresh "
    "context, so give complete instructions (files, exact outputs wanted). Check what comes back and correct "
    "it with a precise follow-up if needed. If the task is actually simple, just answer it. Finish with the "
    "answer for the owner: brief and plain (it is read on a phone); no talk about the hand-offs unless it matters.")


def mcp_config(ctx: Context) -> Path:
    """Per-call MCP config: the senior MCP server bound to this job's workspace."""
    d = ctx.workspace / ".agent"
    d.mkdir(parents=True, exist_ok=True)
    env = {"LLM_WORKSPACE": str(ctx.workspace.resolve()), "PYTHONPATH": str(REPO),
           "PATH": os.environ.get("PATH", ""), "HOME": str(Path.home()), "LLM_APPROVALS": APPROVALS}
    if ctx.job_id is not None:
        env["LLM_JOB_ID"] = str(ctx.job_id)
    path = d / "senior-mcp.json"
    path.write_text(json.dumps({"mcpServers": {SERVER_NAME: {
        "command": sys.executable, "args": ["-m", "agent.senior_mcp"], "env": env}}}, indent=1))
    return path


def senior_prompt(ctx: Context, reason: str) -> str:
    files = sorted(p.name for p in ctx.workspace.iterdir() if p.is_file()) if ctx.workspace.is_dir() else []
    return (f"Task from the owner:\n{ctx.task}\n\nWhy the local agent handed it over: {reason}\n\n"
            f"Files in the shared job workspace: {', '.join(files) or 'none'}")


def hand_to_claude(args: dict, ctx: Context, run=run_claude, audit_db: Path | None = None) -> str:
    if not ctx.task:
        raise ToolError("no task to hand over")
    if "local_only" in ctx.flags:  # the one place every hand-off passes: nothing of this job reaches Claude
        return "Claude is not used for this task (it stays on this PC). Do the task yourself as well as you can."
    reason = str(args.get("reason") or "complex task")
    with closing(audit.connect(audit_db or AUDIT_DB)) as con:
        usage_guard.init(con)
        ok, why = usage_guard.allowed(con, owner_asked="owner_claude" in ctx.flags)
        if not ok:
            return (f"Claude is not available ({why}). Do the task yourself as well as you can, "
                    "and tell the owner in one line that Claude was not used.")
        r = run(senior_prompt(ctx, reason), mcp_config=mcp_config(ctx), allowed_tools=TOOL_NAMES,
                system=SENIOR_SYSTEM, cwd=ctx.workspace, builtin=WEB_BUILTIN)
        usage_guard.record(con, f"handoff:{ctx.job_id}", r)
    if r.ok:
        raise FinalAnswer(r.text)
    return (f"Claude failed ({r.error[:200]}). Do the task yourself as well as you can, "
            "and tell the owner in one line that Claude was not used.")


HAND_TO_CLAUDE = Tool(
    "hand_to_claude",
    "Hand the whole task to Claude, a stronger senior model, which plans it, delegates steps back to local "
    "agents and returns the final answer. Call it FIRST, before other tools, when the task needs real "
    "planning or judgement: multi-step projects, design or strategy decisions, reviewing an approach, "
    "research synthesis, ambiguous requests, or anything where a subtle mistake is likely. Do not use it for "
    "chat, facts, single calculations, file or data questions, or PC status. Claude use is limited.",
    {"type": "object", "properties": {"reason": {"type": "string", "description": "one line: why it is complex"}},
     "required": ["reason"]},
    hand_to_claude,
)
