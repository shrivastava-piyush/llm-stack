"""Agent loop: chat with tools until the model answers without calling one (or runs out of steps).

Every model call goes through audit.audited_chat. Tool failures come back to the model as text
(tools.base.Registry.call never raises); backend errors propagate so the worker can retry the job.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Callable

from agent import audit
from agent.backends import Backend, BackendError, Reply
from tools.base import Context, FinalAnswer, Registry

TOOL_SYSTEM = (
    "You are a careful worker agent. Work in the job workspace with the tools you have. "
    "Compute every number with the python tool; never do arithmetic in your head. "
    "Check inputs before using them. Never invent, assume or simulate data: use real data (files, "
    "price_history, earnings_dates, downloads) or say exactly what is missing. When the task is done, reply with the final answer only, "
    "without calling a tool. If you cannot finish, say what is missing.")
MAX_STEPS = 20          # estimate: model turns per job before giving up
MAX_TOKENS = 4096       # per turn; must exceed the server's reasoning budget (2048)
BAD_CALL = "Failed to parse tool call"  # llama-server's error when the model emits malformed tool-call JSON
MAX_BAD_CALLS = 2
BAD_CALL_NOTE = ("Your last tool call was not valid JSON (often a very long or cut-off argument) and was "
                 "rejected. Try again with a shorter call: keep code compact, and split long work into steps.")


@dataclass(frozen=True)
class AgentResult:
    ok: bool
    answer: str           # final text, or the reason it stopped
    steps: int            # model calls made
    tool_calls: int
    messages: list[dict]  # full transcript, for the job workspace


def assistant_message(reply: Reply, step: int) -> dict:
    """The assistant turn to send back, with ids for each tool call (made up if the server sent none)."""
    msg: dict = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:
        msg["tool_calls"] = [{"id": c.id or f"call_{step}_{i}", "type": "function",
                              "function": {"name": c.name, "arguments": c.raw_arguments}}
                             for i, c in enumerate(reply.tool_calls)]
    return msg


def run_agent(backend: Backend, task: str, registry: Registry, ctx: Context, *,
              system: str = TOOL_SYSTEM, max_steps: int = MAX_STEPS, max_tokens: int = MAX_TOKENS,
              temperature: float = 0.2, audit_con: sqlite3.Connection | None = None,
              caller: str = "agent", on_tool: Callable[[str, dict | None, str], None] | None = None,
              ) -> AgentResult:
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    n_tools = bad_calls = 0
    for step in range(1, max_steps + 1):
        try:
            reply = audit.audited_chat(audit_con, caller, backend, messages, max_tokens=max_tokens,
                                       temperature=temperature, tools=registry.schemas())
        except BackendError as e:
            if BAD_CALL not in str(e) or bad_calls >= MAX_BAD_CALLS:
                raise
            bad_calls += 1
            messages.append({"role": "user", "content": BAD_CALL_NOTE})
            continue
        if reply.empty:
            return AgentResult(False, f"empty reply at step {step} (thinking used all {max_tokens} tokens)",
                               step, n_tools, messages)
        msg = assistant_message(reply, step)
        messages.append(msg)
        if not reply.tool_calls:
            return AgentResult(True, reply.text.strip(), step, n_tools, messages)
        for call, sent in zip(reply.tool_calls, msg["tool_calls"]):
            try:
                out = registry.call(call.name, call.arguments, ctx)
            except FinalAnswer as f:  # a tool (Claude hand-off) produced the answer
                messages.append({"role": "tool", "tool_call_id": sent["id"], "content": f.text})
                return AgentResult(True, f.text.strip(), step, n_tools + 1, messages)
            n_tools += 1
            if on_tool:
                on_tool(call.name, call.arguments, out)
            messages.append({"role": "tool", "tool_call_id": sent["id"], "content": out})
    return AgentResult(False, f"no final answer after {max_steps} steps", max_steps, n_tools, messages)


def save_transcript(result: AgentResult, ctx: Context, name: str = "transcript.json") -> None:
    d = ctx.workspace / ".agent"
    d.mkdir(exist_ok=True)
    if ctx.job_id is not None:  # chats share one folder: one transcript per job
        name = f"job-{ctx.job_id}-{name}"
    (d / name).write_text(json.dumps({"ok": result.ok, "answer": result.answer, "steps": result.steps,
                                      "tool_calls": result.tool_calls, "messages": result.messages},
                                     indent=1, ensure_ascii=False))
