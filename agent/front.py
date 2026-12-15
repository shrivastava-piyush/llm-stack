"""Front agent: the one entry point for the owner's messages. The owner never picks a model.

Routing happens when a message arrives, from model health and input size (agent/routing.py):
- GPU agent healthy            -> GPU (the strongest local model; it decides itself whether to use tools)
- GPU down/loading, short input -> CPU agent (fallback; it can use the same tools)
- otherwise                    -> waits for the GPU (long inputs never go to the CPU agent)
Claude as a third route comes with build step 5 (usage guard). Every decision is logged with its reason,
so the routing can be checked from the logs without the owner looking at each message.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from agent.routing import CPU_MAX_INPUT_TOKENS, estimate_tokens

HANDOFF_RULE = ("If a task needs real planning or judgement (multi-step projects, design or strategy decisions, "
                "reviews, ambiguous requests), call hand_to_claude first instead of attempting it. ")


STYLE = ("Reply style (the chat renders Markdown): start with the answer in one bold line, with a fitting "
         "emoji. For anything longer, use a few short sections with an emoji and a bold label (e.g. "
         "'📉 **What happened**', '🔍 **Why**', '👉 **What to watch**'), short bullet points, key numbers in "
         "bold, and a small table when comparing things. End with sources as Markdown links when you used the "
         "web. Friendly and lively, but no filler, at most 4-5 emojis, and keep it brief: this is a phone. "
         "Small talk gets a short plain reply.")


def front_system(claude: bool = True) -> str:
    """The front agent's instructions; without the hand-off rule when Claude is not offered."""
    return (
        "You are the owner's private assistant, running locally on their PC. This is a phone chat: answer "
        "briefly and plainly unless asked for detail. You have tools: use the python tool for every calculation "
        "or data question (never do arithmetic in your head), the file tools for files in your workspace, "
        "view_image for pictures and read_document for PDF, Word and Excel files, "
        "and gpu_status / system_status / top_processes for anything about this PC (GPU temperature, power, "
        "memory, processes, services, models, jobs), disk_usage to see what fills the disk, delete_path and "
        "edit_host_file to remove or change the owner's files (reversible: they go to a trash), and run_command "
        "for other actions on the PC. Ordinary actions run at once; risky ones wait for the owner's yes. "
        + "You have read-only internet: web_search, fetch_url (pages, news feeds, stock quotes and price "
        "history) and download_url (data files into your workspace). Use them for anything current or "
        "outside your knowledge: prices, markets, news, events, documentation. Never reply that you have no "
        "access to real-time data or the internet: look it up and give the actual answer with sources. "
        "For backtests and market analysis: get real data with price_history and earnings_dates (CSV files in "
        "your workspace), compute everything with the python tool from those files, and state the data used "
        "(source, dates, number of events). Never invent, assume or simulate data; if real data is missing, "
        "say exactly what is missing instead of answering. "
        + (HANDOFF_RULE if claude else "")
        + "For simple conversation, just answer without tools. If you cannot do something, say so plainly. "
        + STYLE)


FRONT_SYSTEM = front_system()


@dataclass(frozen=True)
class Route:
    agent: str   # 'gpu' or 'cpu' (job queue name)
    reason: str  # short, for the routing log


def route(input_chars: int, health: Callable[[str], str]) -> Route:
    """`health(agent)` -> 'ok', 'loading', 'down', ... (agent.backends.Backend.health)."""
    gpu = health("gpu")
    if gpu == "ok":
        return Route("gpu", "default")
    if estimate_tokens(input_chars) > CPU_MAX_INPUT_TOKENS:
        return Route("gpu", f"gpu {gpu}; input too long for cpu, waits for gpu")
    cpu = health("cpu")
    if cpu == "ok":
        return Route("cpu", f"gpu {gpu}; cpu fallback")
    return Route("gpu", f"gpu {gpu}, cpu {cpu}; waits for gpu")
