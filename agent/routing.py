"""Which local agent runs a job.

From the CPU trial (PROGRESS.md): the CPU agent (Qwen3.5-4B, 96K context) does short tasks well
but times out or overflows on long documents. So long inputs always go to the GPU agent.
"""
from __future__ import annotations

CHARS_PER_TOKEN = 4           # estimate for English text and CSV
CPU_MAX_INPUT_TOKENS = 24_000  # estimate: well under the 96K context and the 900 s timeout


def estimate_tokens(chars: int) -> int:
    return -(-chars // CHARS_PER_TOKEN)


def choose_agent(requested: str, input_chars: int) -> tuple[str, str]:
    """(agent, note). `requested`: 'auto', 'gpu' or 'cpu'. The GPU agent is the default worker."""
    if requested not in ("auto", "gpu", "cpu"):
        raise ValueError(f"unknown agent {requested!r}")
    tokens = estimate_tokens(input_chars)
    if requested == "cpu" and tokens > CPU_MAX_INPUT_TOKENS:
        return "gpu", f"input ~{tokens} tokens is too long for the CPU agent; sent to the GPU agent"
    return ("gpu" if requested == "auto" else requested), ""
