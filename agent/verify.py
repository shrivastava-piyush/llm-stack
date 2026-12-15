"""Verification gate for analysis answers (owner: "actually do the thing and verify it, not fake it").

Runs after a job answers and before the answer is delivered. For analysis work (backtests, strategies,
forecasts, "run an analysis") it checks, deterministically, against the job's own transcripts:
  1. real data was obtained: a data tool (price_history, earnings_dates, download_url, read_document,
     read_file) succeeded, or the owner's files were in the workspace;
  2. code actually ran: at least one python run finished with exit 0;
  3. every number in the answer is traceable: it appears (allowing for rounding) in the output of a tool
     that ran. A number that appears nowhere was not computed, so it may be invented.
An answer that fails is not delivered as is (agent/worker.py retries with Claude, then reports honestly).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

# Analysis requests (also typed "bad test" / "backtrst"). chat/commands.py uses the same pattern for routing.
ANALYSIS = re.compile(r"\b(?:back[- ]?te?st\w*|backtrst|bad ?test(?:ing)?|strateg\w*|portfolio|forecast\w*|"
                      r"optimi[sz]\w*|regression|write (?:a |the |some )?(?:code|script|program)|"
                      r"(?:run|do) (?:an? |the |some )?(?:real |actual |full |deep )?analys[ie]s)\b", re.I)
DATA_TOOLS = {"price_history", "earnings_dates", "download_url", "read_document", "read_file"}
MAX_UNTRACED = 0          # numbers in the answer that no tool output contains
LINKS = re.compile(r"\]\([^)]*\)|https?://\S+")  # link targets are not claims
NUMBER = re.compile(r"(?<![\w.])[-+−]?\$?\d[\d,]*(?:\.\d+)?%?")


@dataclass
class Evidence:
    data_tools: list[str] = field(default_factory=list)   # data tools that succeeded
    python_ok: int = 0                                     # python runs with exit 0
    outputs: list[str] = field(default_factory=list)      # every tool output text


def owner_request(prompt: str) -> str:
    """The owner's latest message inside a chat prompt (the part after the last 'Owner:')."""
    return prompt.rsplit("Owner:", 1)[-1].strip()


def is_analysis(prompt: str) -> bool:
    return bool(ANALYSIS.search(owner_request(prompt)))


def gather(transcripts: list[Path]) -> Evidence:
    """Tool calls and their outputs from saved transcripts (the local run and every step Claude handed back)."""
    ev = Evidence()
    for path in transcripts:
        try:
            messages = json.loads(path.read_text()).get("messages", [])
        except (OSError, ValueError):
            continue
        names = {}
        for m in messages:
            for c in m.get("tool_calls") or []:
                names[c.get("id", "")] = c.get("function", {}).get("name", "")
        for m in messages:
            if m.get("role") != "tool":
                continue
            name, out = names.get(m.get("tool_call_id", ""), ""), str(m.get("content", ""))
            ev.outputs.append(out)
            failed = out.startswith(("error:", "refused:", "not saved", "exit 1", "timeout"))
            if name == "python" and out.startswith("exit 0"):
                ev.python_ok += 1
            elif name in DATA_TOOLS and not failed:
                ev.data_tools.append(name)
    return ev


def numbers(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals) for figures worth checking; dates, years and tiny counts are skipped."""
    out = []
    for m in NUMBER.finditer(LINKS.sub("]", text)):
        raw = m.group(0)
        clean = raw.replace("−", "-").replace("$", "").replace(",", "").replace("%", "").lstrip("+")
        try:
            value = float(clean)
        except ValueError:
            continue
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        if decimals == 0 and (abs(value) <= 31 or 1900 <= abs(value) <= 2100):
            continue  # counts, days, list markers, years
        out.append((raw, value, decimals))
    return out


def traced(value: float, decimals: int, pool: list[float]) -> bool:
    """True if some tool output number rounds to the answer's figure (or is its percentage form)."""
    tol = 0.5 * 10 ** -decimals + 1e-9
    for v in pool:
        for candidate in (v, v * 100, -v, -v * 100):  # 0.0352 -> 3.52%, sign written as words ("down 3.5%")
            if math.isfinite(candidate) and abs(candidate - value) <= tol:
                return True
    return False


def check(answer: str, ev: Evidence, owner_files: bool = False) -> list[str]:
    """Problems that stop delivery (empty list: verified)."""
    problems = []
    if not ev.data_tools and not owner_files:
        problems.append("no real data was obtained (no data tool succeeded and no owner files)")
    if ev.python_ok == 0:
        problems.append("no analysis code ran successfully")
    pool = [n[1] for out in ev.outputs for n in numbers_all(out)]
    untraced = [raw for raw, value, dec in numbers(answer) if not traced(value, dec, pool)]
    if len(untraced) > MAX_UNTRACED:
        problems.append(f"{len(untraced)} number(s) in the answer do not come from any tool output: "
                        + ", ".join(untraced[:8]))
    return problems


def numbers_all(text: str) -> list[tuple[str, float, int]]:
    """Every number in a tool output (no skipping: the pool should be complete)."""
    out = []
    for m in NUMBER.finditer(text):
        clean = m.group(0).replace("−", "-").replace("$", "").replace(",", "").replace("%", "").lstrip("+")
        try:
            out.append((m.group(0), float(clean), 0))
        except ValueError:
            continue
    return out
