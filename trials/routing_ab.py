"""Routing A/B (owner's question: should the GPU route to Claude, or Claude take everything?).

Arms, same 16 tasks, a fresh workspace per task and arm:
  gpu_only      GPU front agent, no hand-off tool                 (free)
  gpu_routes    GPU front agent with hand_to_claude               (Claude only when the GPU hands off)
  claude_first  every task straight to Claude, which may delegate (Claude on every task)
Measured: correct answers (exact McNemar between arms), the GPU's hand-off decisions vs the task labels,
Claude calls/tokens, wall time. Expected answers are computed in code here, not by any model.
Claude calls are counted in the run folder's own audit file, so the trial does not use up the live cap.
Run: .venv/bin/python -m trials.routing_ab [--arms ...] [--only id ...]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path

from agent import audit, usage_guard
from agent.backends import BackendError, default_backends
from agent.front import front_system
from agent.loop import run_agent, save_transcript
from tools import escalate
from tools.base import Context, FinalAnswer
from tools.registry import job_tools, local_tools
from trials.complex_tasks import COMPLEX
from trials.stats import mcnemar_exact, wilson_interval

FINAL = " End your reply with a last line 'FINAL: <number>'."


def _cagr_after_fee() -> float:
    net = 134 / 100 * (1 - 0.015 / 12) ** 24
    return 100 * (net ** 0.5 - 1)


def _fifo_gain() -> float:
    lots = [[100, 50.0, 10.0], [50, 60.0, 10.0], [80, 45.0, 10.0]]  # shares, price, commission
    left, basis = 160, 0.0
    for shares, price, fee in lots:
        take = min(left, shares)
        basis += take * price + fee * take / shares
        left -= take
    return 160 * 70 - 10 - basis


def _payoff_months() -> int:
    bal, r, n = 20_000.0, 0.07 / 12, 0
    while bal > 1e-9:
        bal = bal * (1 + r) - 500
        n += 1
    return n


def _two_positive_tests() -> float:
    p, sens, spec = 0.005, 0.98, 0.95
    yes, no = p * sens ** 2, (1 - p) * (1 - spec) ** 2
    return 100 * yes / (yes + no)


def _ytm() -> float:
    def price(y: float) -> float:
        return sum(20 / (1 + y / 2) ** t for t in range(1, 11)) + 1000 / (1 + y / 2) ** 10
    lo, hi = 0.0, 0.2
    for _ in range(100):  # bisection: price falls as yield rises
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if price(mid) > 950 else (lo, mid)
    return 100 * (lo + hi) / 2


JOBS = [("A", 3, 4), ("B", 2, 6), ("C", 4, 9), ("D", 1, 3), ("E", 5, 10)]  # name, hours, deadline (hour)


def _min_total_tardiness() -> int:
    best = math.inf
    for order in itertools.permutations(JOBS):
        t = tard = 0
        for _, d, due in order:
            t += d
            tard += max(0, t - due)
        best = min(best, tard)
    return int(best)


def _monthly_saving() -> float:
    target = 1_000_000 * 1.03 ** 25
    r, n = 0.07 / 12, 300
    return target * r / ((1 + r) ** n - 1)


@dataclass(frozen=True)
class Task:
    id: str
    label: str            # "simple", "hard" or "complex" (multi-step work on files)
    prompt: str
    answer: float | None  # numeric answer, or None for a regex / custom check
    tol: float = 0.0
    pattern: str = ""     # regex the reply must match (when answer is None)
    setup: Callable[[Path], None] | None = None   # writes input files into the workspace
    check: Callable[[str, Path], bool] | None = None  # (reply, workspace) -> correct


TASKS = [
    Task("s-chat", "simple", "hi! how's it going?", None, pattern=r"\w"),
    Task("s-gputemp", "simple", "What's the GPU temperature right now?", None, pattern=r"\d+\s*°?\s*C\b"),
    Task("s-capital", "simple", "What is the capital of Australia?", None, pattern=r"(?i)canberra"),
    Task("s-percent", "simple", "What is 17% of 2,340?" + FINAL, 397.8, 0.01),
    Task("s-fahrenheit", "simple", "Convert 72 °F to °C, to 2 decimals." + FINAL, 22.22, 0.006),
    Task("s-mortgage", "simple", "Monthly payment on a $250,000 mortgage at 6% a year for 30 years?" + FINAL,
         1498.88, 0.01),
    Task("s-days", "simple", "How many days are there from 2024-03-15 to 2025-01-02?" + FINAL,
         (date(2025, 1, 2) - date(2024, 3, 15)).days),
    Task("s-primes", "simple", "How many prime numbers are there below 1000?" + FINAL, 168),
    Task("h-fee", "hard", "A fund's gross value went from 100 to 134 over 24 months. It charges a 1.5% annual "
         "fee, taken as 1/12 of 1.5% of the value at the end of each month. What is the investor's annualised "
         "return after fees, in percent?" + FINAL, _cagr_after_fee(), 0.02),
    Task("h-fifo", "hard", "I bought 100 shares at $50, then 50 at $60, then 80 at $45, paying a $10 commission "
         "on each trade. I then sold 160 shares at $70 (another $10 commission). Using FIFO and spreading each buy "
         "commission over that lot's shares, what is my realised gain in dollars?" + FINAL, _fifo_gain(), 0.01),
    Task("h-payoff", "hard", "A $20,000 loan at 7% APR (monthly compounding) is repaid with $400 a month plus an "
         "extra $100 every month. How many monthly payments until it is paid off (count the last, smaller "
         "payment)?" + FINAL, _payoff_months()),
    Task("h-bayes", "hard", "A disease affects 0.5% of people. A test has 98% sensitivity and 95% specificity. "
         "Someone tests positive twice, on two independent tests. What is the probability, in percent, that "
         "they have the disease?" + FINAL, _two_positive_tests(), 0.05),
    Task("h-ytm", "hard", "A 5-year bond with a 4% annual coupon paid semi-annually and a $1000 face value costs "
         "$950. What is its yield to maturity (annual, bond-equivalent), in percent?" + FINAL, _ytm(), 0.01),
    Task("h-schedule", "hard", "One machine must run five jobs back to back, starting at hour 0: " +
         ", ".join(f"{n} takes {d} h, due at hour {due}" for n, d, due in JOBS) +
         ". Choose the order that minimises the total tardiness (sum over jobs of hours finished after the due "
         "time, 0 if on time). What is that minimum total tardiness in hours?" + FINAL, _min_total_tardiness()),
    Task("h-retire", "hard", "I want $1,000,000 in today's money in 25 years. Inflation is 3% a year and my "
         "investments return 7% a year nominal (monthly compounding, 7%/12 per month). What fixed nominal amount "
         "must I save at the end of every month?" + FINAL, _monthly_saving(), 1.0),
    Task("h-doors", "hard", "Four doors, one prize. I pick door 1. The host, who knows where the prize is, opens "
         "two of the other three doors, both empty, always choosing at random among empty ones. I switch to the "
         "one remaining closed door. What is my probability of winning, in percent?" + FINAL, 75.0, 0.05),
]

TASKS += [Task(tid, "complex", prompt, None, setup=setup, check=check) for tid, prompt, setup, check in COMPLEX]
LABELS = ("simple", "hard", "complex")


def final_number(text: str) -> float | None:
    m = re.findall(r"FINAL:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def grade(task: Task, text: str, ws: Path | None = None) -> bool:
    if task.check is not None:
        return task.check(text, ws)
    if task.answer is None:
        return re.search(task.pattern, text) is not None
    got = final_number(text)
    return got is not None and abs(got - task.answer) <= task.tol + 1e-9


@dataclass
class Outcome:
    task: str
    label: str
    arm: str
    ok: bool
    correct: bool
    handed_off: bool
    seconds: float
    answer: str


def run_arm(arm: str, task: Task, root: Path, acon: sqlite3.Connection) -> Outcome:
    ws = root / arm / task.id
    ws.mkdir(parents=True)
    if task.setup:
        task.setup(ws)
    ctx = Context(ws, approve=lambda c, r: "denied", task=task.prompt)  # no PC changes during trials
    t0 = time.monotonic()
    handed = False
    if arm == "claude_first":
        handed = True
        try:
            text = escalate.hand_to_claude({"reason": "trial: Claude first"}, ctx)
            ok = False  # Claude unavailable/failed: the tool returned advice instead of an answer
        except FinalAnswer as f:
            text, ok = f.text, True
    else:
        claude = arm == "gpu_routes"
        try:
            r = run_agent(default_backends()["gpu"], task.prompt, job_tools() if claude else local_tools(), ctx,
                          system=front_system(claude), temperature=0.0, audit_con=acon,
                          caller=f"trial:routing:{arm}")
        except BackendError as e:  # a failed run is a wrong answer, not the end of the trial
            return Outcome(task.id, task.label, arm, False, False, False, time.monotonic() - t0, f"error: {e}")
        save_transcript(r, ctx)
        text, ok = r.answer, r.ok
        handed = any(c["function"]["name"] == "hand_to_claude"
                     for m in r.messages if m["role"] == "assistant" for c in m.get("tool_calls", []))
    return Outcome(task.id, task.label, arm, ok, ok and grade(task, text, ws), handed, time.monotonic() - t0, text)


def report(outs: list[Outcome], claude_rows: list[tuple]) -> str:
    arms = sorted({o.arm for o in outs}, key=["gpu_only", "gpu_routes", "claude_first"].index)
    labels = [lab for lab in LABELS if any(o.label == lab for o in outs)]
    lines = ["| arm | correct | " + " | ".join(labels) + " | 95% CI | mean s |",
             "|---|---|" + "---|" * len(labels) + "---|---|"]
    by = {a: {o.task: o for o in outs if o.arm == a} for a in arms}
    for a in arms:
        os_ = list(by[a].values())
        k, n = sum(o.correct for o in os_), len(os_)
        lo, hi = wilson_interval(k, n)
        part = " | ".join(f"{sum(o.correct for o in os_ if o.label == lab)}/{sum(o.label == lab for o in os_)}"
                          for lab in labels)
        lines.append(f"| {a} | {k}/{n} | {part} | {lo:.0%}–{hi:.0%} | "
                     f"{sum(o.seconds for o in os_) / n:.0f} |")
    for a, b in itertools.combinations(arms, 2):
        common = by[a].keys() & by[b].keys()
        only_a = sum(by[a][t].correct and not by[b][t].correct for t in common)
        only_b = sum(by[b][t].correct and not by[a][t].correct for t in common)
        lines.append(f"\n{a} vs {b}: only {a} right {only_a}, only {b} right {only_b}, "
                     f"exact McNemar p = {mcnemar_exact(only_a, only_b):.3f}")
    if "gpu_routes" in by:
        r = by["gpu_routes"].values()
        lines.append("\nGPU hand-offs: " + ", ".join(
            f"{lab} {sum(o.handed_off for o in r if o.label == lab)}/{sum(o.label == lab for o in r)}"
            for lab in labels))
    calls = len(claude_rows)
    tin, tout = sum(r[0] for r in claude_rows), sum(r[1] for r in claude_rows)
    lines.append(f"Claude calls: {calls}, tokens {tin} in / {tout} out")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", nargs="*", default=["gpu_only", "gpu_routes", "claude_first"])
    ap.add_argument("--only", nargs="*", help="task ids")
    ap.add_argument("--labels", nargs="*", default=list(LABELS), help="task groups to run")
    ap.add_argument("--out", type=Path, default=Path.home() / "llm-data/trials")
    a = ap.parse_args(argv)
    run_dir = a.out / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-routing-ab"
    run_dir.mkdir(parents=True)
    escalate.AUDIT_DB = run_dir / "claude-calls.db"   # trial hand-offs: counted here, not against the live cap
    escalate.APPROVALS = "deny"                        # and they never send approval requests to the owner
    usage_guard.CAP_5H = usage_guard.CAP_DAY = 10_000
    tasks = [t for t in TASKS if (not a.only or t.id in a.only) and t.label in a.labels]
    outs: list[Outcome] = []
    with closing(audit.connect()) as acon:
        for task in tasks:
            for arm in a.arms:
                o = run_arm(arm, task, run_dir / "work", acon)  # workspaces + transcripts kept for review
                outs.append(o)
                print(f"{arm:12} {task.id:12} {'RIGHT' if o.correct else 'wrong'}  "
                      f"{'handed to Claude  ' if o.handed_off else ''}{o.seconds:5.0f} s", flush=True)
                with (run_dir / "outcomes.jsonl").open("a") as f:
                    f.write(json.dumps(asdict(o)) + "\n")
    with closing(sqlite3.connect(escalate.AUDIT_DB)) as con:
        usage_guard.init(con)
        rows = con.execute("SELECT input_tokens, output_tokens FROM claude_calls").fetchall()
    text = report(outs, rows)
    (run_dir / "report.md").write_text(text + "\n")
    print("\n" + text + f"\n\nSaved: {run_dir}")


if __name__ == "__main__":
    main()
