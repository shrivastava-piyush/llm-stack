"""Run the trial task suite against one local model and write a scorecard (plan §9c).

    .venv/bin/python -m trials.runner --agent gpu --name qwen35-iq4xs-200w

Results go to ~/llm-data/trials/<UTC time>-<name>/: results.jsonl, scorecard.json, config.json, scorecard.md.
Tasks run in a fixed order at temperature 0 by default (paired comparisons across configs, §9d).
First drafted by the local Qwen3.5-35B; rewritten by Claude after review (kind, pass bar, base_url bugs).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import statistics
import sys
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import sqlite3

from agent import audit
from agent.backends import Backend, BackendError, default_backends
from trials.stats import wilson_interval
from trials.tasks import Task, load_tasks, score
from trials.telemetry import GpuSampler

PASS_BAR = {"tool_call_valid": 0.95, "answer_correct": 0.80}  # plan §9c, adjustable


@dataclass(frozen=True)
class Result:
    task_id: str
    profile: str
    kind: str  # "tool" or "answer"
    repeat: int
    passed: bool
    tool_call_valid: bool | None
    detail: str
    completion_tokens: int
    latency_s: float
    gen_tps: float | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Rate:
    k: int
    n: int

    @property
    def value(self) -> float:
        return self.k / self.n if self.n else 0.0

    @property
    def ci(self) -> tuple[float, float]:
        return wilson_interval(self.k, self.n)

    def to_dict(self) -> dict:
        return {"k": self.k, "n": self.n, "value": self.value, "ci": list(self.ci)}


def select(tasks: list[Task], patterns: list[str] | None) -> list[Task]:
    """Tasks whose id matches any glob pattern (all tasks if no patterns)."""
    if not patterns:
        return tasks
    return [t for t in tasks if any(fnmatch.fnmatchcase(t.id, p) for p in patterns)]


def kind_of(task: Task) -> str:
    return "tool" if "tool" in task.expect else "answer"


def run_task(task: Task, backend: Backend, repeat: int, temperature: float, max_tokens: int,
             audit_con: sqlite3.Connection | None = None, caller: str = "trial") -> Result:
    """One audited model call for one task, scored. A backend error counts as a failed result."""
    kind = kind_of(task)
    messages = ([{"role": "system", "content": task.system}] if task.system else []) + \
               [{"role": "user", "content": task.prompt}]
    try:
        reply = audit.audited_chat(audit_con, caller, backend, messages, max_tokens=max_tokens,
                                   temperature=temperature, tools=list(task.tools) or None)
    except BackendError as e:
        return Result(task.id, task.profile, kind, repeat, False, False if kind == "tool" else None,
                      f"backend error: {e}", 0, 0.0, None)
    s = score(task, reply)
    return Result(task.id, task.profile, kind, repeat, s.passed, s.tool_call_valid, s.detail,
                  reply.completion_tokens, reply.latency_s, reply.gen_tps)


def run_suite(tasks: list[Task], backend: Backend, repeats: int = 1, temperature: float = 0.0,
              max_tokens: int = 4096, progress: Callable[[Result], None] | None = None,
              audit_con: sqlite3.Connection | None = None, caller: str = "trial") -> list[Result]:
    """Every task once per repeat, in a fixed order."""
    results = []
    for repeat in range(repeats):
        for task in tasks:
            r = run_task(task, backend, repeat, temperature, max_tokens, audit_con, caller)
            results.append(r)
            if progress:
                progress(r)
    return results


def scorecard(results: list[Result]) -> dict:
    tool = [r for r in results if r.kind == "tool"]
    answer = [r for r in results if r.kind == "answer"]
    profiles = sorted({r.profile for r in results})
    tps = [r.gen_tps for r in results if r.gen_tps is not None]
    rates = {
        "tool_call_valid": Rate(sum(bool(r.tool_call_valid) for r in tool), len(tool)),
        "answer_correct": Rate(sum(r.passed for r in answer), len(answer)),
    }
    return {
        "n_results": len(results),
        **rates,
        "overall": Rate(sum(r.passed for r in results), len(results)),
        "by_profile": {p: Rate(sum(r.passed for r in results if r.profile == p),
                               sum(r.profile == p for r in results)) for p in profiles},
        "median_gen_tps": statistics.median(tps) if tps else None,
        "mean_latency_s": statistics.mean(r.latency_s for r in results) if results else 0.0,
        "total_completion_tokens": sum(r.completion_tokens for r in results),
        "failures": [{"task_id": r.task_id, "repeat": r.repeat, "detail": r.detail}
                     for r in results if not r.passed],
        # a bar metric with no tasks of that kind is ignored
        "passes_bar": all(rate.value >= PASS_BAR[name] for name, rate in rates.items() if rate.n),
    }


def card_to_json(card: dict) -> dict:
    out = {k: (v.to_dict() if isinstance(v, Rate) else v) for k, v in card.items()}
    out["by_profile"] = {p: r.to_dict() for p, r in card["by_profile"].items()}
    return out


def render_markdown(card: dict, config: dict) -> str:
    def row(name: str, r: Rate) -> str:
        lo, hi = r.ci
        return f"| {name} | {r.k}/{r.n} | {r.value:.0%} | {lo:.0%} to {hi:.0%} |"

    tps = card["median_gen_tps"]
    lines = [f"# Trial: {config['name']}", "",
             "Config: " + ", ".join(f"{k} {v}" for k, v in config.items() if k != "name"), "",
             "| metric | k/n | rate | 95% CI (Wilson) |", "|---|---|---|---|",
             row("valid tool calls", card["tool_call_valid"]),
             row("known answers correct", card["answer_correct"]),
             row("overall", card["overall"])]
    lines += [row(f"profile: {p}", r) for p, r in card["by_profile"].items()]
    lines += ["", f"Speed: median {tps:.0f} tok/s" if tps else "Speed: n/a",
              f"Mean latency {card['mean_latency_s']:.1f} s, {card['total_completion_tokens']} completion tokens"]
    if g := card.get("gpu"):
        lines.append(f"GPU: max {g['max_temp_c']:.0f} C, mean {g['mean_power_w']:.0f} W, {g['energy_wh']:.1f} Wh "
                     f"({g['wh_per_result']:.2f} Wh per task), max VRAM {g['max_mem_mib'] / 1024:.1f} GiB")
    lines += ["", f"**{'PASS' if card['passes_bar'] else 'FAIL'}** against the bar "
              f"(valid tool calls >= {PASS_BAR['tool_call_valid']:.0%}, answers >= {PASS_BAR['answer_correct']:.0%})"]
    if card["failures"]:
        lines += ["", f"Failures ({len(card['failures'])}, first 20):"]
        lines += [f"- {f['task_id']} (repeat {f['repeat']}): {f['detail']}" for f in card["failures"][:20]]
    return "\n".join(lines) + "\n"


def write_run(results: list[Result], card: dict, config: dict, out_root: Path) -> Path:
    run_dir = out_root / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{config['name']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r.to_dict()) + "\n" for r in results))
    (run_dir / "scorecard.json").write_text(json.dumps(card_to_json(card), indent=2))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "scorecard.md").write_text(render_markdown(card, config))
    return run_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the trial suite against a local model")
    ap.add_argument("--agent", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--tasks", type=Path, default=Path(__file__).parent / "tasks")
    ap.add_argument("--name", required=True, help="config name, e.g. qwen35-iq4xs-200w")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out", type=Path, default=Path.home() / "llm-data/trials")
    ap.add_argument("--only", nargs="*", help="task id globs, e.g. 'tool-*' 'fin-*'")
    a = ap.parse_args(argv)
    backend = default_backends()[a.agent]
    if (h := backend.health()) != "ok":
        sys.exit(f"{a.agent} model is {h} ({backend.base_url})")
    tasks = select(load_tasks(a.tasks), a.only)
    if not tasks:
        sys.exit("no tasks selected")
    config = {"name": a.name, "agent": a.agent, "base_url": backend.base_url, "temperature": a.temperature,
              "repeats": a.repeats, "max_tokens": a.max_tokens, "n_tasks": len(tasks),
              "only": a.only or "all"}
    with closing(audit.connect()) as con, GpuSampler() as gpu:
        results = run_suite(tasks, backend, a.repeats, a.temperature, a.max_tokens,
                            progress=lambda r: print(f"{'PASS' if r.passed else 'FAIL'}  {r.task_id}  {r.detail[:70]}",
                                                     flush=True),
                            audit_con=con, caller=f"trial:{a.name}")
    card = scorecard(results)
    if (g := gpu.summary()) is not None:  # whole-board numbers, including any other load on the GPU
        card["gpu"] = {**g.to_dict(), "wh_per_result": g.energy_wh / len(results) if results else 0.0}
    run_dir = write_run(results, card, config, a.out)
    print("\n" + render_markdown(card, config) + f"\nSaved: {run_dir}")


if __name__ == "__main__":
    main()
