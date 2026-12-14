"""Soak test (plan §9c): continuous load on one model for a fixed time -> no crashes, no slowdown.

Every call sends the same fixed prompt at temperature 0, so calls are comparable over time.
Pass bar (no sampling, plain counts and medians):
- zero failed calls
- the server process did not restart (systemd NRestarts and MainPID unchanged)
- median generation tok/s in the last window is at least (1 - MAX_SLOWDOWN) x the first window
- max GPU temperature <= MAX_TEMP_C (plan §12)
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from agent import audit
from agent.backends import Backend, BackendError, default_backends
from trials.telemetry import GpuSampler

MAX_SLOWDOWN = 0.10   # estimate: allowed drop in median tok/s, first vs last window
MAX_TEMP_C = 72.0     # plan §12: GPU <= ~72 °C under sustained load at 200 W
WINDOW_S = 600.0      # first / last 10 minutes are compared
PROMPT = ("Explain, in about 300 words, how a household budget differs from a business cash-flow "
          "statement. Use plain prose, no lists.")
UNITS = {"gpu": "llm-gpu-server.service", "cpu": "llm-cpu-server.service"}


@dataclass(frozen=True)
class Call:
    t_s: float          # start time, seconds since the soak began
    worker: int
    ok: bool
    gen_tps: float
    latency_s: float
    completion_tokens: int
    error: str = ""


def unit_state(unit: str) -> dict[str, str]:
    """Read-only `systemctl --user show` for restart counting; empty if systemd is unavailable."""
    try:
        out = subprocess.run(["systemctl", "--user", "show", unit, "-p", "NRestarts,MainPID,ActiveState"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)


def run_soak(backend: Backend, duration_s: float, workers: int = 1, max_tokens: int = 512,
             audit_db: Path | None = None, caller: str = "soak", clock=time.monotonic,
             progress=None) -> list[Call]:
    """Each worker sends PROMPT back to back until `duration_s` has passed (a call in flight finishes).

    With `audit_db`, every call is logged there; each worker opens its own SQLite connection.
    """
    calls: list[Call] = []
    lock = threading.Lock()
    t0 = clock()

    def loop(w: int) -> None:
        if audit_db is None:
            calls_from(w, None)
        else:
            with closing(audit.connect(audit_db)) as con:
                calls_from(w, con)

    def calls_from(w: int, con) -> None:
        while (start := clock() - t0) < duration_s:
            try:
                r = audit.audited_chat(con, caller, backend, [{"role": "user", "content": PROMPT}],
                                       max_tokens=max_tokens, temperature=0.0)
                c = Call(start, w, not r.empty, r.gen_tps, r.latency_s, r.completion_tokens,
                         "empty reply" if r.empty else "")
            except BackendError as e:
                c = Call(start, w, False, 0.0, clock() - t0 - start, 0, str(e)[:200])
                time.sleep(1.0)  # a dead server would otherwise be hammered
            with lock:
                calls.append(c)
            if progress:
                progress(c)

    threads = [threading.Thread(target=loop, args=(w,), daemon=True) for w in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(calls, key=lambda c: c.t_s)


def analyze(calls: list[Call], duration_s: float, window_s: float = WINDOW_S) -> dict:
    """Error count and first-vs-last-window median tok/s of successful calls."""
    ok = [c for c in calls if c.ok]
    window_s = min(window_s, duration_s / 2)
    first = [c.gen_tps for c in ok if c.t_s < window_s]
    last = [c.gen_tps for c in ok if c.t_s >= duration_s - window_s]
    m_first = statistics.median(first) if first else 0.0
    m_last = statistics.median(last) if last else 0.0
    return {"calls": len(calls), "failed": len(calls) - len(ok),
            "errors": sorted({c.error for c in calls if not c.ok})[:10],
            "window_s": window_s, "n_first": len(first), "n_last": len(last),
            "median_tps_first": m_first, "median_tps_last": m_last,
            "slowdown": 1 - m_last / m_first if m_first > 0 else 1.0,
            "min_tps": min((c.gen_tps for c in ok), default=0.0),
            "max_tps": max((c.gen_tps for c in ok), default=0.0)}


def verdict(stats: dict, before: dict, after: dict, max_temp_c: float | None) -> list[str]:
    """Reasons the soak failed; empty list = pass."""
    reasons = []
    if stats["calls"] == 0:
        reasons.append("no calls completed")
    if stats["failed"]:
        reasons.append(f"{stats['failed']} failed calls")
    if stats["n_first"] == 0 or stats["n_last"] == 0:
        reasons.append("a comparison window has no successful calls")
    elif stats["slowdown"] > MAX_SLOWDOWN:
        reasons.append(f"slowdown {stats['slowdown']:.1%} > {MAX_SLOWDOWN:.0%}")
    if before and after:
        if before.get("NRestarts") != after.get("NRestarts") or before.get("MainPID") != after.get("MainPID"):
            reasons.append(f"server restarted ({before} -> {after})")
        if after.get("ActiveState") != "active":
            reasons.append(f"server is {after.get('ActiveState')}")
    if max_temp_c is not None and max_temp_c > MAX_TEMP_C:
        reasons.append(f"GPU reached {max_temp_c:.0f} °C > {MAX_TEMP_C:.0f} °C")
    return reasons


def render(stats: dict, gpu: dict | None, reasons: list[str], config: dict) -> str:
    lines = [f"# Soak {config['name']}: {'PASS' if not reasons else 'FAIL'}", "",
             f"- {config['duration_s'] / 60:.0f} min, {config['workers']} worker(s), {config['agent']} model",
             f"- calls: {stats['calls']}, failed: {stats['failed']}",
             f"- median tok/s: first {stats['window_s'] / 60:.1f} min {stats['median_tps_first']:.1f} "
             f"(n={stats['n_first']}), last {stats['median_tps_last']:.1f} (n={stats['n_last']}), "
             f"slowdown {stats['slowdown']:.1%}",
             f"- tok/s range: {stats['min_tps']:.1f}–{stats['max_tps']:.1f}"]
    if gpu:
        lines.append(f"- GPU: max {gpu['max_temp_c']:.0f} °C, mean {gpu['mean_power_w']:.0f} W, "
                     f"{gpu['energy_wh']:.0f} Wh, max VRAM {gpu['max_mem_mib']:.0f} MiB")
    lines += [f"- fail: {r}" for r in reasons]
    if stats["errors"]:
        lines += ["", "Errors:"] + [f"- {e}" for e in stats["errors"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Soak test: continuous load, check for crashes and slowdown")
    ap.add_argument("--agent", choices=tuple(UNITS), default="gpu")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=1, help="parallel calls (1 leaves a slot for chat)")
    ap.add_argument("--max-tokens", type=int, default=3072,
                    help="must exceed the server reasoning budget (2048) plus the answer")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path.home() / "llm-data/trials")
    a = ap.parse_args(argv)
    backend = default_backends()[a.agent]
    if (h := backend.health()) != "ok":
        sys.exit(f"{a.agent} model is {h} ({backend.base_url})")
    duration_s = a.minutes * 60
    config = {"name": a.name, "agent": a.agent, "duration_s": duration_s, "workers": a.workers,
              "max_tokens": a.max_tokens, "prompt": PROMPT}
    before = unit_state(UNITS[a.agent])
    def show(c: Call) -> None:
        print(f"{c.t_s / 60:6.1f} min  w{c.worker}  {'ok ' if c.ok else 'ERR'}  "
              f"{c.gen_tps:6.1f} tok/s  {c.latency_s:5.1f} s  {c.error}", flush=True)

    with GpuSampler(period_s=5.0) as sampler:
        calls = run_soak(backend, duration_s, a.workers, a.max_tokens, audit_db=audit.DEFAULT_DB,
                         caller=f"soak:{a.name}", progress=show)
    after = unit_state(UNITS[a.agent])
    g = sampler.summary()
    gpu = g.to_dict() if g else None
    stats = analyze(calls, duration_s)
    reasons = verdict(stats, before, after, gpu["max_temp_c"] if gpu else None)
    run_dir = a.out / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-soak-{a.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "calls.jsonl").write_text("".join(json.dumps(asdict(c)) + "\n" for c in calls))
    (run_dir / "soak.json").write_text(json.dumps({"config": config, "stats": stats, "gpu": gpu,
                                                   "server_before": before, "server_after": after,
                                                   "pass": not reasons, "reasons": reasons}, indent=2))
    report = render(stats, gpu, reasons, config)
    (run_dir / "soak.md").write_text(report)
    print("\n" + report + f"\nSaved: {run_dir}")
    sys.exit(0 if not reasons else 1)


if __name__ == "__main__":
    main()
