"""End-to-end test finance job (plan step 4): made-up prices -> agent job with tools -> checked answer.

The prices are invented (a fixed list, no randomness). The expected numbers are computed here with
the standard library, independently of anything the agent does.
Run (needs the GPU worker service): .venv/bin/python -m trials.finance_demo
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import statistics
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

from agent import jobs
from agent.cli import submit_job

# 25 month-end closes (made up) = 24 monthly returns = 2 years
CLOSES = [100.0, 103.0, 101.5, 106.0, 104.0, 109.5, 112.0, 107.0, 98.0, 101.0, 105.5, 111.0, 115.0,
          113.0, 118.5, 121.0, 116.0, 119.5, 124.0, 127.5, 122.0, 126.0, 131.0, 129.5, 134.0]
TOLERANCE_PCT = 0.05  # answers are asked to 2 decimals; allow rounding either way

TASK = ("prices.csv holds month-end closing prices of a made-up fund (columns: month, close). "
        "Using the python tool, compute: (1) CAGR over the whole period in percent, using the number of "
        "monthly returns / 12 as the years; (2) maximum drawdown in percent (largest peak-to-trough fall of "
        "the close, as a positive number); (3) annualised volatility in percent: sample standard deviation "
        "(ddof=1) of the simple monthly returns times sqrt(12). Reply with only a JSON object: "
        '{"cagr_pct": x, "max_drawdown_pct": y, "ann_vol_pct": z}, each rounded to 2 decimals.')


def expected(closes: list[float] = CLOSES) -> dict[str, float]:
    years = (len(closes) - 1) / 12
    cagr = (closes[-1] / closes[0]) ** (1 / years) - 1
    peak, mdd = closes[0], 0.0
    for c in closes:
        peak = max(peak, c)
        mdd = max(mdd, 1 - c / peak)
    rets = [b / a - 1 for a, b in zip(closes, closes[1:])]
    vol = statistics.stdev(rets) * math.sqrt(12)
    return {"cagr_pct": 100 * cagr, "max_drawdown_pct": 100 * mdd, "ann_vol_pct": 100 * vol}


def write_csv(path: Path) -> Path:
    months = [f"{2024 + m // 12}-{m % 12 + 1:02d}" for m in range(-1, len(CLOSES) - 1)]  # 2023-12 ...
    path.write_text("month,close\n" + "".join(f"{m},{c}\n" for m, c in zip(months, CLOSES)))
    return path


def check(answer: str) -> dict[str, tuple[float | None, float, bool]]:
    """key -> (got, want, ok). Reads the last {...} in the answer."""
    found = re.findall(r"\{[^{}]*\}", answer)
    try:
        got = json.loads(found[-1]) if found else {}
    except json.JSONDecodeError:
        got = {}
    out = {}
    for k, want in expected().items():
        g = got.get(k)
        ok = isinstance(g, (int, float)) and abs(g - want) <= TOLERANCE_PCT
        out[k] = (g if isinstance(g, (int, float)) else None, want, ok)
    return out


def main() -> None:
    with closing(sqlite3.connect(jobs.DEFAULT_DB)) as con, tempfile.TemporaryDirectory() as tmp:
        jobs.init(con)
        jid, agent, _ = submit_job(con, TASK, "gpu", files=(write_csv(Path(tmp) / "prices.csv"),))
        print(f"job {jid} queued on the {agent} agent; waiting for the worker...", flush=True)
        deadline = time.time() + 900
        while (job := jobs.get(con, jid)).status in ("queued", "running") and time.time() < deadline:
            time.sleep(3)
    print(f"status: {job.status}, workspace: {jobs.workspace(jid)}")
    if job.status != "done":
        sys.exit(f"failed: {job.error}")
    print(f"answer: {job.result}")
    results = check(job.result)
    for k, (got, want, ok) in results.items():
        print(f"  {'ok ' if ok else 'BAD'} {k}: got {got}, want {want:.2f}")
    sys.exit(0 if all(ok for *_, ok in results.values()) else 1)


if __name__ == "__main__":
    main()
