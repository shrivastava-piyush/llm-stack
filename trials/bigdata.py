"""Big data without Spark: what the job sandbox can and cannot do on this PC (owner request, 2026-12-15).

Each case is a real workload run in the real sandbox (tools/sandbox.py) under the chat and batch profiles,
on data made by formula (deterministic, no random numbers; owner rule). Recorded per run: exit code (137 =
over the memory limit, None = timeout), wall time, the container's peak memory (cgroup memory.peak) and the
peak size of temp files spilled to disk.

Run: .venv/bin/python -m trials.bigdata [--rows-m 100] [--only case,...]   (data in ~/llm-data/bench-bigdata)
"""
from __future__ import annotations

import argparse
import csv
import shutil
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from tools.base import Context
from tools.sandbox import BATCH, CHAT, SPILL, Profile, run_code

ROOT = Path.home() / "llm-data/bench-bigdata"
PEAK = "\nprint('PEAK', open('/sys/fs/cgroup/memory.peak').read().strip())\n"

# events: id, user (U distinct, spread by a multiplicative hash), amount, day, category, hot (half the rows key 0)
EVENTS = """SELECT i AS id, (i * 2654435761) % {users} AS user, (i * 7919 % 100000) / 100.0 AS amount,
 DATE '2020-01-01' + CAST(i % 1826 AS INTEGER) AS day, 'cat' || (i % 50) AS category,
 CASE WHEN i % 2 = 0 THEN 0 ELSE i % 1000000 END AS hot FROM range({rows}) t(i)"""
MAKE = """import duckdb
con = duckdb.connect()
con.execute('''COPY ({events}) TO "events.parquet" (FORMAT parquet)''')
con.execute("COPY (SELECT i AS user, 'name' || i AS name, i % 7 AS tier FROM range({users}) t(i)) TO 'users.parquet' (FORMAT parquet)")
con.execute("COPY (SELECT * FROM 'events.parquet' WHERE id < {csv_rows}) TO 'events_small.csv' (HEADER)")
print('made')"""
SQL = "import duckdb\ncon = duckdb.connect()\nprint(con.execute(\"\"\"{q}\"\"\").fetchall()[:3])"

CASES = {  # name: (what it shows, code)
    "pandas_csv": ("pandas reads a 10M-row CSV fully into memory",
                   "import pandas as pd\nd = pd.read_csv('events_small.csv')\nprint(d.groupby('user').amount.sum().nlargest(3))"),
    "duckdb_csv": ("same question in DuckDB, straight on the CSV",
                   SQL.format(q="SELECT user, sum(amount) s FROM 'events_small.csv' GROUP BY user ORDER BY s DESC LIMIT 3")),
    "pandas_parquet": ("pandas loads 3 columns of the big table",
                       "import pandas as pd\nd = pd.read_parquet('events.parquet', columns=['user', 'amount', 'day'])\nprint(len(d))"),
    "groupby_highcard": ("group by a key with tens of millions of distinct values",
                         SQL.format(q="SELECT count(*), max(s) FROM (SELECT user, sum(amount) s FROM 'events.parquet' GROUP BY user)")),
    "distinct_exact": ("exact distinct count", SQL.format(q="SELECT count(DISTINCT user) FROM 'events.parquet'")),
    "distinct_approx": ("approximate distinct count (HyperLogLog)",
                        SQL.format(q="SELECT approx_count_distinct(user) FROM 'events.parquet'")),
    "sort_full": ("sort the whole table and write it out",
                  "import duckdb\nduckdb.connect().execute(\"COPY (SELECT * FROM 'events.parquet' ORDER BY amount, id) TO 'sorted.parquet' (FORMAT parquet)\")\nprint('ok')"),
    "join": ("join every event to its user",
             SQL.format(q="SELECT u.tier, sum(e.amount) FROM 'events.parquet' e JOIN 'users.parquet' u USING (user) GROUP BY 1 ORDER BY 1")),
    "join_skew": ("join on a hot key (half the rows share one key) to a table with 20 rows per key: 10x output",
                  SQL.format(q="SELECT count(*), sum(e.amount) FROM 'events.parquet' e JOIN (SELECT i % 1000000 AS hot FROM range(20000000) t(i)) h USING (hot) WHERE e.hot = 0")),
    "window": ("rank each user's events by day (window over all rows)",
               SQL.format(q="SELECT count(*) FROM (SELECT row_number() OVER (PARTITION BY user ORDER BY day, id) r FROM 'events.parquet') WHERE r = 1")),
    "polars_streaming": ("Polars lazy scan, streaming engine, group by user",
                         "import polars as pl\nr = pl.scan_parquet('events.parquet').group_by('user').agg(pl.col('amount').sum()).select(pl.len()).collect(engine='streaming')\nprint(r)"),
}


@dataclass
class Result:
    case: str
    profile: str
    exit: int | None
    seconds: float
    peak_mib: float | None
    spill_mib: float
    note: str


def spill_bytes(ws: Path) -> int:
    total = 0
    for folder in (ws / ".tmp", ws / SPILL):
        for p in folder.rglob("*") if folder.exists() else ():
            try:
                total += p.stat().st_size if p.is_file() else 0
            except OSError:
                pass
    return total


def run(case: str, ws: Path, profile: Profile) -> Result:
    peak_spill, done = [0], threading.Event()

    def watch():
        while not done.wait(0.5):
            peak_spill[0] = max(peak_spill[0], spill_bytes(ws))
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    start = time.monotonic()
    r = run_code(CASES[case][1] + PEAK, Context(ws), profile=profile)
    seconds = time.monotonic() - start
    done.set()
    t.join()
    peak = next((int(line.split()[1]) / 2**20 for line in r.output.splitlines() if line.startswith("PEAK ")), None)
    lines = [x for x in r.output.splitlines() if x.strip() and not x.startswith("PEAK ")]
    note = "timeout" if r.exit_code is None else "out of memory" if r.exit_code == 137 else (lines[-1][:90] if lines else "")
    for f in ("sorted.parquet",):
        (ws / f).unlink(missing_ok=True)
    return Result(case, profile.name, r.exit_code, round(seconds, 1), peak and round(peak), round(peak_spill[0] / 2**20),
                  note)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-m", type=int, default=100, help="rows of the big table, millions")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    ws = ROOT / f"{a.rows_m}m"
    ws.mkdir(parents=True, exist_ok=True)
    rows, users = a.rows_m * 10**6, a.rows_m * 10**6 // 2
    if not (ws / "events.parquet").exists():
        t = time.monotonic()
        made = run_code(MAKE.format(events=EVENTS.format(rows=rows, users=users), users=users, csv_rows=10**7),
                        Context(ws), profile=replace(BATCH, timeout_s=3 * 3600))
        print(f"data made in {time.monotonic() - t:.0f} s: {made.output.strip()[-300:]}", flush=True)
        if made.exit_code != 0:
            raise SystemExit("could not make the data")
    sizes = {p.name: round(p.stat().st_size / 2**20) for p in ws.iterdir() if p.is_file()}
    print("files (MiB):", sizes, flush=True)
    out = ROOT / f"results-{a.rows_m}m.csv"
    with out.open("a", newline="") as f:
        w = csv.writer(f)
        for case in (a.only.split(",") if a.only else CASES):
            for profile in (CHAT, replace(BATCH, timeout_s=1800)):
                r = run(case, ws, profile)
                w.writerow([time.strftime("%F %T"), a.rows_m, *vars(r).values()])
                f.flush()
                print(r, flush=True)
    if shutil.disk_usage(ROOT).free < 100 * 2**30:
        print("warning: under 100 GiB free disk")


if __name__ == "__main__":
    main()
