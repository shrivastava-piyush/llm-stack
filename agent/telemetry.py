"""GPU health sampler for the audit dashboard (drafted by the local Qwen3.5-35B, reviewed by Claude).

Every interval: a fixed read-only nvidia-smi query per GPU (temperature, power, load, VRAM) stored in
audit.db (gpu_samples), then the extreme-anomaly rules (agent/anomalies.py). Old samples are pruned daily.
Run: .venv/bin/python -m agent.telemetry   (service: deploy/systemd-user/llm-telemetry.service)
"""
from __future__ import annotations

import argparse
import logging
import signal
import sqlite3
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event

from agent import anomalies

SCHEMA = """
CREATE TABLE IF NOT EXISTS gpu_samples (
    ts REAL NOT NULL,
    gpu INTEGER NOT NULL,
    temp_c REAL,
    power_w REAL,
    util_pct REAL,
    mem_used_mib REAL
);
CREATE INDEX IF NOT EXISTS gpu_samples_ts ON gpu_samples(ts);
"""

QUERY = [
    "nvidia-smi",
    "--query-gpu=index,temperature.gpu,power.draw,utilization.gpu,memory.used",
    "--format=csv,noheader,nounits"
]

logger = logging.getLogger(__name__)
MAX_BAD_ROUNDS = 5  # in a row: then exit, so systemd starts a clean process


def to_float(val: str) -> float | None:
    try:
        return float(val)
    except (ValueError, TypeError):
        return None  # e.g. "[N/A]"


def parse(csv_text: str) -> list[tuple[int, float | None, float | None, float | None, float | None]]:
    """Parse nvidia-smi CSV output into a list of tuples."""
    rows: list[tuple[int, float | None, float | None, float | None, float | None]] = []
    for line in csv_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        rows.append((
            idx,
            to_float(parts[1]),
            to_float(parts[2]),
            to_float(parts[3]),
            to_float(parts[4])
        ))
    return rows


def read_gpus(run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> list[tuple]:
    """Run nvidia-smi and parse the output."""
    try:
        result = run(QUERY, capture_output=True, text=True, timeout=10, check=True)
        return parse(result.stdout)
    except (OSError, subprocess.SubprocessError):
        return []


def init(con: sqlite3.Connection) -> None:
    """Initialize the database schema."""
    con.executescript(SCHEMA)
    con.commit()


def record(con: sqlite3.Connection, rows: list[tuple], now: float) -> int:
    """Insert sample rows into the database."""
    if not rows:
        return 0
    sql = "INSERT INTO gpu_samples (ts, gpu, temp_c, power_w, util_pct, mem_used_mib) VALUES (?, ?, ?, ?, ?, ?)"
    data = [(now, *row) for row in rows]
    cur = con.cursor()
    cur.executemany(sql, data)
    con.commit()
    return cur.rowcount


def prune(con: sqlite3.Connection, now: float, keep_days: float = 400) -> int:
    """Delete samples older than keep_days."""
    cutoff = now - (keep_days * 86400)
    cur = con.cursor()
    cur.execute("DELETE FROM gpu_samples WHERE ts < ?", (cutoff,))
    con.commit()
    return cur.rowcount


def main() -> None:
    """Main entry point for the telemetry agent."""
    parser = argparse.ArgumentParser(description="GPU Telemetry Agent")
    parser.add_argument("--db", type=Path, default=Path.home() / "llm-data" / "audit.db")
    parser.add_argument("--interval", type=float, default=60.0)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    stop_event = Event()

    def signal_handler(signum, frame):
        logger.info("Received termination signal, stopping...")
        stop_event.set()

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    db_path = args.db
    db_path.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(db_path))
    init(con)

    last_prune_time = time.time()
    bad_rounds = 0
    day_seconds = 86400

    logger.info(f"Starting telemetry agent. DB: {db_path}, Interval: {args.interval}s")

    try:
        while not stop_event.is_set():
            start = time.time()
            rows = read_gpus()
            now = time.time()
            inserted = record(con, rows, now)
            ok = inserted > 0
            try:
                anomalies.evaluate(con, now)
            except Exception:  # noqa: BLE001 - a broken rule must not stop the sampling
                con.rollback()  # an open transaction would lock audit.db for every other service
                logger.exception("anomaly check failed")
                ok = False
            bad_rounds = 0 if ok else bad_rounds + 1
            if bad_rounds >= MAX_BAD_ROUNDS:
                raise SystemExit(f"{bad_rounds} rounds in a row failed: restarting")

            if now - last_prune_time > day_seconds:
                pruned = prune(con, now)
                logger.info(f"Pruned {pruned} old samples.")
                last_prune_time = now

            elapsed = time.time() - start
            sleep_time = max(0, args.interval - elapsed)
            stop_event.wait(timeout=sleep_time)
    finally:
        con.close()
        logger.info("Telemetry agent stopped.")


if __name__ == "__main__":
    main()
