"""Extreme-anomaly alerts for the audit dashboard (owner: "only extreme anomalies").

Evaluated every minute by agent/telemetry.py. Each rule looks at recorded samples, so a duration ("for 3
minutes") comes from data, not from in-memory state, and survives restarts. An alert opens once when its
rule becomes true and is marked resolved when it clears; the chat bot posts both, once.
All thresholds are estimates (tune here).
"""
from __future__ import annotations

import shutil
import sqlite3
import subprocess
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from agent import jobs, usage_guard
from agent.backends import default_backends

GPU_HOT_C = 83.0           # estimate: RTX 3090 starts throttling around here
GPU_HOT_SAMPLES = 3        # consecutive one-minute samples
DOWN_MINUTES = 10
SILENT_MINUTES = 10        # no GPU sample for this long: the sampler itself is broken
RESTARTS_PER_HOUR = 3
DISK_FREE_MIN = 0.05
FAILED_JOBS_PER_HOUR = 5
UNITS = ("llm-gpu-server", "llm-gpu-worker", "llm-cpu-server", "llm-cpu-worker", "llm-chat-bot", "llm-claude-worker",
         "llm-telemetry")

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL, message TEXT NOT NULL,
    started REAL NOT NULL, resolved REAL,
    announced INTEGER NOT NULL DEFAULT 0,            -- 1: start posted, 2: resolution posted too
    detail TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS alerts_open ON alerts(key, resolved);
CREATE TABLE IF NOT EXISTS health_samples (ts REAL NOT NULL, name TEXT NOT NULL, ok INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS unit_samples (ts REAL NOT NULL, unit TEXT NOT NULL, restarts INTEGER NOT NULL);
"""


@dataclass(frozen=True)
class Finding:
    key: str      # stable id, e.g. "gpu_hot:0"
    message: str  # what the owner reads


def init(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    con.commit()


# --- samples the rules need besides gpu_samples ---------------------------------------------------------

def unit_restarts(unit: str) -> int | None:
    try:
        out = subprocess.run(["systemctl", "--user", "show", unit, "-p", "NRestarts", "--value"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return int(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def sample(con: sqlite3.Connection, now: float, health: Callable[[], dict[str, bool]] | None = None,
           restarts: Callable[[str], int | None] = unit_restarts) -> None:
    states = health() if health is not None else {n: b.health() == "ok" for n, b in default_backends().items()}
    con.executemany("INSERT INTO health_samples VALUES (?, ?, ?)", [(now, n, int(ok)) for n, ok in states.items()])
    for unit in UNITS:
        if (n := restarts(unit)) is not None:
            con.execute("INSERT INTO unit_samples VALUES (?, ?, ?)", (now, unit, n))
    con.execute("DELETE FROM health_samples WHERE ts < ?", (now - 7 * 86400,))
    con.execute("DELETE FROM unit_samples WHERE ts < ?", (now - 7 * 86400,))
    con.commit()


# --- rules ----------------------------------------------------------------------------------------------

def gpu_hot(con: sqlite3.Connection, now: float) -> list[Finding]:
    out = []
    for (gpu,) in con.execute("SELECT DISTINCT gpu FROM gpu_samples WHERE ts > ?", (now - 600,)).fetchall():
        temps = [t for (t,) in con.execute("SELECT temp_c FROM gpu_samples WHERE gpu = ? AND ts > ? ORDER BY ts "
                                           "DESC LIMIT ?", (gpu, now - 60 * (GPU_HOT_SAMPLES + 1), GPU_HOT_SAMPLES))]
        if len(temps) == GPU_HOT_SAMPLES and all(t is not None and t >= GPU_HOT_C for t in temps):
            out.append(Finding(f"gpu_hot:{gpu}", f"🌡️ GPU {gpu} is at {max(temps):.0f} °C (≥ {GPU_HOT_C:.0f} °C for "
                                                 f"{GPU_HOT_SAMPLES} min)"))
    return out


def model_down(con: sqlite3.Connection, now: float) -> list[Finding]:
    out = []
    since = now - DOWN_MINUTES * 60
    for name, n, ok in con.execute("SELECT name, COUNT(*), SUM(ok) FROM health_samples WHERE ts > ? GROUP BY name",
                                   (since,)).fetchall():
        if n >= DOWN_MINUTES - 1 and ok == 0:
            out.append(Finding(f"model_down:{name}", f"🔴 The {name.upper()} model has been down for "
                                                     f"{DOWN_MINUTES}+ min"))
    return out


def crash_loop(con: sqlite3.Connection, now: float) -> list[Finding]:
    out = []
    for unit, lo, hi in con.execute("SELECT unit, MIN(restarts), MAX(restarts) FROM unit_samples WHERE ts > ? "
                                    "GROUP BY unit", (now - 3600,)).fetchall():
        if hi - lo >= RESTARTS_PER_HOUR:
            out.append(Finding(f"crash_loop:{unit}", f"🔁 {unit} crashed and restarted {hi - lo} times in the last hour"))
    return out


def disk_low(path: Path = Path.home(), usage=shutil.disk_usage) -> list[Finding]:
    u = usage(path)
    if u.free / u.total < DISK_FREE_MIN:
        return [Finding("disk_low", f"💾 Disk almost full: {u.free / 2**30:.1f} GiB free "
                                    f"({100 * u.free / u.total:.1f} %)")]
    return []


def jobs_failing(jobs_con: sqlite3.Connection, now: float) -> list[Finding]:
    (n,) = jobs_con.execute("SELECT COUNT(*) FROM jobs WHERE status = 'failed' AND updated > ?",
                            (now - 3600,)).fetchone()
    return [Finding("jobs_failing", f"❌ {n} tasks failed in the last hour")] if n >= FAILED_JOBS_PER_HOUR else []


def claude_cap(con: sqlite3.Connection, now: float) -> list[Finding]:
    usage_guard.init(con)
    why = usage_guard.hard_block(con, now=now)  # pacing holds are normal, not anomalies
    return [Finding("claude_cap", f"💳 Claude is blocked: {why}")] if why else []


def sampler_silent(con: sqlite3.Connection, now: float) -> bool:
    """Checked by the chat bot, not the sampler: a broken sampler cannot report itself. Only reads."""
    try:
        (last,) = con.execute("SELECT MAX(ts) FROM gpu_samples").fetchone()
    except sqlite3.OperationalError:  # no table, or locked for good: nothing is being recorded
        return True
    return last is None or now - last > SILENT_MINUTES * 60


# --- alert bookkeeping ----------------------------------------------------------------------------------

def update(con: sqlite3.Connection, findings: list[Finding], now: float) -> None:
    """Open alerts for new findings, resolve open alerts whose finding is gone."""
    active = {f.key: f for f in findings}
    open_keys = {k for (k,) in con.execute("SELECT key FROM alerts WHERE resolved IS NULL")}
    for key, f in active.items():
        if key not in open_keys:
            con.execute("INSERT INTO alerts (key, message, started) VALUES (?, ?, ?)", (key, f.message, now))
    for key in open_keys - active.keys():
        con.execute("UPDATE alerts SET resolved = ? WHERE key = ? AND resolved IS NULL", (now, key))
    con.commit()


def evaluate(con: sqlite3.Connection, now: float | None = None, jobs_db: Path = jobs.DEFAULT_DB) -> None:
    """One minute's check: take samples, run every rule, update alerts."""
    now = time.time() if now is None else now
    init(con)
    sample(con, now)
    findings = gpu_hot(con, now) + model_down(con, now) + crash_loop(con, now) + disk_low() + claude_cap(con, now)
    if jobs_db.exists():
        with closing(sqlite3.connect(jobs_db)) as jcon:  # "with connect()" alone never closes it
            findings += jobs_failing(jcon, now)
    update(con, findings, now)


def to_announce(con: sqlite3.Connection) -> list[tuple[int, str, bool]]:
    """(alert id, text, is_resolution) not yet posted."""
    init(con)
    out = [(i, f"🚨 **Alert:** {m}", False) for i, m in
           con.execute("SELECT id, message FROM alerts WHERE announced = 0 ORDER BY id")]
    out += [(i, f"✅ **Resolved** after {(r - s) / 60:.0f} min: {m}", True) for i, m, s, r in
            con.execute("SELECT id, message, started, resolved FROM alerts WHERE announced = 1 AND resolved IS NOT NULL")]
    return out


def mark_announced(con: sqlite3.Connection, alert_id: int, resolution: bool) -> None:
    con.execute("UPDATE alerts SET announced = ? WHERE id = ?", (2 if resolution else 1, alert_id))
    con.commit()
