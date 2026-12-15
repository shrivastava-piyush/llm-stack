"""Read-only tools about this PC: GPU state, CPU/RAM/disk, services, models, job queue.

They run on the host (not in the sandbox) but only fixed, read-only commands and files: no shell,
no arguments from the model reach a command line. n GPUs: one line per GPU.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from agent import jobs
from agent.backends import default_backends
from tools.base import Context, Tool, ToolError

GPU_FIELDS = ("index", "name", "temperature.gpu", "power.draw", "power.limit", "memory.used", "memory.total",
              "utilization.gpu", "clocks.sm", "fan.speed")
UNITS = ("llm-gpu-server", "llm-gpu-worker", "llm-cpu-server", "llm-cpu-worker", "llm-chat-bot")
HWMON = Path("/sys/class/hwmon")


def run(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True).stdout
    except (OSError, subprocess.SubprocessError) as e:
        raise ToolError(f"{cmd[0]} failed: {e}") from e


def format_gpus(csv_text: str) -> str:
    lines = []
    for row in csv_text.strip().splitlines():
        i, name, temp, power, limit, used, total, util, sm, fan = [x.strip() for x in row.split(",")]
        lines.append(f"GPU {i} {name}: {temp} °C, {float(power):.0f} W of {float(limit):.0f} W cap, "
                     f"VRAM {used}/{total} MiB, load {util} %, SM clock {sm} MHz, fan {fan} %")
    return "\n".join(lines) or "no NVIDIA GPU found"


def gpu_status(args: dict, ctx: Context, query: Callable[[list[str]], str] = run) -> str:
    return format_gpus(query(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}",
                              "--format=csv,noheader,nounits"]))


def cpu_temp_c(root: Path = HWMON) -> float | None:
    """AMD k10temp Tctl, or Intel coretemp package; None if neither is there."""
    for d in sorted(root.glob("hwmon*")):
        try:
            if (d / "name").read_text().strip() in ("k10temp", "coretemp"):
                return int((d / "temp1_input").read_text()) / 1000
        except (OSError, ValueError):
            continue
    return None


def meminfo(path: Path = Path("/proc/meminfo")) -> tuple[float, float]:
    """(used GiB, total GiB)."""
    kb = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in path.read_text().splitlines())}
    return (kb["MemTotal"] - kb["MemAvailable"]) / 2**20, kb["MemTotal"] / 2**20


def unit_states(units: tuple[str, ...] = UNITS) -> str:
    try:
        out = subprocess.run(["systemctl", "--user", "is-active", *units], capture_output=True, text=True,
                             timeout=10).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return "services: unknown"
    return "services: " + ", ".join(f"{u.removeprefix('llm-')} {s}" for u, s in zip(units, out))


def system_status(args: dict, ctx: Context) -> str:
    load1, load5, _ = os.getloadavg()
    used, total = meminfo()
    t = cpu_temp_c()
    uptime_h = float(Path("/proc/uptime").read_text().split()[0]) / 3600
    disk = shutil.disk_usage(Path.home())
    lines = [f"CPU: {os.cpu_count()} threads, load {load1:.2f} (1 min) {load5:.2f} (5 min)"
             + (f", {t:.0f} °C" if t is not None else ""),
             f"RAM: {used:.1f} of {total:.1f} GiB used",
             f"disk (home): {disk.free / 2**30:.0f} GiB free of {disk.total / 2**30:.0f} GiB",
             f"uptime: {uptime_h:.1f} h",
             unit_states(),
             "models: " + ", ".join(f"{n} {b.health()}" for n, b in default_backends().items())]
    if jobs.DEFAULT_DB.exists():
        with closing(sqlite3.connect(jobs.DEFAULT_DB)) as con:
            c = jobs.counts(con)
        lines.append("jobs: " + (", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "none"))
    return "\n".join(lines)


def format_ps(text: str, top: int) -> str:
    """`ps -eo rss,pcpu,comm,args --sort=-rss` (no header) -> top lines by memory."""
    lines = []
    for row in text.strip().splitlines()[:top]:
        rss, cpu, comm, *args = row.split(None, 3)
        cmd = (args[0] if args else comm)[:80]
        lines.append(f"{int(rss) / 2**20:6.2f} GiB  {float(cpu):5.1f} % CPU  {cmd}")
    return "\n".join(lines) or "no processes"


def top_processes(args: dict, ctx: Context, query: Callable[[list[str]], str] = run) -> str:
    top = max(1, min(int(args.get("top") or 15), 50))
    return "RAM        CPU        command\n" + format_ps(
        query(["ps", "-eo", "rss=,pcpu=,comm=,args=", "--sort=-rss"]), top)


NO_ARGS = {"type": "object", "properties": {}, "required": []}
SYSTEM_TOOLS = [
    Tool("gpu_status", "Live state of this PC's GPU(s): temperature, power draw and cap, VRAM, load, clock, fan.",
         NO_ARGS, gpu_status),
    Tool("system_status", "Live state of this PC: CPU load and temperature, RAM, disk, uptime, the llm-stack "
         "services, the local models and the job queue.", NO_ARGS, system_status),
    Tool("top_processes", "Read-only: the processes using the most RAM on this PC, with their CPU use.",
         {"type": "object", "properties": {"top": {"type": "integer", "description": "how many (default 15)"}},
          "required": []}, top_processes),
]
