"""GPU telemetry during a trial run: read-only nvidia-smi samples -> temperature, power, energy, VRAM.

Energy is the trapezoid integral of the sampled board power (Wh). n GPUs: one sample row per GPU;
power and energy are summed over GPUs, temperature and memory are the per-GPU maximum.
"""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

QUERY = "index,temperature.gpu,power.draw,memory.used"


@dataclass(frozen=True)
class Sample:
    t_s: float
    gpu: int
    temp_c: float
    power_w: float
    mem_mib: float


@dataclass(frozen=True)
class Summary:
    duration_s: float
    max_temp_c: float
    mean_power_w: float  # summed over GPUs
    energy_wh: float     # summed over GPUs
    max_mem_mib: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def parse(csv_text: str, t_s: float) -> list[Sample]:
    """Rows of `nvidia-smi --query-gpu=QUERY --format=csv,noheader,nounits`."""
    out = []
    for line in csv_text.strip().splitlines():
        idx, temp, power, mem = (x.strip() for x in line.split(","))
        out.append(Sample(t_s, int(idx), float(temp), float(power), float(mem)))
    return out


def energy_wh(samples: list[Sample]) -> float:
    """Trapezoid integral of power over time, per GPU, summed."""
    total = 0.0
    for g in {s.gpu for s in samples}:
        pts = [s for s in samples if s.gpu == g]
        total += sum((b.t_s - a.t_s) * (a.power_w + b.power_w) / 2 for a, b in zip(pts, pts[1:]))
    return total / 3600


def summarize(samples: list[Sample]) -> Summary | None:
    if not samples:
        return None
    t0, t1 = min(s.t_s for s in samples), max(s.t_s for s in samples)
    e = energy_wh(samples)
    return Summary(t1 - t0, max(s.temp_c for s in samples), e * 3600 / (t1 - t0) if t1 > t0 else 0.0,
                   e, max(s.mem_mib for s in samples))


class GpuSampler:
    """Context manager: samples every `period_s` in a background thread until exit."""

    def __init__(self, period_s: float = 1.0, command: tuple[str, ...] | None = None):
        self.period_s = period_s
        self.command = command or ("nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits")
        self.samples: list[Sample] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            try:
                out = subprocess.run(self.command, capture_output=True, text=True, timeout=10, check=True).stdout
                self.samples += parse(out, time.monotonic() - t0)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass  # no GPU or a bad read: skip this sample
            self._stop.wait(self.period_s)

    def __enter__(self) -> GpuSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(15)

    def summary(self) -> Summary | None:
        return summarize(self.samples)
