"""Calibrate the roofline's bandwidth efficiency from real llama-bench decode runs.

Flow: run llama-bench (batch 1, decode only, a few context depths) on the downloaded GGUF files,
keep the raw JSON in ~/llm-data/sim/bench/, then fit per device kind, by least squares on step time,
the bandwidth efficiency and the decode-attention throughput (sim/roofline.py `calibrate`). The result is printed, not written into assumptions.py:
a person reviews the residuals and updates the estimate by hand.

The GPU runs under whatever power cap is set (200 W on this PC). The fit divides out that cap's
bandwidth factor, which is itself an estimate until runs at several caps exist.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from sim.assumptions import bw_factor_for_power_cap
from sim.hardware import Pool, this_pc_cpu, this_pc_gpus
from sim.models import ARCHS
from sim.quants import QUANTS, QuantFile
from sim.roofline import attention_flops, calibrate, predict, with_efficiency
from sim.vram import KV_BYTES_PER_ELEM

LLAMA_SRC = Path(os.environ.get("LLAMA_SRC", Path.home() / "llm-data/src/llama.cpp"))
MODELS_DIR = Path(os.environ.get("LLM_MODELS", Path.home() / "llm-data/models"))
BENCH_DIR = Path.home() / "llm-data/sim/bench"
DEPTHS = (0, 4096, 16384)
N_GEN = 128


@dataclass(frozen=True)
class BenchRow:
    filename: str
    n_prompt: int
    n_gen: int
    n_depth: int
    type_k: str
    n_gpu_layers: int
    avg_ts: float
    stddev_ts: float

    @property
    def is_decode(self) -> bool:
        return self.n_prompt == 0 and self.n_gen > 0

    @property
    def mean_fill(self) -> int:
        """Average tokens in context while the n_gen tokens are generated."""
        return self.n_depth + self.n_gen // 2


@dataclass(frozen=True)
class Point:
    row: BenchRow
    quant: QuantFile
    bytes_per_token: float
    predicted_tps: float  # with the fitted efficiency

    @property
    def rel_err(self) -> float:
        return self.predicted_tps / self.row.avg_ts - 1


@dataclass(frozen=True)
class Calibration:
    bw_efficiency: float  # at stock clocks (cap factor divided out)
    attn_tflops: float    # decode-attention throughput as run (at the cap in force); inf = no term
    bw_factor: float      # power-cap factor assumed during the runs
    points: tuple[Point, ...]

    @property
    def rms_rel_err(self) -> float:
        return (sum(p.rel_err ** 2 for p in self.points) / len(self.points)) ** 0.5


def parse_bench_json(text: str) -> list[BenchRow]:
    """Rows from `llama-bench -o json` (a JSON array of test results)."""
    return [BenchRow(Path(r["model_filename"]).name, int(r["n_prompt"]), int(r["n_gen"]),
                     int(r.get("n_depth", 0)), r["type_k"], int(r["n_gpu_layers"]),
                     float(r["avg_ts"]), float(r["stddev_ts"]))
            for r in json.loads(text)]


def quant_for_file(filename: str) -> QuantFile:
    for q in QUANTS:
        if q.filename == Path(filename).name:
            return q
    raise KeyError(f"{filename} is not in sim/quants.py")


def is_complete(path: Path, q: QuantFile) -> bool:
    """True if the file exists and has its full size (skips downloads still in progress)."""
    return path.exists() and path.stat().st_size == q.size_bytes


def bench_args(binary: Path, model: Path, kv: str, gpu: bool, threads: int,
               depths: tuple[int, ...] = DEPTHS, n_gen: int = N_GEN, reps: int = 3) -> list[str]:
    if kv not in KV_BYTES_PER_ELEM:
        raise ValueError(kv)
    return [str(binary), "-m", str(model), "-o", "json", "-p", "0", "-n", str(n_gen),
            "-d", ",".join(map(str, depths)), "-ctk", kv, "-ctv", kv, "-fa", "on",
            "-r", str(reps), "-ngl", "99" if gpu else "0", "-t", str(threads)]


def fit(rows: list[BenchRow], pool: Pool, bw_factor: float = 1.0) -> Calibration:
    """Least-squares (bandwidth efficiency, attention throughput) over decode rows run on `pool`."""
    used: list[tuple[BenchRow, QuantFile, float, float]] = []
    for r in rows:
        if not r.is_decode:
            continue
        q = quant_for_file(r.filename)
        arch = ARCHS[q.model]
        p = predict(arch, q, r.type_k, r.mean_fill, 1, pool)
        if p.bound == "memory":
            used.append((r, q, p.bytes_per_step, attention_flops(arch, r.mean_fill, 1)))
    if not used:
        raise ValueError("no memory-bound decode rows to fit")
    eff, attn = calibrate([(b, f, r.avg_ts) for r, _, b, f in used], pool.devices[0], bw_factor)
    tuned = with_efficiency(pool, eff * bw_factor, attn)  # as run: cap folded into the efficiency
    points = tuple(Point(r, q, b, predict(ARCHS[q.model], q, r.type_k, r.mean_fill, 1, tuned).tps_per_slot)
                   for r, q, b, _ in used)
    return Calibration(eff, attn, bw_factor, points)


def run_bench(model: Path, kv: str, gpu: bool) -> list[BenchRow]:
    build = "build-cuda" if gpu else "build-cpu"
    threads = os.cpu_count() or 8
    out = subprocess.run(bench_args(LLAMA_SRC / build / "bin/llama-bench", model, kv, gpu, threads),
                         check=True, capture_output=True, text=True).stdout
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    (BENCH_DIR / f"{model.stem}-{'gpu' if gpu else 'cpu'}-{kv}.json").write_text(out)
    return parse_bench_json(out)


def table(cal: Calibration) -> str:
    lines = [f"{'file':40s} {'KV':5s} {'fill':>6s} {'meas':>7s} {'pred':>7s} {'err':>6s}"]
    for p in cal.points:
        lines.append(f"{p.row.filename:40s} {p.row.type_k:5s} {p.row.mean_fill:6d} "
                     f"{p.row.avg_ts:7.1f} {p.predicted_tps:7.1f} {p.rel_err:+6.1%}")
    lines.append(f"bw efficiency {cal.bw_efficiency:.3f} (stock clocks; cap factor {cal.bw_factor:.2f} "
                 f"divided out), attention {cal.attn_tflops:.2f} TFLOP/s, rms error {cal.rms_rel_err:.1%}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Fit roofline bandwidth efficiency from llama-bench runs")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--kv", default="q8_0", choices=sorted(KV_BYTES_PER_ELEM))
    ap.add_argument("--power-cap", type=float, default=200, help="GPU power cap in W during the runs")
    ap.add_argument("--reuse", action="store_true", help="fit saved JSON in ~/llm-data/sim/bench only")
    a = ap.parse_args(argv)
    gpu = a.device == "gpu"
    pool = this_pc_gpus(1) if gpu else this_pc_cpu()
    rows: list[BenchRow] = []
    if a.reuse:
        for f in sorted(BENCH_DIR.glob(f"*-{a.device}-{a.kv}.json")):
            rows += parse_bench_json(f.read_text())
    else:
        for q in QUANTS:
            path = MODELS_DIR / q.filename
            if is_complete(path, q) and ARCHS[q.model].target == a.device:
                print(f"bench {q.filename} ({a.device}, KV {a.kv}) ...", flush=True)
                rows += run_bench(path, a.kv, gpu)
    print(table(fit(rows, pool, bw_factor_for_power_cap(a.power_cap) if gpu else 1.0)))


if __name__ == "__main__":
    main()
