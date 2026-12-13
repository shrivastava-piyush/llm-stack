"""Layer A report: rank model x quant x KV type x context x slots configurations.

Usage: python -m sim.report [--out DIR] [--top N] [--power-cap W]
Prints the ranked tables and writes DIR/layer-a-report.md (default ~/llm-data/sim).

Ranking (GPU): configurations that fit, by predicted per-slot decode speed with
the context FULL (worst case for that config), at the plan's 200 W cap; ties go
to the longer context. All speeds are roofline predictions with ESTIMATED
efficiency until calibrated.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sim.assumptions import ASSUMPTIONS, value
from sim.models import ARCHS, Arch, config_url
from sim.quants import QUANTS, QuantFile, quants_for
from sim.roofline import GPU_SCENARIOS, Scenario, predict
from sim.thermal import all_scenarios, scenario_table
from sim.vram import GIB, budget_bytes, max_context, memory

KV_TYPES = ("f16", "q8_0", "q4_0")
GPU_CONTEXTS = (32768, 65536, 131072, 262144)
CPU_CONTEXTS = (8192, 16384, 32768, 65536, 131072)
SLOTS = (1, 2, 4)
SHORT_FILL = 4096


@dataclass(frozen=True)
class Row:
    arch: Arch
    q: QuantFile
    kv: str
    ctx: int
    slots: int
    total_gib: float
    budget_gib: float
    max_ctx: int
    tps_short: float  # per slot, 4K tokens in context
    tps_full: float  # per slot, context full
    tps_total_short: float  # all slots together, 4K in context

    @property
    def fits(self) -> bool:
        return self.total_gib <= self.budget_gib

    @property
    def note(self) -> str:
        return "q4 KV: trial only" if self.kv == "q4_0" else ""


def evaluate(arch: Arch, q: QuantFile, kv: str, ctx: int, slots: int, scenario: Scenario, budget: float) -> Row:
    m = memory(arch, q, kv, ctx, slots, arch.target)
    short = predict(arch, q, kv, min(SHORT_FILL, ctx), slots, scenario=scenario)
    full = predict(arch, q, kv, ctx, slots, scenario=scenario)
    return Row(arch, q, kv, ctx, slots, m.total / GIB, budget / GIB,
               max_context(arch, q, kv, slots, budget, arch.target),
               short.tps_per_slot, full.tps_per_slot, short.tps_total)


def grid(target: str, scenario: Scenario, budget_gib: float | None = None) -> list[Row]:
    contexts = GPU_CONTEXTS if target == "gpu" else CPU_CONTEXTS
    slots = SLOTS if target == "gpu" else (1,)
    budget = budget_bytes(target, budget_gib)
    return [evaluate(a, q, kv, ctx, s, scenario, budget)
            for a in ARCHS.values() if a.target == target
            for q in quants_for(a.key) for kv in KV_TYPES
            for ctx in contexts if ctx <= a.max_ctx for s in slots]


def ranked(rows: list[Row]) -> list[Row]:
    return sorted((r for r in rows if r.fits), key=lambda r: (-r.tps_full, -r.ctx, -r.slots, r.arch.key, r.q.quant, r.kv))


def _k(n: int) -> str:
    return f"{n // 1024}K" if n else "-"


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def ranked_table(rows: list[Row]) -> list[str]:
    return md_table(
        ["#", "model", "quant", "KV", "ctx/slot", "slots", "GiB", "fits", "tok/s/slot @4K", "tok/s/slot @full", "tok/s total @4K", "max ctx/slot", "note"],
        [[str(i), r.arch.name, r.q.quant, r.kv, _k(r.ctx), str(r.slots), f"{r.total_gib:.1f}/{r.budget_gib:.1f}",
          "yes" if r.fits else "NO", f"{r.tps_short:.0f}", f"{r.tps_full:.0f}", f"{r.tps_total_short:.0f}", _k(r.max_ctx), r.note]
         for i, r in enumerate(rows, 1)])


def max_context_table(rows: list[Row], slots: int) -> list[str]:
    """Max context per model x quant x KV at a given slot count (from any row with that slot count)."""
    seen: dict[tuple, Row] = {}
    for r in rows:
        if r.slots == slots:
            seen.setdefault((r.arch.key, r.q.quant, r.kv), r)
    body = []
    for (_, _, _), r in sorted(seen.items(), key=lambda kv: (-kv[1].max_ctx, kv[0])):
        body.append([r.arch.name, r.q.quant, r.kv, f"{r.q.size_bytes / GIB:.1f}", _k(r.max_ctx), _k(r.arch.max_ctx), r.note])
    return md_table(["model", "quant", "KV", "weights GiB", f"max ctx/slot ({slots} slot{'s' if slots > 1 else ''})", "model max", "note"], body)


def power_table(configs: list[tuple[str, str, str, int, int]]) -> list[str]:
    body = []
    for key, quant, kv, fill, slots in configs:
        a = ARCHS[key]
        q = next(x for x in QUANTS if x.model == key and x.quant == quant)
        cells = [f"{predict(a, q, kv, fill, slots, scenario=s).tps_per_slot:.0f}" for s in GPU_SCENARIOS]
        body.append([f"{a.name} {quant} {kv} @{_k(fill)} x{slots}"] + cells)
    return md_table(["config (tok/s per slot)"] + [s.name for s in GPU_SCENARIOS], body)


def assumptions_table() -> list[str]:
    return md_table(["name", "value", "unit", "source / note"],
                    [[k, f"{v:g}", u, n] for k, (v, u, n) in ASSUMPTIONS.items()])


def sources_table() -> list[str]:
    body = [[a.name, config_url(a.key), next(q.source_url for q in QUANTS if q.model == a.key)] for a in ARCHS.values()]
    return md_table(["model", "config.json (architecture)", "GGUF file sizes"], body)


CALIBRATION_TODO = [
    "GPU bandwidth efficiency: llama-bench tg128 at 3-5 configs (batch 1, short context) -> `roofline.calibrate_efficiency`.",
    "CPU bandwidth efficiency: same on CPU with 8 threads (one CCD may cap reads below 76.8 GB/s).",
    "Power-cap curve and SM-clock lock: tok/s and watts at 420/250/200/150 W and at locked clocks.",
    "Real memory use: llama-server load logs (KV, compute buffers) vs. this model; especially the overhead estimate, "
    "whether the input embedding stays in host RAM, and whether Gemma 4's K=V global layers store one tensor or two.",
    "Sliding-window cache size in llama.cpp (window + ubatch per slot assumed).",
    "MoE expert reads at 2-4 slots (uniform-routing assumption is an upper bound).",
    "Thermal: GPU and room R/C from auditor samples (30 s) and a room sensor -> `thermal.fit_first_order`. "
    "A single room time constant (~35 min placeholder) likely underestimates slow warming through the walls.",
    "Long-context speed: attention cost at 128K-256K (prediction falls with fill; measure at 32K/128K).",
]


def build_report(top: int, cap_w: float) -> tuple[list[str], list[str]]:
    """Return (console lines, markdown lines)."""
    scenario = Scenario(f"{cap_w:g} W cap", cap_w)
    cpu_alt = value("cpu_ram_budget_alt_gib")
    gpu_rows, cpu_rows, cpu_alt_rows = grid("gpu", scenario), grid("cpu", scenario), grid("cpu", scenario, cpu_alt)
    gpu_ranked, cpu_ranked = ranked(gpu_rows), ranked(cpu_rows)
    gpu_fit, gpu_all = len(gpu_ranked), len(gpu_rows)
    power = power_table([
        ("gpt-oss-20b", "MXFP4", "q8_0", 4096, 1),
        ("gemma4-26b-a4b", "UD-Q4_K_XL", "q8_0", 4096, 1),
        ("qwen3.5-35b-a3b", "UD-IQ4_XS", "q8_0", 4096, 1),
        ("qwen3.5-27b", "Q4_K_M", "q8_0", 4096, 1),
        ("gemma4-26b-a4b", "UD-Q4_K_XL", "q8_0", 131072, 1),
    ])
    thermal = scenario_table([r for r in all_scenarios() if r.schedule == "busy 24 h"])

    head = [f"# Layer A simulation report ({date.today().isoformat()})", "",
            f"Speeds: roofline predictions at a {cap_w:g} W cap with ESTIMATED efficiency (not measured yet). "
            "Memory: exact file sizes + config-derived cache + estimated overhead. "
            f"GPU budget {budget_bytes('gpu') / GIB:.1f} GiB, CPU RAM budget {budget_bytes('cpu') / GIB:.1f} GiB.", ""]

    console = head + [f"## GPU: top {top} of {gpu_fit} fitting configs ({gpu_all} evaluated)"] + ranked_table(gpu_ranked[:top]) + [
        "", "## GPU: longest context per model/quant/KV (1 slot)"] + max_context_table(gpu_rows, 1) + [
        "", f"## CPU (8 cores): top {top} fitting configs at {budget_bytes('cpu') / GIB:.0f} GiB RAM"] + ranked_table(cpu_ranked[:top]) + [
        "", f"## CPU: longest context per model/quant/KV at {budget_bytes('cpu') / GIB:.0f} GiB RAM"] + max_context_table(cpu_rows, 1) + [
        "", f"## CPU: longest context at {cpu_alt:.0f} GiB RAM (alternative budget)"] + max_context_table(cpu_alt_rows, 1) + [
        "", "## Power cap / clock lock (GPU)"] + power + [
        "", "## Thermal, busy 24 h (placeholder parameters)"] + thermal

    md = head + [
        "## GPU: all fitting configs, ranked"] + ranked_table(gpu_ranked) + [
        "", "## GPU: configs that do NOT fit"] + ranked_table([r for r in gpu_rows if not r.fits]) + [
        "", "## GPU: longest context (1 slot)"] + max_context_table(gpu_rows, 1) + [
        "", "## GPU: longest context (4 slots)"] + max_context_table(gpu_rows, 4) + [
        "", f"## CPU: all configs at {budget_bytes('cpu') / GIB:.0f} GiB RAM"] + ranked_table(sorted(cpu_rows, key=lambda r: (not r.fits, -r.tps_full))) + [
        "", f"## CPU: longest context at {budget_bytes('cpu') / GIB:.0f} GiB RAM"] + max_context_table(cpu_rows, 1) + [
        "", f"## CPU: all configs at {cpu_alt:.0f} GiB RAM"] + ranked_table(sorted(cpu_alt_rows, key=lambda r: (not r.fits, -r.tps_full))) + [
        "", f"## CPU: longest context at {cpu_alt:.0f} GiB RAM"] + max_context_table(cpu_alt_rows, 1) + [
        "", "## Power cap / clock lock (GPU)"] + power + [
        "", "## Thermal, 24 h scenarios (placeholder parameters)"] + scenario_table(all_scenarios()) + [
        "", "## Needs real measurement to calibrate"] + [f"- {t}" for t in CALIBRATION_TODO] + [
        "", "## Estimated inputs (sim/assumptions.py)"] + assumptions_table() + [
        "", "## Sources (taken from files, not estimated)"] + sources_table()
    return console, md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Layer A ranked report")
    ap.add_argument("--out", type=Path, default=Path.home() / "llm-data/sim")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--power-cap", type=float, default=200.0)
    a = ap.parse_args(argv)
    console, md = build_report(a.top, a.power_cap)
    print("\n".join(console))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "layer-a-report.md"
    path.write_text("\n".join(md) + "\n")
    print(f"\nReport written: {path}")


if __name__ == "__main__":
    main()
