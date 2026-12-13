"""Roofline decode-speed model: tokens/s ~ usable bandwidth / bytes read per token.

One decode step serves `batch` parallel slots (one new token each). It reads:
- dense weights (attention, dense MLP, shared experts, router, output head) once;
- routed experts: for a batch, the EXPECTED number of distinct experts per layer
  under uniform independent routing, E * (1 - (1 - k/E)^B). This is a closed-form
  expectation, not sampling. Real routing is correlated, so this is an upper
  bound on expert reads (ESTIMATE);
- per slot: the KV cache attended so far (full layers: `fill` tokens; sliding
  layers: min(fill, window)) and linear-attention state (read + write).

step time = max(bytes / usable bandwidth, FLOPs / usable compute)
usable bandwidth = peak x efficiency x power-cap factor x memory-clock factor
usable compute   = peak x efficiency x SM-clock factor

Efficiency factors and the power-cap curve are ESTIMATES (sim/assumptions.py)
to calibrate with 3-5 real llama-bench runs (see `calibrate_efficiency`).

CLI: python -m sim.roofline --model gpt-oss-20b --quant MXFP4 --kv q8_0 --fill 4096
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

from sim.assumptions import bw_factor_for_power_cap, value
from sim.models import ARCHS, Arch
from sim.quants import QuantFile, get
from sim.vram import KV_BYTES_PER_ELEM, full_kv_bytes_per_token, swa_kv_bytes_per_token


@dataclass(frozen=True)
class Hardware:
    name: str
    peak_bw_gbs: float
    bw_efficiency: float
    peak_tflops: float
    compute_efficiency: float


def gpu_3090() -> Hardware:
    return Hardware("RTX 3090", value("gpu_peak_bw_gbs"), value("gpu_bw_efficiency"),
                    value("gpu_peak_tflops"), value("gpu_compute_efficiency"))


def cpu_8core() -> Hardware:
    return Hardware("8-core DDR5-4800", value("cpu_peak_bw_gbs"), value("cpu_bw_efficiency"),
                    value("cpu_peak_tflops"), value("cpu_compute_efficiency"))


@dataclass(frozen=True)
class Scenario:
    """Power cap and/or clock locks, as multipliers on bandwidth and compute."""

    name: str
    power_cap_w: float | None = None  # None = no cap applied
    mem_clock_factor: float = 1.0  # locked memory clock / stock memory clock
    sm_clock_factor: float = 1.0  # locked graphics clock / stock boost clock

    @property
    def bw_factor(self) -> float:
        cap = 1.0 if self.power_cap_w is None else bw_factor_for_power_cap(self.power_cap_w)
        return cap * self.mem_clock_factor


STOCK = Scenario("stock")
GPU_SCENARIOS = (
    Scenario("420 W (stock limit)", 420),
    Scenario("250 W cap", 250),
    Scenario("200 W cap (plan default)", 200),
    Scenario("150 W cap (room mode)", 150),
    Scenario("SM clock lock 1400 MHz", None, 1.0, 1400 / 2100),
    Scenario("200 W + SM lock 1400 MHz", 200, 1.0, 1400 / 2100),
)


@dataclass(frozen=True)
class WeightSplit:
    """Bytes per parameter for dense and expert tensors of one GGUF file."""

    dense: float
    expert: float


def weight_split(arch: Arch, q: QuantFile) -> WeightSplit:
    if q.expert_bpw is not None and arch.n_experts:
        expert = q.expert_bpw / 8
        rest_params = arch.params_total - arch.params_experts_total
        dense = (q.size_bytes - arch.params_experts_total * expert) / rest_params
        if dense <= 0:
            raise ValueError(f"{q.quant}: file too small for {q.expert_bpw} bpw experts")
        return WeightSplit(dense, expert)
    uniform = q.size_bytes / arch.params_total  # ESTIMATE: uniform bits/weight
    return WeightSplit(uniform, uniform)


def expected_unique_experts(n_experts: int, top_k: int, batch: int) -> float:
    if n_experts == 0:
        return 0.0
    return n_experts * (1 - (1 - top_k / n_experts) ** batch)


def kv_read_bytes_per_seq(arch: Arch, kv: str, fill: int, k_eq_v_shares_cache: bool = False) -> float:
    swa_tokens = min(fill, arch.swa_window) if arch.swa_layers else 0
    return (fill * full_kv_bytes_per_token(arch, kv, k_eq_v_shares_cache)
            + swa_tokens * swa_kv_bytes_per_token(arch, kv)
            + 2 * arch.linear_layers * arch.linear_state_bytes)


def weight_read_bytes(arch: Arch, q: QuantFile, batch: int) -> float:
    s = weight_split(arch, q)
    dense = (arch.params_dense + arch.params_output) * s.dense
    experts = arch.moe_layers * expected_unique_experts(arch.n_experts, arch.top_k, batch) * arch.params_expert_each * s.expert
    return dense + experts


def flops_per_step(arch: Arch, fill: int, batch: int) -> float:
    """2 FLOPs per active weight + attention (QK^T and AV: 4 x heads x head_dim per attended token)."""
    swa_tokens = min(fill, arch.swa_window) if arch.swa_layers else 0
    attn = 4 * arch.n_heads * (arch.full_layers * arch.full_head_dim * fill + arch.swa_layers * arch.swa_head_dim * swa_tokens)
    return batch * (2 * arch.params_active + attn)


@dataclass(frozen=True)
class Prediction:
    bytes_per_step: float
    flops_per_step: float
    step_s: float
    bound: str  # "memory" or "compute"
    batch: int

    @property
    def tps_per_slot(self) -> float:
        return 1 / self.step_s

    @property
    def tps_total(self) -> float:
        return self.batch / self.step_s


def predict(arch: Arch, q: QuantFile, kv: str, fill: int, batch: int = 1,
            hw: Hardware | None = None, scenario: Scenario = STOCK,
            k_eq_v_shares_cache: bool = False) -> Prediction:
    if kv not in KV_BYTES_PER_ELEM:
        raise ValueError(kv)
    hw = hw or (gpu_3090() if arch.target == "gpu" else cpu_8core())
    nbytes = weight_read_bytes(arch, q, batch) + batch * kv_read_bytes_per_seq(arch, kv, fill, k_eq_v_shares_cache)
    nflops = flops_per_step(arch, fill, batch)
    t_mem = nbytes / (hw.peak_bw_gbs * 1e9 * hw.bw_efficiency * scenario.bw_factor)
    t_cmp = nflops / (hw.peak_tflops * 1e12 * hw.compute_efficiency * scenario.sm_clock_factor)
    return Prediction(nbytes, nflops, max(t_mem, t_cmp), "memory" if t_mem >= t_cmp else "compute", batch)


def calibrate_efficiency(measurements: list[tuple[float, float]], hw: Hardware) -> float:
    """Least-squares bandwidth efficiency from (bytes_per_token, measured tokens/s) pairs.

    Model: tps = eff * peak / bytes  ->  eff = sum(x*y) / sum(x*x) with x = peak/bytes, y = tps.
    Use memory-bound runs only (batch 1, short context).
    """
    if not measurements:
        raise ValueError("need at least one measurement")
    xs = [hw.peak_bw_gbs * 1e9 / b for b, _ in measurements]
    ys = [t for _, t in measurements]
    return sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)


def with_efficiency(hw: Hardware, bw_efficiency: float) -> Hardware:
    return replace(hw, bw_efficiency=bw_efficiency)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Roofline decode speed for one config")
    ap.add_argument("--model", required=True, choices=sorted(ARCHS))
    ap.add_argument("--quant", required=True)
    ap.add_argument("--kv", default="q8_0", choices=sorted(KV_BYTES_PER_ELEM))
    ap.add_argument("--fill", type=int, default=4096, help="tokens already in context")
    ap.add_argument("--batch", type=int, default=1, help="parallel slots decoding together")
    ap.add_argument("--bw-eff", type=float, help="override bandwidth efficiency")
    a = ap.parse_args(argv)
    arch, q = ARCHS[a.model], get(a.model, a.quant)
    hw = gpu_3090() if arch.target == "gpu" else cpu_8core()
    if a.bw_eff is not None:
        hw = with_efficiency(hw, a.bw_eff)
    scenarios = GPU_SCENARIOS if arch.target == "gpu" else (STOCK,)
    print(f"{arch.name} {q.quant}, KV {a.kv}, fill {a.fill}, batch {a.batch}, {hw.name} (bw eff {hw.bw_efficiency:.2f} est)")
    for sc in scenarios:
        p = predict(arch, q, a.kv, a.fill, a.batch, hw, sc)
        print(f"  {sc.name:28s} {p.tps_per_slot:7.1f} tok/s/slot {p.tps_total:7.1f} total  "
              f"({p.bytes_per_step / 1e9:.2f} GB/step, {p.bound}-bound)")


if __name__ == "__main__":
    main()
