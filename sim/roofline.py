"""Roofline decode-speed model: tokens/s ~ usable bandwidth / bytes read per token.

One decode step serves `batch` parallel slots (one new token each). It reads
(weight bytes per tensor group are exact, from the GGUF headers):
- dense weights (attention, dense MLP, shared experts, router, output head) once;
- routed experts: for a batch, the EXPECTED number of distinct experts per layer
  under uniform independent routing, E * (1 - (1 - k/E)^B). This is a closed-form
  expectation, not sampling. Real routing is correlated, so this is an upper
  bound on expert reads (ESTIMATE);
- per slot: the KV cache attended so far (full layers: `fill` tokens; sliding
  layers: min(fill, window)) and linear-attention state (read + write).

step time = max(bytes / usable bandwidth, FLOPs / usable compute), per device,
summed over the GPUs of a pool (layer split, see sim/hardware.py) plus hops
usable bandwidth = peak x efficiency x power-cap factor x memory-clock factor
usable compute   = peak x efficiency x SM-clock factor (caps/locks: GPUs only)

Efficiency factors and the power-cap curve are ESTIMATES (sim/assumptions.py)
to calibrate with 3-5 real llama-bench runs (see `calibrate_efficiency`).

CLI: python -m sim.roofline --model gpt-oss-20b --quant MXFP4 --kv q8_0 --fill 4096 [--gpus N]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

from sim.assumptions import bw_factor_for_power_cap
from sim.hardware import Device, Pool, default_pool, this_pc_cpu, this_pc_gpus
from sim.models import ARCHS, Arch
from sim.quants import QuantFile, get
from sim.vram import KV_BYTES_PER_ELEM, full_kv_bytes_per_token, swa_kv_bytes_per_token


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
    """Weight bytes read per decode step, from the file's exact tensor-group sizes."""
    t = q.tensors
    experts = 0.0
    if arch.n_experts:
        share = expected_unique_experts(arch.n_experts, arch.top_k, batch) / arch.n_experts
        experts = t.experts * share
    return t.dense + t.output_read + experts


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
            pool: Pool | None = None, scenario: Scenario = STOCK,
            k_eq_v_shares_cache: bool = False) -> Prediction:
    """Decode-step prediction on a pool of devices (1..n GPUs, layer split; or the CPU)."""
    if kv not in KV_BYTES_PER_ELEM:
        raise ValueError(kv)
    pool = pool or default_pool(arch.target)
    nbytes = weight_read_bytes(arch, q, batch) + batch * kv_read_bytes_per_seq(arch, kv, fill, k_eq_v_shares_cache)
    nflops = flops_per_step(arch, fill, batch)
    gpu = pool.kind == "gpu"  # power caps and clock locks apply to GPUs only
    step, bound = pool.step_time(nbytes, nflops, scenario.bw_factor if gpu else 1.0,
                                 scenario.sm_clock_factor if gpu else 1.0)
    return Prediction(nbytes, nflops, step, bound, batch)


def calibrate_efficiency(measurements: list[tuple[float, float]], device: Device) -> float:
    """Least-squares bandwidth efficiency of one device from (bytes_per_token, measured tokens/s).

    Model: tps = eff * peak / bytes  ->  eff = sum(x*y) / sum(x*x) with x = peak/bytes, y = tps.
    Use memory-bound runs on that device alone (batch 1, short context).
    """
    if not measurements:
        raise ValueError("need at least one measurement")
    xs = [device.peak_bw_gbs * 1e9 / b for b, _ in measurements]
    ys = [t for _, t in measurements]
    return sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)


def with_efficiency(pool: Pool, bw_efficiency: float) -> Pool:
    return replace(pool, devices=tuple(replace(d, bw_efficiency=bw_efficiency) for d in pool.devices))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Roofline decode speed for one config")
    ap.add_argument("--model", required=True, choices=sorted(ARCHS))
    ap.add_argument("--quant", required=True)
    ap.add_argument("--kv", default="q8_0", choices=sorted(KV_BYTES_PER_ELEM))
    ap.add_argument("--fill", type=int, default=4096, help="tokens already in context")
    ap.add_argument("--batch", type=int, default=1, help="parallel slots decoding together")
    ap.add_argument("--bw-eff", type=float, help="override bandwidth efficiency")
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs (layer split)")
    a = ap.parse_args(argv)
    arch, q = ARCHS[a.model], get(a.model, a.quant)
    pool = this_pc_gpus(a.gpus) if arch.target == "gpu" else this_pc_cpu()
    if a.bw_eff is not None:
        pool = with_efficiency(pool, a.bw_eff)
    scenarios = GPU_SCENARIOS if pool.kind == "gpu" else (STOCK,)
    print(f"{arch.name} {q.quant}, KV {a.kv}, fill {a.fill}, batch {a.batch}, {pool.name} "
          f"(bw eff {pool.devices[0].bw_efficiency:.2f} est)")
    for sc in scenarios:
        p = predict(arch, q, a.kv, a.fill, a.batch, pool, sc)
        print(f"  {sc.name:28s} {p.tps_per_slot:7.1f} tok/s/slot {p.tps_total:7.1f} total  "
              f"({p.bytes_per_step / 1e9:.2f} GB/step, {p.bound}-bound)")


if __name__ == "__main__":
    main()
