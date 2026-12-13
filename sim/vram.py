"""VRAM / RAM fit calculator for llama.cpp-style serving.

total = weights + full-attention KV + sliding-window KV + linear-attention state + overhead

- weights: whole GGUF file (all experts stay resident). Exact file size.
- full-attention KV: every layer that owns a full cache stores K and V for every
  token of every slot: ctx x slots x layers x 2 x kv_heads x head_dim x bytes.
- sliding-window KV: per slot, min(ctx, window + n_ubatch) tokens (ESTIMATE of
  llama.cpp's non-"--swa-full" cache size).
- linear attention (Gated DeltaNet): fixed f32 state per layer per slot.
- overhead: CUDA context + compute buffers + logits buffer (ESTIMATES, see
  sim/assumptions.py).

Bytes per KV element come from ggml's block formats (exact): f16 = 2,
q8_0 = 34 bytes / 32 values, q4_0 = 18 bytes / 32 values.

CLI: python -m sim.vram --model qwen3.5-27b --quant Q4_K_M --kv q8_0 --ctx 65536 --slots 2
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from sim.assumptions import value
from sim.models import ARCHS, Arch
from sim.quants import QuantFile, get

GIB = 2**30
KV_BYTES_PER_ELEM = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
CTX_STEP = 256  # llama.cpp pads context to multiples of 256


def full_kv_bytes_per_token(arch: Arch, kv: str, k_eq_v_shares_cache: bool = False) -> float:
    """Full-attention cache bytes per token (all owning layers, one slot)."""
    kv_tensors = 1 if (arch.full_k_eq_v and k_eq_v_shares_cache) else 2
    return arch.full_layers * kv_tensors * arch.full_kv_heads * arch.full_head_dim * KV_BYTES_PER_ELEM[kv]


def swa_kv_bytes_per_token(arch: Arch, kv: str) -> float:
    return arch.swa_layers * 2 * arch.swa_kv_heads * arch.swa_head_dim * KV_BYTES_PER_ELEM[kv]


def swa_tokens_per_slot(arch: Arch, ctx: int) -> int:
    if not arch.swa_layers:
        return 0
    return min(ctx, arch.swa_window + int(value("n_ubatch")))


def default_overhead_bytes(arch: Arch, device: str) -> float:
    """ESTIMATE: fixed runtime overhead + logits buffer (n_ubatch x vocab x f32)."""
    logits = value("n_ubatch") * arch.vocab * 4
    fixed = value("compute_fixed_gib") + (value("cuda_context_gib") if device == "gpu" else value("cpu_process_gib"))
    return fixed * GIB + logits


def budget_bytes(device: str, budget_gib: float | None = None) -> float:
    if budget_gib is not None:
        return budget_gib * GIB
    if device == "gpu":
        return (value("gpu_vram_total_gib") - value("gpu_reserved_gib")) * GIB
    return value("cpu_ram_budget_gib") * GIB


@dataclass(frozen=True)
class MemBreakdown:
    weights: float
    kv_full: float
    kv_swa: float
    linear_state: float
    overhead: float

    @property
    def cache(self) -> float:
        return self.kv_full + self.kv_swa + self.linear_state

    @property
    def total(self) -> float:
        return self.weights + self.cache + self.overhead


def memory(
    arch: Arch,
    qfile: QuantFile,
    kv: str,
    ctx: int,
    slots: int = 1,
    device: str = "gpu",
    overhead_bytes: float | None = None,
    k_eq_v_shares_cache: bool = False,
) -> MemBreakdown:
    """Memory for `slots` parallel sequences of `ctx` tokens each."""
    if ctx < 1 or slots < 1:
        raise ValueError("ctx and slots must be >= 1")
    return MemBreakdown(
        weights=float(qfile.size_bytes),
        kv_full=ctx * slots * full_kv_bytes_per_token(arch, kv, k_eq_v_shares_cache),
        kv_swa=swa_tokens_per_slot(arch, ctx) * slots * swa_kv_bytes_per_token(arch, kv),
        linear_state=float(arch.linear_layers * arch.linear_state_bytes * slots),
        overhead=default_overhead_bytes(arch, device) if overhead_bytes is None else overhead_bytes,
    )


def max_context(
    arch: Arch,
    qfile: QuantFile,
    kv: str,
    slots: int,
    budget: float,
    device: str = "gpu",
    overhead_bytes: float | None = None,
    k_eq_v_shares_cache: bool = False,
) -> int:
    """Largest per-slot context (multiple of CTX_STEP, <= model max) that fits; 0 if none."""

    def fits(ctx: int) -> bool:
        return memory(arch, qfile, kv, ctx, slots, device, overhead_bytes, k_eq_v_shares_cache).total <= budget

    lo, hi = 0, arch.max_ctx // CTX_STEP  # search in units of CTX_STEP
    if not fits(CTX_STEP):
        return 0
    while lo < hi:  # memory is monotone in ctx, so bisection is exact
        mid = (lo + hi + 1) // 2
        if fits(mid * CTX_STEP):
            lo = mid
        else:
            hi = mid - 1
    return lo * CTX_STEP


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="VRAM/RAM fit for one config")
    ap.add_argument("--model", required=True, choices=sorted(ARCHS))
    ap.add_argument("--quant", required=True)
    ap.add_argument("--kv", default="q8_0", choices=sorted(KV_BYTES_PER_ELEM))
    ap.add_argument("--ctx", type=int, default=32768, help="context per slot")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--device", choices=["gpu", "cpu"], help="default: model's planned target")
    ap.add_argument("--budget-gib", type=float, help="default: 24 GiB minus reserve (gpu) / RAM budget (cpu)")
    ap.add_argument("--overhead-gib", type=float, help="override the estimated runtime overhead")
    a = ap.parse_args(argv)

    arch = ARCHS[a.model]
    q = get(a.model, a.quant)
    device = a.device or arch.target
    ovh = a.overhead_gib * GIB if a.overhead_gib is not None else None
    m = memory(arch, q, a.kv, a.ctx, a.slots, device, ovh)
    budget = budget_bytes(device, a.budget_gib)
    print(f"{arch.name} {q.quant}, KV {a.kv}, ctx {a.ctx} x {a.slots} slot(s), {device}")
    for label, v in [("weights", m.weights), ("KV full-attn", m.kv_full), ("KV sliding", m.kv_swa),
                     ("linear state", m.linear_state), ("overhead (est)", m.overhead), ("TOTAL", m.total)]:
        print(f"  {label:15s} {v / GIB:7.2f} GiB")
    print(f"  budget          {budget / GIB:7.2f} GiB -> {'FITS' if m.total <= budget else 'DOES NOT FIT'}")
    print(f"  max ctx/slot    {max_context(arch, q, a.kv, a.slots, budget, device, ovh)} (model max {arch.max_ctx})")


if __name__ == "__main__":
    main()
