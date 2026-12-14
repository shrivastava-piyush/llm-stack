"""Hardware: devices and the pools a model is spread over. Built for n consumer GPUs.

A Pool is the set of devices one model is loaded on. For GPUs this follows
llama.cpp's default layer split (`--split-mode layer`): each GPU holds a
contiguous block of layers, sized in proportion to its free memory, and a
decode step runs through the GPUs one after another. Hence:
  memory budget   = sum over devices
  runtime overhead = sum over devices (each GPU has its own context and buffers)
  step time        = sum over devices of (its share of bytes / its bandwidth)
                     + one hop per GPU boundary
With identical GPUs, single-sequence decode speed does not rise with n (it
falls slightly by the hops); what n adds is memory, so bigger models or more
context. Row/tensor split (GPUs working in parallel) is not modelled yet.

This PC today: `this_pc_gpus(1)` = one RTX 3090. Numbers come from
sim/assumptions.py (spec values and marked estimates).
"""

from __future__ import annotations

import math

from dataclasses import dataclass

from sim.assumptions import value

GIB = 2**30


@dataclass(frozen=True)
class Device:
    name: str
    kind: str  # "gpu" or "cpu"
    memory_gib: float  # VRAM (gpu) or RAM budget (cpu)
    reserved_gib: float  # not available to models (desktop, driver)
    overhead_gib: float  # runtime overhead on this device (ESTIMATE)
    peak_bw_gbs: float
    bw_efficiency: float
    peak_tflops: float
    compute_efficiency: float
    # Effective decode-attention throughput (TFLOP/s). Decode attention kernels are latency-bound,
    # so their time ADDS to the memory time instead of hiding under it. inf = no extra time.
    attn_tflops: float = math.inf

    @property
    def usable_bytes(self) -> float:
        return (self.memory_gib - self.reserved_gib) * GIB


@dataclass(frozen=True)
class Pool:
    devices: tuple[Device, ...]
    hop_latency_s: float = 0.0  # per device boundary per decode step

    def __post_init__(self) -> None:
        if not self.devices:
            raise ValueError("a pool needs at least one device")
        if len({d.kind for d in self.devices}) != 1:
            raise ValueError("a pool mixes GPU and CPU devices")

    @property
    def kind(self) -> str:
        return self.devices[0].kind

    @property
    def n(self) -> int:
        return len(self.devices)

    @property
    def name(self) -> str:
        names = [d.name for d in self.devices]
        return f"{self.n} x {names[0]}" if len(set(names)) == 1 else " + ".join(names)

    @property
    def budget_bytes(self) -> float:
        return sum(d.usable_bytes for d in self.devices)

    @property
    def overhead_bytes(self) -> float:
        return sum(d.overhead_gib for d in self.devices) * GIB

    @property
    def shares(self) -> tuple[float, ...]:
        """Fraction of the model on each device (proportional to usable memory, like llama.cpp)."""
        total = self.budget_bytes
        return tuple(d.usable_bytes / total for d in self.devices)

    def step_time(self, nbytes: float, nflops: float, bw_factor: float = 1.0,
                  compute_factor: float = 1.0, attn_flops: float = 0.0) -> tuple[float, str]:
        """Seconds for one decode step, and whether memory or compute bounds it.

        Per device: max(memory time, matmul compute time) + attention time (additive).
        """
        t_mem = t_cmp = t = 0.0
        for d, share in zip(self.devices, self.shares):
            m = share * nbytes / (d.peak_bw_gbs * 1e9 * d.bw_efficiency * bw_factor)
            c = share * nflops / (d.peak_tflops * 1e12 * d.compute_efficiency * compute_factor)
            a = share * attn_flops / (d.attn_tflops * 1e12 * compute_factor)
            t += max(m, c) + a
            t_mem += m
            t_cmp += c
        t += (self.n - 1) * self.hop_latency_s
        return t, ("memory" if t_mem >= t_cmp else "compute")


def rtx3090(reserved_gib: float | None = None) -> Device:
    return Device(
        "RTX 3090", "gpu", value("gpu_vram_total_gib"),
        value("gpu_reserved_gib") if reserved_gib is None else reserved_gib,
        value("cuda_context_gib") + value("gpu_compute_buffer_gib"),
        value("gpu_peak_bw_gbs"), value("gpu_bw_efficiency"),
        value("gpu_peak_tflops"), value("gpu_compute_efficiency"), value("gpu_attn_tflops"))


def cpu_8core(ram_budget_gib: float | None = None) -> Device:
    return Device(
        "8-core DDR5-4800", "cpu",
        value("cpu_ram_budget_gib") if ram_budget_gib is None else ram_budget_gib, 0.0,
        value("cpu_process_gib") + value("cpu_compute_buffer_gib"),
        value("cpu_peak_bw_gbs"), value("cpu_bw_efficiency"),
        value("cpu_peak_tflops"), value("cpu_compute_efficiency"), value("cpu_attn_tflops"))


def this_pc_gpus(n: int = 1) -> Pool:
    """n identical RTX 3090s; only the first drives the display (desktop reserve)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    devices = (rtx3090(),) + tuple(rtx3090(reserved_gib=0.0) for _ in range(n - 1))
    return Pool(devices, value("gpu_hop_latency_us") * 1e-6)


def this_pc_cpu(ram_budget_gib: float | None = None) -> Pool:
    return Pool((cpu_8core(ram_budget_gib),))


def default_pool(kind: str) -> Pool:
    return this_pc_gpus(1) if kind == "gpu" else this_pc_cpu()
