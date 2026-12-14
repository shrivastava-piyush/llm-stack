"""Every ESTIMATED number used by the simulations, in one place.

Numbers here are NOT taken from a config file or a spec sheet unless the note
says "spec". They are placeholders to be replaced by measurements on this PC
(plan §9d: measure -> calibrate -> predict). The report prints this table.

Format: NAME = (value, unit, note). Use `value(NAME)` to read one.
"""

from __future__ import annotations

ASSUMPTIONS: dict[str, tuple[float, str, str]] = {
    # ---- memory accounting (vram.py) ----
    "gpu_vram_total_gib": (24126 / 1024, "GiB", "MEASURED 2026-12-13: CUDA total per RTX 3090 (llama-bench --list-devices: 24126 MiB; nvidia-smi says 24576)"),
    "gpu_reserved_gib": ((24126 - 23847) / 1024, "GiB", "MEASURED 2026-12-13: total - free with the desktop on the GPU (279 MiB); ~0 once on the iGPU"),
    "gpu_hop_latency_us": (20.0, "µs", "estimate: per GPU boundary per decode step with layer split (PCIe copy + sync)"),
    "cuda_context_gib": (0.35, "GiB", "estimate: CUDA context + cuBLAS workspace, per GPU"),
    "gpu_compute_buffer_gib": (0.6, "GiB", "estimate: llama.cpp CUDA compute buffers per GPU (flash attention, ubatch 512)"),
    "cpu_process_gib": (0.2, "GiB", "estimate: llama-server process overhead on CPU"),
    "cpu_compute_buffer_gib": (0.3, "GiB", "estimate: llama.cpp CPU compute buffers"),
    "n_ubatch": (512, "tokens", "llama.cpp default micro-batch; pads the sliding-window cache"),
    "cpu_ram_budget_gib": (5.0, "GiB", "plan §5: ~5 GB RAM budget for the CPU agent"),
    "cpu_ram_budget_alt_gib": (8.0, "GiB", "alternative to compare: ~25 GiB of 30 is free today"),
    # ---- bandwidth / compute (roofline.py) ----
    "gpu_peak_bw_gbs": (936.2, "GB/s", "spec: 19.5 Gbps x 384 bit / 8"),
    "gpu_bw_efficiency": (0.391, "fraction", "FITTED 2026-12-13 with gpu_attn_tflops (sim/calibrate.py): gpt-oss-20b + Qwen3.5-35B-A3B, 200 W, q8 KV, depth 0-16K, rms 6.4%; cap factor 0.92 assumed"),
    "gpu_peak_tflops": (71.0, "TFLOPS", "spec: FP16 tensor with FP32 accumulate, dense"),
    "gpu_compute_efficiency": (0.40, "fraction", "estimate; only matters at large batch"),
    "gpu_attn_tflops": (1.26, "TFLOP/s", "FITTED 2026-12-13 jointly with gpu_bw_efficiency; as run at the 200 W cap (SM 675-900 MHz), not rescaled for other caps"),
    "cpu_peak_bw_gbs": (76.8, "GB/s", "spec: DDR5-4800 x 2 channels x 8 bytes"),
    "cpu_bw_efficiency": (0.586, "fraction", "FITTED 2026-12-13 with cpu_attn_tflops: Qwen3.5-4B Q4_K_M, 8 threads, q8 KV, depth 0-16K, rms 0.5% (3 points, 2 params: weak check)"),
    "cpu_peak_tflops": (2.2, "TFLOPS", "estimate: 8 Zen 5 cores x ~4.3 GHz x 64 FP32 FLOP/cycle (AVX-512)"),
    "cpu_compute_efficiency": (0.30, "fraction", "estimate"),
    "cpu_attn_tflops": (0.11, "TFLOP/s", "FITTED 2026-12-13 jointly with cpu_bw_efficiency (one model only)"),
    # power cap -> fraction of bandwidth still delivered (memory-bound decode). CALIBRATE.
    "bw_factor_at_420w": (1.00, "fraction", "estimate: stock limit"),
    "bw_factor_at_300w": (1.00, "fraction", "estimate: decode draws < 300 W, cap does not bind"),
    "bw_factor_at_250w": (0.97, "fraction", "estimate"),
    "bw_factor_at_200w": (0.92, "fraction", "estimate"),
    "bw_factor_at_150w": (0.80, "fraction", "estimate"),
    "bw_factor_at_100w": (0.55, "fraction", "estimate"),
    # ---- thermal (thermal.py) ----
    "t_house_c": (20.0, "°C", "estimate: central heating setpoint outside the room"),
    "room_ua_closed_w_per_k": (120.0, "W/K", "estimate: small closed room, door closed; gives the plan's +2-3 °C at ~300 W"),
    "room_ua_open_w_per_k": (400.0, "W/K", "estimate: door open; gives the plan's +0.5-1 °C"),
    "room_heat_capacity_j_per_k": (250e3, "J/K", "estimate: air of a small room + furniture/wall surface"),
    "gpu_r_k_per_w": (0.20, "K/W", "estimate: GPU core to room air incl. warm case air (1 case fan)"),
    "gpu_c_j_per_k": (1500.0, "J/K", "estimate: ~1.5 kg cooler"),
    "gpu_uncapped_decode_w": (300.0, "W", "estimate: GPU draw during decode with no cap"),
    "gpu_idle_w": (20.0, "W", "plan §7: model unloaded ~15-20 W"),
    "pc_rest_busy_w": (100.0, "W", "estimate: CPU agent, board, disk, fans while busy"),
    "pc_rest_idle_w": (60.0, "W", "estimate"),
}

POWER_CAP_POINTS_W = (100, 150, 200, 250, 300, 420)


def value(name: str) -> float:
    return ASSUMPTIONS[name][0]


def bw_factor_for_power_cap(cap_w: float) -> float:
    """Piecewise-linear interpolation of the bw_factor_at_*w estimates."""
    pts = [(w, value(f"bw_factor_at_{w}w")) for w in POWER_CAP_POINTS_W]
    if cap_w <= pts[0][0]:
        return pts[0][1]
    for (w0, f0), (w1, f1) in zip(pts, pts[1:]):
        if cap_w <= w1:
            return f0 + (f1 - f0) * (cap_w - w0) / (w1 - w0)
    return pts[-1][1]
