from dataclasses import replace

"""Roofline speed model against hand-checked numbers."""

import pytest

from sim.models import ARCHS
from sim.quants import get
from sim.hardware import Device, Pool
from sim.roofline import (STOCK, Scenario, calibrate, attention_flops, expected_unique_experts,
                          kv_read_bytes_per_seq, predict, weight_read_bytes)
from sim.assumptions import bw_factor_for_power_cap

def dev(bw_gbs: float, tflops: float = 1e6, mem_gib: float = 24.0, name: str = "test") -> Device:
    return Device(name, "gpu", mem_gib, 0.0, 0.0, bw_gbs, 1.0, tflops, 1.0)


IDEAL = Pool((dev(100.0),))  # 100 GB/s, huge compute -> always memory-bound


def test_expected_unique_experts_limits():
    assert expected_unique_experts(128, 8, 1) == pytest.approx(8)
    assert expected_unique_experts(32, 4, 2) == pytest.approx(32 * (1 - (28 / 32) ** 2))  # 7.5
    assert expected_unique_experts(256, 8, 10_000) == pytest.approx(256)
    assert expected_unique_experts(0, 0, 4) == 0


def test_dense_model_reads_whole_file_except_input_embedding():
    # Qwen3.5-27B is dense and untied: all tensors except token_embd are read each token
    a, q = ARCHS["qwen3.5-27b"], get("qwen3.5-27b", "Q4_K_M")
    t = q.tensors
    assert t.experts == 0
    assert weight_read_bytes(a, q, 1) == t.dense + t.output_read
    assert q.size_bytes - (t.dense + t.output_read + t.embed_in) < 12e6  # rest is the header
    p = predict(a, q, "f16", fill=0, pool=IDEAL)
    state = 2 * 48 * a.linear_state_bytes
    assert p.tps_per_slot == pytest.approx(100e9 / (t.dense + t.output_read + state))


def test_moe_reads_top_k_share_of_experts_at_batch_1():
    a, q = ARCHS["gpt-oss-20b"], get("gpt-oss-20b", "MXFP4")
    t = q.tensors
    assert weight_read_bytes(a, q, 1) == pytest.approx(t.dense + t.output_read + t.experts * 4 / 32)
    # all 32 experts at a very large batch
    assert weight_read_bytes(a, q, 10_000) == pytest.approx(t.dense + t.output_read + t.experts)


def test_tied_output_head_reads_token_embedding():
    q = get("qwen3.5-4b", "Q4_K_M")  # tie_word_embeddings = true: no output.weight in file
    assert q.tensors.output_read > 0


def test_kv_read_grows_with_fill_only_for_full_layers():
    a = ARCHS["gpt-oss-20b"]
    # 12 full layers x 2 x 8 heads x 64 x 2 B = 24576 B/token; 12 sliding layers capped at 128 tokens
    assert kv_read_bytes_per_seq(a, "f16", 1000) == 1000 * 24576 + 128 * 24576
    assert kv_read_bytes_per_seq(a, "f16", 100) == 100 * 24576 * 2


def test_batch_raises_total_but_lowers_per_slot_speed():
    a, q = ARCHS["qwen3.5-35b-a3b"], get("qwen3.5-35b-a3b", "MXFP4_MOE")
    one = predict(a, q, "q8_0", 4096, 1, IDEAL)
    four = predict(a, q, "q8_0", 4096, 4, IDEAL)
    assert four.tps_total > one.tps_total
    assert four.tps_per_slot < one.tps_per_slot


def test_compute_bound_when_compute_is_tiny():
    slow = Pool((dev(1000.0, tflops=0.001),))
    p = predict(ARCHS["qwen3.5-4b"], get("qwen3.5-4b", "Q4_K_M"), "f16", 0, 1, slow)
    assert p.bound == "compute"
    assert p.step_s == pytest.approx(2 * ARCHS["qwen3.5-4b"].params_active / 1e9)


def test_power_cap_curve_interpolates_and_scales_speed():
    assert bw_factor_for_power_cap(420) == 1.0
    assert bw_factor_for_power_cap(175) == pytest.approx((0.80 + 0.92) / 2)
    assert bw_factor_for_power_cap(50) == bw_factor_for_power_cap(100)
    a, q = ARCHS["gpt-oss-20b"], get("gpt-oss-20b", "MXFP4")
    base = predict(a, q, "q8_0", 4096, 1, IDEAL, STOCK)
    capped = predict(a, q, "q8_0", 4096, 1, IDEAL, Scenario("cap", 200))
    mem_lock = predict(a, q, "q8_0", 4096, 1, IDEAL, Scenario("mem", None, 0.5))
    sm_lock = predict(a, q, "q8_0", 4096, 1, IDEAL, Scenario("sm", None, 1.0, 0.5))
    assert capped.tps_per_slot == pytest.approx(0.92 * base.tps_per_slot)
    assert mem_lock.tps_per_slot == pytest.approx(0.5 * base.tps_per_slot)
    assert sm_lock.tps_per_slot == pytest.approx(base.tps_per_slot)  # memory-bound: SM clock irrelevant


def test_calibrate_recovers_exact_values():
    """1/tps = b / (0.55 * 936e9) + f / 3e12  ->  (0.55, 3.0)."""
    d = Device("x", "gpu", 24, 0, 0, 936.0, 0.6, 71, 0.4)
    pts = [(b, f) for b, f in ((2e9, 0.0), (5e9, 1e10), (16e9, 4e10), (8e9, 2e11))]
    meas = [(b, f, 1 / (b / (0.55 * 936e9) + f / 3e12)) for b, f in pts]
    eff, attn = calibrate(meas, d)
    assert eff == pytest.approx(0.55) and attn == pytest.approx(3.0)
    eff_capped, _ = calibrate([(b, f, t * 0.9) for b, f, t in meas], d, bw_factor=0.9)
    assert eff_capped == pytest.approx(0.55, rel=1e-6)


def test_calibrate_without_attention_work_is_bandwidth_only():
    d = Device("x", "gpu", 24, 0, 0, 936.0, 0.6, 71, 0.4)
    eff, attn = calibrate([(b, 0.0, 0.5 * 936e9 / b) for b in (2e9, 8e9)], d)
    assert eff == pytest.approx(0.5) and attn == float("inf")


def test_attention_time_is_additive_and_grows_with_fill():
    a, q = ARCHS["gpt-oss-20b"], get("gpt-oss-20b", "MXFP4")
    slow_attn = Pool((replace(dev(100.0), attn_tflops=1.0),))  # same as IDEAL but slow attention
    t0 = predict(a, q, "q8_0", 16384, 1, IDEAL).step_s
    t1 = predict(a, q, "q8_0", 16384, 1, slow_attn).step_s
    assert t1 - t0 == pytest.approx(attention_flops(a, 16384, 1) / 1e12)


def test_n_identical_gpus_layer_split_same_speed_minus_hops():
    a, q = ARCHS["qwen3.5-27b"], get("qwen3.5-27b", "Q4_K_M")
    one = predict(a, q, "q8_0", 4096, 1, Pool((dev(100.0),)))
    three = predict(a, q, "q8_0", 4096, 1, Pool((dev(100.0),) * 3, hop_latency_s=1e-3))
    assert three.step_s == pytest.approx(one.step_s + 2e-3)


def test_mixed_gpus_split_by_memory_and_time_adds_up():
    a, q = ARCHS["gpt-oss-20b"], get("gpt-oss-20b", "MXFP4")
    pool = Pool((dev(100.0, mem_gib=24), dev(50.0, mem_gib=12)))
    assert pool.shares == pytest.approx((2 / 3, 1 / 3))
    p = predict(a, q, "f16", 0, 1, pool)
    assert p.step_s == pytest.approx(p.bytes_per_step * (2 / 3 / 100e9 + 1 / 3 / 50e9))


def test_power_cap_does_not_apply_to_cpu():
    cpu = Pool((Device("cpu", "cpu", 8, 0, 0, 100.0, 1.0, 1e6, 1.0),))
    a, q = ARCHS["qwen3.5-4b"], get("qwen3.5-4b", "Q4_K_M")
    assert predict(a, q, "q8_0", 4096, 1, cpu, Scenario("cap", 150)).step_s == predict(a, q, "q8_0", 4096, 1, cpu).step_s
