"""Roofline speed model against hand-checked numbers."""

import pytest

from sim.models import ARCHS
from sim.quants import get
from sim.roofline import (STOCK, Hardware, Scenario, calibrate_efficiency, expected_unique_experts,
                          kv_read_bytes_per_seq, predict, weight_split)
from sim.assumptions import bw_factor_for_power_cap

IDEAL = Hardware("ideal 100 GB/s", 100.0, 1.0, 1e6, 1.0)  # huge compute -> always memory-bound


def test_expected_unique_experts_limits():
    assert expected_unique_experts(128, 8, 1) == pytest.approx(8)
    assert expected_unique_experts(32, 4, 2) == pytest.approx(32 * (1 - (28 / 32) ** 2))  # 7.5
    assert expected_unique_experts(256, 8, 10_000) == pytest.approx(256)
    assert expected_unique_experts(0, 0, 4) == 0


def test_dense_model_bytes_equal_file_share_at_batch_1():
    # Qwen3.5-4B is dense with tied embeddings: every stored parameter is read each token
    a, q = ARCHS["qwen3.5-4b"], get("qwen3.5-4b", "Q4_K_M")
    p = predict(a, q, "f16", fill=0, hw=IDEAL)
    state = 2 * 24 * a.linear_state_bytes
    assert p.bytes_per_step == pytest.approx(q.size_bytes + state)
    assert p.tps_per_slot == pytest.approx(100e9 / (q.size_bytes + state))


def test_mxfp4_split_puts_rest_of_file_in_dense_tensors():
    a, q = ARCHS["gpt-oss-20b"], get("gpt-oss-20b", "MXFP4")
    s = weight_split(a, q)
    assert s.expert == 4.25 / 8
    total = a.params_experts_total * s.expert + (a.params_total - a.params_experts_total) * s.dense
    assert total == pytest.approx(q.size_bytes)
    assert 0.9 < s.dense < 1.2  # non-expert tensors ~8-9 bits (q8_0/bf16 mix)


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
    slow = Hardware("slow compute", 1000.0, 1.0, 0.001, 1.0)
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


def test_calibrate_efficiency_recovers_exact_value():
    hw = Hardware("x", 936.0, 0.6, 71, 0.4)
    meas = [(b, 0.55 * 936e9 / b) for b in (2e9, 5e9, 16e9)]
    assert calibrate_efficiency(meas, hw) == pytest.approx(0.55)
