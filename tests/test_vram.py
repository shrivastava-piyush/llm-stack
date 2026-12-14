"""VRAM/RAM calculator against hand-checked numbers."""

import pytest

from sim.models import ARCHS
from sim.hardware import this_pc_gpus
from sim.quants import get
from sim.vram import (GIB, KV_BYTES_PER_ELEM, full_kv_bytes_per_token, max_context, memory,
                      swa_kv_bytes_per_token)


def test_kv_element_sizes_match_ggml_blocks():
    assert KV_BYTES_PER_ELEM == {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}


@pytest.mark.parametrize("key,kv,expected", [
    ("gpt-oss-20b", "f16", 12 * 2 * 8 * 64 * 2),        # 24 576 B/token (plan: "~25 KB/token")
    ("gemma4-26b-a4b", "f16", 5 * 2 * 2 * 512 * 2),     # 20 480
    ("qwen3.5-27b", "f16", 16 * 2 * 4 * 256 * 2),       # 65 536
    ("qwen3.5-27b", "q8_0", 16 * 2 * 4 * 256 * 34 / 32),  # 34 816
    ("qwen3.5-35b-a3b", "q4_0", 10 * 2 * 2 * 256 * 18 / 32),
    ("gemma4-e4b", "f16", 4 * 2 * 2 * 512 * 2),
])
def test_full_kv_per_token(key, kv, expected):
    assert full_kv_bytes_per_token(ARCHS[key], kv) == expected


def test_k_eq_v_option_halves_gemma_global_cache():
    a = ARCHS["gemma4-26b-a4b"]
    assert full_kv_bytes_per_token(a, "f16", k_eq_v_shares_cache=True) == 10240
    # gpt-oss has no K=V sharing; option has no effect
    assert full_kv_bytes_per_token(ARCHS["gpt-oss-20b"], "f16", True) == 24576


def test_gemma_26b_full_context_kv_is_5_gib():
    a, q = ARCHS["gemma4-26b-a4b"], get("gemma4-26b-a4b", "UD-Q4_K_XL")
    m = memory(a, q, "f16", 262144, 1, overhead_bytes=0)
    assert m.kv_full == 5 * GIB                          # plan §5: "KV ~5 GiB at full 262K"
    assert m.kv_swa == (1024 + 512) * 25 * 2 * 8 * 256 * 2  # window + ubatch tokens, 300 MiB
    assert m.weights == 17010980576
    assert m.total == m.weights + m.kv_full + m.kv_swa


def test_swa_cache_is_capped_by_context():
    a, q = ARCHS["gpt-oss-20b"], get("gpt-oss-20b", "MXFP4")
    small = memory(a, q, "f16", 100, 1, overhead_bytes=0)
    assert small.kv_swa == 100 * swa_kv_bytes_per_token(a, "f16")
    big = memory(a, q, "f16", 100_000, 3, overhead_bytes=0)
    assert big.kv_swa == 3 * (128 + 512) * swa_kv_bytes_per_token(a, "f16")


def test_qwen_9b_32k_q8_kv():
    # plan §5: "9B KV ~1.1 GB at 32K" (f16): 32768 x 32 KiB = 1 GiB
    a, q = ARCHS["qwen3.5-9b"], get("qwen3.5-9b", "Q4_K_M")
    m = memory(a, q, "f16", 32768, 1, overhead_bytes=0)
    assert m.kv_full == GIB
    assert m.linear_state == 24 * a.linear_state_bytes


def test_slots_scale_cache_not_weights():
    a, q = ARCHS["qwen3.5-27b"], get("qwen3.5-27b", "Q4_K_M")
    one = memory(a, q, "q8_0", 8192, 1, overhead_bytes=0)
    four = memory(a, q, "q8_0", 8192, 4, overhead_bytes=0)
    assert four.weights == one.weights
    assert four.cache == pytest.approx(4 * one.cache)


def test_max_context_is_exact_at_boundary():
    a, q = ARCHS["qwen3.5-27b"], get("qwen3.5-27b", "Q4_K_M")
    budget = memory(a, q, "q8_0", 40960, 2, overhead_bytes=GIB).total
    assert max_context(a, q, "q8_0", 2, budget, overhead_bytes=GIB) == 40960
    assert max_context(a, q, "q8_0", 2, budget - 1, overhead_bytes=GIB) == 40960 - 256


def test_max_context_capped_at_model_max_and_zero_when_weights_too_big():
    a = ARCHS["gpt-oss-20b"]
    assert max_context(a, get("gpt-oss-20b", "MXFP4"), "f16", 1, 24 * GIB) == 131072
    q8 = get("qwen3.5-27b", "Q8_0")  # 26.6 GiB file
    assert max_context(ARCHS["qwen3.5-27b"], q8, "q4_0", 1, 24 * GIB) == 0


def test_n_gpus_add_budget_and_per_gpu_overhead():
    one, two = this_pc_gpus(1), this_pc_gpus(2)
    assert two.budget_bytes == one.budget_bytes + 24126 * 2**20  # second GPU has no desktop reserve
    assert two.overhead_bytes == 2 * one.overhead_bytes
    a, q = ARCHS["qwen3.5-27b"], get("qwen3.5-27b", "Q8_0")   # 26.6 GiB: needs two GPUs
    assert max_context(a, q, "q8_0", 1, pool=one) == 0
    assert max_context(a, q, "q8_0", 1, pool=two) > 0
    assert memory(a, q, "q8_0", 4096, 1, two).overhead == two.overhead_bytes
