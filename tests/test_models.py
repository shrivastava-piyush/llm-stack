"""Derived architecture numbers vs. hand counts and published sizes."""

import pytest

from sim.fetch_configs import compare
from sim.models import ARCHS, CONFIGS, layer_types


def test_layer_pattern_expansion():
    assert layer_types("LLLF", 8) == ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]


@pytest.mark.parametrize("key,full,swa,lin", [
    ("gemma4-26b-a4b", 5, 25, 0),   # layers 5, 11, 17, 23, 29 are full (config layer_types)
    ("qwen3.5-27b", 16, 0, 48),     # every 4th of 64
    ("qwen3.5-35b-a3b", 10, 0, 30),
    ("gpt-oss-20b", 12, 12, 0),     # alternating
    ("qwen3.5-4b", 8, 0, 24),
    ("qwen3.5-9b", 8, 0, 24),
    ("gemma4-e4b", 4, 20, 0),       # 42 layers, last 18 share KV -> 24 own: full at 5, 11, 17, 23
])
def test_cache_owning_layers(key, full, swa, lin):
    a = ARCHS[key]
    assert (a.full_layers, a.swa_layers, a.linear_layers) == (full, swa, lin)


# published sizes: total / active (billions). Text-only counts, so a few % below names that include vision.
@pytest.mark.parametrize("key,total,active", [
    ("gemma4-26b-a4b", 25.2, 3.8),
    ("qwen3.5-27b", 26.9, None),
    ("qwen3.5-35b-a3b", 34.7, 3.0),
    ("gpt-oss-20b", 20.9, 3.6),     # model card: 21B total, 3.6B active
    ("qwen3.5-4b", 4.2, None),
    ("qwen3.5-9b", 9.0, None),
    ("gemma4-e4b", 7.5, None),
])
def test_param_counts(key, total, active):
    a = ARCHS[key]
    assert a.params_total / 1e9 == pytest.approx(total, rel=0.02)
    if active:
        assert a.params_active / 1e9 == pytest.approx(active, rel=0.05)


def test_gdn_state_hand_count():
    # Qwen3.5-27B: 48 value heads x 128 x 128 f32 recurrent + 3 x (2*16*128 + 48*128) f32 conv
    assert ARCHS["qwen3.5-27b"].linear_state_bytes == (48 * 128 * 128 + 3 * (4096 + 6144)) * 4 == 3_268_608


def test_compare_detects_mismatch():
    stored = CONFIGS["qwen3.5-4b"]["config"]
    official = {"text_config": {**{k: v for k, v in stored.items() if k != "layer_pattern"},
                                "layer_types": layer_types("LLLF", 32)}}
    assert compare(stored, official) == []
    official["text_config"]["head_dim"] = 128
    assert compare(stored, official) == ["head_dim: stored 256, official 128"]
