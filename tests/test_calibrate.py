import json
from dataclasses import replace

import pytest

from sim.calibrate import BenchRow, bench_args, fit, is_complete, parse_bench_json, quant_for_file
from sim.hardware import this_pc_gpus
from sim.models import ARCHS
from sim.quants import get
from sim.roofline import predict, with_efficiency

Q = get("gpt-oss-20b", "MXFP4")
Q2 = get("qwen3.5-35b-a3b", "UD-IQ4_XS")


def synthetic(q, depth, tps, kv="q8_0", n_prompt=0, n_gen=128):
    return BenchRow(q.filename, n_prompt, n_gen, depth, kv, 99, tps, 0.5)


def test_parse_bench_json():
    text = json.dumps([{"model_filename": "/x/y/" + Q.filename, "n_prompt": 0, "n_gen": 128,
                        "n_depth": 4096, "type_k": "q8_0", "type_v": "q8_0", "n_gpu_layers": 99,
                        "avg_ts": 150.25, "stddev_ts": 1.5, "other": "ignored"}])
    (r,) = parse_bench_json(text)
    assert r == BenchRow(Q.filename, 0, 128, 4096, "q8_0", 99, 150.25, 1.5)
    assert r.is_decode and r.mean_fill == 4096 + 64


def test_quant_for_file():
    assert quant_for_file("/models/" + Q.filename) is Q
    with pytest.raises(KeyError):
        quant_for_file("nope.gguf")


def test_bench_args():
    args = bench_args("llama-bench", "m.gguf", "q8_0", gpu=True, threads=8, depths=(0, 512))
    s = " ".join(args)
    assert "-p 0" in s and "-d 0,512" in s and "-ctk q8_0 -ctv q8_0" in s and "-ngl 99" in s
    assert "-ngl 0" in " ".join(bench_args("b", "m", "f16", gpu=False, threads=8))
    with pytest.raises(ValueError):
        bench_args("b", "m", "q5_9", gpu=True, threads=8)


def rows_from_truth(eff, bw_factor, pool):
    """Fake measurements produced by the roofline itself at a known efficiency."""
    truth = with_efficiency(pool, eff * bw_factor)
    rows = []
    for q in (Q, Q2):
        for d in (0, 4096, 16384):
            r = synthetic(q, d, 0)
            tps = predict(ARCHS[q.model], q, "q8_0", r.mean_fill, 1, truth).tps_per_slot
            rows.append(replace(r, avg_ts=tps))
    return rows


def test_fit_recovers_known_efficiency():
    pool = this_pc_gpus(1)
    cal = fit(rows_from_truth(0.7, 1.0, pool), pool)
    assert cal.bw_efficiency == pytest.approx(0.7, rel=1e-9)
    assert cal.rms_rel_err == pytest.approx(0, abs=1e-9)
    assert len(cal.points) == 6


def test_fit_divides_out_power_cap():
    pool = this_pc_gpus(1)
    cal = fit(rows_from_truth(0.7, 0.92, pool), pool, bw_factor=0.92)
    assert cal.bw_efficiency == pytest.approx(0.7, rel=1e-9)


def test_fit_ignores_prompt_rows_and_needs_decode():
    pool = this_pc_gpus(1)
    prompt_only = [synthetic(Q, 0, 3000, n_prompt=512, n_gen=0)]
    with pytest.raises(ValueError):
        fit(prompt_only, pool)
    cal = fit(prompt_only + rows_from_truth(0.6, 1.0, pool), pool)
    assert len(cal.points) == 6


def test_is_complete_skips_partial_downloads(tmp_path):
    f = tmp_path / Q.filename
    assert not is_complete(f, Q)
    f.write_bytes(b"x" * 10)
    assert not is_complete(f, Q)
    assert is_complete(f, replace(Q, size_bytes=10))
