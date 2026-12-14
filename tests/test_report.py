"""Report: grid coverage, ranking order, determinism."""

from sim.report import GPU_CONTEXTS, KV_TYPES, SLOTS, build_report, grid, ranked
from sim.hardware import this_pc_cpu, this_pc_gpus
from sim.roofline import Scenario
from sim.quants import quants_for

CAP = Scenario("200 W", 200)


def test_grid_covers_every_combination_within_model_max():
    rows = grid(this_pc_gpus(1), CAP)
    expected = 0
    for key, max_ctx in [("gemma4-26b-a4b", 262144), ("qwen3.5-27b", 262144), ("qwen3.5-35b-a3b", 262144), ("gpt-oss-20b", 131072)]:
        n_ctx = sum(c <= max_ctx for c in GPU_CONTEXTS)
        expected += len(quants_for(key)) * len(KV_TYPES) * n_ctx * len(SLOTS)
    assert len(rows) == expected


def test_ranking_keeps_only_fitting_rows_sorted_by_full_context_speed():
    r = ranked(grid(this_pc_gpus(1), CAP))
    assert r and all(x.fits for x in r)
    assert all(a.tps_full >= b.tps_full for a, b in zip(r, r[1:]))


def test_cpu_budget_changes_fit():
    small = sum(r.fits for r in grid(this_pc_cpu(), CAP))
    large = sum(r.fits for r in grid(this_pc_cpu(8), CAP))
    assert large > small


def test_report_is_deterministic():
    assert build_report(10, 200) == build_report(10, 200)


def test_two_gpus_fit_more_configs_than_one():
    one = sum(r.fits for r in grid(this_pc_gpus(1), CAP))
    two = sum(r.fits for r in grid(this_pc_gpus(2), CAP))
    assert two > one
