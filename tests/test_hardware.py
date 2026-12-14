"""Device pools for 1..n GPUs (layer split) and the CPU."""

import pytest

from sim.hardware import GIB, Device, Pool, cpu_8core, this_pc_gpus


def test_this_pc_one_gpu_matches_assumptions():
    p = this_pc_gpus(1)
    assert p.n == 1 and p.kind == "gpu" and p.name == "1 x RTX 3090"
    assert p.budget_bytes == 23847 * 2**20  # measured free VRAM
    assert p.overhead_bytes == pytest.approx((0.35 + 0.6) * GIB)


def test_only_first_gpu_carries_desktop_reserve():
    p = this_pc_gpus(3)
    assert [d.reserved_gib > 0 for d in p.devices] == [True, False, False]
    assert p.name == "3 x RTX 3090"


def test_pool_rejects_empty_and_mixed():
    with pytest.raises(ValueError):
        Pool(())
    with pytest.raises(ValueError):
        Pool((this_pc_gpus(1).devices[0], cpu_8core()))
    with pytest.raises(ValueError):
        this_pc_gpus(0)


def test_step_time_sums_devices_and_hops():
    d = Device("d", "gpu", 10, 0, 0, 10.0, 1.0, 1e9, 1.0)  # 10 GB/s
    p = Pool((d, d), hop_latency_s=0.5)
    t, bound = p.step_time(20e9, 0)
    assert bound == "memory"
    assert t == pytest.approx(10e9 / 10e9 * 2 + 0.5)
