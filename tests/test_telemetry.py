import sys
import time

import pytest

from trials.telemetry import GpuSampler, Sample, energy_wh, parse, summarize


def test_parse_two_gpus():
    s = parse("0, 55, 199.5, 23000\n1, 61, 150.0, 12000\n", 3.0)
    assert s == [Sample(3.0, 0, 55, 199.5, 23000), Sample(3.0, 1, 61, 150.0, 12000)]


def test_energy_trapezoid_summed_over_gpus():
    # GPU 0: 100 W -> 200 W over 36 s = 150 W * 36 s = 1.5 Wh; GPU 1: 100 W for 36 s = 1.0 Wh
    s = [Sample(0, 0, 50, 100, 1), Sample(36, 0, 60, 200, 2), Sample(0, 1, 40, 100, 1), Sample(36, 1, 45, 100, 3)]
    assert energy_wh(s) == pytest.approx(2.5)
    m = summarize(s)
    assert (m.duration_s, m.max_temp_c, m.max_mem_mib) == (36, 60, 3)
    assert m.mean_power_w == pytest.approx(250)
    assert summarize([]) is None


def test_sampler_with_fake_command():
    fake = (sys.executable, "-c", "print('0, 50, 100.0, 1000')")
    with GpuSampler(period_s=0.05, command=fake) as g:
        while len(g.samples) < 3:
            time.sleep(0.01)
    assert g.summary().max_temp_c == 50 and g.summary().mean_power_w == pytest.approx(100)


def test_sampler_survives_missing_binary():
    with GpuSampler(period_s=0.05, command=("/nonexistent-binary",)) as g:
        pass
    assert g.samples == [] and g.summary() is None
