"""RC thermal model: closed-form checks and exact parameter recovery."""

import math

import pytest

from sim.thermal import (ThermalParams, fit_first_order, fit_from_csv, run_scenario, simulate,
                         step_first_order)


def test_step_reaches_63_percent_after_one_time_constant():
    # R = 0.2 K/W, C = 1500 J/K -> tau = 300 s; 200 W -> +40 K at steady state
    t = step_first_order(20.0, 20.0, 200.0, 0.2, 1500.0, 300.0)
    assert t == pytest.approx(20 + 40 * (1 - math.exp(-1)))


def test_steady_state_is_ambient_plus_p_times_r():
    t = step_first_order(20.0, 20.0, 200.0, 0.2, 1500.0, 1e9)
    assert t == pytest.approx(60.0)


def test_simulation_is_deterministic_and_reaches_steady_state():
    p = ThermalParams(gpu_r=0.2, gpu_c=1500, room_ua=120, room_c=250e3, t_house=20)
    run = lambda: simulate(p, lambda t: 200.0, lambda t: 100.0, 48 * 3600, dt=30)
    a, b = run(), run()
    assert a == b
    room_ss = 20 + 300 / 120          # 22.5 °C
    assert a[-1].t_room == pytest.approx(room_ss, abs=1e-6)
    assert a[-1].t_gpu == pytest.approx(room_ss + 200 * 0.2, abs=1e-6)


def _synthetic(params, dt=30.0):
    # power steps make the data informative: idle 20 W, 250 W, 150 W
    gpu = lambda t: 20.0 if t < 1800 else (250.0 if t < 7200 else 150.0)
    rest = lambda t: 60.0 if t < 1800 else 100.0
    return simulate(params, gpu, rest, 4 * 3600, dt), dt


def test_fit_recovers_gpu_and_room_parameters_exactly():
    true = ThermalParams(gpu_r=0.17, gpu_c=1800, room_ua=150, room_c=300e3, t_house=19.5)
    s, dt = _synthetic(true)
    gpu = fit_first_order([x.t_gpu for x in s], [x.p_gpu for x in s], [x.t_room for x in s], dt)
    assert gpu.r == pytest.approx(0.17, rel=1e-9)
    assert gpu.c == pytest.approx(1800, rel=1e-9)
    assert gpu.rmse < 1e-9
    room = fit_first_order([x.t_room for x in s], [x.p_total for x in s], [19.5] * len(s), dt)
    assert 1 / room.r == pytest.approx(150, rel=1e-9)
    assert room.c == pytest.approx(300e3, rel=1e-9)


def test_fit_from_csv(tmp_path):
    true = ThermalParams(gpu_r=0.2, gpu_c=1500, room_ua=120, room_c=250e3, t_house=20)
    s, _ = _synthetic(true)
    f = tmp_path / "samples.csv"
    f.write_text("t_s,p_gpu_w,t_gpu_c,t_room_c,p_total_w,t_house_c\n" + "".join(
        f"{x.t_s},{x.p_gpu},{x.t_gpu!r},{x.t_room!r},{x.p_total},20\n" for x in s))
    gpu, room = fit_from_csv(str(f))
    assert gpu.r == pytest.approx(0.2, rel=1e-6)
    assert 1 / room.r == pytest.approx(120, rel=1e-6)


def test_fit_rejects_constant_data():
    with pytest.raises(ValueError):
        fit_first_order([40.0] * 10, [0.0] * 10, [40.0] * 10, 30)


def test_scenario_energy_and_ordering():
    r150, r200 = run_scenario(150, "busy 24 h"), run_scenario(200, "busy 24 h")
    assert r150.kwh_per_day == pytest.approx((150 + 100) * 24 / 1000, rel=1e-3)  # 6.0 kWh
    assert r150.room_peak_c < r200.room_peak_c
    assert len(r200.hourly_room_c) == 25
    assert run_scenario(200, "busy 24 h", "open").room_rise_k < r200.room_rise_k
