"""RC thermal model: closed-form checks and exact parameter recovery."""

import math

import pytest

from sim.thermal import (GpuNode, ThermalParams, fit_first_order, fit_from_csv, run_scenario, simulate,
                         step_first_order)


def test_step_reaches_63_percent_after_one_time_constant():
    # R = 0.2 K/W, C = 1500 J/K -> tau = 300 s; 200 W -> +40 K at steady state
    t = step_first_order(20.0, 20.0, 200.0, 0.2, 1500.0, 300.0)
    assert t == pytest.approx(20 + 40 * (1 - math.exp(-1)))


def test_steady_state_is_ambient_plus_p_times_r():
    t = step_first_order(20.0, 20.0, 200.0, 0.2, 1500.0, 1e9)
    assert t == pytest.approx(60.0)


def test_simulation_is_deterministic_and_reaches_steady_state():
    p = ThermalParams((GpuNode(0.2, 1500),), room_ua=120, room_c=250e3, t_house=20)
    run = lambda: simulate(p, [lambda t: 200.0], lambda t: 100.0, 48 * 3600, dt=30)
    a, b = run(), run()
    assert a == b
    room_ss = 20 + 300 / 120          # 22.5 °C
    assert a[-1].t_room == pytest.approx(room_ss, abs=1e-6)
    assert a[-1].t_gpus[0] == pytest.approx(room_ss + 200 * 0.2, abs=1e-6)


def _synthetic(params, dt=30.0):
    # power steps make the data informative: idle 20 W, 250 W, 150 W
    gpu = lambda t: 20.0 if t < 1800 else (250.0 if t < 7200 else 150.0)
    rest = lambda t: 60.0 if t < 1800 else 100.0
    return simulate(params, [gpu] * len(params.gpus), rest, 4 * 3600, dt), dt


def test_fit_recovers_gpu_and_room_parameters_exactly():
    true = ThermalParams((GpuNode(0.17, 1800),), room_ua=150, room_c=300e3, t_house=19.5)
    s, dt = _synthetic(true)
    gpu = fit_first_order([x.t_gpus[0] for x in s], [x.p_gpus[0] for x in s], [x.t_room for x in s], dt)
    assert gpu.r == pytest.approx(0.17, rel=1e-9)
    assert gpu.c == pytest.approx(1800, rel=1e-9)
    assert gpu.rmse < 1e-9
    room = fit_first_order([x.t_room for x in s], [x.p_total for x in s], [19.5] * len(s), dt)
    assert 1 / room.r == pytest.approx(150, rel=1e-9)
    assert room.c == pytest.approx(300e3, rel=1e-9)


def test_fit_from_csv(tmp_path):
    true = ThermalParams((GpuNode(0.2, 1500),), room_ua=120, room_c=250e3, t_house=20)
    s, _ = _synthetic(true)
    f = tmp_path / "samples.csv"
    f.write_text("t_s,p_gpu_w,t_gpu_c,t_room_c,p_total_w,t_house_c\n" + "".join(
        f"{x.t_s},{x.p_gpus[0]},{x.t_gpus[0]!r},{x.t_room!r},{x.p_total},20\n" for x in s))
    gpus, room = fit_from_csv(str(f))
    assert gpus[0].r == pytest.approx(0.2, rel=1e-6)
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


def test_two_gpus_each_fitted_and_heat_the_same_room(tmp_path):
    true = ThermalParams((GpuNode(0.2, 1500), GpuNode(0.25, 1200)), room_ua=120, room_c=250e3, t_house=20)
    s, _ = _synthetic(true)
    f = tmp_path / "two.csv"
    f.write_text("t_s,t_room_c,t_gpu0_c,p_gpu0_w,t_gpu1_c,p_gpu1_w\n" + "".join(
        f"{x.t_s},{x.t_room!r},{x.t_gpus[0]!r},{x.p_gpus[0]},{x.t_gpus[1]!r},{x.p_gpus[1]}\n" for x in s))
    gpus, room = fit_from_csv(str(f))
    assert [g.r for g in gpus] == pytest.approx([0.2, 0.25], rel=1e-6)
    assert room is None
    # room steady state sees both GPUs: 150 W each + 100 W rest
    ss = simulate(true, [lambda t: 150.0] * 2, lambda t: 100.0, 48 * 3600, 30)[-1]
    assert ss.t_room == pytest.approx(20 + 400 / 120, abs=1e-6)


def test_scenario_scales_with_gpu_count():
    one, two = run_scenario(200, "busy 24 h", n_gpus=1), run_scenario(200, "busy 24 h", n_gpus=2)
    assert two.kwh_per_day == pytest.approx(one.kwh_per_day + 0.2 * 24, rel=1e-3)
    assert two.room_rise_k > one.room_rise_k
