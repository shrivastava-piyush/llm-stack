"""First-order (RC) thermal model of n GPUs and the room. Deterministic.

    GPU i: C_i dT_i/dt = P_i     - (T_i - T_room)  / R_i      (one node per GPU)
    room:  C_r dT_r/dt = P_total - (T_r - T_house) * UA

P_total is all electrical power of the PC (it all ends up as heat in the room).
T_house is the rest of the house, held by central heating. Each step solves
the linear ODE exactly with inputs held constant over the step (zero-order
hold), GPU first using the room temperature at the start of the step.

All parameters are PLACEHOLDERS (sim/assumptions.py) until fitted with
`fit_first_order` from the auditor's 30 s samples (GPU temp, power, room sensor).

CLI:
  python -m sim.thermal [--gpus N]          # 24 h scenarios for 150/200/250 W per GPU
  python -m sim.thermal --fit samples.csv   # fit R, C from data
      CSV columns: t_s, t_room_c, and per GPU t_gpu_c, p_gpu_w (one GPU) or
      t_gpu0_c, p_gpu0_w, t_gpu1_c, p_gpu1_w, ... (n GPUs) [, p_total_w, t_house_c]
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from typing import Callable, Sequence

from sim.assumptions import value

HOURS = 3600.0
POWER_MODES_W = (150, 200, 250)


@dataclass(frozen=True)
class GpuNode:
    r: float  # K/W, GPU core to room air
    c: float  # J/K


@dataclass(frozen=True)
class ThermalParams:
    gpus: tuple[GpuNode, ...]  # one node per GPU; all heat the same room
    room_ua: float  # W/K, room to rest of house
    room_c: float  # J/K
    t_house: float  # °C

    @classmethod
    def placeholders(cls, door: str = "closed", n_gpus: int = 1) -> "ThermalParams":
        ua = value("room_ua_closed_w_per_k") if door == "closed" else value("room_ua_open_w_per_k")
        node = GpuNode(value("gpu_r_k_per_w"), value("gpu_c_j_per_k"))
        return cls((node,) * n_gpus, ua, value("room_heat_capacity_j_per_k"), value("t_house_c"))


def step_first_order(t: float, t_amb: float, power: float, r: float, c: float, dt: float) -> float:
    """Exact solution after dt seconds with constant power and ambient."""
    t_inf = t_amb + power * r
    return t_inf + (t - t_inf) * math.exp(-dt / (r * c))


@dataclass(frozen=True)
class Sample:
    t_s: float
    p_gpus: tuple[float, ...]
    p_total: float
    t_gpus: tuple[float, ...]
    t_room: float

    @property
    def t_gpu_max(self) -> float:
        return max(self.t_gpus)


PowerFn = Callable[[float], float]  # time in seconds -> watts


def simulate(params: ThermalParams, gpu_powers: Sequence[PowerFn], rest_power: PowerFn, duration_s: float,
             dt: float = 10.0, t_gpu0: float | None = None, t_room0: float | None = None) -> list[Sample]:
    """gpu_powers: one power function per GPU node, in the order of params.gpus."""
    if len(gpu_powers) != len(params.gpus):
        raise ValueError("need one power function per GPU")
    t_room = params.t_house if t_room0 is None else t_room0
    t_gpus = [t_room if t_gpu0 is None else t_gpu0] * len(params.gpus)
    out = []
    n = int(round(duration_s / dt))
    for k in range(n + 1):
        t = k * dt
        p_gpus = tuple(f(t) for f in gpu_powers)
        p_total = sum(p_gpus) + rest_power(t)
        out.append(Sample(t, p_gpus, p_total, tuple(t_gpus), t_room))
        t_gpus = [step_first_order(tg, t_room, p, g.r, g.c, dt) for tg, p, g in zip(t_gpus, p_gpus, params.gpus)]
        t_room = step_first_order(t_room, params.t_house, p_total, 1 / params.room_ua, params.room_c, dt)
    return out


@dataclass(frozen=True)
class Fit:
    r: float  # K/W
    c: float  # J/K
    rmse: float  # one-step-ahead error, K

    @property
    def tau_s(self) -> float:
        return self.r * self.c


def fit_first_order(temps: Sequence[float], powers: Sequence[float], ambients: Sequence[float], dt: float) -> Fit:
    """Fit R and C of one node from evenly spaced samples (exact least squares, closed form).

    Exact discrete model: T[k+1] - T[k] = a*P[k] - b*(T[k] - Ta[k]),
    with b = 1 - exp(-dt/RC) and a = b*R. Solve the 2x2 normal equations.
    """
    n = len(temps) - 1
    if n < 2 or len(powers) < n or len(ambients) < n:
        raise ValueError("need at least 3 samples of temps, powers, ambients")
    d = [temps[k + 1] - temps[k] for k in range(n)]
    x1 = powers[:n]
    x2 = [-(temps[k] - ambients[k]) for k in range(n)]
    s11 = sum(v * v for v in x1)
    s22 = sum(v * v for v in x2)
    s12 = sum(u * v for u, v in zip(x1, x2))
    s1y = sum(u * y for u, y in zip(x1, d))
    s2y = sum(v * y for v, y in zip(x2, d))
    det = s11 * s22 - s12 * s12
    if abs(det) < 1e-12 * max(s11 * s22, 1e-300):
        raise ValueError("data do not excite the model (need power or temperature changes)")
    a = (s1y * s22 - s2y * s12) / det
    b = (s2y * s11 - s1y * s12) / det
    if not (0 < b < 1) or a <= 0:
        raise ValueError(f"fit not physical (a={a:.3g}, b={b:.3g}); check data and dt")
    r = a / b
    tau = -dt / math.log(1 - b)
    resid = [y - (a * u + b * v) for y, u, v in zip(d, x1, x2)]
    return Fit(r, tau / r, math.sqrt(sum(e * e for e in resid) / n))


def gpu_columns(header: Sequence[str]) -> list[tuple[str, str]]:
    """(temperature, power) column pairs: t_gpu_c/p_gpu_w for one GPU, or t_gpu0_c/p_gpu0_w, t_gpu1_c/... for n."""
    if "t_gpu_c" in header:
        return [("t_gpu_c", "p_gpu_w")]
    pairs, i = [], 0
    while f"t_gpu{i}_c" in header:
        pairs.append((f"t_gpu{i}_c", f"p_gpu{i}_w"))
        i += 1
    if not pairs:
        raise ValueError("no GPU columns (t_gpu_c or t_gpu0_c, ...)")
    return pairs


def fit_from_csv(path: str) -> tuple[list[Fit], Fit | None]:
    """Fit every GPU node, and the room node too if p_total_w and t_house_c are present."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)
    ts = [float(r["t_s"]) for r in rows]
    dts = {round(b - a, 6) for a, b in zip(ts, ts[1:])}
    if len(dts) != 1:
        raise ValueError("samples must be evenly spaced (resample first)")
    dt = dts.pop()
    t_room = [float(r["t_room_c"]) for r in rows]
    gpus = [fit_first_order([float(r[tc]) for r in rows], [float(r[pc]) for r in rows], t_room, dt)
            for tc, pc in gpu_columns(header)]
    room = None  # room R is 1/UA
    if "p_total_w" in header and "t_house_c" in header:
        room = fit_first_order(t_room, [float(r["p_total_w"]) for r in rows], [float(r["t_house_c"]) for r in rows], dt)
    return gpus, room


# ---- 24-hour scenarios ----

SCHEDULES: dict[str, Callable[[float], bool]] = {
    "busy 24 h": lambda h: True,
    "busy 09-17 (out)": lambda h: 9 <= h % 24 < 17,
    "busy 23-07 (night)": lambda h: h % 24 >= 23 or h % 24 < 7,
}


@dataclass(frozen=True)
class ScenarioResult:
    n_gpus: int
    power_mode_w: int  # per GPU
    schedule: str
    door: str
    gpu_peak_c: float
    room_peak_c: float
    room_rise_k: float
    kwh_per_day: float
    hourly_room_c: list[float]


def run_scenario(power_mode_w: int, schedule: str, door: str = "closed", n_gpus: int = 1,
                 dt: float = 10.0) -> ScenarioResult:
    """All n GPUs busy/idle together at the same per-GPU power mode."""
    params = ThermalParams.placeholders(door, n_gpus)
    busy = SCHEDULES[schedule]
    gpu_busy = min(power_mode_w, value("gpu_uncapped_decode_w"))

    def gpu_power(t: float) -> float:
        return gpu_busy if busy(t / HOURS) else value("gpu_idle_w")

    def rest_power(t: float) -> float:
        return value("pc_rest_busy_w") if busy(t / HOURS) else value("pc_rest_idle_w")

    samples = simulate(params, [gpu_power] * n_gpus, rest_power, 24 * HOURS, dt)
    per_hour = int(round(HOURS / dt))
    kwh = sum(s.p_total for s in samples[:-1]) * dt / 3.6e6
    return ScenarioResult(
        n_gpus, power_mode_w, schedule, door,
        gpu_peak_c=max(s.t_gpu_max for s in samples),
        room_peak_c=max(s.t_room for s in samples),
        room_rise_k=max(s.t_room for s in samples) - params.t_house,
        kwh_per_day=kwh,
        hourly_room_c=[samples[i].t_room for i in range(0, len(samples), per_hour)],
    )


def all_scenarios(n_gpus: int = 1) -> list[ScenarioResult]:
    return [run_scenario(w, s, d, n_gpus) for d in ("closed", "open") for s in SCHEDULES for w in POWER_MODES_W]


def scenario_table(results: list[ScenarioResult]) -> list[str]:
    lines = ["| GPUs | mode (per GPU) | schedule | door | hottest GPU °C | room peak °C | room rise K | kWh/day |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.n_gpus} | {r.power_mode_w} W | {r.schedule} | {r.door} | {r.gpu_peak_c:.1f} | "
                     f"{r.room_peak_c:.1f} | +{r.room_rise_k:.1f} | {r.kwh_per_day:.2f} |")
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="RC thermal model: 24 h scenarios or fit from data")
    ap.add_argument("--fit", metavar="CSV", help="fit R and C from evenly spaced samples")
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs in the scenarios")
    a = ap.parse_args(argv)
    if a.fit:
        gpus, room = fit_from_csv(a.fit)
        for i, gpu in enumerate(gpus):
            print(f"GPU{i}: R={gpu.r:.4f} K/W  C={gpu.c:.0f} J/K  tau={gpu.tau_s:.0f} s  rmse={gpu.rmse:.3f} K")
        if room:
            print(f"room: UA={1 / room.r:.1f} W/K  C={room.c:.0f} J/K  tau={room.tau_s / 60:.0f} min  rmse={room.rmse:.3f} K")
        return
    print("24 h thermal scenarios (PLACEHOLDER parameters, house at "
          f"{value('t_house_c'):.0f} °C; fit from measured data before trusting)")
    print("\n".join(scenario_table(all_scenarios(a.gpus))))


if __name__ == "__main__":
    main()
