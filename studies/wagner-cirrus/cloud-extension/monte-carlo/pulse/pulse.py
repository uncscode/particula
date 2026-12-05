# %% Controlled edge pulses from the archived ascent spectra.
# ruff: noqa: S101 -- these assertions check the numerical experiment.
"""Independent vectorized host calculation of an ice-water and light budget."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from particula.optics import get_mie_efficiencies

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1]
RD, RV, EPS, CP, LS, RHO = 287.05, 461.5, 0.622, 1005.0, 2.834e6, 917.0
DURATION = 1200.0
LAYER = 500.0
BOUNDS = np.array([0, 10, 25, 50, 100, np.inf])
GROUPS = ["<10", "10–25", "25–50", "50–100", "≥100"]
SCENARIOS = {
    "dry": (0.5, True, "uniform"),
    "saturated": (1.0, True, "uniform"),
    "no_settling": (0.5, False, "uniform"),
    "intermittent": (0.5, True, "intermittent"),
}


def fall_table():
    """Evaluate the terminal speed for each radius at 228 K and 300 hPa."""
    r = np.arange(501) * 1e-6
    mu = 1.716e-5 * (228 / 273.15) ** 1.5 * (273.15 + 111) / (228 + 111)
    rho = 30000 / (RD * 228)
    stokes = (RHO - rho) * 9.80665 * (2 * r) ** 2 / (18 * mu)
    speed = stokes.copy()
    for _ in range(60):
        speed = stokes / (1 + 0.15 * (2 * r * rho * speed / mu) ** 0.687)
    return speed


def mie_index():
    """Interpolate the ice refractive index at 804 nm."""
    x, n, k = np.loadtxt(
        CLOUD / "optics/index-knots.csv", delimiter=",", skiprows=1, unpack=True
    )
    return np.interp(np.log(0.804), np.log(x), n) + 1j * np.exp(
        np.interp(np.log(0.804), np.log(x), np.log(k))
    )


def optical_sample(radius, number, core, index):
    """Return each suspended cohort’s vertical Mie optical depth."""
    use = (radius > core) & (number > 0)
    tau = np.zeros(len(radius))
    if use.any():
        eff = get_mie_efficiencies(radius[use], 0.804e-6, index)
        tau[use] = (
            LAYER * np.pi * radius[use] ** 2 * number[use] * eff.extinction
        )
    return tau


def run(job):
    """Integrate one prescribed air-replacement history for one coating."""
    scenario, coating, dt, full = job
    match_literals = scenario == "cuda_literals"
    # Warp 1.11.1 generates these source constants as float32 before its
    # explicit float64 cast. Retain a separate comparison at matched literals.
    lit = (lambda x: float(np.float32(x))) if match_literals else float
    ref_scenario = "dry" if match_literals else scenario
    eps = lit(EPS)
    rd = lit(RD)
    pi = lit(np.pi)
    sphere = 4 * pi * RHO / 3

    def esat(t):
        return np.exp(
            lit(9.550426)
            - lit(5723.265) / t
            + lit(3.53068) * np.log(t)
            - lit(0.00728332) * t
        )

    def density(t, p, q):
        return p / (rd * t * (1 + q / eps))

    rows = pd.read_csv(CLOUD / "results/spectra.csv").query(
        'case=="mass_57" and stage=="peak" and coating==@coating'
    )
    ref = (
        pd.read_csv(CLOUD / "results/states.csv")
        .query(
            'case=="mass_57" and bins==256 and stage=="peak" '
            "and coating==@coating"
        )
        .iloc[0]
    )
    metadata = json.loads((CLOUD / "results/run.json").read_text())
    core = metadata["core_radius_m"]
    radius = rows.radius_um.to_numpy() * 1e-6
    initial_group = np.digitize(radius * 1e6, BOUNDS[1:-1])
    t = 228.0
    p = ref.pressure_Pa
    q = eps * esat(t) / (p - esat(t))
    rho0 = density(t, p, q)
    weights = rows.number_L.to_numpy() * 1000 / rho0
    rh, settle, shape = SCENARIOS[ref_scenario]
    inflow_t = metadata["adiabatic_top_K"]
    e = rh * esat(inflow_t)
    inflow_q = eps * e / (p - e)
    ice = weights * sphere * (radius**3 - core**3)
    ice0 = ice.sum()
    assert abs(ice0 * rho0 * 1e6 - 0.5) < 1e-6
    qt0 = q + ice0
    mix_water = 0.0
    evaporated, deposited, sediment, diluted = np.zeros((4, len(weights)))
    out = []
    grouped = []
    transfer = []
    max_residual = 0.0
    elapsed_dilution = 0.0
    speeds = fall_table()
    index = mie_index()
    nsteps = round(DURATION / dt)
    stride = round(30 / dt)

    def record(step):
        rho = density(t, p, q)
        n = weights * rho
        tau = optical_sample(radius, n, core, index)
        use = radius > core
        optical_area = np.where(use, n * np.pi * radius**2, 0.0)
        count = np.where(use, n / 1000, 0.0)
        shell_iwc = ice.sum() * rho * 1e6
        scale = (
            rho0 * 1e6
        )  # accounting is per initial cubic metre of parcel air
        key = dict(
            scenario=scenario, coating=coating, dt_s=dt, time_s=step * dt
        )
        out.append(
            {
                **key,
                "Sice": p * q / (eps + q) / esat(t),
                "T_K": t,
                "ice_L": count.sum(),
                "IWC_mg_m3": shell_iwc,
                "IWC_initialvol_mg_m3": ice.sum() * scale,
                "projected_area_m2_m3": optical_area.sum(),
                "tau804": tau.sum(),
                "direct_fraction": math.exp(-tau.sum() / np.cos(np.pi / 4)),
                "sublimated_mg_m3_initial": evaporated.sum() * scale,
                "deposited_mg_m3_initial": deposited.sum() * scale,
                "sedimented_mg_m3_initial": sediment.sum() * scale,
                "diluted_mg_m3_initial": diluted.sum() * scale,
                "replaced_fraction": -np.expm1(-elapsed_dilution),
            }
        )
        if not full:
            return
        curr = np.digitize(radius * 1e6, BOUNDS[1:-1])
        for kind, gids in [
            ("instantaneous", curr),
            ("initial_cohort", initial_group),
        ]:
            for j, name in enumerate(GROUPS):
                mask = gids == j
                grouped.append(
                    {
                        **key,
                        "grouping": kind,
                        "radius_group_um": name,
                        "ice_L": count[mask].sum(),
                        "projected_area_m2_m3": optical_area[mask].sum(),
                        "IWC_mg_m3": ice[mask].sum() * rho * 1e6,
                        "tau804": tau[mask].sum(),
                    }
                )
        for j, name in enumerate(GROUPS):
            mask = initial_group == j
            transfer.append(
                {
                    **key,
                    "initial_radius_group_um": name,
                    **{
                        k: v[mask].sum() * scale
                        for k, v in [
                            ("sublimated_mg_m3_initial", evaporated),
                            ("deposited_mg_m3_initial", deposited),
                            ("sedimented_mg_m3_initial", sediment),
                            ("diluted_mg_m3_initial", diluted),
                        ]
                    },
                }
            )

    record(0)
    for i in range(nsteps):
        active_period = shape == "uniform" or int(i * dt // 120) % 2 == 0
        rate = (
            np.log(2)
            / DURATION
            * (1 if shape == "uniform" else 2)
            * active_period
        )
        elapsed_dilution += rate * dt
        replace = -np.expm1(-rate * dt)
        mix_water += replace * (inflow_q - q - ice.sum())
        diluted += replace * ice
        q += replace * (inflow_q - q)
        t += replace * (inflow_t - t)
        weights *= 1 - replace
        es = esat(t)
        humidity = p * q / (eps + q) / es
        diffus = lit(2.11e-5) * (t / lit(273.15)) ** lit(1.94) * 101325 / p
        vapor = es / (RV * t)
        g = 1 / (
            RHO / (diffus * vapor)
            + RHO * LS / (lit(0.0205) * t) * (LS / (RV * t) - 1)
        )
        ell = 4 * g * RHO / (np.sqrt(8 * RV * t / pi) * vapor)
        active = radius > core
        new = radius.copy()
        new[active] = np.maximum(
            core,
            np.sqrt(
                np.maximum(
                    0, (radius[active] + ell) ** 2 + 2 * g * dt * (humidity - 1)
                )
            )
            - ell,
        )
        exchange = (
            sphere
            * weights
            * (new - radius)
            * (new**2 + new * radius + radius**2)
        )
        evaporated += np.maximum(-exchange, 0)
        deposited += np.maximum(exchange, 0)
        q -= exchange.sum()
        t += LS / CP * exchange.sum()
        radius = new
        v = np.interp(radius * 1e6, np.arange(len(speeds)), speeds)
        number_lost = (
            weights * (-np.expm1(-dt * v / LAYER)) * settle * (radius > core)
        )
        shell = sphere * (radius**3 - core**3)
        sediment += number_lost * shell
        weights -= number_lost
        ice = weights * shell
        max_residual = max(
            max_residual,
            abs(q + ice.sum() - qt0 - mix_water + sediment.sum()),
            abs(
                ice.sum()
                - ice0
                - deposited.sum()
                + evaporated.sum()
                + diluted.sum()
                + sediment.sum()
            ),
        )
        elapsed = (i + 1) * dt
        around_crossing = (
            scenario == "dry"
            and dt == 0.25
            and elapsed % 2 == 0
            and (716 <= elapsed <= 754 or 1046 <= elapsed <= 1084)
        )
        if (
            (i + 1 == nsteps)
            or (full and (i + 1) % stride == 0)
            or around_crossing
        ):
            record(i + 1)
    assert max_residual < 2e-16
    assert abs(elapsed_dilution - np.log(2)) < 1e-12
    return (
        out,
        grouped,
        transfer,
        dict(
            scenario=scenario,
            coating=coating,
            dt_s=dt,
            max_mass_error_kg_kg=max_residual,
        ),
    )


def main():
    """Run paired pulse experiments and save the cohort and water budgets."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--workers", type=int, default=6)
    opts = ap.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (s, c, t, t == 0.5)
        for s, c, t in product(SCENARIOS, ["dried", "compact"], [0.5, 0.25])
    ]
    jobs.extend(
        [("cuda_literals", c, 0.5, False) for c in ("dried", "compact")]
    )
    frames = [[], [], [], []]
    with ProcessPoolExecutor(opts.workers) as pool:
        for result in pool.map(run, jobs):
            for i, part in enumerate(result):
                frames[i].extend(part if isinstance(part, list) else [part])
    for data, file in zip(
        frames,
        ["series", "size_groups", "budget_groups", "closure"],
        strict=True,
    ):
        pd.DataFrame(data).to_csv(
            opts.out / f"{file}.csv", index=False, float_format="%.14g"
        )


if __name__ == "__main__":
    main()
