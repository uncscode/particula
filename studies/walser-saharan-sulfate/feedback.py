# %%
"""Isolate the change caused by the cloud's thermodynamic response to sulfate."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.sparse import diags
from particula.dynamics.multivapor_parcel import ParcelTendencies
from cloud import material_bins, ascent
from integrate import run_sparse


def forced(initial, baseline, w):
    law = ParcelTendencies(initial, w, True)
    state = PchipInterpolator(
        baseline.time,
        np.column_stack(
            [baseline.pressure, baseline.temperature, baseline.vapor[:, 0]]
        ),
    )
    scale = initial.masses[:, 0]

    def rhs(t, y):
        p, temp, q = state(t)
        masses = initial.masses.copy()
        masses[:, 0] = scale * y
        return law.rates(p, temp, np.array([q]), masses)[3][:, 0] / scale

    def jac(t, y):
        dy = np.maximum(1e-8, abs(y) * 1e-7)
        return diags((rhs(t, y + dy) - rhs(t, y)) / dy, format="csc")

    stop = baseline.time[-1]
    solution = solve_ivp(
        rhs,
        (0, stop),
        np.ones_like(scale),
        method="Radau",
        jac=jac,
        rtol=2e-7,
        atol=2e-10,
        t_eval=[stop],
        first_step=1e-4,
    )
    assert solution.success
    masses = initial.masses.copy()
    masses[:, 0] = solution.y[:, -1] * scale
    return np.cbrt(3 * (masses @ (1 / initial.density)) / (4 * np.pi))


def read_drops(rad, initial, volume):
    return [
        initial.number @ (rad >= size * 1e-6) / volume * 1e-6
        for size in [1.0, 2.0, 3.0]
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--optics", type=Path, required=True)
    p.add_argument("mode", choices=["pilot", "full", "high", "blend"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads(args.optics.read_text())["central"]
    start = time.monotonic()
    records = []
    grids = {"pilot": [24], "full": [64, 128], "high": [256], "blend": [128]}[args.mode]
    for grid in grids:
        for w in (
            [0.20, 0.25, 0.30]
            if args.mode == "blend"
            else [0.25]
            if args.mode == "pilot"
            else [0.1, 0.20, 0.25, 0.30, 0.6]
            if args.mode == "full"
            else [0.1, 0.25, 0.6]
        ):
            t = np.linspace(0, 100 / w, 401)
            base = ascent(
                material_bins(chosen, "before", grid), w, 400, return_state=True
            )
            history = run_sparse(base, w, t)
            bdrop = read_drops(history.wet_radius[-1], base, history.volume[-1])[1]
            choices = (
                [("before", 1.1), ("stage", 1.1)]
                if args.mode == "pilot"
                else [
                    ("before", 1.1),
                    ("uniform", 1.1),
                    ("stage", 1.0),
                    ("stage", 1.1),
                    ("stage", 1.3),
                    ("large2", 1.1),
                    ("small2", 1.1),
                ]
            )
            if args.mode == "blend":
                choices = [
                    (name, 1.1)
                    for name in [
                        "uniform",
                        "blend50",
                        "blend75",
                        "blend90",
                        "blend97",
                        "stage",
                    ]
                ]
            for policy, margin in choices:
                init = ascent(
                    material_bins(chosen, policy, grid, margin),
                    w,
                    400,
                    return_state=True,
                )
                hist = history if policy == "before" else run_sparse(init, w, t)
                drops = read_drops(hist.wet_radius[-1], init, hist.volume[-1])
                same = read_drops(forced(init, history, w), init, history.volume[-1])[1]
                err = np.ptp((hist.vapor + hist.liquid)[:, 0])
                assert err < 2e-8
                records.append(
                    dict(
                        grid=grid,
                        w=w,
                        policy=policy,
                        margin=margin,
                        classes=len(init.number),
                        baseline=bdrop,
                        coupled=drops[1],
                        forced=same,
                        coupled_minus_before=drops[1] - bdrop,
                        forced_minus_before=same - bdrop,
                        peak_pct=100 * max(hist.supersaturation),
                        base_peak_pct=100 * max(history.supersaturation),
                        drops1=drops[0],
                        drops3=drops[2],
                        lwc_g_m3=hist.liquid[-1, 0] / hist.volume[-1] * 1000,
                        water_error=err,
                    )
                )
                pd.DataFrame(records).to_csv(
                    args.out / "feedback.csv", index=False, float_format="%.10g"
                )
                print(
                    grid,
                    w,
                    policy,
                    margin,
                    round(drops[1], 2),
                    round(same, 2),
                    flush=True,
                )
    (args.out / "run.json").write_text(
        json.dumps(
            dict(
                coupled=len(records) + (3 if args.mode == "blend" else 0),
                prescribed=len(records),
                wall_s=time.monotonic() - start,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
