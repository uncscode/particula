# %%
"""Controlled warm-cloud ascent of the two observed-material populations."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from particula.dynamics.multivapor_parcel import (
    MultiVaporParcelInitialState,
    ParcelVapor,
)
from particula.dynamics.parcel import run_parcel, RD, RV, _saturation_pressure
from particula.particles.activity_strategies import ActivityKappaParameter

from constraints import pop
from optical import source, SALTS
from study import thresholds, curvature


def material_bins(r, policy, perdec, margin=1.1):
    d, n, v, stage = pop(
        "10July", 1400, (r["inner"], r["outer"]), SALTS[int(r["v_id"])]
    )
    core = (1 - v) * d**3
    salt = v * d**3
    req = thresholds(core, 0.02, 0.61, curvature(312.0), 0.002, "cpu")
    active = (salt >= req) & (core + salt > 0)
    if policy == "before":
        share, s1, s2 = np.ones_like(n), salt, np.zeros_like(salt)
    else:
        placement = "stage" if policy.startswith("blend") else policy
        share, s1, s2 = source(
            d, n, stage, core, salt, req, active, placement, 0.62, margin
        )
        if policy.startswith("blend"):
            weight = float(policy[5:]) / 100
            s1 = weight * s1 + (1 - weight) * 0.38 * salt
            s2 = weight * s2 + (1 - weight) * 0.38 * salt
            assert abs(n @ (share * s1 + (1 - share) * s2) / (n @ salt) - 0.38) < 1e-9
    dry = np.r_[s1 + core, s2 + core]
    num = np.r_[share * n, (1 - share) * n]
    sal = np.r_[s1, s2]
    co = np.tile(core, 2)
    orig = np.tile(d, 2)
    keep = (num > 0) & (dry > 0)
    post = np.r_[s1 >= req * (1 - 1e-11), s2 >= req * (1 - 1e-11)]
    cls = np.tile(np.arange(len(n)) % 4, 2)
    keys = (np.floor(perdec * np.log10(orig / 10)).astype(int) * 4 + cls) * 2 + post
    keys = keys[keep]
    num = num[keep]
    salt = sal[keep]
    core = co[keep]
    w = np.bincount(keys, num)
    groups = w > 0
    sc = (np.bincount(keys, num * salt)[groups] / w[groups]) * np.pi / 6 * 1e-27
    cc = (np.bincount(keys, num * core)[groups] / w[groups]) * np.pi / 6 * 1e-27
    assert np.isclose(
        w[groups] @ sc, num @ salt * np.pi / 6 * 1e-27, rtol=1e-10, atol=0
    )
    return w[groups], sc, cc


def ascent(components, w, steps, temp=293.15, solver="native", return_state=False):
    n, sc, cc = components
    p = 95000.0
    q_sat = _saturation_pressure(temp)
    e = 0.99 * q_sat
    q = RD / RV * e / (p - e)
    a = 2 * 0.072 / (RV * 1000 * temp)
    dry = np.cbrt((sc + cc) * 3 / (4 * np.pi))
    k = (0.61 * sc + 0.02 * cc) / (sc + cc)
    wet = dry * np.array(
        [
            brentq(
                lambda rr: (rr**3 - 1) / (rr**3 - 1 + kk) * np.exp(a / (rd * rr))
                - 0.99,
                1,
                (1 + kk * 99) ** (1 / 3) + 1e-8,
            )
            for rd, kk in zip(dry, k)
        ]
    )
    dens = np.array([1000.0, 1770.0, 2600.0])
    water = 4 * np.pi / 3 * (wet**3 - dry**3)
    masses = np.column_stack((water, sc, cc)) * dens
    strategy = ActivityKappaParameter(
        kappa=np.array([0.0, 0.61, 0.02]),
        density=dens,
        molar_mass=np.array([0.01801528, 0.13214, 0.1]),
        water_index=0,
    )
    count = n * 1e6 * (RD * 273.15 / 101325)
    vapor = ParcelVapor("water", 0, 0.01801528, q_sat, temp, 2.5e6, 2.11e-5)
    initial = MultiVaporParcelInitialState(
        masses=masses,
        number=count,
        vapor=np.array([q]),
        material_names=("water", "sulfate", "refractory"),
        density=dens,
        vapors=(vapor,),
        activity_strategy=strategy,
        pressure=p,
        temperature=temp,
    )
    if return_state:
        return initial
    if solver == "native":
        trajectory = run_parcel(
            initial, updraft=w, timestep=100 / w / steps, steps=steps, device="cpu"
        )
    else:
        from integrate import run_sparse

        trajectory = run_sparse(initial, w, np.linspace(0, 100 / w, steps + 1))
    rad = trajectory.wet_radius
    vol = trajectory.volume
    ss = trajectory.supersaturation
    water_err = np.ptp((trajectory.vapor + trajectory.liquid)[:, 0])
    assert water_err < 2e-8 and np.isfinite(rad).all() and np.argmax(ss) < steps
    large = rad[-1] >= 2e-6
    return dict(
        peak_pct=100 * max(ss),
        height_peak=trajectory.height[np.argmax(ss)],
        final_drops_cm3=count @ large / vol[-1] * 1e-6,
        final_1um_radius=count @ (rad[-1] >= 1e-6) / vol[-1] * 1e-6,
        lwc_g_m3=trajectory.liquid[-1, 0] / vol[-1] * 1000,
        water_error=water_err,
        classes=len(n),
        final_3um_radius=count @ (rad[-1] >= 3e-6) / vol[-1] * 1e-6,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "parity", "full", "refine"])
    p.add_argument("--optics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    r = json.loads(args.optics.read_text())["central"]
    rows = []
    start = time.monotonic()
    for resolution in {"pilot": [6], "parity": [6], "full": [12, 24], "refine": [48]}[
        args.mode
    ]:
        for policy in (
            ["before", "stage"]
            if args.mode in ("pilot", "parity")
            else ["before", "uniform", "stage", "large2"]
        ):
            comps = material_bins(r, policy, resolution)
            for w in [0.25] if args.mode in ("pilot", "parity") else [0.1, 0.25, 0.6]:
                result = ascent(
                    comps,
                    w,
                    100 if args.mode in ("pilot", "parity") else 200,
                    solver="native" if args.mode == "pilot" else "sparse",
                )
                rows.append(dict(resolution=resolution, policy=policy, w=w, **result))
                pd.DataFrame(rows).to_csv(
                    args.out / "cloud.csv", index=False, float_format="%.11g"
                )
                print(rows[-1], flush=True)
    (args.out / "run.json").write_text(
        json.dumps(
            dict(cpu_parcels=len(rows), wall_s=time.monotonic() - start), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
