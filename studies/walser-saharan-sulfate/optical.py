# %%
"""SkyOPC two-cone response and source-conserving removal comparison."""

from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr, expit
from particula.optics import (
    get_mie_coefficients,
    get_scattering_amplitudes,
    get_differential_cross_sections,
)
import warp as wp

from constraints import LOW, HIGH, OBS_TD, check, pop, source_thresholds
from study import MODES, OBS, curvature, thresholds, reserve

DIGITAL = np.array([122.0, 267.0, 534.0, 847.0, 1073.0, 1099.0, 1126.0])
SALTS = [
    [0.05, 0.45, 0.85, 1.0],
    [0.02, 0.2, 0.72, 1.0],
    [0.09, 0.64, 0.97, 1.0],
    [0.0, 0.1, 0.72, 1.0],
    [0.0, 0.25, 0.85, 1.0],
    [0.01, 0.4, 0.92, 1.0],
    [0.0, 0.1, 0.96, 1.0],
]
HORIZ_LOW = np.array([293, 355, 420, 466, 0, 602])
HORIZ_HIGH = np.array([336, 398, 470, 524, 900, 698])


def scatter(grid, index, order):
    mie = get_mie_coefficients(index, np.pi * grid / 655)
    x, w = np.polynomial.legendre.leggauss(order)
    polarized = np.zeros(len(grid))
    random = np.zeros(len(grid))
    for angle in [9.0, 60.0]:
        g = np.deg2rad(angle)
        mu = x * np.sin(g)
        amps = get_scattering_amplitudes(mie, np.arccos(mu))
        diff = get_differential_cross_sections(*amps, 655e-9, 1.0)
        h = np.arccos(np.cos(g) / np.sqrt(1 - mu**2))
        wi = w * np.sin(g)
        polarized += diff.perpendicular @ (
            (h + 0.5 * np.sin(2 * h)) * wi
        ) + diff.parallel @ ((h - 0.5 * np.sin(2 * h)) * wi)
        random += diff.unpolarized @ (2 * h * wi)
    return polarized * 1e4, random * 1e4  # m² to cm²


def efficiency(signal, gain=5.7e9, offset=-0.08, samp=17.0, camp=1.2, b=0.3, scale=1.0):
    volts = np.where(
        DIGITAL < 983.04,
        5 * DIGITAL / 1024,
        np.maximum(4.8, (DIGITAL - 1024) * 5 / 1024 * samp + camp),
    )
    t = (volts - offset) / gain
    passed = ndtr((signal[:, None] * scale / t - 1) / np.hypot(b, 0.09))
    return np.maximum(0.0, -np.diff(passed, axis=1))


def source(d, n, stage, core, salt, need, active, policy, f, margin):
    if policy in ("global", "stage", "size"):
        groups = (
            np.zeros_like(stage)
            if policy == "global"
            else stage
            if policy == "stage"
            else np.repeat(np.arange(len(d) // 4), 4)
        )
        return reserve(n, salt, need, active, groups, f, margin)
    if policy == "whole_salt":
        return np.full_like(n, 1 - f), salt, np.zeros_like(salt)
    beta = {"uniform": 0.0, "large2": 2.0, "small2": -2.0, "large4": 4.0}[policy]
    intercept = brentq(
        lambda b: n @ (salt * expit(b + beta * np.log(d / 100))) / (n @ salt) - f,
        -60,
        60,
    )
    probability = expit(intercept + beta * np.log(d / 100))
    return np.ones_like(n), salt * (1 - probability), np.zeros_like(n)


def activation(core, salt, threshold):
    return ((salt >= threshold * (1 - 1e-11)) & (core + salt > 0)).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "full"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    wp.init()
    grid = np.geomspace(3, 3200, 1601 if args.mode == "full" else 801)
    if args.mode == "full":
        indexes = [1.5 + 0j, 1.55 + 0.0025j, 1.6 + 0.005j]
        scales = [0.87, 1.0, 1.13]
        slopes = [0, 4, 8, 12, 16, 24, 32]
        inners = [-3, 0, 3]
        vsets = range(len(SALTS))
    else:
        indexes = [1.55 + 0.0025j]
        scales = [1.0]
        slopes = [0, 8, 24]
        inners = [0]
        vsets = [0, 1, 3]
    settings = []
    effs = []
    order = 64 if args.mode == "full" else 32
    for idx in indexes:
        pol, unpol = scatter(grid, idx, order)
        for polarization, xs in [("linear", pol), ("unpolarized", unpol)]:
            for scale in scales:
                effs.append(efficiency(xs, scale=scale))
                settings.append((idx.real, idx.imag, polarization, scale))
    optics = np.stack(effs)

    def calc(flight, slopes, v, grid_n=300):
        d, n, vol, stage = pop(flight, grid_n, slopes, v)

        # Project weighted populations to the shared optical lookup table
        # with the exact linear-interpolation weights used for efficiency.
        def project(ds, nn):
            ix = np.clip(np.searchsorted(grid, ds) - 1, 0, len(grid) - 2)
            left = np.clip((grid[ix + 1] - ds) / (grid[ix + 1] - grid[ix]), 0, 1)
            w = np.bincount(ix, nn * left, minlength=len(grid)) + np.bincount(
                ix + 1, nn * (1 - left), minlength=len(grid)
            )
            return w

        ambient = project(d, n)
        rem = d * np.cbrt(1 - vol)
        heated = project(rem[rem > 0], n[rem > 0])
        hot = heated @ optics
        pre = ambient @ optics
        dm = project(d, n * d) @ optics / pre
        return dm, 1 - hot / pre

    rows = []
    threshold_points = 0
    for vi in vsets:
        for outer in slopes:
            for inner in inners:
                v = SALTS[vi]
                sh = (inner, outer)
                base = []
                for flight in ["10July", "next"]:
                    d, n, _, _, c, s, need, active = check(flight, 300, sh, v)
                    threshold_points += len(n)
                    base.append(n @ active)
                sizes, vfs = calc("next", sh, v)
                for ix, (size, vf) in enumerate(zip(sizes, vfs)):
                    mis = np.maximum.reduce((LOW - vf, vf - HIGH, np.zeros_like(vf)))
                    xi = np.maximum.reduce(
                        (HORIZ_LOW - size, size - HORIZ_HIGH, np.zeros_like(size))
                    )
                    real, imag, pol, scale = settings[ix]
                    rows.append(
                        dict(
                            v_id=vi,
                            inner=inner,
                            outer=outer,
                            opt=ix,
                            index_real=real,
                            index_imag=imag,
                            polarization=pol,
                            scale=scale,
                            first=base[0],
                            next=base[1],
                            count_ok=all(
                                abs(value - OBS[f][0]) <= OBS[f][1]
                                for value, f in zip(base, ["10July", "next"])
                            ),
                            vf_misses=sum(mis > 0.0025),
                            size_misses=sum(xi > 1),
                            worst_vf=max(mis),
                            rms=np.mean((vf - OBS_TD) ** 2) ** 0.5,
                            **dict(zip([f"d{i}" for i in range(6)], size)),
                            **dict(zip([f"vf{i}" for i in range(6)], vf)),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(out / "screen.csv", index=False, float_format="%.9g")
    # Activate the physical equation and central published parameter values
    # first. Never use removal predictions or next-day data in model choice.
    central = df.query(
        'count_ok and scale==1 and index_real==1.55 and polarization=="linear"'
    )
    primary = central.sort_values(
        ["size_misses", "vf_misses", "worst_vf", "rms", "v_id", "inner", "outer"]
    ).iloc[0]
    allpass = df.query("count_ok and size_misses==0 and vf_misses==0")
    print("primary", primary.to_dict(), "consistent cases", len(allpass), flush=True)
    verified = allpass.drop_duplicates(["v_id", "inner", "outer"])
    models = [("nominal", primary)]
    models.extend((f"alternative{i}", r) for i, r in verified.iterrows())
    outrows = []
    held = []
    spectra = []
    bins = []
    for tag, r in models:
        shape = (r.inner, r.outer)
        v = SALTS[int(r.v_id)]
        for flight in MODES if tag == "nominal" else ["10July"]:
            # Preserve the held-out day forecast before reading its six channels.
            if tag == "nominal":
                size, vf = calc(flight, shape, v, 1600)
                for ix, (dvals, values) in enumerate(zip(size, vf)):
                    for j, (dm, net) in enumerate(zip(dvals, values)):
                        held.append(
                            dict(
                                flight=flight,
                                opt=ix,
                                channel=j + 2,
                                mean_nm=dm,
                                net=net,
                            )
                        )
            grids = (
                [400, 800, 1600, 3200]
                if tag == "nominal" and args.mode == "full"
                else [300]
            )
            for grid_n in grids:
                d, n, vol, stage, core, salt, need, active = check(
                    flight, grid_n, shape, v
                )
                threshold_points += len(n)
                ssgrid = [0.001, 0.0015, 0.0019, 0.002, 0.0021, 0.0025, 0.003, 0.004]
                th = (
                    {
                        s: thresholds(core, 0.02, 0.61, curvature(312.0), s, "cuda:0")
                        for s in ssgrid
                    }
                    if tag == "nominal" and grid_n == max(grids)
                    else {}
                )
                threshold_points += len(n) * len(th)
                for margin in [1.0, 1.1] if tag == "nominal" else [1.1]:
                    cap, cap12 = source_thresholds(
                        n, salt, need, active, stage == 1, margin
                    )
                    for f in [0.49, 0.62, 0.75] if tag == "nominal" else [0.62]:
                        for policy in [
                            "uniform",
                            "whole_salt",
                            "global",
                            "stage",
                            "size",
                            "large2",
                            "small2",
                            "large4",
                        ]:
                            share, s1, s2 = source(
                                d, n, stage, core, salt, need, active, policy, f, margin
                            )
                            rem = share * s1 + (1 - share) * s2
                            after = share * activation(core, s1, need) + (
                                1 - share
                            ) * activation(core, s2, need)
                            assert abs(n @ rem / (n @ salt) - (1 - f)) < 1e-9

                            def removed(b):
                                return 1 - (n[b] @ rem[b]) / (n[b] @ salt[b])

                            outrows.append(
                                dict(
                                    model=tag,
                                    v=r.v_id,
                                    inner=r.inner,
                                    outer=r.outer,
                                    f=f,
                                    margin=margin,
                                    policy=policy,
                                    grid=grid_n,
                                    flight=flight,
                                    initial=n @ active,
                                    loss=n @ (active - after),
                                    after=n @ after,
                                    salt_um3_cm3=n @ salt * np.pi / 6e9,
                                    small_no_loss=cap,
                                    small_12=cap12,
                                    near_fraction=removed((d >= 75) & (d < 100)),
                                    fine_fraction=removed(stage == 1),
                                    mid_fraction=removed(stage == 2),
                                )
                            )
                            if th and margin == 1.1 and f == 0.62:
                                for ss, t in th.items():
                                    spectra.append(
                                        dict(
                                            flight=flight,
                                            policy=policy,
                                            ss_percent=100 * ss,
                                            initial=n @ activation(core, salt, t),
                                            after=n
                                            @ (
                                                share * activation(core, s1, t)
                                                + (1 - share) * activation(core, s2, t)
                                            ),
                                        )
                                    )
                                for lo, hi in [
                                    (10, 50),
                                    (50, 75),
                                    (75, 100),
                                    (100, 125),
                                    (125, 150),
                                    (150, 300),
                                    (300, 500),
                                    (500, 1000),
                                ]:
                                    b = (d >= lo) & (d < hi)
                                    bins.append(
                                        dict(
                                            flight=flight,
                                            policy=policy,
                                            lo=lo,
                                            hi=hi,
                                            before=n[b] @ active[b],
                                            after=n[b] @ after[b],
                                            source_fraction=removed(b),
                                        )
                                    )
    for name, values in [
        ("removal", outrows),
        ("spectra", spectra),
        ("source-size", bins),
        ("held", held),
    ]:
        pd.DataFrame(values).to_csv(
            out / (name + ".csv"), index=False, float_format="%.10g"
        )
    (out / "run.json").write_text(
        json.dumps(
            dict(
                central=primary.to_dict(),
                models_allpass=len(verified),
                allpass=len(allpass),
                optical_screen_rows=len(df),
                grid=grid.size,
                angular_quadrature=order,
                source_cases=len(outrows),
                threshold_points=threshold_points,
                elapsed_s=time.monotonic() - start,
            ),
            indent=2,
            default=float,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
