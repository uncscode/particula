# %% Paired cloud histories from chamber-error and entrainment scenarios.
"""Compute Monte Carlo outcomes on CUDA, reusing the registered cloud integrator."""

from pathlib import Path
import argparse
import sys
import json
import time
import numpy as np
import pandas as pd
import warp as wp
from scipy.optimize import isotonic_regression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import cloud_parcel as cloud

SEEDS = [87311, 138077, 299471, 349967, 467833, 571889, 694619, 782921]
CONFIRM_SEEDS = [
    953921,
    1033267,
    1121903,
    1245191,
    1346731,
    1453967,
    1575419,
    1689323,
]
ARMS = [
    "scan",
    "environment",
    "joint",
    "shared_scan",
    "uniform",
    "slow_growth",
    "finite_10L",
    "finite_100L",
    "finite_1000L",
    "tail",
]
MU = np.cos(np.pi / 4)


def triangular(u, lo, mode, hi):
    cut = (mode - lo) / (hi - lo)
    return np.where(
        u < cut,
        lo + np.sqrt(u * (hi - lo) * (mode - lo)),
        hi - np.sqrt((1 - u) * (hi - lo) * (hi - mode)),
    )


def inputs(u, arm):
    def draw(i, lo, mid, hi):
        return (
            lo + (hi - lo) * u[:, i]
            if arm == "uniform"
            else triangular(u[:, i], lo, mid, hi)
        )

    n = len(u)
    ones = np.ones(n)
    zeros = np.zeros(n)
    env = arm != "scan"
    scan = arm != "environment"
    vals = dict(
        water=draw(0, 0.25, 0.5, 1.0) if env else 0.5 * ones,
        replace=draw(1, 0.35, 0.5, 0.65) if env else 0.5 * ones,
        rh=draw(2, 0.35, 0.5, 0.65) if env else 0.5 * ones,
        alpha=np.exp(np.log(0.2) * u[:, 7]) if arm == "slow_growth" else ones,
    )
    for j, name in enumerate(["d", "c"]):
        vals["h_" + name] = (
            draw(3 if arm == "shared_scan" else 3 + j, -1.0, 0.0, 1.0)
            if scan
            else zeros
        )
        vals["scale_" + name] = (
            draw(5 if arm == "shared_scan" else 5 + j, 0.7, 1.0, 1.3)
            if scan
            else ones
        )
    return pd.DataFrame(vals)


def simulate(frame, arm, seed, bins, dt, dev, lookup):
    n = len(frame)
    edges = np.linspace(1.0, cloud.END, bins + 1)
    data = cloud.load()
    dry = cloud.source_radii()
    w = np.zeros((n, 2, bins))
    last = np.zeros((n, 2))
    for j, (name, k) in enumerate([("dried", "d"), ("compact", "c")]):
        v = data[name]
        fit = isotonic_regression(v[:, 3]).x
        for i, (bias, scale) in enumerate(
            zip(frame["h_" + k], frame["scale_" + k])
        ):
            x = v[:, 0] + abs(bias) * (v[:, 1 if bias > 0 else 2] - v[:, 0])
            cdf = np.interp(edges, x, fit, left=0.0) * scale
            if arm == "tail":
                # Continue the final measured secant beyond its shifted endpoint.
                slope = (fit[-1] - fit[-2]) / (x[-1] - x[-2]) * scale
                cdf = np.minimum(
                    1.0, cdf + np.maximum(0.0, edges - x[-1]) * slope
                )
            p = np.maximum(0.0, np.diff(cdf))
            last[i, j] = x[-1]
            if arm.startswith("finite_"):
                volume = int(arm.split("_")[1][:-1])
                # Independent finite aerosol samples; same environment and calibration as joint arm.
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, i, j, volume, 1949])
                )
                samples = rng.multinomial(100 * volume, np.r_[p, 1.0 - sum(p)])
                p = samples[:-1] / (100 * volume)
            w[i, j] = p
    params = np.column_stack(
        [
            np.full(n, 0.2),
            frame["replace"],
            frame.rh,
            np.zeros(n),
            np.zeros(n),
            np.full(n, 20e-6),
            np.ones(n),
            frame.alpha,
            np.full(n, 100.0),
            frame.water,
            np.ones(n),
        ]
    )
    dim = n * 2
    arr = lambda x: wp.array(np.asarray(x), dtype=wp.float64, device=dev)
    zero = lambda shape: wp.zeros(shape, dtype=wp.float64, device=dev)
    hist = zero((dim, 80, len(cloud.H)))
    rs = zero((dim, 2, bins + 1))
    ns = zero((dim, 2, bins + 1))
    wp.launch(
        cloud.evolve,
        dim,
        inputs=[
            arr(np.repeat(params, 2, axis=0)),
            arr(w.reshape(dim, bins)),
            arr((edges[1:] + edges[:-1]) / 2),
            arr(cloud.fall_speeds()),
            dry,
            cloud.HEIGHT,
            cloud.TOP_T,
            cloud.Q0,
            dt,
            zero((dim, bins + 1)),
            zero((dim, bins + 1)),
            hist,
            rs,
            ns,
        ],
        device=dev,
    )
    wp.synchronize_device(dev)
    hist = hist.numpy().reshape(n, 2, 80, -1)
    rs = rs.numpy().reshape(n, 2, 2, -1)
    ns = ns.numpy().reshape(rs.shape)
    # Empty cohort slots carry a placeholder radius after equal-mass normalization.
    ru = np.where(ns > 0, rs * 1e6, 0.0)
    assert np.all(np.isfinite(hist)), (arm, seed, "nonfinite")
    assert np.abs(hist[:, :, :, 7]).max() < 1e-11, (
        arm,
        seed,
        "budget",
        np.abs(hist[:, :, :, 7]).max(),
    )
    assert ru.max() < 500 and hist[:, :, :, 15].max() < 0.0005, (
        arm,
        seed,
        "oversize",
        ru.max(),
        hist[:, :, :, 15].max(),
        np.unravel_index(ru.argmax(), ru.shape),
    )
    q = np.interp(ru, lookup.radius_um, lookup.qext)
    tau = 500 * np.pi * (rs * rs * ns * q).sum(axis=-1)
    transmission = 100 * np.exp(-tau / MU)
    out = frame.copy()
    out["arm"] = arm
    out["seed"] = seed
    out["draw"] = np.arange(n)
    out["valid"] = np.all(
        np.isclose(
            hist[:, :, 39, 4], frame.water.to_numpy()[:, None], rtol=1e-7
        ),
        axis=1,
    )
    for j, k in enumerate(["d", "c"]):
        out["entry_N_" + k] = hist[:, j, 39, 3]
        out["N_" + k] = hist[:, j, 79, 3]
        out["tau0_" + k] = tau[:, j, 0]
        out["tau_" + k] = tau[:, j, 1]
        out["above_tail_" + k] = hist[:, j, 39, 14] > last[:, j]
        for ind, label in [(8, "settled"), (9, "sublimed"), (11, "diluted")]:
            # mg/m3 of the original, matched parcel (same dry-air basis for every sink).
            out[label + "_" + k] = (
                hist[:, j, 79, ind] * hist[:, j, 39, 13] * 1e6
            )
    out["initial_pp"] = transmission[:, 0, 0] - transmission[:, 1, 0]
    out["final_pp"] = transmission[:, 0, 1] - transmission[:, 1, 1]
    out["budget_error"] = np.abs(hist[:, :, :, 7]).max(axis=(1, 2))
    out["both_clear"] = (tau[:, 0, 1] == 0) & (tau[:, 1, 1] == 0)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--arms", nargs="+", default=ARMS)
    p.add_argument("--bins", type=int, default=128)
    p.add_argument("--dt", type=float, default=1.0)
    args = p.parse_args()
    dev = wp.get_device("cuda:0")
    assert dev.is_cuda
    lookup = pd.read_csv(ROOT / "spectral/qext.csv")
    frames = []
    start = time.monotonic()
    seeds = (CONFIRM_SEEDS if args.confirm else SEEDS)[: args.seeds]
    for seed in seeds:
        u = np.random.default_rng(seed).random((args.n, 8))
        for arm in args.arms:
            part = simulate(
                inputs(u, arm), arm, seed, args.bins, args.dt, dev, lookup
            )
            frames.append(part)
        print("completed seed", seed, flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(
        args.out, index=False, compression={"method": "gzip", "mtime": 0}
    )
    meta = dict(
        device=dev.name,
        warp=wp.__version__,
        pairs=len(out),
        bins=args.bins,
        dt=args.dt,
        seeds=seeds,
        draws_per_seed=args.n,
        arms=args.arms,
        seconds=time.monotonic() - start,
    )
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
