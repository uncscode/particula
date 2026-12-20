"""Repeat the Mount Helmos parcel experiments on CUDA, one stage at a time."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from particula.dynamics.parcel import (
    RD,
    RHO_W,
    RV,
    ParcelInitialState,
    ParcelROS3,
    _saturation_pressure,
    run_parcel,
)
from particula.particles import get_kappa_kohler_critical_dry_diameter as cutoff
from scipy.optimize import curve_fit, least_squares
from scipy.special import expit, ndtr, ndtri

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/helmos-activation"
)
OUT = Path(".artifacts/helmos-activation")


def read(table, kind="source"):
    """Read one table from the public archive."""
    with ZipFile(DATA / f"{kind}-data.zip") as z, z.open(table + ".csv") as f:
        return pl.read_csv(f)


sizes = read("sizes")
diam = sizes["nm"].to_numpy()
forcing = read("forcing")


@lru_cache(None)
def inputs(i):
    """Project signed bins onto nonnegative counts at fixed summit total."""
    r = forcing.filter(i=i).row(0, named=True)
    n = np.maximum(sizes[f"event{i}"].to_numpy(), 0.0)
    n *= r["Ntot_HAC_amb"] / n.sum()
    return r, n, sizes["activated"].to_numpy()


def kel(t):
    """Return the Kelvin length in meters at temperature t in K."""
    return 4 * 0.072 / (461.5 * t * 1000)


def dry(t, k, pct):
    """Return the critical dry diameter in nm for supersaturation in percent."""
    return cutoff(k, 1 + pct * 0.01, kel(t)) * 1e9


def added(mode):
    """Allocate the missing number to measured bins or a lognormal mode."""
    if mode == 0:
        return inputs(0)[2]
    edge = np.sqrt(diam[:-1] * diam[1:])
    return np.diff(ndtr(np.log(np.r_[0.001, edge, 1e5] / mode) / np.log(1.30)))


def scan(count, matrix, frac=0.5):
    """Interpolate the level activating half the sampled number."""
    y = matrix @ count
    tgt = count.sum() * frac
    return (
        np.interp(tgt, y, np.arange(1, 11) / 10)
        if y[0] < tgt <= y[-1]
        else -1.0
    )


def simulate(
    r, d, n, k, w, rtol=1e-5, height=100, steps=100, device="cuda:0", rh=0.99
):
    """Follow one kg of dry air with a fixed inventory of nuclei."""
    t = r["Tair_Avg"] + 273.15
    p = r["P"] * 100
    e = rh * _saturation_pressure(t)
    v = RD / RV * e / (p - e)
    v0 = (RD + RV * v) * t / p
    dry_r = d * 5e-10
    number = n * 1e6 * v0
    ic = ParcelInitialState(dry_r, number, k, p, t, v)
    state = run_parcel(
        ic,
        device=device,
        updraft=float(w),
        timestep=height / (steps * w),
        steps=steps,
        adaptive=ParcelROS3(rtol=rtol),
    )
    wet = state.wet_radius
    water = state.vapor + 4 * np.pi / 3 * RHO_W * ((wet**3 - dry_r**3) @ number)
    err = np.ptp(water)
    if not (np.all(wet >= dry_r) and err < 1e-09 and (min(state.vapor) > 0)):
        raise ValueError("Invalid water budget or wet radius")
    peak = int(np.argmax(state.supersaturation))
    if not (0 < peak < steps):
        raise ValueError("Unbracketed supersaturation peak")
    factor = v0 / state.volume[-1]
    drop = wet[-1] * 2e6 >= 3
    de = wet[-1] * 2e6
    q = n * drop
    out = dict(
        water_err=err,
        S=100 * state.supersaturation[peak],
        z=peak * height / steps,
        N3=drop @ n * factor,
        N10=(de >= 10) @ n * factor,
        Re=0.5 * (q @ de**3) / (q @ de**2) if q.sum() > 0 else 0,
        expansion=factor,
        L=1000 * state.liquid[-1] / state.volume[-1],
    )
    return out, de


@lru_cache(None)
def nodes(m):
    """Subdivide each interior bin while preserving dry volume."""
    if m == 1:
        return diam, np.arange(len(diam))
    q = (np.arange(m) + 0.5) / m - 0.5
    centers = diam[1:-1, None] * np.exp(q[None, :] * np.log(800 / 10) / 39)
    centers *= diam[1:-1, None] / np.cbrt(np.mean(centers**3, axis=1))[:, None]
    d = np.r_[diam[0], centers.ravel(), diam[-1]]
    idx = np.r_[0, np.repeat(np.arange(1, 39), m), 39]
    return d, idx


@lru_cache(None)
def counter(i, k, m):
    """Map dry diameter to activation at each nominal counter setting."""
    d, _ = nodes(m)
    t = inputs(i)[0]["Activation_Temperature"]
    return np.array([d >= dry(t, k, s) for s in np.arange(1, 11) / 10], float)


def path(job, m=3, rtol=1e-5, steps=90, device="cuda:0", height=180):
    """Return the expanded inventory and the subset entering the inlet."""
    i, mode, mult, k, speed, num, vel = job
    r, n, _ = inputs(i)
    d, idx = nodes(m)
    orig = (n + mult * r["D"] * added(mode)) * num
    inc = orig[idx] / np.bincount(idx)[idx]
    if not (
        np.isclose(inc.sum(), orig.sum(), rtol=1e-12)
        and np.isclose(inc @ d**3, orig @ diam**3, rtol=1e-12)
    ):
        raise ValueError("Dry inventory changed on refinement")
    w = r["sw"] * speed * vel
    o, de = simulate(r, d, inc, k, w, rtol, height, steps, device)
    end = inc * o["expansion"]
    left = end * (de < 10)
    o["dV"] = inc.sum() - r["Ntot_VL_amb"]
    if not (abs(end.sum() - left.sum() - o["N10"]) < 1e-06):
        raise ValueError("Inlet inventory does not close")
    return o, left, de, end


def quant(n):
    """Sample equal-probability intervals of a unit half-normal."""
    return ndtri(0.5 + 0.5 * (np.arange(n) + 0.5) / n)


def sigmoid(params, x):
    """Evaluate the counter fit at positive supersaturations."""
    amplitude, s, b = params
    return amplitude * expit(b * np.log(x / s))


def fit(y):
    """Fit a positive amplitude, midpoint and slope magnitude."""
    grid = np.arange(1, 11) / 10
    res = least_squares(
        lambda p: sigmoid(p, grid) - y,
        [max(y), 0.6, 5],
        bounds=([1.0e-5, 0.01, 0.2], [max(3 * y[-1], 1), 2.0, 40.0]),
    )
    if not res.success:
        raise ValueError(res.message)
    return res.x


# Height (m), speed nodes, subdivisions, integration intervals, ROS3 tolerance.
STAGES = {
    "headline": (180, 33, 14, 360, 1e-6),
    "check21": (180, 21, 6, 180, 3e-6),
    "challenge": (155, 33, 14, 360, 1e-6),
    "factor": (155, 21, 9, 180, 2e-6),
    "screen": (180, 1, 1, 90, 1e-5),
}


def cases(stage):
    """Yield event, dry mode (nm), amount, kappa and speed factor."""
    if stage == "screen":
        for i, k, w in product(
            range(12),
            [0.21, 0.15, 0.27, 0.1, 0.4],
            [0.7, 0.476, 1.0, 0.32, 1.4],
        ):
            yield i, 0, 0.0, k, w
            for mode, mult in product(
                [0, 75, 115, 180], [0.25, 0.5, 0.75, 1.0, 1.25]
            ):
                yield i, mode, mult, k, w
        return
    if stage in ("factor", "challenge"):
        for mode in [75, 180]:
            yield 2, mode, 0.75, 0.27, 0.7
    for code in range(8) if stage == "factor" else [0, 7]:
        yield (
            3,
            180 if code & 1 else 115,
            1.0 if code & 2 else 0.5,
            0.27,
            0.476 if code & 4 else 1.0,
        )


def experiment(case, stage):
    """Grow, sample, then count the same inventory across rising speeds."""
    i, mode, mult, k, speed = case
    height, paths, m, steps, tol = STAGES[stage]
    speeds = [speed] if paths == 1 else speed * quant(paths) / 0.7
    result = dict(i=i, mode=mode, mult=mult, k=k, speed=speed)
    drift = 0.0
    for num, vel, label in [
        (1.0, 1.0, "base"),
        (1.1, 1.0, "dnum"),
        (1.0, 1.1, "dvel"),
    ]:
        counts, peaks, liquid, radii = [], [], [], []
        second, third, left = [], [], []
        for g in speeds:
            job = (i, mode, mult, k, float(g), num, vel)
            o, sampled, de, end = path(
                job, m=m, height=height, steps=steps, rtol=tol
            )
            drift = max(drift, o["water_err"])
            counts.append(o["N3"])
            if label != "base":
                continue
            drop = de >= 3
            left.append(sampled)
            peaks.append(o["S"])
            liquid.append(o["L"])
            second.append(end[drop] @ de[drop] ** 2)
            third.append(end[drop] @ de[drop] ** 3)
            radii.append(o["Re"])
        if label != "base":
            result[label] = np.mean(counts) - result["N3"]
            continue
        survivors = np.mean(left, axis=0)
        matrix = counter(i, k, m)
        y = matrix @ survivors
        radius = radii[0]
        if paths > 1:
            if height == 180:
                radius = sum(liquid) / np.sum(np.array(liquid) / radii)
            else:
                radius = 0.5 * sum(third) / sum(second)
        _, idx = nodes(m)
        n = inputs(i)[1]
        dist = abs(np.bincount(idx, weights=survivors) - n).sum() / n.sum()
        result.update(
            N3=np.mean(counts),
            S=np.mean(peaks),
            Re=radius,
            Rmean=np.mean(radii),
            dist=dist,
            sample=scan(survivors, matrix),
            dV=o["dV"],
        )
        if stage == "screen":
            break
        if stage == "challenge":
            # Match the independent fit used for the fine 155 m endpoints.
            midpoint = curve_fit(
                lambda x, amplitude, s, b: amplitude / (1 + (x / s) ** (-b)),
                np.arange(1, 11) * 0.1,
                y,
                p0=[150, 0.7, 5],
                maxfev=5000,
            )[0][1]
        else:
            midpoint = fit(y)[1]
        result.update(
            fitS=midpoint, **{f"ccn{j}": v for j, v in enumerate(y, 1)}
        )
    result["water_error"] = drift
    return result


def check(frame, stage):
    """Compare diagnostics in the published case order."""
    if stage == "screen":
        z = frame.join(forcing, on="i", validate="m:1")
        passed = np.ones(len(z), bool)
        screens = read("screens", "figure")
        for field, error, threshold in [
            ("count", z["N3"] / z["D"] - 1, 0.158),
            ("nr", z["Re"] / z["R"] - 1, 0.10),
            ("nrs", z["dist"], 0.2),
            ("good", z["sample"] - z["sx"], 0.1),
        ]:
            passed &= abs(error.to_numpy()) <= threshold
            np.testing.assert_array_equal(
                np.bincount(z["i"].to_numpy()[passed], minlength=len(screens)),
                screens[field].to_numpy(),
            )
            print("remaining", passed.sum())
        if not (len(z) == 6300 and passed.sum() == 359):
            raise ValueError("Screening totals changed")
        return
    columns = ["N3", "S", "Re", "fitS", "dnum", "dvel"]
    if stage in ("headline", "check21"):
        saved = read(
            "mix33" if stage == "headline" else "mix21", "figure"
        ).select(columns)
        if stage == "headline":
            table = read("scan", "figure")
            np.testing.assert_allclose(
                frame.select([f"ccn{j}" for j in range(1, 11)]).to_numpy().T,
                table.select("a", "b").to_numpy(),
                atol=1e-7,
                rtol=1e-7,
            )
    elif stage == "challenge":
        saved = read("challenge", "figure").select(
            "n", "peak", "radius", "hardS", "number", "ascent"
        )
    else:
        saved = read("factor", "figure").select(
            "N", "S", "R", "sfit", "dnum", "dvel"
        )
    np.testing.assert_allclose(
        frame.select(columns).to_numpy(), saved.to_numpy(), atol=1e-7, rtol=1e-7
    )
    print("Matched", stage, "maximum water drift", frame["water_error"].max())


def main():
    """Run a complete stage and retain a compact summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    stage = parser.parse_args().stage
    results = []
    for case in cases(stage):
        results.append(experiment(case, stage))
        if len(results) % 100 == 0 or stage != "screen":
            print(stage, len(results), case, results[-1]["N3"], flush=True)
    frame = pl.DataFrame(results)
    OUT.mkdir(exist_ok=True, parents=True)
    frame.write_csv(OUT / (stage + ".csv"))
    check(frame, stage)


if __name__ == "__main__":
    main()
