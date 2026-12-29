"""Regenerate the public tables from impact efficiencies, weather and digitizations."""

import numpy as np
import polars as pl
from column import (
    WN,
    A,
    B,
    C,
    D,
    N,
    allocate,
    cells,
    nodes,
    props,
    run,
    table,
    weather,
)
from reservoir import calc
from scipy.optimize import brentq, least_squares
from scipy.stats import qmc


def capture():
    """Integrate over the 80 diameter nodes for each of two independent repeats."""
    wet = 1.0
    d, weights = nodes(5)
    efficiencies = np.load("efficiencies.npy")
    assert efficiencies.shape == (2, 16, 80)
    r, (z, dm, v, dt, rh) = run(d, wet, nz=496)
    p, T = weather(z, wet)[:2]
    rho, visc = props(z, wet)[:2]
    vol = np.pi * (d * 0.001) ** 3 / 6
    dv = 118 / 760 * 1.0e-4 * (T / 296) ** 1.75 * 101325 / p
    x = (visc / rho / dv)[:, None] ** (1 / 3) * np.sqrt(
        (rho / visc)[:, None] * v * dm
    )
    kg = (
        2
        * dv[:, None]
        * np.where(x < 1.4, 1 + 0.108 * x**2, 0.78 + 0.308 * x)
        / dm
    )
    swept = kg * np.pi * dm**2 * dt * (0.001 / vol)
    gas = (p / (8.314 * T) * 35.45e-6) @ swept
    geo = 1.5 / d * (dm / (d * 0.001)) ** 2 * v * dt

    data = {**r, "weights": weights, "efficiency": efficiencies.mean(0)}
    rows = []
    for rep, E in enumerate(efficiencies):
        s = (geo.reshape(16, 31, -1).sum(1) * E).sum(0)
        # Both supplies decrease with size, so filling small classes
        # first maximizes their common upper envelope.
        assert all(np.all(np.diff(y) < 0) for y in [s, gas, r["t_s"]])
        for skew in [-1.0, 0.0, 1.0]:
            # ±1 weights shift counts toward one edge of each bin
            wk = weights * (
                1 + skew * np.tile(np.polynomial.legendre.leggauss(5)[0], 16)
            )
            width = (wk * vol * 1e3 / 0.0054).reshape(16, 5).sum(1)
            wbin = (wk * vol * 1e3 / 0.0054) / np.repeat(width, 5)
            m = cells["D"].to_numpy()
            mult = np.round(d.reshape(16, 5)[:, 2], 5)[:, None] == m
            n = cells["n"].to_numpy()
            y = lambda delta: width * (mult @ np.maximum(1, n - delta))
            offset = brentq(lambda b: sum(y(b)) - 1.03, -50.0, 50.0)
            lo = y(50.0)
            hi = y(-50.0)
            event = y(offset)
            for kind in ["event", "ordered", "unrestricted"]:
                depth = 0.08
                yy = {
                    "event": event / 1.03,
                    "ordered": allocate(-width, lo, hi, 1.03) / 1.03,
                    "unrestricted": allocate(-width, np.zeros(16), hi, depth)
                    / depth,
                }[kind]
                # Verify that all first-fraction amounts fit the storm totals simultaneously
                assert np.maximum(yy * depth, lo).sum() <= 1.03 + 1.0e-9
                w = np.repeat(yy, 5) * wbin
                assert np.isclose(sum(w), 1)
                if skew == 0.0:
                    data[kind] = w
                rows.append(
                    dict(
                        rep=rep,
                        skew=skew,
                        kind=kind,
                        Na=s @ w * B / N,
                        Cl=s @ w * A / C,
                        ppt=(C - A * min(s @ w, WN / 1.2)) / (gas @ w),
                        DH=1 / (w @ (1 / d)),
                        t=r["t_s"] @ w,
                        top=r["water_factor"] @ w,
                    )
                )

    result = pl.DataFrame(rows).sort("rep", "skew", "kind")
    ref = table("capture", "figure")
    assert result.select("rep", "skew", "kind").equals(
        ref.select("rep", "skew", "kind")
    )
    for key in ("Na", "Cl", "ppt", "DH", "t", "top"):
        np.testing.assert_allclose(result[key], ref[key], rtol=1e-6)
    print(result.filter(pl.col("skew") == 0))
    return data


def capacity(area):
    """Translate the ±50 count allowance to per-class count bounds."""
    n = cells["n"].to_numpy()
    matrix = D[:, None] == cells["D"].to_numpy()
    volume = D**3 * np.pi / 6 / area

    def amount(delta):
        return volume * (matrix @ np.maximum(1, n - delta))

    offset = brentq(lambda k: sum(amount(k)) - 1.03, -50.0, 50.0)
    return np.array([amount(50.0), amount(-50.0), amount(offset)]) / volume


def source(a, draw, gradient, burst):
    """Match first depth and select feasible storm releases from a Sobol design."""
    depth = 0.06 + 0.04 * draw[0]
    rate = 1.128 + (draw[1] - 0.5) * 4 * 2 / 375
    duration = depth * 3600 / rate
    tau = 60 * 15 ** draw[2]
    # Correlated perturbation, event amount fixed. Count uncertainty is a bounded stress.
    skew = 2 * draw[3] - 1
    area = 5000 + 400 * draw[4]
    wt = a["weights"] * (
        1 + skew * np.tile(np.polynomial.legendre.leggauss(5)[0], 16)
    )
    vol = wt * (a["diameter"] ** 3 * np.pi / 6 / area)
    width = vol.reshape(16, 5).sum(1)
    lo, hi, mid = capacity(area)
    lower = lo * width
    upper = hi * width
    # Feasible y using a segment between the calibrated spectrum and a random feasible vertex
    # (both conserve volume). Shift calibrated counts for within-bin size.
    v = np.clip(mid * width, lower, upper)
    assert sum(lower) < 1.03 < sum(upper)
    slack = upper - v if sum(v) < 1.03 else v - lower
    v += slack * ((1.03 - sum(v)) / sum(slack))
    order = np.argsort(draw[10:26])
    slack = (upper - lower)[order]
    vtx = lower.copy()
    vtx[order] += np.clip(
        1.03 - sum(lower) - np.r_[0.0, np.cumsum(slack)[:-1]], 0, slack
    )
    evt = v * (1 - draw[5]) + vtx * draw[5]
    y = np.repeat(evt / width, 5) * vol
    assert np.isclose(y.sum(), 1.03)

    start = arrivals(a, gradient)
    portion = np.clip((1 - start / duration) / burst, 0.0, 1.0)
    f = depth / (y @ portion)
    if f >= 1 or not np.any(
        (start < duration) & (start + duration * burst >= duration)
    ):
        return None
    w = y * portion * f / depth
    assert np.isclose(sum(w), 1) and np.max(w * depth - y) < 1e-9
    assert max(start) + duration < 7980
    assert np.isclose(
        sum(y * f * (1 - portion)) + sum(y * (1 - f)) + depth, 1.03
    )
    return w, depth, tau, duration, start, duration * burst


def arrivals(a, gradient):
    """Use minutes per km, path displacements in metres and elapsed seconds."""
    start = a["t_s"] - 0.06 * (gradient @ np.stack([a["east_m"], a["north_m"]]))
    return start - start.min()


def planes(radius):
    """Reconstruct the spatial gradient of first rain from six-minute gauges."""
    t = table("stations").filter(
        (pl.col("km") < radius) & pl.col("offset1").is_not_null()
    )
    x = np.c_[np.ones(len(t)), t["E"], t["N"]]
    y = t["offset1"].to_numpy()

    def plane(x, y):
        return least_squares(
            lambda b: x @ b - y, np.zeros(3), loss="soft_l1", f_scale=6.0
        ).x

    b = plane(x, y)
    loo = np.array(
        [
            x[i] @ plane(np.delete(x, i, 0), np.delete(y, i))
            for i in range(len(y))
        ]
    )
    ref = (
        table("fronts", "figure")
        .filter(pl.col("km") == radius)
        .row(0, named=True)
    )
    np.testing.assert_allclose(
        [*b[1:], np.abs(loo - y).mean()],
        [ref["east_min_km"], ref["north_min_km"], ref["MAE"]],
        rtol=1e-5,
    )
    return x, y, b[1:]


def fit(X, y):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(300):
        w = 1 / np.sqrt(1 + ((X @ beta - y) / 6.0) ** 2)
        upd = np.linalg.lstsq(X * w[:, None] ** 0.5, y * w**0.5, rcond=None)[0]
        if max(abs(upd - beta)) < 1e-8:
            return upd
        beta = upd
    return beta


def switches(a):
    """Vary station sets and delay the gate, counting only measured water."""
    rng = np.random.default_rng(1106)
    size = a["diameter"]
    storm = 1.03 * a["event"]
    depth = 0.08
    duration = 3600 * depth / 1.128
    width = duration * 0.2
    ref = table("switch", "figure")
    for radius in (20, 30):
        x, y, _ = planes(radius)
        records = []
        # Consume the complete original station bootstrap before changing radius.
        for i in range(1024):
            b = rng.integers(len(y), size=len(y))
            if np.linalg.matrix_rank(x[b]) < 3:
                continue
            offsets = (y + rng.uniform(-3, 3, size=len(y)))[b]
            if i >= 708:
                continue
            start = arrivals(a, fit(x[b], offsets)[1:])
            for delay in (0, 30, 90):
                stop = delay + duration
                low = np.clip((delay - start) / width, 0, 1)
                high = np.clip((stop - start) / width, 0, 1)
                available = storm @ (high - low)
                if (
                    available <= depth
                    or stop + max(start) >= 7980
                    or not np.any(
                        (start < stop) & (start + width >= stop) & (storm > 0)
                    )
                ):
                    continue
                water = storm * (high - low) * (depth / available)
                assert np.isclose(sum(water), depth)
                # Weight expected optical counts in the first minute by bin-center volume.
                frac = np.clip((delay + 60 - start) / width, 0, 1) - low
                beam = (storm * frac / size**3).reshape(16, 5).sum(1) * D**3
                early = beam[:4].sum() > 0.5 * beam.sum()
                full = water[:20].sum() > 0.5 * depth
                records.append((i, delay, bool(early), bool(full)))
        original = {i: full for i, d, _, full in records if d == 0}
        for lag in [0, 30, 90]:
            z = [(early, full) for _, d, early, full in records if d == lag]
            expected = ref.filter(
                (pl.col("lag") == lag) & (pl.col("radius") == radius)
            )
            actual = [len(z), *np.sum(z, axis=0)]
            np.testing.assert_array_equal(
                actual,
                expected.select("ok", "early_majority", "majority").row(0),
            )
            flips = [
                full != original[i]
                for i, d, _, full in records
                if d == lag and i in original
            ]
            assert (len(flips), sum(flips)) == expected.select(
                "pairs", "flip"
            ).row(0)
            missed = sum(early and not full for early, full in z)
            print(radius, lag, actual, "early positives lost by switch", missed)
            if radius == 30 and lag == 0:
                assert missed == 114


def ensembles(a):
    """Check the fitted bounds, gas percentiles and cumulative spectra."""
    population = qmc.Sobol(26, seed=11032022).random_base2(9)
    ref = table("bursts", "figure")
    for radius in (20, 30):
        _, _, gradient = planes(radius)
        for label, n, burst, resolution in [
            ("fitted", 256, 1.0, (160, 64, 4)),
            ("bursts", 256, 0.2, (160, 64, 4)),
            ("check", 32, 0.2, (320, 128, 2)),
        ]:
            samples = []
            curves = []
            paired = table("resolution", "figure").filter(
                pl.col("front") == radius
            )
            for idx, draw in enumerate(population[:n]):
                case = source(a, draw, gradient, burst)
                if case is None:
                    continue
                w = case[0]
                samples.append(calc(a, *case, *resolution)[:3])
                if label != "fitted" and idx < 32:
                    prefix = "fine" if label == "check" else "base"
                    check = paired.filter(pl.col("i") == idx).select(
                        prefix + "_Na", prefix + "_ppt"
                    )
                    assert len(check) == 1
                    np.testing.assert_allclose(
                        samples[-1][[0, 2]], check.row(0), rtol=1e-6
                    )
                curves.append(np.r_[0.0, np.cumsum(w.reshape(16, 5).sum(1))])
            row = ref.filter(
                (pl.col("front") == radius) & (pl.col("fit") == label)
            ).row(0, named=True)
            print(label, radius, len(samples), flush=True)
            assert len(samples) == row["allowed"]
            if not samples:
                continue
            values = np.array(samples)
            actual = [
                *np.median(values[:, :2], axis=0),
                *np.percentile(values[:, 2], [5, 50, 95]),
            ]
            np.testing.assert_allclose(
                actual,
                [row[k] for k in ["Na50", "Cl50", "ppt5", "ppt50", "ppt95"]],
                rtol=1e-6,
            )
            if label == "bursts":
                saved = table("water", "figure").filter(
                    pl.col("radius_km") == radius
                )
                np.testing.assert_allclose(
                    np.percentile(curves, [5, 50, 95], axis=0).T,
                    saved.select("q05", "q50", "q95").to_numpy(),
                    atol=1e-10,
                )
                print("Median below 0.75 mm", np.median(np.array(curves)[:, 4]))


if __name__ == "__main__":
    flights, _ = run(D)
    archived = table("flight", "figure")
    for key in archived.columns:
        np.testing.assert_allclose(flights[key], archived[key], rtol=1e-9)
    data = capture()
    for row in table("air", "figure").iter_rows(named=True):
        tau = row["tau_s"]
        got = calc(
            data,
            data["unrestricted"],
            0.08,
            np.inf if tau < 0 else tau,
            3600 * 0.08 / 1.128,
            nz=240,
            ng=96,
            gate=2.0,
            feedback=row["feedback"],
        )
        np.testing.assert_allclose(
            got,
            [row[k] for k in ["Na", "Cl", "HCl_ppt", "top_water", "cooling"]],
            rtol=1e-6,
        )
    switches(data)
    ensembles(data)
