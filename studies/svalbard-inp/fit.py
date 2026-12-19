"""Reconstruct paired counts, the six-curve bound and four cloud inputs."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from scipy.io import netcdf_file
from scipy.optimize import brentq, linprog
from scipy.stats import binom, chi2

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/svalbard-inp"
)
with ZipFile(DATA / "source-data.zip") as book:
    with book.open("filters.csv") as stream:
        filters = pl.read_csv(stream, null_values=["nan"])
    with (
        book.open("Fig02_nm_ns.nc") as stream,
        netcdf_file(BytesIO(stream.read()), mmap=False) as f,
    ):
        soil_t = f.variables["T"][:].astype(float)
        soil_m = f.variables["n_m"][:].astype(float)


def saved(name):
    """Read one table of reviewed values for comparison."""
    with (
        ZipFile(DATA / "figure-data.zip") as book,
        book.open(name + ".csv") as stream,
    ):
        return pl.read_csv(stream)


def reconstruct():
    """Select the nearest integer count and dilution on the log axis."""
    values = []
    for row in filters.iter_rows(named=True):
        if row["pixel"] is None:
            values.append(np.nan)
            continue
        reading = 10 ** ((177.6 - row["pixel"]) / 92.25)
        candidates = []
        for d in [1, 10, 100]:
            k = round(-49 * np.expm1(-5e-6 * row["Cv"] * reading / d))
            if 0 < k < 49:
                concentration = -np.log1p(-k / 49) * d / (row["Cv"] * 5e-6)
                candidates.append(
                    (
                        abs(92.25 * np.log10(concentration / reading)),
                        d,
                        k,
                        concentration,
                    )
                )
        _, d, k, n = min(candidates)
        np.testing.assert_(((d, k) == (row["dilution"], row["k"])))
        values.append(n)
    np.testing.assert_allclose(
        values, filters["reconstructed"].to_numpy(), rtol=1e-12
    )
    return np.asarray(values).reshape(6, 7)


def sources(temperature):
    """Five measured soil activities and the Kawai law in sites per gram."""
    a = np.array([np.interp(-temperature, -soil_t[1:], x[1:]) for x in soil_m])
    return np.vstack([a, kawai(temperature)])


def kawai(temperature):
    """Compute Kawai et al. Arctic dust activity in sites per gram."""
    return np.exp(
        -0.0244 * temperature * temperature - 1.82 * temperature - 8.2
    ) - 72000 * temperature**3 * (
        -np.expm1(
            -np.exp(
                -0.012 * temperature * temperature - 3.4 * temperature - 21.6
            )
        )
    )


def activity(x, n):
    """Normalize each size and source to unit activity at −20 °C."""
    m = np.pi / 6 * 2650 * 1000 * (np.geomspace(0.1, 10, n) * 1e-6) ** 3
    a = -np.expm1(-sources(-x)[:, :, None] * m[None, None, :])
    a = a.transpose(1, 0, 2).reshape(len(x), -1)
    ref = -np.expm1(-sources(np.array([-20.0])) * m[None, :]).ravel()
    return a / ref


def fit(n):
    """Maximize the dust share while preserving a monotone remainder."""
    s = activity(temperature, n)
    d = np.diff(s, axis=0, prepend=0.0)
    b = np.diff(v, prepend=0.0)
    r = linprog(
        -s[4],
        A_ub=d,
        b_ub=b,
        bounds=(0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    np.testing.assert_((r.success))
    scale = r.x
    remaining = v - s @ scale
    np.testing.assert_((min(np.diff(remaining, prepend=0.0)) > -1e-9))
    remaining = np.maximum.accumulate(np.maximum(remaining, 0))
    return scale, remaining


def interp(x, y, law):
    """Interpolate in log space only above a positive lower value."""
    indices = np.clip(np.searchsorted(temperature, x, side="left"), 1, 6)
    a, b = temperature[indices - 1], temperature[indices]
    f = (x - a) / (b - a)
    left, r = y[indices - 1], y[indices]
    if law == "log":
        ok = left > 1e-10
        z = left + f * (r - left)
        z[ok] = left[ok] * (r[ok] / left[ok]) ** f[ok]
        return z
    return left + (r - left) * f


@lru_cache(None)
def bound(w, c, ratio):
    # Under null exists u = expected warm frozen proportion, at which the
    # cold success probability is at most 1-(1-u)^ratio.
    """Bound the joint tail using the two marginal binomial tails."""

    def hot(u):
        return binom.cdf(w, 49, u)

    def cold(u):
        return (
            binom.sf(c - 1, 49, -np.expm1(ratio * np.log1p(-u)))
            if u < 1
            else 1.0
        )

    u = brentq(lambda p: hot(p) - cold(p), 0, 1, xtol=1e-14)
    return min(1.0, 2 * max(hot(u), cold(u)))


def pool(values):
    """Combine independent filter probabilities with Fisher’s method."""
    return chi2.sf(-2 * np.log(values).sum(), 2 * len(values))


temperature = np.arange(10.0, 25.1, 2.5)
values = reconstruct()
v = values[1]
reference = saved("reference")
for func, col, tol in [
    (np.nanmean, "observed", 5e-7),
    (np.nanmin, "lower", 5e-10),
    (np.nanmax, "upper", 5e-10),
]:
    np.testing.assert_allclose(
        func(values[:, ::2], axis=0), reference[col], rtol=0, atol=tol
    )
pairs = values[:5, [1, 4]]
np.testing.assert_allclose(
    pairs, saved("pairs").select("n125", "n20").to_numpy()
)
ratio = pairs[:, 1].mean() / pairs[:, 0].mean()


def limit(offset):
    """Bound the paired increase under a common temperature offset."""
    curves = sources(np.array([-12.5, -20.0]) + offset)
    return max(curves[:, 1] / curves[:, 0])


print("Ratio of means, activity bound", ratio, limit(0))
np.testing.assert_allclose(
    [ratio, limit(0)], saved("rise").select("ratio", "max_ratio").row(0)
)
# Conservative, one-sided binomial tails at the inferred dilution on each plate.
for i, r in enumerate([limit(0), max(map(limit, np.arange(-1, 1.1, 0.5)))]):
    probs = []
    for j in range(5):
        warm, cold = [filters.row(7 * j + k, named=True) for k in (1, 4)]
        probs.append(
            bound(warm["k"], cold["k"], r * warm["dilution"] / cold["dilution"])
        )
    print(
        "Combined tail with and without filter I", pool(probs), pool(probs[1:])
    )
    np.testing.assert_allclose(
        [r, *probs, pool(probs), pool(probs[1:])], saved("counting").row(i)
    )
scale, residual = fit(192)
x = np.arange(1000, 2501) / 100.0
known = activity(x, 192) @ scale
expected = saved("curves")
np.testing.assert_allclose(known, expected["known"], atol=1e-10)
for law in ["log", "linear"]:
    for key, y in [
        ("direct", interp(x, v, law)),
        ("mixed", known + interp(x, residual, law)),
    ]:
        np.testing.assert_allclose(y[::250], v, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            y, expected[key + "_" + law], rtol=0, atol=1e-10
        )
        np.testing.assert_((np.min(np.diff(y)) >= -1e-12))
print("Maximum tested contribution at -20 C", known[1000], known[1000] / v[4])
