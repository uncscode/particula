"""Replay charge balance and paired parcel contrasts."""

import argparse
import ctypes
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from chamber import OUT, V, dry, ref, sphere
from cloud import rise
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import qmc


@lru_cache(maxsize=1)
def kernel():
    """Build the size quadrature in temporary storage on Linux."""
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "aqueous.so"
        compiler = shutil.which("g++")
        if compiler is None:
            raise FileNotFoundError("Install g++ for the aqueous calculation")
        # Compile only the adjacent study source with fixed flags.
        subprocess.run(  # noqa: S603
            [
                compiler,
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("aqueous.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        f = ctypes.CDLL(str(library)).integrate
        f.argtypes = [ctypes.c_int] * 4 + [
            np.ctypeslib.ndpointer(np.float64, 1, flags="C_CONTIGUOUS")
        ] * 7
        return f


R = 8.314462618


def constants(temperature):
    """Evaluate equilibrium and reaction constants at cloud temperature."""
    d = 1 / temperature - 1 / 298
    a = np.array(
        [0.013, 6.6e-8, 0.0102, 1.7e-5, 1e-14, 0.011, 1.23, 2.4e4, 3.7e5, 1.5e9]
    )
    e = np.array(
        [
            1960,
            1500,
            2720,
            -450,  # NH₃ + H₂O ⇌ NH₄⁺ + OH⁻, Shah et al. (2020), Table 2
            -6710,
            5040 / 1.9872,
            6250 / 1.9872,
            0,
            -5530,
            -5280,
        ]
    )
    return (
        *list(a * np.exp(d * e)),
        0.59 * 101.325 * np.exp(4200 * (1 / temperature - 1 / 298.15)),
    )


def solve(
    i,
    nb=96,
    nt=300,
    held=False,
    am=1.0,
    length=300.0,
    mult=1.0,
    wet=0.0,
    bias=0.0,
    water=1.0,
    frac=None,
    source=None,
    follow=0.0,
):
    """Return the oxidized volume, diagnostics and the whole dry population."""
    s = ref[i]
    temperature = s["Tmin"]
    p = 0.8
    diameters, n, _ = dry(i, nb) if source is None else source
    act = s["act"] if frac is None else frac
    r0 = np.cumsum(n) - s["N"] * (1 - act)
    active = np.clip(r0, 0, n)
    q = active > 1e-10
    d = diameters[q]
    a = active[q]
    number = np.array(p * a * 1e6)
    seed = a * p * sphere(d) / V
    wt = number * d**wet
    wt /= sum(wt)
    j = np.searchsorted(np.cumsum(number), number.sum() / 2)
    atm = p * s["air"] * 1e6 * R * temperature / 101325
    par = np.array(
        [
            temperature,
            atm,
            p * s["cap"] / V,
            p * s["gasNH3"] * 1e12 * (am if am >= 0 else 1),
            water * s["water"],
            length,
            s["neutral"],
            s["o3"] * 1e-9 * atm,
            mult,
            bias,
            j,
            follow,
        ]
    )
    out = np.zeros_like(wt)
    diag = np.zeros(8)
    ret = kernel()(
        len(out),
        nt,
        int(held),
        int(am >= 0),
        par,
        np.array(constants(temperature)),
        number,
        seed,
        wt,
        out,
        diag,
    )
    if ret:
        raise ValueError((ret, i, am, held, bias, nt, diag))
    if not (
        np.isfinite(diag).all()
        and abs(out.sum() - diag[-1]) < 1e-9
        and out.min() >= 0
    ):
        raise ValueError("Invalid oxidized sulfur inventory")
    if not held:
        if not (diag[3] < 1e-8):
            raise ValueError("Sulfur budget failed")
    if am < 0:
        if not (diag[4] < 1e-8):
            raise ValueError("Nitrogen budget failed")
    gain = diag[-1] * V / p
    vol = sphere(d) + out * V / (p * a)
    dd = np.r_[np.cbrt(6 * vol / np.pi) * 1e3, diameters]
    nn = np.r_[a, n - active] * p
    pick = nn > 1e-9
    dd = dd[pick]
    nn = nn[pick]
    if not (
        abs(nn @ sphere(dd) / p - s["seed"] - gain) < 1e-6
        and abs(nn.sum() - p * s["N"]) < 1e-5
    ):
        raise ValueError("Dry volume or number changed during transfer")
    return gain, diag[2], diag[0], dd, nn


def calibrate():
    """Fit only the two 1249 model points and reserve 1306 for transfer."""
    factors = {}
    rows = []
    for name, key in [("amfit", "am"), ("kfit", "mult")]:

        def loss(m, parameter=key):
            return sum(
                np.log(
                    solve(i, held=True, **{parameter: np.exp(m)})[0]
                    / ref[i]["model"]
                )
                ** 2
                for i in (0, 1)
            )

        value = np.exp(
            minimize_scalar(loss, bounds=(-3, 6), method="bounded").x
        )
        factors[name] = {key: value}
        for i, s in enumerate(ref):
            gain, ph, peak, *_ = solve(i, held=True, **factors[name])
            rows.append((s["stage"], name, value, gain, ph, peak))
    pl.DataFrame(
        rows,
        schema=["stage", "fit", "factor", "gain", "pH", "peakN"],
        orient="row",
    ).write_csv(OUT / "fits.csv")
    return {**factors, "nominal": {}, "limited": {"am": -1.0}}


def check_ammonium_budget():
    """Isolate the prescribed ammonium source by switching off gas NH₃."""
    for i, row in enumerate(ref):
        gain, _, peak, *_ = solve(i, nb=64, nt=180, held=True, am=0, follow=1)
        # All new NH₄⁺ follows sulfate. Undo the common air-loss correction
        # on growth. The last wet midpoint approximates the final inventory.
        supplied = row["neutral"] * 0.8 * gain / V
        if not supplied > 0:
            raise ValueError("Expected positive sulfate production")
        np.testing.assert_allclose(peak, supplied, rtol=1e-5, atol=0)
        _, _, seed_only, *_ = solve(i, nb=64, nt=180, held=True, am=0, follow=0)
        np.testing.assert_equal(seed_only, 0.0)


def screen():
    """Test the published model's three diagnostics on common Sobol settings."""
    check_ammonium_budget()
    draws = qmc.Sobol(d=7, scramble=True, seed=20131120).random_base2(12)
    rows = []
    for follow in (0, 1):
        for i, s in enumerate(ref):
            peaks = []
            joint = 0
            for x in draws:
                g, ph, peak, *_ = solve(
                    i,
                    nb=64,
                    nt=180,
                    held=True,
                    am=10 ** (-1 + x[0] * 2.3),
                    mult=10 ** (-0.5 + 2 * x[1]),
                    wet=1.2 * x[2],
                    bias=1.6 * x[3] - 0.8,
                    follow=follow,
                    length=240 + 120 * x[4],
                    water=1 + (2 * x[5] - 1) * 0.05 / s["water"],
                    frac=min(0.999, s["act"] * (0.9 + 0.2 * x[6])),
                )
                if abs(g / s["model"] - 1) <= 0.2:
                    peaks.append(peak)
                    if (
                        abs(ph - s["pH"]) <= 0.2
                        and abs(peak / (s["peakNH4"] * 1e12) - 1) <= 0.25
                    ):
                        joint += 1
            rows.append(
                (
                    s["stage"],
                    follow,
                    len(draws),
                    len(peaks),
                    joint,
                    float(np.median(peaks)) if peaks else None,
                )
            )
    pl.DataFrame(
        rows,
        schema=["stage", "follow", "cases", "near", "joint", "median_peak_nh4"],
        orient="row",
    ).write_csv(OUT / "screen.csv")


u = qmc.Sobol(d=10, scramble=True, seed=124903).random_base2(8)


@lru_cache(maxsize=4)
def spec(i, j, nb):
    """Vary the seed shape while preserving its measured constraints."""
    d, n, width = dry(i, nb)
    s = ref[i]

    x = u[j]
    # Insert a shoulder, then fit half the count either side of the median
    # and tilt by log diameter to recover the third moment.
    centre = np.exp(np.log(25) + np.log(300 / 25) * x[0])
    spread = 0.08 + 0.24 * x[1]
    bump = np.exp(-0.5 * (np.log(d / centre) / spread) ** 2)
    base = np.log(np.maximum(1e-50, n)) + np.log(2 + 5 * x[2]) * bump
    lo = d < s["dry"]

    def convert(b):
        log = base + b * np.log(d / s["dry"])
        return (
            s["N"]
            * 0.5
            * np.exp(
                log - np.where(lo, logsumexp(log[lo]), logsumexp(log[~lo]))
            )
        )

    tilt = brentq(lambda b: convert(b) @ sphere(d) - s["seed"], -12.0, 12.0)
    c = convert(tilt)
    if not (
        abs(c @ sphere(d) - s["seed"]) < 1.0e-8
        and abs(c[lo].sum() / s["N"] - 0.5) < 1e-10
        and abs(c.sum() - s["N"]) < 1e-6
    ):
        raise ValueError("Seed shape violates a fitted constraint")
    return d, c, width


def pair(i, j, mode, params, delta, nb, midpoint):
    """Pair gas boundaries at fixed peak water or fixed midpoint exposure."""
    s = ref[i]
    x = u[j]
    d, n, _ = spec(i, j, nb)
    active = np.clip(np.cumsum(n) - s["N"] * (1 - s["act"]), 0, n)
    edges = np.geomspace(17, 415, nb + 1)
    med = np.exp(
        np.interp(active.sum() / 2, np.r_[0, np.cumsum(active)], np.log(edges))
    )

    def residual(a):
        return (
            np.pi
            / 6
            * (s["drop"] * 1e-6) ** 3
            * 0.8e12
            * (active @ ((d / med) ** a))
            - s["water"]
            - delta
        )

    exponent = brentq(residual, 0.0, 4.0, xtol=1e-10)
    bias = 1.6 * x[6] - 0.8
    cosine = 2 * bias / (1 + np.sqrt(1 + 8 * bias * bias))
    maximum = (
        1 if midpoint else np.sqrt(1 - cosine * cosine) * (1 + bias * cosine)
    )
    w = (1 if i == 1 else 2) * (1 + 0.3 * (x[7] - 0.5))
    temperature = 278.0 + 10 * x[9]
    k = 0.53 + 0.19 * x[8]
    sides = []
    for held in (False, True):
        gain, _, _, dry_d, num = solve(
            i,
            nb=nb,
            nt=600 if nb == 1024 else 1200,
            held=held,
            source=spec(i, j, nb),
            length=240 + 120 * x[3],
            bias=bias,
            wet=exponent,
            water=(1 + delta / s["water"]) / maximum,
            **params,
        )
        wet, number = rise(
            dry_d,
            num,
            w,
            k,
            temperature,
            spacing=0.25 if nb == 1024 else 0.125,
            height=120.0,
        )
        sides.append(
            [gain, number[-1] @ (wet[-1] >= 3), number[-1] @ (wet[-1] >= 6)]
        )
    # Match the storage precision of the original ensemble before differencing.
    dtype = np.float64 if nb == 1536 and delta else np.float32
    a, b = np.array(sides, dtype=dtype).astype(float)
    return b - a


def design(group):
    """Keep all paired settings together, including the selected edge checks."""
    if group == "edges":
        for j in [12, 10, 15, 6]:
            for delta in [-0.05, 0.05]:
                yield 1, j, "amfit", delta, 1536
        return
    size = {"midpoint": 64, "peak": 16, "fine": 12, "sample": 1}[group]
    modes = (
        ["amfit", "nominal", "kfit", "limited"]
        if group == "midpoint"
        else ["amfit", "nominal"]
    )
    for j in range(size):
        for i in [1, 2]:
            for mode in modes:
                for delta in [0.0, -0.05, 0.05] if group == "peak" else [0.0]:
                    yield i, j, mode, delta, 1536 if group == "fine" else 1024


def summarize(group, values):
    """Save medians of within-pair differences, including disjoint sizes."""
    rows = []
    for (i, j, mode, delta, _), (g, n3, n6) in zip(
        design(group), values, strict=True
    ):
        rows.append((ref[i]["stage"], j, mode, delta, g, n3, n6, n3 - n6))
    data = pl.DataFrame(
        rows,
        schema=["stage", "j", "mode", "delta", "growth", "n3", "n6", "middle"],
        orient="row",
    )
    keys = ["stage", "mode", "delta"]
    out = data.group_by(keys).agg(
        pl.len(),
        *[pl.col(k).median() for k in ("growth", "n3", "n6", "middle")],
        pl.col("n3").min().alias("min3"),
        pl.col("n3").max().alias("max3"),
    )
    out.sort(keys).write_csv(OUT / (group + ".csv"))
    if group == "peak":
        data.filter(
            (pl.col("stage") == "1249.09") & (pl.col("mode") == "amfit")
        ).write_csv(OUT / "water.csv")
    if group == "edges":
        # Match endpoint reruns to the coarse paired values from the peak sweep.
        coarse = pl.read_csv(OUT / "water.csv")
        keys = ["j", "delta"]
        edges = data.join(
            coarse,
            on=keys,
            suffix="_old",
            validate="1:1",
            maintain_order="left",
        )
        if not (edges.height == 8):
            raise ValueError("Incomplete refinement comparison")
        edges.select(
            "j",
            (pl.col("delta") + ref[1]["water"]).alias("peak"),
            dG="growth",
            dn3="n3",
            dn6="n6",
            old_dG="growth_old",
            old_dn3="n3_old",
            old_dn6="n6_old",
        ).write_csv(OUT / "edges.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=["screen", "sample", "midpoint", "peak", "fine", "edges"],
    )
    group = parser.parse_args().group
    OUT.mkdir(parents=True, exist_ok=True)
    factors = calibrate()
    if group == "screen":
        screen()
    else:
        summarize(
            group,
            (
                pair(i, j, m, factors[m], delta, nb, group == "midpoint")
                for i, j, m, delta, nb in design(group)
            ),
        )
