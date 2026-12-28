"""Simulate ammonium nitrate loss in a continuous-flow CCN counter."""

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from particula.particles.properties.kappa_kohler import (
    get_kappa_kohler_critical_dry_diameter as threshold,
)
from particula.particles.properties.kelvin_effect_module import (
    get_kelvin_radius,
)
from particula.util.constants import GAS_CONSTANT as R
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import qmc

ARCHIVE = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/romakkaniemi-counter/counter.zip"
)


def read(name):
    """Load one numeric table from the public archive."""
    with ZipFile(ARCHIVE) as archive, archive.open(name + ".csv") as file:
        return pl.read_csv(file)


def dry(k, s):
    """Return the equilibrium dry threshold in nm for s in percent."""
    return 1.0e9 * threshold(k, 1.0 + np.asarray(s) / 100.0, 2.1e-9)


def calibration():
    """Fit effective hygroscopicity to the fixed-mass nodes."""
    nodes = read("models")

    def obj(k):
        return np.mean(
            (dry(k, nodes["red_s_pct"].to_numpy()) - nodes["red_nm"].to_numpy())
            ** 2
        )

    result = minimize_scalar(
        obj, bounds=(0.2, 1.5), method="bounded", options={"xatol": 1.0e-13}
    )
    if not (result.success):
        raise ValueError("Failed check: result.success")
    return result.x, np.sqrt(result.fun)


def response(n, core, flow):
    """Return the annular diffusion solution for two inlet profiles."""
    # cells in r/R, do not smear core area into nonoverlapping rings
    edges = np.arange(n + 1) / n
    r = (edges[1:] + edges[:-1]) / 2
    u = 1 - (flow == "poiseuille") * r**2
    m = r * u / n
    interior = edges[1:-1] * n
    diag = -(np.r_[0, interior] + np.r_[interior, 2 * n]) / m
    lam, v = eigh_tridiagonal(diag, interior / np.sqrt(m[1:] * m[:-1]))
    if not (np.max(lam) < 0):
        raise ValueError("Failed check: np.max(lam) < 0")
    f = np.clip((core**2 - edges[:-1] ** 2) / np.diff(edges**2), 0, 1)
    initial = np.column_stack((np.ones(n), f))
    b = v.T @ (initial * np.sqrt(m[:, None]))
    center = v[0] / np.sqrt(m[0])
    mean = (v.T @ (f * np.sqrt(m))) / (f @ m)
    weights = (
        (np.stack([center, mean])[:, :, None] * b)
        .transpose(1, 0, 2)
        .reshape(n, 4)
    )

    def pred(z, scale):
        return np.exp(np.outer(np.maximum(z, 0) * scale, lam)) @ weights

    return pred


def fit(n=128, width=2.3, flow="poiseuille"):
    """Fit the inverse length scale to centerline gas attenuation."""
    z, g = read("wall").to_numpy().T
    p = response(n, width / 11.5, flow)

    def obj(k):
        return np.mean(np.log(p(z, k)[:, 0] / g) ** 2)

    f = minimize_scalar(obj, bounds=(0.1, 20), method="bounded")
    if not (f.success):
        raise ValueError("Failed check: f.success")
    return p, f.x, np.sqrt(f.fun)


@dataclass(frozen=True)
class Case:
    """Specify a single transit in SI units with sizes in nm and gas in ppb."""

    s: float = 0.4
    T: float = 298.15
    core: float = 0.1  # HNO3 ppb
    base: float = 0.1  # NH3 ppb
    sheath: float = 1.0  # ratio to sample
    alpha: float = 1.0
    tau: float = 11.7
    onset: float = 0.0  # m
    h0: float = 0.65
    G: float = 1.1e-10  # m2/s
    k: float = 0.6410820944
    threshold: float = 1000.0
    noflux: bool = False
    rtol: float = 2e-6
    method: str = "LSODA"
    limit: float = 0.16
    humidity: str = "blend"


@lru_cache(None)
def gas():
    """Sample both fitted vapor profiles on a common axial grid."""
    profile, scale, _ = fit(384)
    z = np.linspace(0, 0.22, 1101)
    values = profile(z, scale)
    return z, values[:, 2], values[:, 3]


@lru_cache(None)
def humidity(i):
    """Read axial distance, supersaturation and peak supersaturation."""
    z, y = read(f"humidity{i}").to_numpy().T
    return z, y, y.max()


@lru_cache(4096)
def forcing(s, h0, sheath, profile):
    """Tabulate water saturation ratio and relative gas abundances."""
    z, a, b = gas()
    # truncate only after 3.5 decades of attenuation
    h = b + sheath * (a - b)
    x = np.arange(0, 0.50005, 0.0001)

    def vapor(x):
        return np.interp(x, z, h) * np.exp(-39 * np.maximum(x - z[-1], 0))

    acid = vapor(x)
    base = vapor(x * (2.1 / 1.51))
    w = np.clip(np.log(s / 0.207) / np.log(0.413 / 0.207), 0.0, 1.0)
    if profile == "slow":
        w = 0.0
    if profile == "fast":
        w = 1.0

    def deficit(i):
        zi, yi, peak = humidity(i)
        initial = 100 * (1 - h0) + s
        rate = math.log(initial / (peak - yi[0])) / zi[0]
        return np.where(
            x < zi[0], initial * np.exp(-rate * x), peak - np.interp(x, zi, yi)
        )

    rh = 1 + (s - (1 - w) * deficit(1) - w * deficit(2)) / 100
    if not (abs(rh[0] - h0) < 1e-9):
        raise ValueError("Failed check: abs(rh[0] - h0) < 1e-9")
    return np.stack([rh, acid, base], axis=1)


def constants(temp):
    """Compute pressure factors and curvature and transport lengths."""
    log = math.log(temp)
    kp = math.exp(118.87 - 24084 / temp - 6.025 * log) / (
        1.01325**2
    )  # nbar^2 to n-atm^2
    p1, p2, p3 = [
        math.exp(a + b / temp + d * log)
        for a, b, d in [
            (-135.94, 8763, 19.12),
            (-122.65, 9969, 16.22),
            (-182.61, 13875, 24.46),
        ]
    ]
    v = 0.080043 / 1720.0
    water_length = 2e9 * get_kelvin_radius(0.072, 997.0, 0.01801528, temp)
    salt_length = 2e9 * get_kelvin_radius(0.072, 1720.0, 0.080043, temp)
    # Twice the mean free path in nm (mean free path = 3 D / thermal speed).
    lam = [
        6.0e9 * d / math.sqrt(8 * R * temp / (math.pi * m))
        for d, m in [(1.51e-5, 0.06301), (2.1e-5, 0.01703)]
    ]
    return kp, p1, p2, p3, water_length, salt_length, lam, v


def beta(kn, alpha):
    """Return the Fuchs and Sutugin transition correction."""
    return (
        0.75
        * alpha
        * (1 + kn)
        / (kn * kn + kn + 0.283 * alpha * kn + 0.75 * alpha)
    )


def solve(dry_nm, c):
    """Return the exit wet diameter in nm or zero for a depleted seed."""
    # Water and salt volumes relative to the initial dry volume.
    kp, p1, p2, p3, water_length, salt_length, lam, v = constants(c.T)
    la, lb = lam
    profiles = forcing(c.s, c.h0, c.sheath, c.humidity)
    u = 0.5 / c.tau
    h0 = c.h0
    ini = c.k
    y0 = brentq(
        lambda y: y
        / (y + ini)
        * math.exp(water_length / (dry_nm * (1 + y) ** (1 / 3)))
        - h0,
        0.0,
        1.0e4,
    )
    # d(vw/v0)/dt = 4 pi r G / v0 times departure from equilibrium
    g = 12.0e18 * c.G / dry_nm**3
    m = 12.0e18 * v * (101325.0e-9 / (R * c.T)) / dry_nm**3

    def rhs(t, y):
        water = max(1.0e-14, y[0])
        n = max(0.0, y[1])
        d = dry_nm * (water + n) ** (1 / 3)
        i = min(int(t * u * 10000), 4999)
        h = t * u * 10000 - i
        rh = profiles[i, 0] * (1 - h) + profiles[i + 1, 0] * h
        deficit = (n * c.k) / (water + n * c.k)
        water_rate = (
            g
            * d
            * (rh - (1 - deficit) * math.exp(min(40.0, water_length / d)))
            / (1 + 160 / d)
        )
        if c.noflux or t * u < c.onset:
            return water_rate, 0.0
        acid = c.core * (profiles[i, 1] * (1 - h) + profiles[i + 1, 1] * h)
        base = c.base * (profiles[i, 2] * (1 - h) + profiles[i + 1, 2] * h)
        # Mozurkewich Eq. 34, joined to dilute continuation at aw=0.997.
        q = max(0.003, deficit)
        product = kp * (p1 - p2 * q + p3 * q * q) * q**1.75 * (deficit / q) ** 2
        product *= math.exp(min(40.0, salt_length / d))
        # Equal molar fluxes constrain the surface pressure product.
        ka = 1.51e-5 * beta(la / d, c.alpha)
        kb = 2.1e-5 * beta(lb / d, c.alpha)
        denom = (
            ka * acid
            + kb * base
            + math.sqrt((ka * acid - kb * base) ** 2 + 4 * ka * kb * product)
        )
        flux = 2 * ka * kb * (acid * base - product) / denom if denom else 0.0
        return water_rate, m * d * flux

    def vanished(t, y):
        return y[1] - 1e-6

    vanished.terminal = True
    vanished.direction = -1
    result = solve_ivp(
        rhs,
        (0, c.tau),
        (y0, 1.0),
        method=c.method,
        rtol=c.rtol,
        atol=c.rtol * 1e-4,
        max_step=c.limit,
        events=vanished,
    )
    if (
        not result.success
        or not np.all(np.isfinite(result.y))
        or result.y[:2].min() < -1.0e-6
    ):
        raise ValueError((dry_nm, c, result.message, result.y.min()))
    if result.status == 1:
        return 0.0
    w, n = result.y[:, -1]
    return dry_nm * (w + n) ** (1 / 3)


def midpoint(c, guess=None, tol=0.002):
    """Invert the exit criterion for the dry inlet diameter in nm."""
    ref = guess or dry(c.k, c.s)

    def distance(d):
        return solve(d, c) - c.threshold

    lower, r = ref * 0.68, ref * 1.65 + 15
    if distance(lower) >= 0:
        lower = ref * 0.2
    if distance(r) <= 0:
        r = ref * 3 + 20
    return brentq(distance, lower, r, xtol=tol)


def cases():
    """Yield the anchor and the first 128 prescribed Sobol cases."""
    yield 0, Case(T=304.0)
    for i, a in enumerate(
        qmc.Sobol(8, scramble=True, seed=132026).random_base2(7)
    ):
        yield (
            i + 1,
            Case(
                T=296.0 + 15 * a[0],
                alpha=0.35 + 0.65 * a[1],
                tau=9 + 5 * a[2],
                onset=0.018 * a[3],
                h0=0.63 + 0.23 * a[4],
                G=(0.8 + 0.6 * a[5]) * 1e-10,
                humidity=["slow", "blend", "fast"][int(3 * a[7])],
            ),
        )


def select(screen):
    """Recompute the two RMS errors in nm over all eight settings."""
    obs = read("observations")
    result = []
    for group in screen.sort("id", "s_pct").partition_by("id"):
        if not (group["s_pct"].equals(obs["s_pct"])):
            raise ValueError("Screen settings differ from measurements")
        shift = group["trace_nm"] - group["off_nm"]
        errors = [
            ((shift - obs[col] + obs["red_log_nm"]) ** 2).mean() ** 0.5
            for col in ("blue_log_nm", "observed_nm")
        ]
        if min(errors) <= 2:
            result.append(group["id"][0])
    return result


def check_water(c, dose, b, both, delta):
    """Match the vapor response by lowering supersaturation alone."""
    water = brentq(
        lambda x, d=b, ref=dose: solve(d, replace(ref, s=x)) - ref.threshold,
        c.s * 0.65,
        c.s,
        xtol=1e-8,
    )
    blank = replace(c, noflux=True, k=0.61)
    change = midpoint(replace(blank, s=water)) - midpoint(blank)
    if not (abs(midpoint(replace(dose, s=water)) - b) < 0.005):
        raise ValueError("Water match exceeds 0.005 nm")
    refined = replace(c, method="Radau", rtol=1e-7, limit=0.04)
    check = midpoint(refined) - midpoint(replace(refined, core=3.0, base=3.0))
    if not (abs(check - delta) < 0.005):
        raise ValueError("Failed check: abs(check - delta) < 0.005")
    print(
        "Both streams",
        both,
        "water %",
        water,
        "blank nm",
        change,
        "refined gap nm",
        check,
        flush=True,
    )


def run(full=False):
    """Check fresh trajectories and test a water mismatch."""
    k, rms = calibration()
    print("Fitted kappa and RMS (nm)", k, rms, flush=True)
    if not (abs(k - Case.k) < 1e-7):
        raise ValueError("Failed check: abs(k - Case.k) < 1e-7")
    screen = read("screen")
    config = dict(cases())
    for i, c in config.items():
        config[i] = replace(c, method="BDF", rtol=1e-5, limit=0.12)
    if full:
        rows = []
        for i, s, _, _ in screen.iter_rows():
            c = replace(config[i], s=s)
            rows.append((i, s, midpoint(replace(c, noflux=True)), midpoint(c)))
        fresh = pl.DataFrame(rows, schema=screen.columns, orient="row")
        np.testing.assert_allclose(
            fresh.to_numpy(), screen.to_numpy(), atol=0.01, rtol=0
        )
        screen = fresh
    pairs = read("pairs")
    if not (select(screen) == pairs["case"].unique().sort().to_list()):
        raise ValueError("Screen and paired case IDs differ")
    differences = [[], []]
    for i, both, s, high, low, offset, gap in pairs.iter_rows():
        c = replace(config[i], s=s, sheath=float(both))
        dose = replace(c, core=3.0, base=3.0)
        a, b = midpoint(dose), midpoint(c)
        bias = midpoint(replace(c, noflux=True)) - dry(c.k, s)
        delta = (b - bias) - (a - bias)
        differences[int(both)].append(delta)
        np.testing.assert_allclose(
            [a, b, bias, delta], [high, low, offset, gap], atol=0.01, rtol=0
        )
        if i == 31:
            check_water(c, dose, b, both, delta)
    for values in differences:
        print(
            "min, median, max (nm), above 2 nm",
            np.quantile(values, [0, 0.5, 1]),
            sum(np.array(values) > 2),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full", action="store_true", help="Also recompute the 129-case screen"
    )
    run(parser.parse_args().full)
