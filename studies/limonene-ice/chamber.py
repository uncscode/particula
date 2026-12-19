"""Replay the unfiltered Particula chamber calculation on CUDA."""

import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import particula as par
import polars as pl
import warp as wp
from particula.gpu.dynamics.condensation_funcs import (
    _mass_transfer_rate_latent_heat_wp,
)
from particula.util.constants import GAS_CONSTANT
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

R = GAS_CONSTANT
M = 0.01801528
rho = 917.0
pi = np.pi
F = wp.float64
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website/public/study-data/limonene-ice"
MW_ICE = wp.constant(F(M))
RHO = wp.constant(F(rho))
GAS_R = wp.constant(F(R))
D_VAP = wp.constant(F(1.7e-5))
LATENT = wp.constant(F(2.834e6))
FOUR = wp.constant(F(4 * pi))
QHEAT = wp.constant(F(0.283 / 0.75))


@wp.func
def mix(x: wp.float64, y: wp.float64, w: wp.float64):
    """Interpolate linearly across the lamina."""
    return x + (y - x) * w


@wp.func
def interval(r: wp.float64, lam: wp.float64, a: wp.float64, amount: wp.float64):
    """Integrate radial resistance for one growth increment."""
    ratio = lam / (lam + r)
    slope = (
        r + lam / (wp.float64(0.75) * a) - (wp.float64(1.0) - QHEAT) * ratio * r
    )
    curve = wp.float64(1.0) - (wp.float64(1.0) - QHEAT) * ratio * ratio
    root = wp.sqrt(
        wp.max(
            wp.float64(0.0), slope * slope + wp.float64(2.0) * curve * amount
        )
    )
    return wp.max(
        wp.float64(0.0), r + wp.float64(2.0) * amount / (slope + root)
    )


@wp.func
def forcing(
    v: wp.array3d(dtype=wp.float64), i: int, k: int, f: wp.float64, j: int
):
    """Interpolate a wall history in time."""
    return mix(v[i, k, j], v[i, k + 1, j], f)


@wp.func
def lookup(z: wp.array2d(dtype=wp.float64), i: int, w: wp.float64, j: int):
    """Interpolate tabulated thermodynamic properties."""
    return mix(z[i, j], z[i + 1, j], w)


@wp.func
def potential(
    temp: wp.float64,
    conductivity: wp.float64,
    es: wp.float64,
    vapor: wp.float64,
    r: wp.float64,
    r0: wp.float64,
    kelvin: wp.float64,
    num: wp.float64,
):
    """Return growth potential with latent heat and curvature."""
    draw = (
        FOUR
        / wp.float64(3.0)
        * RHO
        * num
        * (r * r * r - r0 * r0 * r0)
        * GAS_R
        * temp
        / MW_ICE
    )
    eq = es * wp.exp(kelvin / r)

    rate = _mass_transfer_rate_latent_heat_wp(
        vapor - eq - draw,
        D_VAP,
        temp,
        MW_ICE,
        LATENT,
        conductivity,
        eq,
        D_VAP,
        GAS_R,
    )
    return rate / RHO


@lru_cache
def table():
    """Tabulate gas properties and the Kelvin length on a 0.05 K grid."""
    t = 195.0 + 0.05 * np.arange(1801)
    k = par.gas.get_thermal_conductivity(t)
    lam = 3 * 1.7e-5 / np.sqrt(8 * R * t / (pi * M))
    kelvin = np.array(
        [
            par.particles.get_kelvin_radius(0.109, rho, M, float(temp))
            for temp in t
        ]
    )
    return np.column_stack([pressure(t - 273.15), k, lam, kelvin])


WATER = wp.constant(F(4.0 * pi * rho / 3.0))


@wp.kernel
def parcel(  # noqa: C901
    v: wp.array3d(dtype=wp.float64),
    x: wp.array2d(dtype=wp.float64),
    t: wp.array2d(dtype=wp.float64),
    a: wp.array3d(dtype=wp.float64),
    b: wp.array3d(dtype=wp.float64),
    state: wp.array2d(dtype=wp.float64),
    steps: int,
    reps: int,
    groups: int,
    seed: int,
    record: wp.array2d(dtype=wp.float64),
):
    """Grow size groups in one stream sharing a finite vapor budget."""
    u = wp.tid()
    row = u // reps
    h = u % reps
    idx = int(x[row, 0])
    lag = b[idx, h, 1]
    dt = (x[row, 1] * lag) / wp.float64(steps)
    shift = b[idx, h, 0]
    alpha = x[row, 3]
    valley = x[row, 4]
    speed = x[row, 5]
    width = x[row, 6]
    load = x[row, 8] * wp.float64(1.0e6)
    cond = x[row, 9]
    curve = x[row, 10]
    wait = x[row, 11]
    offset = x[row, 12]

    rng = wp.rand_init(seed, h + int(x[row, 13]) * reps)
    rand = wp.float64(wp.randf(rng))
    removed = wp.float64(0.0)
    maxdrop = wp.float64(0.0)
    supply = wp.float64(0.0)
    exposure = wp.float64(0.0)
    total = wp.float64(0.0)
    failed = wp.float64(0.0)
    for j in range(steps):
        tm = (wp.float64(j) + wp.float64(0.5)) * dt
        actual = wp.float64(16.0) - dt * wp.float64(steps) + tm
        k = int(actual)
        w = actual - wp.float64(k)
        f = forcing(v, idx, k, w, 2) + shift
        tw = forcing(v, idx, k, w, 0)
        tc = forcing(v, idx, k, w, 1)
        temp = mix(tw, tc, f)
        loc = (temp - wp.float64(195.0)) * wp.float64(20.0)
        ix = wp.clamp(int(loc), 0, 1799)
        frac = loc - wp.float64(ix)
        if (
            frac < wp.float64(0.0)
            or frac > wp.float64(1.0)
            or f <= wp.float64(0.0)
            or f >= wp.float64(1.0)
        ):
            failed = wp.float64(1.0)
            break
        es = lookup(t, ix, frac, 0)
        conductivity = lookup(t, ix, frac, 1)
        lam = lookup(t, ix, frac, 2)
        kelvin = lookup(t, ix, frac, 3) * curve
        base = (
            mix(forcing(v, idx, k, w, 4), forcing(v, idx, k, w, 5), f)
            + offset * es
        )
        if cond >= wp.float64(0.0):
            survived = wp.float64(0.0)
            if cond > wp.float64(0.0):
                survived = wp.exp(-dt / cond)
            supply += removed * (wp.float64(1.0) - survived)
            removed = removed * survived
        draw = removed * GAS_R * temp / MW_ICE
        vapor = base - draw
        maxdrop = wp.max(maxdrop, draw / es)
        if vapor < wp.float64(0.0):
            failed = wp.float64(2.0)
        if tm >= wait:
            rate = speed
            if width > wp.float64(0.0):
                rate = speed * wp.exp(
                    wp.clamp(
                        (vapor / es - valley) / width,
                        wp.float64(-40.0),
                        wp.float64(40.0),
                    )
                )
            exposure += rate * dt
        total = wp.float64(0.0)
        prev = wp.float64(0.0)
        for g in range(groups):
            initial = a[row, g, 0]
            number = a[row, g, 1] * load
            # Size and age groups share a random phase in each stream.
            prob = wp.frac(rand + a[row, g, 2])
            trigger = -wp.log(wp.max(prob, wp.float64(1.0e-14)))
            r = state[g, u]
            if (
                r == wp.float64(0.0)
                and exposure >= trigger
                and vapor > es * wp.exp(kelvin / initial)
                and number > wp.float64(0.0)
            ):
                r = initial
            if r > wp.float64(0.0):
                prev += (
                    number * (r * r * r - initial * initial * initial) * WATER
                )
                p = potential(
                    temp,
                    conductivity,
                    es,
                    vapor,
                    r,
                    initial,
                    kelvin,
                    wp.float64(0.0),
                )
                mid = wp.max(
                    initial, interval(r, lam, alpha, dt * wp.float64(0.5) * p)
                )
                q = potential(
                    temp,
                    conductivity,
                    es,
                    vapor,
                    mid,
                    initial,
                    kelvin,
                    wp.float64(0.0),
                )
                r = interval(r, lam, alpha, dt * q)
                if r < initial:
                    r = wp.float64(-1.0)
                else:
                    total += (
                        number
                        * (r * r * r - initial * initial * initial)
                        * WATER
                    )
                state[g, u] = r
        removed += total - prev
    record[u, 0] = total
    record[u, 1] = removed
    record[u, 2] = supply
    record[u, 3] = maxdrop
    record[u, 4] = failed
    record[u, 5] = exposure


def setup(n, seed, clocks, cv=0.1, jitter=0.02):
    """Sample stream positions and relative transit times."""
    q = qmc.Sobol(3, seed=seed, scramble=True).random_base2(int(np.log2(n)))
    np.testing.assert_equal(len(q), n)
    z = ndtri(np.clip(q[:, 1:], 1.0e-9, 1.0 - 1.0e-9))
    lag = np.clip(np.exp(cv * z[:, 0] - 0.5 * cv**2), 0.7, 1.3)
    rows = []
    for v in clocks:
        pos = np.clip((q[:, 0] - 0.5) * v[0, 3] + jitter * z[:, 1], -0.24, 0.24)
        rows.append(np.column_stack((pos, lag)))
    return np.stack(rows)


def param(
    index,
    number,
    duration=8.0,
    alpha=0.3,
    reference=1.38,
    speed=0.4,
    slope=0.02,
    replenish=-1.0,
    sigma=0.109,
    wait=0.0,
    shift=0.0,
    stream=0.0,
):
    """Pack one chamber exposure in kernel order."""
    return np.array(
        [
            index,
            duration,
            0.0,
            alpha,
            reference,
            speed,
            slope,
            0.0,
            number,
            replenish,
            sigma / 0.109,
            wait,
            shift,
            stream,
        ]
    )


def gpu(v, x, a, n, steps, seed, cv=0.1, jitter=0.02):
    """Integrate on CUDA and check vapor and ice inventories."""
    b = setup(n, seed, v, cv, jitter)
    if np.max(x[:, 1]) * b[:, :, 1].max() > 16:
        raise ValueError("Exposure exceeds the sampled history")
    cases, k, _ = a.shape
    length = cases * n
    arrays = [
        wp.array(s, dtype=F, device="cuda:0") for s in [v, x, table(), a, b]
    ]
    r = wp.zeros((k, length), dtype=F, device="cuda:0")
    y = wp.empty((length, 6), dtype=F, device="cuda:0")
    wp.launch(
        parcel,
        dim=length,
        inputs=[*arrays, r, steps, n, k, seed, y],
        device="cuda:0",
    )
    wp.synchronize_device("cuda:0")
    d = r.numpy().T.reshape(cases, n, k)
    z = y.numpy().reshape(cases, n, 6)
    if not (
        np.isfinite(z).all() and np.isfinite(d).all() and not z[:, :, 4].any()
    ):
        raise ArithmeticError("Invalid trajectory or forcing")
    np.testing.assert_allclose(
        z[:, :, 0], z[:, :, 1] + z[:, :, 2], atol=1e-15, rtol=1.0e-9
    )
    expected = (4 * pi * rho / 3 * 1.0e6 * x[:, 8, None]) * np.sum(
        np.maximum(0.0, d**3 - a[:, None, :, 0] ** 3) * a[:, None, :, 1], axis=2
    )
    np.testing.assert_allclose(expected, z[:, :, 0], atol=1.0e-15, rtol=1.0e-8)
    return np.maximum(d, 0.0) * 2.0e6, z


def pressure(c):
    """Return saturation vapor pressure over ice in Pa from Celsius."""
    k = c + 273.15
    return np.exp(
        9.550426 - 5723.265 / k + 3.53068 * np.log(k) - 0.00728332 * k
    )


def simulate():
    """Substitute individual temperature fluctuations, preserving fit means."""
    wp.init()
    print(wp.get_device("cuda:0").name)
    with ZipFile(DATA / "source-data.zip") as z:
        p = json.loads(z.read("settings.json"))
        with z.open("20240223.csv") as f:
            df = pl.read_csv(f)
        with z.open("particles.csv") as f:
            dry = pl.read_csv(f).to_numpy()
    np.testing.assert_allclose(dry[:, 1].sum(), 1)
    sec = np.array(p["sec"])
    j = sec[:, None] + np.arange(-18, -1) - df["sec"][0]
    np.testing.assert_array_equal(
        df["sec"].to_numpy()[j], sec[:, None] + np.arange(-18, -1)
    )
    cold = df.select("C3", "C4", "C7").to_numpy().mean(axis=1)[j]
    warm = df["warm"].to_numpy()[j]
    ratio = df["ratio"].to_numpy()[j]
    params = {
        k: p[k]
        for k in [
            "duration",
            "alpha",
            "speed",
            "slope",
            "replenish",
            "wait",
            "shift",
        ]
    }
    x = np.stack(
        [
            param(i, p["N"], stream=float(idx), **params)
            for i, idx in enumerate(p["ids"])
        ]
    )
    a = np.repeat(dry[None], len(sec), axis=0)
    result = pl.DataFrame({"sec": sec})
    for name in [
        "mean",
        "C3",
        "C4",
        "C7",
        "minus04",
        "minus08",
        "minus12",
        "minus16",
    ]:
        forcing = x.copy()
        if name.startswith("minus"):
            forcing[:, 12] -= int(name[-2:]) / 100
        c = cold
        if name.startswith("C"):
            single = df[name].to_numpy()[j]
            c = single + (cold[:6] - single[:6]).mean()
        v = np.stack(
            [
                warm + 273.15,
                c + 273.15,
                ratio,
                np.broadcast_to(np.array(p["width"])[:, None], j.shape),
                pressure(warm),
                pressure(c),
            ],
            axis=-1,
        )
        if name == "mean":
            mean_walls = v
        for steps in [512, 1024]:
            d, _ = gpu(v, forcing, a, 1024, steps, 9003, p["cv"], 0.02)
            pred = detect(d, a, p, forcing[:, 8])
            result = result.with_columns(pl.Series(f"{name}_{steps}", pred))
            print(
                name,
                steps,
                pred[0],
                pred[5],
                pred[6:11].mean(),
                pred[11:].mean(),
                flush=True,
            )
    return result, seed_test(x, a, p, mean_walls)


def seed_test(x, a, p, walls):
    """Replay six prescribed feeds after the 280 nm selector."""
    with ZipFile(DATA / "source-data.zip") as z, z.open("feeds.csv") as f:
        feeds = pl.read_csv(f)
    rows = []
    for (ratio, parent), group in feeds.group_by("ratio", "parent"):
        # The first eleven exposures define the onset window.
        pars = x[:11].copy()
        pars[:, 8] = group["available"][0]
        dry = a[:11].copy()
        dry[:, :, 0] = np.tile(group["radius_m"].to_numpy(), 8)
        dry[:, :, 1] = np.tile(group["weight"].to_numpy() / 8, 8)
        d, _ = gpu(walls[:11], pars, dry, 1024, 1024, 9003, p["cv"], 0.02)
        y = detect(d, dry, p, pars[:, 8])
        rows.append(
            dict(ratio=ratio, parent=parent, corrected=1.4 * np.median(y))
        )
    return pl.DataFrame(rows).sort("ratio", "parent")


def detect(d, dry, p, available):
    """Count optical diameters above the nominal 2.5 µm threshold."""
    h = np.log(np.maximum(d * p["scale"], 1.0e-25))
    detected = ndtr((h - np.log(2.5)) / p["blur"])
    return (detected * dry[:, :, 1][:, None, :]).sum(axis=2).mean(
        axis=1
    ) * available


if __name__ == "__main__":
    frame, seeds = simulate()
    with ZipFile(DATA / "figure-data.zip") as z:
        with z.open("timing.csv") as f:
            saved = pl.read_csv(f)
        with z.open("seeds.csv") as f:
            target = pl.read_csv(f).sort("ratio", "parent")
    np.testing.assert_allclose(
        frame.to_numpy(),
        saved.select(frame.columns).to_numpy(),
        rtol=0,
        atol=1.0e-5,
    )
    np.testing.assert_equal(
        seeds.select("ratio", "parent").equals(
            target.select("ratio", "parent")
        ),
        True,
    )
    np.testing.assert_allclose(
        seeds["corrected"], target["corrected"], rtol=0, atol=1.0e-5
    )
    print("Verified all 17 time points and six seed treatments.")
