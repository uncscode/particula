"""Replay the Svalbard freezing contrasts on CUDA from the study archives."""

import argparse
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import particula as par
import polars as pl
import warp as wp
from scipy.interpolate import interp1d
from scipy.optimize import brentq

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/svalbard-inp"
)
F = wp.float64
rho = 917.0
rv = 461.5


def table(file, archive="figure-data"):
    """Read a named table from the public ZIP."""
    with (
        ZipFile(DATA / (archive + ".zip")) as bundle,
        bundle.open(file + ".csv") as item,
    ):
        return pl.read_csv(item, try_parse_dates=True)


def prepare(day, res=2):
    """Tabulate spherical drag at the measured air temperature and pressure."""
    profile = (
        table("soundings", "source-data")
        .filter(pl.col("time").dt.day() == day)
        .sort("z")
    )
    z = profile["z"].to_numpy()
    np.testing.assert_((np.all(np.diff(z) == 50)))
    t = profile["T"].to_numpy() + 273.15
    p = profile["p"].to_numpy() * 100.0
    rh = profile["rh"].to_numpy() / 100
    radius = np.arange(1, 1001 * res + 1) * 1e-6 / res
    # Interpolate Particula drag between selected heights.
    zz = np.unique(np.r_[np.arange(0, len(t), max(1, 5 // res)), len(t) - 1])
    vz = []
    for j in zz:
        vz.append(
            par.particles.get_particle_settling_velocity_with_drag(
                radius,
                rho,
                float(p[j] / (287.05 * t[j])),
                par.gas.get_dynamic_viscosity(float(t[j])),
                1.0,
                tol=1e-10,
            )
        )
    speeds = interp1d(zz, np.array(vz), axis=0)(np.arange(len(z)))
    np.testing.assert_((np.all(speeds >= 0) and np.max(speeds) < 14))
    return z, t, p, rh, np.column_stack((np.zeros(len(z)), speeds))


def population(cum, radius=8e-6):
    # Distinct freezing classes in a litre. A common liquid radius is assumed.
    """Convert cumulative counts per litre into Particula weights."""
    inc = np.diff(cum, prepend=0.0)
    np.testing.assert_(((inc >= 0).all()))
    pop = par.particles.create_particle_data_from_radii(
        radii=np.full(len(inc), radius),
        population=inc,
        volume=0.001,
        distribution_type="discrete",
        density=1000.0,
    )
    q = pop.slot_concentration_density[0] / 1000
    np.testing.assert_allclose(np.cumsum(q), cum, rtol=1e-12)
    return q, pop.masses[0, :, 0]


def sat(initial_temp):
    """Return saturation vapor pressure over liquid water in Pa."""
    return np.exp(
        54.842763
        - 6763.22 / initial_temp
        - 4.21 * np.log(initial_temp)
        + 0.000367 * initial_temp
        + np.tanh(0.0415 * (initial_temp - 218.8))
        * (
            53.878
            - 1331.22 / initial_temp
            - 9.44523 * np.log(initial_temp)
            + 0.014025 * initial_temp
        )
    )


def ice(initial_temp):
    """Return saturation vapor pressure over ice in Pa."""
    return np.exp(
        9.550426
        - 5723.265 / initial_temp
        + 3.53068 * np.log(initial_temp)
        - 0.00728332 * initial_temp
    )


def mix(q, vs, p):
    """Convert partial pressure to a mass mixing ratio."""
    return q * vs / (p - vs)


def adjust(env, water, offset=0):
    """Evaporate up to the prescribed liquid supply at fixed pressure."""
    z, initial_temp, p, rh, drag = env
    epsilon = 0.622
    cv = 1005.0
    latent = 2.50e6
    e = (rh + offset) * sat(initial_temp)
    q0 = mix(epsilon, e, p)
    # Solve for the vapor increment required to saturate the air.
    delta = np.array(
        [
            brentq(
                lambda x, a=a, b=b, c=c: b
                + x
                - mix(epsilon, sat(a - latent * x / cv), c),
                -0.003,
                0.003,
                xtol=1e-15,
            )
            for a, b, c in zip(initial_temp, q0, p, strict=True)
        ]
    )
    used = np.minimum(delta, water / 1000)
    t = initial_temp - latent * used / cv
    vapor = q0 + used
    r = vapor * p / (epsilon + vapor) / sat(t)
    np.testing.assert_((np.max(r) < 1 + 1e-9 and r.min() > 0))
    np.testing.assert_(
        (np.max(abs(vapor + (water / 1000 - used) - q0 - water / 1000)) < 1e-12)
    )
    np.testing.assert_(
        (np.max(abs(cv * (t - initial_temp) + latent * (vapor - q0))) < 1e-9)
    )
    r[delta <= water / 1000] = 1
    return t, r, delta, used


def tables(env, water, offset=0):
    """Return cooling coordinates and liquid and ice growth factors."""
    z, initial_temp, p, rh, drag = env
    t, r, delta, used = adjust(env, water, offset)
    diffusivity = 2.11e-5 * (t / 273.15) ** 1.94 * (101325 / p)
    conductivity = par.gas.get_thermal_conductivity(t)

    def factor(den, latent, es):
        return 1 / (
            den * rv * t / (diffusivity * es)
            + den * latent / (conductivity * t) * (latent / (rv * t) - 1)
        )

    gl = factor(1000.0, 2.50e6, sat(t)) * (r - 1)
    gi = factor(rho, 2.834e6, ice(t)) * (r * sat(t) / ice(t) - 1)
    # Keep drag lookup at reference air conditions for all matched scenarios.
    return np.stack([273.15 - t, gl, gi]), r, delta, used


@wp.kernel
def kinetic(  # noqa: C901 - phase transitions share one CUDA path
    rates: wp.array(dtype=F),
    cfg: wp.array2d(dtype=F),
    field: wp.array2d(dtype=F),
    drag: wp.array2d(dtype=F),
    res: int,
    z0: F,
    z1: F,
    dt: F,
    steps: int,
    seed: int,
    n: int,
    out: wp.array2d(dtype=F),
):
    """Track one carrier until loss, first exit or the time limit."""
    tid = wp.tid()
    i = tid // n
    rng = wp.rand_init(seed, tid)
    z = z0 + F(50.0)
    # Stratified uniform quantile converted to an exponential threshold
    q0 = cfg[i, 0] + cfg[i, 7] * F(wp.randf(rng))
    left = -wp.log(F(1.0) - q0) - cfg[i, 8]
    w = cfg[i, 1]
    sigma = cfg[i, 2]
    a = wp.exp(-dt / cfg[i, 3])
    b = wp.sqrt(F(1.0) - a * a) * sigma
    r = cfg[i, 4]
    fall = cfg[i, 5]
    cap = cfg[i, 6]
    u = sigma * F(wp.randn(rng))
    state = int(0)
    elapsed = F(0.0)
    frozen = int(0)
    vf = F(0.0)
    exchange = F(0.0)
    density = F(1000.0)
    if left <= F(0.0):
        frozen = int(1)
        vf = r * r * r * density
        r *= wp.pow(F(1000.0) / F(917.0), F(1.0) / F(3.0))
        density = F(917.0)
    for _step in range(steps):
        q = (z - z0) / F(50.0)
        j = wp.min(int(q), field.shape[1] - 2)
        f = q - F(j)
        g = field[frozen + 1, j] + f * (
            field[frozen + 1, j + 1] - field[frozen + 1, j]
        )
        if frozen == 1:
            g *= cap
        up = a * u + b * F(wp.randn(rng))
        speed = w + F(0.5) * (u + up)
        y = r * F(1.0e6) * F(res)
        k = wp.min(int(y), drag.shape[1] - 2)
        frac = y - F(k)
        v0 = drag[j, k] + frac * (drag[j, k + 1] - drag[j, k])
        v1 = drag[j + 1, k] + frac * (drag[j + 1, k + 1] - drag[j + 1, k])
        v = v0 + f * (v1 - v0)
        if frozen == 1:
            v *= fall
        else:
            v *= F(1000.0) / F(917.0)
            if fall == F(0.0):
                v = F(0.0)
        zn = z + (speed - v) * dt
        part = F(1.0)
        if zn >= z1:
            state = int(1)
            part = (z1 - z) / (zn - z)
        elif zn <= z0:
            state = int(2)
            part = (z0 - z) / (zn - z)
        onset = F(1.0)
        if frozen == 0:
            theta = field[0, j] + f * (field[0, j + 1] - field[0, j])
            ix = wp.clamp(
                int((theta - F(10.0)) * F(100.0)), 0, rates.shape[0] - 1
            )
            hazard = rates[ix] * dt
            if hazard > F(0.0) and left <= hazard:
                onset = left / hazard
            left -= hazard
        first = wp.min(onset, part)
        if g < F(0.0) and r * r + F(2.0) * dt * g * first <= F(0.0):
            part = -r * r / (F(2.0) * dt * g)
            state = int(3)
            exchange -= density * r * r * r
            r = F(0.0)
        else:
            rp = wp.sqrt(wp.max(F(0.0), r * r + F(2.0) * dt * g * first))
            exchange += density * (rp * rp * rp - r * r * r)
            r = rp
            if frozen == 0 and left <= F(0.0) and onset <= part:
                frozen = int(1)
                vf = r * r * r * density
                density = F(917.0)
                r *= wp.pow(F(1000.0) / F(917.0), F(1.0) / F(3.0))
                iceg = field[2, j] + f * (field[2, j + 1] - field[2, j])
                rnew2 = r * r + F(2.0) * (part - first) * dt * iceg * cap
                if rnew2 <= F(0.0):
                    state = int(3)
                    part = first - r * r / (F(2.0) * dt * iceg * cap)
                rp = wp.sqrt(wp.max(F(0.0), rnew2))
                exchange += density * (rp * rp * rp - r * r * r)
                r = rp
        z += part * (zn - z)
        elapsed += dt * part
        u = up
        if state != 0:
            break
        if r >= F(0.001):
            state = int(4)
            break
    out[tid, 0] = F(state)
    out[tid, 1] = F(frozen)
    out[tid, 2] = r
    out[tid, 3] = exchange
    out[tid, 4] = vf
    out[tid, 5] = elapsed
    out[tid, 6] = z


def run_rates(rates, dev, env, tab, cfg, n, dt, seed, res, seconds=2400):
    """Check exits, phase and the water budget on every CUDA path."""

    def arr(a):
        return wp.array(np.asarray(a, dtype=np.float64), dtype=F, device=dev)

    z = env[0]
    ans = wp.empty((len(cfg) * n, 7), dtype=F, device=dev)
    wp.launch(
        kinetic,
        len(cfg) * n,
        inputs=[
            arr(rates),
            arr(cfg),
            arr(tab),
            arr(env[-1]),
            res,
            float(z[0]),
            float(z[-1]),
            float(dt),
            round(seconds / dt),
            seed,
            n,
            ans,
        ],
        device=dev,
    )
    wp.synchronize_device(dev)
    a = ans.numpy().reshape(len(cfg), n, 7)
    np.testing.assert_(
        (
            np.isfinite(a).all()
            and a[:, :, 0].max() < 4
            and a[:, :, 2].min() >= 0
        )
    )
    np.testing.assert_(
        (a[:, :, 6].min() >= z[0] - 1e-6 and a[:, :, 6].max() <= z[-1] + 1e-6)
    )
    np.testing.assert_((np.all((a[:, :, 1] == 1) == (a[:, :, 4] > 0))))
    final = np.where(a[:, :, 1] == 1, 917.0, 1000.0) * a[:, :, 2] ** 3
    residual = final - a[:, :, 3] - 1000.0 * cfg[:, 4, None] ** 3
    err = abs(residual) / (1000 * cfg[:, 4, None] ** 3 + final)
    if err.max() >= 2e-8:
        ii, jj = np.unravel_index(np.argmax(err), err.shape)
        print(
            "water",
            seed,
            err.max(),
            residual[ii, jj],
            cfg[ii],
            a[ii, jj],
            flush=True,
        )
    np.testing.assert_((err.max() < 2e-8))
    return a


def summary(a):
    """Reduce phase counts and ice mass by stratum before weighting."""
    state, phase, r, exchange, vf, age, z = a.transpose(2, 0, 1)
    ice = phase == 1
    unit = 4 * np.pi / 3 * 1e9
    m = unit * 917.0 * r**3 * phase
    rows = [phase, (~ice) & (state == 3), exchange * unit, vf * unit, age]
    for j in range(4):
        k = (state == j) & ice
        rows.extend([k, m * k, (k & (r >= 50e-6))])
    rows.extend([(~ice) & (state == j) for j in range(3)])
    y = np.stack([x.mean(1) for x in rows])
    np.testing.assert_allclose(
        y[[1, 5, 8, 11, 14, 17, 18, 19]].sum(0), 1, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        y[[5, 8, 11, 14]].sum(0), y[0], rtol=0, atol=1e-10
    )
    return y


def rate_table(model, reserve, clock, entry, history):
    """Recover the spectrum during constant laboratory cooling."""
    curves = table("curves")
    temp = -curves["C"].to_numpy()
    if model == "cold_reference":
        count = np.exp(
            np.interp(
                temp,
                temp[::250],
                np.log(curves["direct_log"].to_numpy()[::250]),
            )
        )
    elif model == "scalar":
        no = table("reference")["no"].to_numpy()
        meas = no * curves["direct_log"][-1] / no[-1]
        count = np.exp(np.interp(temp, temp[::500], np.log(meas)))
    else:
        count = curves[model].to_numpy()
    hazard = -np.log1p(-count / reserve)
    rate = np.diff(hazard) * 100 * clock / 60
    # Exposure per 0.01 C at the stipulated reference cooling speed in K/min
    replay = reserve * (
        -np.expm1(-hazard[0] - np.r_[0.0, np.cumsum(rate) * 0.01 * 60 / clock])
    )
    np.testing.assert_(
        (np.max(abs(replay - count)) < 1e-12 and np.min(rate) >= -1e-12)
    )
    return np.maximum(0, rate), np.interp(
        entry, temp, hazard
    ) if history else 0.0


def simulate_case(
    env,
    tab,
    model,
    mult,
    speed,
    history,
    w,
    sigma,
    radius,
    dtstep,
    n,
    bins,
    reps,
    res,
    seed,
    dev="cuda:0",
):
    """Average independent blocks and estimate sampling errors."""
    total = table("curves")["direct_log"][-1] * mult
    rates, prior = rate_table(model, total, speed, tab[0, 1], history)
    valid = rates[: int(np.ceil((tab[0].max() - 10) * 100)) + 1]
    # Exclude only the provably unreachable tail. No tagged site can see
    # more than the maximum in-layer hazard for the whole experiment.
    pmax = -np.expm1(-prior - max(valid) * 2400.0)
    start = -np.expm1(-prior)
    zz = np.r_[
        np.linspace(0, start, 9)[:-1],
        start + (pmax - start) * np.linspace(0, 1, bins + 1) ** 2,
    ]
    zz = np.unique(zz)
    cfg = np.array(
        [
            [q, w, sigma, 30, radius * 1e-6, 1.0, 1.0, step, prior]
            for q, step in zip(zz[:-1], np.diff(zz), strict=True)
        ]
    )
    # The same physical carrier pool is weighted by its uniform quantile widths.
    weights = population(total * zz[1:], radius=radius * 1e-6)[0]
    np.testing.assert_((abs(weights.sum() - pmax * total) < 1e-12))
    batch = []
    for b in range(reps):
        a = run_rates(rates, dev, env, tab, cfg, n, dtstep, seed + b, res)
        batch.append(summary(a) @ weights)
    samples = np.stack(batch)
    m = samples.mean(0)
    se = samples.std(0, ddof=1) / np.sqrt(reps)
    return {
        "freeze": m[0],
        "se_freeze": se[0],
        "bottom_mass": m[12],
        "se_bottom_mass": se[12],
    }


def cases(group):
    """Preserve the original case indices, including gaps in the coarse grid."""
    if group in ("mixed", "headline"):
        for i, (w, day, hist, law) in enumerate(
            product([0.8, 0.2], [16, 15], [True, False], ["log", "linear"])
        ):
            if group == "headline" and i >= 2:
                break
            yield (
                day,
                0.14,
                w,
                hist,
                law,
                "mixed_" + law,
                95000000 + 1000 * i,
                3072,
                128,
                0.125,
                8,
            )
        return
    coarse = group == "coarse"
    water = [0.14, 0.0, 0.1, -1.0] if coarse else [0.14, 0.1]
    for day in (15, 16):
        for i, (q, w, hist) in enumerate(
            product(
                water, [0.8, 0.2, 0.5] if coarse else [0.8, 0.2], [True, False]
            )
        ):
            if q in (0.14, 0.1) and w != 0.5:
                seed = (
                    (91000000 if coarse else 92000000) + day * 10000 + 200 * i
                )
                config = (
                    (2048, 96, 0.125, 6) if coarse else (3072, 192, 0.0625, 8)
                )
                yield day, q, w, hist, "log", "scalar", seed, *config


def main(group):
    """Compare the requested simulation pairs with the saved results."""
    wp.init()
    if not wp.get_device("cuda:0").is_cuda:
        raise RuntimeError("This simulation requires CUDA")
    envs = {day: prepare(day) for day in (15, 16)}
    expected = table("mixed" if group == "headline" else group)
    for day, q, w, hist, law, model, seed, n, bins, step, blocks in cases(
        group
    ):
        env = envs[day]
        tab = tables(env, q)[0]
        pair = [
            simulate_case(
                env,
                tab,
                name,
                2.0,
                1.0,
                hist,
                w,
                0.35,
                8.0,
                step,
                n,
                bins,
                blocks,
                2,
                seed + 100 * j,
            )
            for j, name in enumerate(
                [
                    "cold_reference" if model == "scalar" else "direct_" + law,
                    model,
                ]
            )
        ]
        sub = expected.filter(day=day, q=q, w=w, history=hist)
        if model != "scalar":
            sub = sub.filter(law=law)
        np.testing.assert_((sub.height == 1))
        print(group, day, q, w, hist, model, flush=True)
        for k in ["freeze", "bottom_mass"]:
            a, b = pair
            delta = b[k] - a[k]
            se = np.hypot(a["se_" + k], b["se_" + k])
            print(
                k,
                a[k],
                b[k],
                delta,
                se,
                "saved difference",
                sub[k + "_diff"][0],
                flush=True,
            )
            # Different hardware can change individual stochastic trajectories.
            for row, suffix in [
                (a, ""),
                (b, "_s" if model == "scalar" else "_mix"),
            ]:
                np.testing.assert_(
                    (
                        abs(row[k] - sub[k + suffix][0])
                        <= 6 * row["se_" + k] + 1e-10
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=["headline", "mixed", "coarse", "refined"]
    )
    main(parser.parse_args().group)
