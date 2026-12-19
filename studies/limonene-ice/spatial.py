"""Compare moving gas streams with uniform and spatially varying SPIN walls."""

import json
from zipfile import ZipFile

import numpy as np
import polars as pl
import warp as wp
from chamber import (
    DATA,
    GAS_R,
    MW_ICE,
    WATER,
    F,
    forcing,
    interval,
    lookup,
    mix,
    potential,
    table,
)
from scipy.optimize import least_squares
from scipy.special import expit, ndtr, ndtri
from scipy.stats import qmc

Modes = wp.types.vector(length=8, dtype=F)
PI = wp.constant(F(np.pi))
ZERO = wp.constant(F(0.0))
ONE = wp.constant(F(1.0))


@wp.func
def interpolate(
    w: wp.array3d(dtype=F),
    row: int,
    k: int,
    t: F,
    pos: F,
    lateral: F,
    offset: int,
):
    """Interpolate in time, along the plate and between the two tracks."""
    a = int(pos)
    weight = pos - F(a)
    left = mix(
        forcing(w, row, k, t, offset + a),
        forcing(w, row, k, t, offset + a + 1),
        weight,
    )
    right = mix(
        forcing(w, row, k, t, offset + a + 11),
        forcing(w, row, k, t, offset + a + 12),
        weight,
    )
    return mix(left, right, lateral)


@wp.func
def ice_pressure(k: F):
    """Return equilibrium pressure over ice in pascals."""
    return wp.exp(
        F(9.550426)
        - F(5723.265) / k
        + F(3.53068) * wp.log(k)
        - F(0.00728332) * k
    )


@wp.func
def field(
    modes: Modes, da: F, db: F, x: F, step: F, diffusivity: F, count: int
):
    """Diffuse a linear ramp in both wall values across the ice-lined gap."""
    v = modes
    correction = F(0.0)
    for m in range(count):
        n = F(m + 1) * PI
        sign = F(1.0)
        if m % 2 == 1:
            sign = F(-1.0)
        rate = step * diffusivity * n * n / F(0.000064)
        decay = wp.exp(-rate)
        v[m] = decay * modes[m] - F(2.0) * (da + sign * db) * (ONE - decay) / (
            rate * n
        )
        correction += v[m] * wp.sin(n * x)
    return v, correction


@wp.kernel
def track(  # noqa: C901
    w: wp.array3d(dtype=F),
    config: wp.array2d(dtype=F),
    prop: wp.array2d(dtype=F),
    groups: wp.array2d(dtype=F),
    streams: wp.array2d(dtype=F),
    radii: wp.array2d(dtype=F),
    record: wp.array2d(dtype=F),
    steps: int,
    reps: int,
    seed: int,
    count: int,
):
    """Advance shared vapor and compact ice along one streamline per thread."""
    u = wp.tid()
    row = u // reps
    h = u % reps
    rng = wp.rand_init(seed, h + int(config[row, 0]) * reps)
    phase = F(wp.randf(rng))
    duration = config[row, 1] * streams[h, 1]
    delay = config[row, 2]
    supply = config[row, 3] * F(1.0e6)
    alpha = config[row, 4]
    # Column 44 is the measured centerline fraction from warm to cold.
    lateral = streams[h, 2]
    shift = streams[h, 0] + streams[h, 3] * config[row, 5]
    heat = Modes()
    humidity = Modes()
    tw = F(0.0)
    tc = F(0.0)
    pw = F(0.0)
    pc = F(0.0)
    temp = F(0.0)
    base = F(0.0)
    x = F(0.0)
    dose = F(0.0)
    ice = F(0.0)
    exchange = F(0.0)
    deficit = F(0.0)
    fail = F(0.0)
    for j in range(steps + steps // 4):
        dt = duration / F(steps)
        age = dt * (F(j) + F(0.5))
        rel = age - duration
        if j >= steps:
            dt = delay / F(steps // 4)
            rel = (F(j - steps) + F(0.5)) * dt
        stamp = F(20.0) - delay + rel
        k = int(stamp)
        f = stamp - F(k)
        if j < steps:
            x = forcing(w, row, k, f, 44) + shift
            pos = wp.clamp(
                (age / duration - config[row, 6]) / F(0.08), ZERO, F(9.999999)
            )
            a = interpolate(w, row, k, f, pos, lateral, 0)
            b = interpolate(w, row, k, f, pos, lateral, 22)
        else:
            a = forcing(w, row, k, f, 45)
            b = forcing(w, row, k, f, 46)
            restored = deficit * (ONE - wp.exp(-dt / F(0.38)))
            exchange += restored
            deficit -= restored
        pa = ice_pressure(a)
        pb = ice_pressure(b)
        # Initial gas is equilibrated to the entrance profile.
        if j == 0:
            tw = a
            tc = b
            pw = pa
            pc = pb
        elapsed = dt
        if j == steps:
            elapsed = F(0.5) * (dt + duration / F(steps))
        heat, dtgas = field(heat, a - tw, b - tc, x, elapsed, F(1.45e-5), count)
        humidity, dp = field(
            humidity, pa - pw, pb - pc, x, elapsed, F(1.7e-5), count
        )
        tw = a
        tc = b
        pw = pa
        pc = pb
        temp = mix(a, b, x) + dtgas
        base = mix(pa, pb, x) + dp
        loc = (temp - F(195.0)) * F(20.0)
        i = int(loc)
        if x <= ZERO or x >= ONE or i < 0 or i >= 1800:
            fail = ONE
            break
        frac = loc - F(i)
        es = lookup(prop, i, frac, 0)
        conductivity = lookup(prop, i, frac, 1)
        lam = lookup(prop, i, frac, 2)
        kelvin = lookup(prop, i, frac, 3)
        vapor = (
            base
            + config[row, 7] * wp.exp(-wp.max(ZERO, rel) / F(0.38)) * es
            - deficit * GAS_R * temp / MW_ICE
        )
        if vapor < ZERO:
            fail = ONE
        if j < steps and age >= config[row, 8]:
            dose += (
                dt
                * config[row, 9]
                * wp.exp(
                    wp.clamp(
                        (vapor / es - config[row, 10]) / config[row, 11],
                        F(-40.0),
                        F(40.0),
                    )
                )
            )
        total = F(0.0)
        for g in range(groups.shape[0]):
            r0 = groups[g, 0]
            r = radii[g, u]
            if j < steps and r == ZERO and vapor > es * wp.exp(kelvin / r0):
                trigger = -wp.log(
                    wp.max(F(1.0e-14), wp.frac(phase + groups[g, 2]))
                )
                if dose >= trigger:
                    r = r0
            if r > ZERO:
                p = potential(
                    temp, conductivity, es, vapor, r, r0, kelvin, ZERO
                )
                mid = wp.max(r0, interval(r, lam, alpha, dt * F(0.5) * p))
                q = potential(
                    temp, conductivity, es, vapor, mid, r0, kelvin, ZERO
                )
                r = interval(r, lam, alpha, dt * q)
                if r < r0:
                    r = F(-1.0)
                else:
                    total += (
                        supply
                        * groups[g, 1]
                        * (r * r * r - r0 * r0 * r0)
                        * WATER
                    )
                radii[g, u] = r
        deficit += total - ice
        ice = total
    record[u, 0] = ice
    record[u, 1] = deficit + exchange
    record[u, 2] = fail


def read(day):
    """Recover the preceding 20 seconds for every detection, including gaps."""
    with ZipFile(DATA / "walls.zip") as z:

        def get(name, date=day):
            with z.open(f"{name}{date}.csv") as f:
                return pl.read_csv(f)

        w = get("wall")
        obs = get("counts")
        dry = get("seed")
        ratio = dry["stock_cm3"][0] / get("seed", 23)["stock_cm3"][0]
    with ZipFile(DATA / "source-data.zip") as z:
        cfg = json.loads(z.read("settings.json"))
    cfg["N"] *= ratio
    t = w["sec"].to_numpy()
    idx = obs["sec"].to_numpy()[:, None] + np.arange(-20, 1)
    j = np.searchsorted(t, idx)
    np.testing.assert_array_equal(t[j], idx)
    return obs, w, j, dry, cfg


def boundary(w, case):
    """Build the two outside tracks of the width interpolation, in kelvin."""
    tracks = []
    left = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15]
    right = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15]
    for side in ("W", "C"):
        x = w.select([f"{side}{k}" for k in range(16)]).to_numpy()
        if case == "uniform":
            mean = x[:, :15].mean(1) if side == "W" else x[:, [3, 4, 7]].mean(1)
            x = np.broadcast_to(mean[:, None], x.shape)
        if case == "area":
            # Integral of the piecewise linear plate with constant end caps.
            weights = np.array([0.19, *([0.08] * 9), 0.09])
            mean = ((x[:, left] + x[:, right]) * 0.5) @ weights
            x = np.broadcast_to(mean[:, None], x.shape)
        if case == "mirror" and side == "W":
            tracks.extend([x[:, right], x[:, left]])
        else:
            tracks.extend([x[:, left], x[:, right]])
    return np.column_stack(
        [
            np.column_stack(tracks) + 273.15,
            w["center"],
            w["ew"].to_numpy() + 273.15,
            w["ec"].to_numpy() + 273.15,
        ]
    )


def simulate(
    inputs,
    case,
    n=128,
    steps=128,
    ages=2,
    seed=9003,
    modes=4,
    start=0.15,
    width=None,
    offset=0.0,
    wait=None,
    keep=None,
):
    """Check water balance and apply the optical thresholds."""
    obs, w, j, dry, p = inputs
    if keep is not None:
        obs = obs[keep]
        j = j[keep]
    cloud = boundary(w, case)
    vol = 9.1 / w["total"].to_numpy()[j[:, -1]]
    c = np.column_stack(
        [
            obs["stream"],
            vol * p["duration"],
            vol * 2.0,
            np.full(len(j), p["N"]),
            np.full(len(j), p["alpha"]),
            w["width"].to_numpy()[j[:, 2]] * 0.1,
            *[
                np.full(len(j), v)
                for v in [
                    start,
                    p["shift"] + offset,
                    p["wait"] if wait is None else wait,
                    p["speed"],
                    1.38,
                    p["slope"],
                ]
            ],
        ]
    )
    q = qmc.Sobol(4, scramble=True, seed=seed).random_base2(int(np.log2(n)))
    lateral = (
        np.clip(2 * q[:, 3] - 0.5, 0, 1) if width is None else np.full(n, width)
    )
    z = ndtri(np.clip(q[:, 1:3], 1.0e-9, 1 - 1.0e-9))
    lag = np.clip(np.exp(p["cv"] * z[:, 0] - 0.5 * p["cv"] ** 2), 0.7, 1.3)
    stream = np.column_stack([0.02 * z[:, 1], lag, lateral, q[:, 0] - 0.5])
    if (
        np.max(c[:, 1]) * stream[:, 1].max() + np.max(c[:, 2]) >= 20
        or not 0 <= modes <= 8
    ):
        raise ValueError("Unsupported history or mode count")
    ids = np.tile(np.arange(16), ages)
    groups = np.column_stack(
        [
            dry["radius_m"].to_numpy()[ids],
            dry["weight"].to_numpy()[ids] / ages,
            np.mod(
                ids * 0.6180339887498949
                + np.repeat(np.arange(ages) / ages, 16),
                1.0,
            ),
        ]
    )
    np.testing.assert_allclose(groups[:, 1].sum(), 1.0)
    output = []
    for chunk in np.array_split(np.arange(len(j)), int(np.ceil(len(j) / 80))):
        arrays = [
            wp.array(a, dtype=F, device="cuda:0")
            for a in [cloud[j[chunk]], c[chunk], table(), groups, stream]
        ]
        size = len(chunk) * n
        r = wp.zeros((len(groups), size), dtype=F, device="cuda:0")
        d = wp.zeros((size, 3), dtype=F, device="cuda:0")
        wp.launch(
            track,
            dim=size,
            inputs=[*arrays, r, d, steps, n, seed, modes],
            device="cuda:0",
        )
        wp.synchronize_device("cuda:0")
        result = d.numpy()
        radius = np.maximum(0.0, r.numpy().T)
        if result[:, 2].any() or not (
            np.isfinite(result).all() and np.isfinite(radius).all()
        ):
            raise ArithmeticError("Invalid exposure")
        np.testing.assert_allclose(
            result[:, 0], result[:, 1], atol=1.0e-15, rtol=1.0e-8
        )
        expected = (
            4
            * np.pi
            / 3
            * 917
            * p["N"]
            * 1.0e6
            * ((np.maximum(0, radius**3 - groups[:, 0] ** 3)) @ groups[:, 1])
        )
        np.testing.assert_allclose(
            expected, result[:, 0], atol=1.0e-15, rtol=1.0e-8
        )

        def response(diameter, radius=radius):
            y = ndtr(
                np.log(
                    np.maximum(1.0e-25, radius * 2.0e6 * p["scale"] / diameter)
                )
                / p["blur"]
            )
            return p["N"] * (y @ groups[:, 1]).reshape(-1, n).mean(1)

        output.append(np.column_stack([response(2.5), response(4.5)]))
    return np.vstack(output)


def histories(inputs):
    """Average just the three short intervals preceding detection."""
    _, w, j, _, _ = inputs
    return np.column_stack(
        [
            w[key].to_numpy()[j[:, 20 - lag - np.arange(3)]].mean(1)
            for key in ["S", "temp", "C3", "C4", "C7"]
            for lag in [2, 6, 10]
        ]
    )


def fractions(train, test, mask):
    """Fit an effective exposed fraction from the training data."""
    x = histories(train[0])
    h = train[1][:, 0][mask]
    m = measured(train[0][0])[mask]
    y = histories(test[0])
    result = []
    for n in (6, 15):
        mean = x[mask, :n].mean(0)
        std = x[mask, :n].std(0)
        u = np.column_stack([np.ones(mask.sum()), (x[mask, :n] - mean) / std])

        def residual(beta, u=u):
            return np.r_[(h * expit(u @ beta) - m) / 50, beta[1:]]

        def jacobian(beta, u=u, n=n):
            f = expit(u @ beta)
            return np.vstack(
                [u * (h * f * (1 - f) / 50)[:, None], np.eye(n + 1)[1:]]
            )

        fit = least_squares(
            residual, np.zeros(n + 1), jac=jacobian, ftol=1.0e-9, max_nfev=200
        )
        if not fit.success:
            raise ArithmeticError(fit.message)
        factor = expit(fit.x[0] + (y[:, :n] - mean) / std @ fit.x[1:])
        result.append(test[1][:, 0] * factor)
    return np.column_stack(result)


def measured(obs):
    """Large optical particles per cm³ before the 1.4 correction."""
    return obs["large"].to_numpy() * 0.06 / obs["sample"].to_numpy()


EVENTS = {
    23: [1708705198, 1708705203, 1708705507, 1708705517],
    28: [1709138222, 1709138226, 1709138291, 1709138300],
}
LAYOUTS = {
    "paths": {},
    "early": dict(start=0.11),
    "late": dict(start=0.19),
    "mirror": {},
}


def calculate():
    """Run the controlled comparison, numerical checks and path ensemble."""
    frames = []
    lanes = []
    checks = []
    for day in (23, 28):
        inputs = read(day)
        obs = inputs[0]
        time = obs["sec"].to_numpy()
        index = np.searchsorted(time, EVENTS[day])
        np.testing.assert_array_equal(time[index], EVENTS[day])
        print(f"Running both ramp directions on February {day}", flush=True)

        def fine(case, inputs=inputs, **kwargs):
            return simulate(
                inputs, case, n=256, steps=256, ages=2, modes=8, **kwargs
            )

        uniform = fine("uniform")
        spatial = fine("spatial")
        area = fine("area")
        test = (inputs, uniform)
        if day == 23:
            train = test
            good = obs["extra"].to_numpy() == 0
            up = obs["up"].to_numpy()
            empirical = np.empty((len(obs), 2))
            for flag in (up, ~up):
                empirical[flag] = fractions(train, test, good & ~flag)[flag]
        else:
            empirical = fractions(train, test, good)
        frames.append(
            pl.DataFrame(
                dict(
                    day=day,
                    sec=time,
                    observed=measured(obs),
                    complete=obs["extra"] == 0,
                    ice=obs["ice"],
                    uniform=uniform[:, 0],
                    spatial=spatial[:, 0],
                    area=area[:, 0],
                    average_fit=empirical[:, 0],
                    sensor_fit=empirical[:, 1],
                )
            )
        )
        for name, actual, target in [
            ("coarse", simulate(inputs, "spatial", ages=1), spatial),
            ("repeat", fine("spatial", seed=3456), spatial),
            (
                "refined",
                simulate(inputs, "spatial", 512, 512, 4, 9003, 8, keep=index),
                spatial[index],
            ),
        ]:
            delta = abs(actual[:, 0] - target[:, 0])
            checks.append(
                dict(
                    day=day,
                    run=name,
                    n=len(delta),
                    mean=delta.mean(),
                    maximum=delta.max(),
                )
            )
        for layout, options in LAYOUTS.items():
            for x in np.linspace(0, 1, 41):
                counts = fine(layout, width=x, keep=index, **options)[:, 0]
                lanes.append(
                    dict(
                        day=day,
                        layout=layout,
                        position=x,
                        first=counts[0],
                        last=counts[1],
                        second_start=counts[2],
                        second_end=counts[3],
                    )
                )
    return {
        "spatial.csv": pl.concat(frames),
        "lanes.csv": pl.DataFrame(lanes),
        "grid.csv": pl.DataFrame(checks),
    }


if __name__ == "__main__":
    wp.init()
    print(wp.get_device("cuda:0").name)
    with ZipFile(DATA / "figure-data.zip") as archive:
        for name, frame in calculate().items():
            with archive.open(name) as f:
                saved = pl.read_csv(f)
            for col in frame.columns:
                if frame[col].dtype == pl.Float64:
                    np.testing.assert_allclose(
                        frame[col], saved[col], atol=1.0e-5, rtol=0
                    )
                elif not frame[col].equals(saved[col]):
                    raise ValueError(f"Mismatch in {name} column {col}")
            print(f"Verified {name} ({len(frame)} rows).")
