"""Compact sphere test. Custom trajectories with tabulated Particula speeds."""

import sys
import time
from functools import lru_cache

import numpy as np
import polars as pl
import warp as wp
from profiles import ei, profiles
from reference import initial


@wp.kernel
def fall(
    env: wp.array3d(dtype=float),
    vel: wp.array2d(dtype=float),
    cases: wp.array2d(dtype=float),
    result: wp.array2d(dtype=float),
    dz: float,
):
    b = wp.tid()
    h = int(cases[b, 0])
    steps = int(cases[b, 1] / dz)
    r2 = cases[b, 2] * cases[b, 2]
    down = cases[b, 3]
    scale = cases[b, 4]
    mode = int(cases[b, 5])
    sec = float(0.0)
    east = float(0.0)
    y = float(0.0)
    speed = float(0.0)
    state = int(0)
    at11 = float(-1.0)
    at12 = float(-1.0)
    at13 = float(-1.0)
    at14 = float(-1.0)
    for idx in range(13, 20):
        result[b, idx] = -1.0
    at1 = float(-1.0)
    at6 = float(-1.0)
    at10 = float(-1.0)
    for i in range(steps):
        pos = (float(i) + 0.5) * dz
        j = int(pos)
        f = pos - float(j)
        g = 1.0 - f
        ix = g * env[h, j, 0] + f * env[h, j + 1, 0]
        factor = g * env[h, j, 1] + f * env[h, j + 1, 1]
        sc = g * env[h, j, 2] + f * env[h, j + 1, 2]
        w = g * env[h, j, 3] + f * env[h, j + 1, 3] + down
        if cases[b, 6] > 0.0:
            blend = wp.clamp((pos - cases[b, 6] + 50.0) / 100.0, 0.0, 1.0)
            w = w * (1.0 - blend) + cases[b, 7] * blend
        u = g * env[h, j, 4] + f * env[h, j + 1, 4]
        r = wp.sqrt(r2)
        if r >= 450.0 or ix < 0.0 or ix >= 50.0:
            state = 4
            break
        density_bin = int(ix)
        k = int(r)
        a = r - float(k)
        c = ix - float(density_bin)
        v = (1.0 - c) * (
            (1.0 - a) * vel[density_bin, k] + a * vel[density_bin, k + 1]
        ) + c * (
            (1.0 - a) * vel[density_bin + 1, k]
            + a * vel[density_bin + 1, k + 1]
        )
        speed = v + w
        if speed <= 0.0:
            state = 2
            break
        re = 2.0 * r * (0.44 + ix * 0.005) * v / 16.4
        X = sc * wp.sqrt(re)
        vent = wp.max(1.0, 0.78 + 0.308 * X)
        if mode == 1:
            vent = 1.0 + 0.00108 * 0.795853 * re
        if mode == 2 and X < 1.4:
            vent = 1.0 + 0.108 * X * X
        dt = dz / speed
        rate = factor * scale * vent
        if rate < 0.0 and r2 + dt * rate <= 0.0:
            dt = -r2 / rate
            state = 1
        if sec + dt > 3600.0:
            dt = 3600.0 - sec
            state = 3
        for idx in range(7):
            at = float(idx + 2) * 60.0
            if idx >= 4:
                at += 60.0
            if sec <= at and sec + dt >= at:
                result[b, 13 + idx] = y + (at - sec) * speed
        if sec <= 660.0 and sec + dt >= 660.0:
            at11 = y + (660.0 - sec) * speed
        if sec <= 720.0 and sec + dt >= 720.0:
            at12 = y + (720.0 - sec) * speed
        if sec <= 780.0 and sec + dt >= 780.0:
            at13 = y + (780.0 - sec) * speed
        if sec <= 840.0 and sec + dt >= 840.0:
            at14 = y + (840.0 - sec) * speed
        if sec <= 60.0 and sec + dt >= 60.0:
            at1 = y + (60.0 - sec) * speed
        if sec <= 360.0 and sec + dt >= 360.0:
            at6 = y + (360.0 - sec) * speed
        if sec <= 600.0 and sec + dt >= 600.0:
            at10 = y + (600.0 - sec) * speed
        sec += dt
        east += u * dt
        y += dt * speed
        r2 = wp.max(0.0, r2 + rate * dt)
        if state != 0:
            break
    result[b, 0] = float(state)
    result[b, 1] = y
    result[b, 2] = sec
    result[b, 3] = wp.sqrt(r2)
    result[b, 4] = speed
    result[b, 5] = east / 1000.0
    result[b, 6] = at6
    result[b, 7] = at10
    result[b, 8] = at1
    result[b, 9] = at11
    result[b, 10] = at12
    result[b, 11] = at13
    result[b, 12] = at14


def prepare():
    """Add wind and humidity substitutions to the measured profiles."""
    data = profiles()
    june = data["June_IGRA"]

    def add(key):
        a = june.copy()
        data[key] = a
        return a

    add("J_reverse")[2] = june[2, ::-1]
    add("J_uniform")[2] = june[2].mean()
    a = add("J_gridwind")
    a[3] = data["June_30.5_114.5"][3]
    a = add("J_gridRH")
    a[2] = data["June_30.5_114.5"][2]
    a = add("J_gridstill")
    a[:] = data["June_30.5_114.5"]
    a[3] = 0.0
    for shift in [-100, 100]:
        a = add(f"J_shift{shift}")
        a[2] = np.interp(np.arange(1501) + shift, np.arange(1501), june[2])
    return data


def atmos(data):
    """Pack drag, vapor exchange and wind fields for the device."""
    fields = []
    for p, t, rh, d, u, _ in data.values():
        rho = p / 287.05 / t
        dv = 2.11e-5 * (t / 273.15) ** 1.94 * 101325 / p
        sc = (1.64e-5 / (rho * dv)) ** (1 / 3)
        L = 2.834e6
        F = 461.5 * t / (dv * ei(t)) + L / (0.023 * t) * (L / (461.5 * t) - 1)
        field = np.column_stack(
            [(rho - 0.44) / 0.005, 2.0e12 * (rh - 1) / (917 * F), sc, d, u]
        )
        fields.append(np.pad(field, ((0, 1501 - len(p)), (0, 0)), mode="edge"))
    return np.array(fields, dtype="f")


def evaluate(data, cases, dz, name, save=True):
    """Integrate independent trajectories on CUDA with height step dz in metres."""
    tic = time.monotonic()

    @lru_cache(None)
    def invert(air, s):
        return 1.0e6 * initial(s, air, "drag")

    rows = []
    params = []
    for key, s, down, scale, mode, fixed, *extra in cases:
        a = data[key]
        r = invert(
            a[0, 0] / 287.05 / a[1, 0],
            round(s - (0 if fixed else down) - a[3, 0], 8),
        )
        params.append(
            [
                list(data).index(key),
                a.shape[1] - 1,
                r,
                down,
                scale,
                mode,
                *(extra or [0.0, 0.0]),
            ]
        )
        rows.append((key, s, down, scale, mode, fixed, r))
    init = time.monotonic()
    device = "cuda:0"
    arrays = [
        wp.array(x, dtype=float, device=device)
        for x in [
            atmos(data),
            np.load("velocity.npy").astype("f"),
            np.array(params, dtype="f"),
        ]
    ]
    result = wp.zeros((len(cases), 20), dtype=float, device=device)
    wp.synchronize_device(device)
    before = time.monotonic()
    wp.launch(fall, len(cases), inputs=[*arrays, result, dz], device=device)
    wp.synchronize_device(device)
    after = time.monotonic()
    o = result.numpy().astype(float)
    assert (
        np.isfinite(o).all() and np.max(o[:, 0]) < 4 and np.min(o[:, 1:4]) >= 0
    )
    print(
        name,
        dz,
        len(o),
        "input_s",
        init - tic,
        "device_s",
        after - before,
        "array_bytes",
        sum(x.size * 4 for x in [*arrays, result]),
        "states",
        np.unique(o[:, 0], return_counts=True),
        flush=True,
    )
    df = pl.DataFrame(
        rows,
        schema=["profile", "speed", "down", "scale", "mode", "fixed", "r0"],
        orient="row",
        infer_schema_length=None,
    )
    for i, k in enumerate(
        [
            "state",
            "distance",
            "seconds",
            "radius",
            "end_speed",
            "east_km",
            "y360",
            "y600",
            "y60",
            "y660",
            "y720",
            "y780",
            "y840",
            "y120",
            "y180",
            "y240",
            "y300",
            "y420",
            "y480",
            "y540",
        ]
    ):
        df = df.with_columns(pl.Series(k, o[:, i]))
    df = df.with_columns(
        (pl.col("radius") / pl.col("r0")).pow(3).alias("fraction")
    )
    if save:
        df.write_csv(name + ".csv", float_precision=7)
    return df


def pilot(data):
    """Choose short runs spanning both events and all ventilation modes."""
    return [
        (k, s, d, 1.0, m, False)
        for k in ["June_IGRA", "June_30.5_114.5", "May_IGRA"]
        for s in ([1.5] if k.startswith("M") else [2.5, 1.5])
        for d in ([0.0, 0.25] if s == 2.5 else [0.0])
        for m in range(3)
    ]


if __name__ == "__main__":
    wp.init()
    data = prepare()
    if sys.argv[1] == "pilot":
        for dz in [2.0, 1.0, 0.25]:
            evaluate(data, pilot(data), dz, "pilot" + str(dz))
    if sys.argv[1] == "full":
        matrix = [
            (k, s, d, 1.0, m, f)
            for k in data
            for s in ([1.5] if k.startswith("May") else [1.5, 2.0, 2.5, 3.0])
            for d in [-0.25, 0.0, 0.25]
            for m in range(3)
            for f in [False, True]
            if not (d == 0 and f)
        ]
        for dz in [1.0, 0.25, 0.0625]:
            evaluate(data, matrix, dz, "controls" + str(dz))
        grid = [
            ("June_IGRA", s, float(d) / 100, float(scale) / 100, m, False)
            for s in [1.5, 2.0, 2.5, 3.0]
            for d in range(-50, 51, 5)
            for scale in range(25, 121)
            for m in [0, 1]
        ]
        for dz in [1.0, 0.25]:
            evaluate(data, grid, dz, "grid" + str(dz))
        # Refine the wind and moisture thresholds immediately around the central reference.
        cuts = [
            ("June_IGRA", 2.5, d, x, 0, False)
            for d, x in [(i / 1000, 1.0) for i in range(-300, 301)]
            + [(0.0, i / 1000) for i in range(200, 1101) if i != 1000]
        ]
        for dz in [1.0, 0.25, 0.0625]:
            evaluate(data, cuts, dz, "cuts" + str(dz))
