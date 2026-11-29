# %% Test the transport result with a continuous Doppler field and round trip.
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from forward import HOLD, sample_speeds, score
from study import (
    HERE,
    altitude,
    cases,
    events,
    json_dump,
    quantiles,
    totals,
    write_rows,
)


@wp.func
def speed_at(
    t: wp.float64,
    z: wp.float64,
    v: wp.float64,
    w: wp.float64,
    z0: wp.float64,
    dz: wp.float64,
    field: wp.array2d(dtype=wp.float64),
):
    tf = t + wp.float64(29.5)
    zf = (z - z0) / dz
    i = int(wp.floor(tf))
    j = int(wp.floor(zf))
    ut = tf - wp.float64(i)
    uz = zf - wp.float64(j)
    res = v
    if w > wp.float64(0.0) and i >= -1 and i < 180 and j >= -1 and j < 36:
        for di in range(2):
            for dj in range(2):
                ii = i + di
                jj = j + dj
                if ii >= 0 and ii < 180 and jj >= 0 and jj < 36:
                    vv = field[ii, jj]
                    if vv > wp.float64(-90.0):
                        wt = wp.where(di == 1, ut, wp.float64(1.0) - ut)
                        wz = wp.where(dj == 1, uz, wp.float64(1.0) - uz)
                        res += w * wt * wz * (vv - v)
    return res


@wp.func
def level(t: wp.float64, h: wp.array(dtype=wp.float64)):
    i = wp.clamp(int(wp.floor(t * wp.float64(2.0))), 0, 299)
    return wp.lerp(h[i], h[i + 1], t * wp.float64(2.0) - wp.float64(i))


@wp.kernel
def integrate(
    start: wp.array(dtype=wp.float64),
    velocity: wp.array(dtype=wp.float64),
    field: wp.array2d(dtype=wp.float64),
    layer: wp.array(dtype=wp.float64),
    z0: wp.float64,
    dz: wp.float64,
    step: wp.float64,
    w: wp.float64,
    back: int,
    nmax: int,
    result: wp.array(dtype=wp.float64),
):
    j = wp.tid()
    t = start[j]
    v = velocity[j]
    z = wp.float64(0.0)
    sign = wp.float64(1.0)
    if back == 0:
        z = level(t, layer)
        sign = wp.float64(-1.0)
    root = wp.float64(-999.0)
    for m in range(nmax):
        if t > wp.float64(209.001) or t <= wp.float64(0.0):
            break
        dt = step
        if back == 1:
            dt = wp.min(dt, t * wp.float64(60.0))
            if t > wp.float64(150.00000001) and t - dt / wp.float64(60.0) < wp.float64(
                150.0
            ):
                dt = (t - wp.float64(150.0)) * wp.float64(60.0)
        tnew = t - sign * dt / wp.float64(60.0)
        first = speed_at(t, z, v, w, z0, dz, field)
        mid = speed_at(
            (t + tnew) * wp.float64(0.5),
            z + sign * dt * first * wp.float64(0.5),
            v,
            w,
            z0,
            dz,
            field,
        )
        newz = z + sign * dt * mid
        if back == 0 and newz <= wp.float64(0.0):
            root = t + z / (z - newz) * dt / wp.float64(60.0)
            break
        if back == 1 and t <= wp.float64(150.00000001):
            y = z - level(t, layer)
            yy = newz - level(tnew, layer)
            if (y < wp.float64(0.0) and yy >= wp.float64(0.0)) or (
                y > wp.float64(0.0) and yy <= wp.float64(0.0)
            ):
                root = t - y / (y - yy) * dt / wp.float64(60.0)
                break
        t = tnew
        z = newz
    result[j] = root


def main(dest):
    wp.init()
    dev = wp.get_device("cuda:0")
    start = perf_counter()

    def a(x):
        return wp.array(
            np.ascontiguousarray(x, dtype="float64"), dtype=wp.float64, device=dev
        )

    ev = events()
    t, k, v, f, diam = ev
    d = np.load(HERE / "spectra" / "slow-echo-fields.npz")
    z = d["height_m"]
    delta = np.diff(z).mean()
    field = a(np.where(d["available"] & d["detected"], d["centroid"], -999.0))
    h = a(altitude("central_m", np.arange(301) * 0.5))
    npath = 0

    def trace(st, vel, w, dt, back):
        nonlocal npath
        npath += len(st)
        out = wp.empty(len(st), dtype=wp.float64, device=dev)
        wp.launch(
            integrate,
            dim=len(st),
            device=dev,
            inputs=[
                a(st),
                a(vel),
                field,
                h,
                z[0],
                delta,
                dt,
                w,
                back,
                int(np.ceil(211 * 60 / dt)) + 4,
                out,
            ],
        )
        y = out.numpy()
        y[y < -900] = np.nan
        return y

    scores = []
    history = []
    checks = []
    half = k == 0
    obs = np.bincount(t[~half].astype(int), weights=f[~half], minlength=209)
    for dt in [5.0, 2.5, 1.25]:
        step_minutes = 0.5
        tau = np.arange(step_minutes / 2, 150, step_minutes)
        vq = sample_speeds(ev, HOLD, 128, False)[0]
        for w in [0.0, 0.5, 1.0]:
            src = np.empty(len(k))
            src[half] = trace(t[half], v[half], 0.0, dt, 1)
            src[~half] = trace(t[~half], v[~half], w, dt, 1)
            stats = totals(cases(True)[-1], ev, src, np.zeros(len(k)))
            keep = ~half & np.isfinite(src)
            landed = trace(src[keep], v[keep], w, dt, 0)
            finite = np.isfinite(landed)
            e = abs(landed[finite] - t[keep][finite]) * 60
            error = quantiles(e, f[keep][finite], [0.5, 0.95, 0.99])
            arr = trace(
                np.repeat(tau, len(vq)), np.tile(vq, len(tau)), w, dt, 0
            ).reshape(len(tau), len(vq))
            keep_time = np.isfinite(arr) & (arr < 209)
            basis = np.zeros((209, 4))
            tail = 0.0
            total = 0.0
            for phase in [0, 1]:
                for large in [0, 1]:
                    s = (
                        half
                        & np.isfinite(src)
                        & ((src >= 60) == phase)
                        & ((diam >= 0.0005) == large)
                    )
                    supply = np.bincount(
                        (src[s] / step_minutes).astype(int),
                        weights=f[s] / 2,
                        minlength=len(tau),
                    )
                    ww = np.broadcast_to(supply[:, None] / len(vq), arr.shape)
                    basis[:, phase * 2 + large] = np.bincount(
                        arr[keep_time].astype(int), weights=ww[keep_time], minlength=209
                    )
                    tail += ww[~keep_time].sum()
                    total += supply.sum()
            np.testing.assert_allclose(tail + basis.sum(), total, rtol=1e-12)
            name = f"smooth_{w}_{dt}"
            s, p = score(basis, obs, HOLD, name)
            scores += s
            history += p
            checks.append(
                dict(
                    case=name,
                    weight=w,
                    dt_s=dt,
                    early=stats["early_ratio"],
                    late=stats["late_ratio"],
                    ratio=stats["late_over_early"],
                    roundtrip_assigned_flux_fraction=f[keep][finite].sum()
                    / f[keep].sum(),
                    roundtrip_abs_median_s=error[0],
                    roundtrip_abs_p95_s=error[1],
                    roundtrip_abs_p99_s=error[2],
                    budget_outside_record_fraction=tail / total,
                )
            )
    write_rows(dest / "smooth-checks.csv", checks)
    write_rows(dest / "smooth-scores.csv", scores)
    write_rows(dest / "smooth-blocks.csv", history)
    json_dump(
        dest / "smooth-run.json",
        dict(
            configurations=len(checks),
            trajectory_cases=npath,
            device=dev.name,
            seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=HERE)
    main(p.parse_args().dest)
