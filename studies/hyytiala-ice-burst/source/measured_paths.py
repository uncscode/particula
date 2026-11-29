# %% Conditional single-column kinematics with observed range-resolved Doppler
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from study import (
    HERE,
    altitude,
    cases,
    cpu_one,
    events,
    json_dump,
    quantiles,
    totals,
    write_rows,
)


@wp.kernel
def trace(
    t0: wp.array(dtype=wp.float64),
    k: wp.array(dtype=wp.float64),
    v: wp.array(dtype=wp.float64),
    slow: wp.array2d(dtype=wp.float64),
    median: wp.array(dtype=wp.float64),
    z0: wp.float64,
    dz: wp.float64,
    layer: wp.array2d(dtype=wp.float64),
    weight: wp.array(dtype=wp.float64),
    anomaly: wp.array(dtype=wp.int32),
    step: wp.float64,
    limit: int,
    out: wp.array2d(dtype=wp.float64),
    fraction: wp.array2d(dtype=wp.float64),
):
    i, j = wp.tid()
    a = t0[j]
    z = wp.float64(0.0)
    now = a
    counted = wp.float64(0.0)
    result = wp.float64(-999.0)
    share = wp.float64(0.0)
    for m in range(limit):
        if now <= wp.float64(0.0):
            break
        # Cut exactly at each source-domain edge.
        dt = wp.min(step, now * wp.float64(60.0))
        if now > wp.float64(150.00000001) and now - dt / wp.float64(60.0) < wp.float64(
            150.0
        ):
            dt = (now - wp.float64(150.0)) * wp.float64(60.0)
        mid = now - dt / wp.float64(120.0)
        previous = now - dt / wp.float64(60.0)
        zmid = z + v[j] * dt / wp.float64(2.0)
        minute = int(wp.floor(mid + wp.float64(30.0)))
        gate = int(wp.floor((zmid - z0) / dz + wp.float64(0.5)))
        speed = v[j]
        has = False
        if (
            k[j] > wp.float64(0.5)
            and minute >= 0
            and minute < 180
            and gate >= 0
            and gate < 36
        ):
            ss = slow[minute, gate]
            if ss > wp.float64(-90.0):
                if anomaly[i] == 1:
                    ss += v[j] - median[minute]
                speed += weight[i] * (ss - v[j])
                has = True
        newz = z + speed * dt
        if now <= wp.float64(150.00000001):
            # Source surface sampled at half-minute nodes.
            time_index = wp.clamp(int(wp.floor(now * wp.float64(2.0))), 0, 299)
            h = wp.lerp(
                layer[i, time_index],
                layer[i, time_index + 1],
                now * wp.float64(2.0) - wp.float64(time_index),
            )
            previous_time_index = wp.clamp(
                int(wp.floor(previous * wp.float64(2.0))), 0, 299
            )
            hh = wp.lerp(
                layer[i, previous_time_index],
                layer[i, previous_time_index + 1],
                previous * wp.float64(2.0) - wp.float64(previous_time_index),
            )
            y = z - h
            yy = newz - hh
            if (y < wp.float64(0.0) and yy >= wp.float64(0.0)) or (
                y > wp.float64(0.0) and yy <= wp.float64(0.0)
            ):
                part = y / (y - yy)
                result = now - part * dt / wp.float64(60.0)
                if has:
                    counted += part * dt
                share = counted / ((a - result) * wp.float64(60.0))
                break
        if has:
            counted += dt
        now = previous
        z = newz
    out[i, j] = result
    fraction[i, j] = share


def run(dest):
    wp.init()
    device = wp.get_device("cuda:0")
    assert device.is_cuda
    start = perf_counter()
    ev = events()
    t, k, v, f, _ = ev
    obs = np.load(HERE / "spectra" / "slow-echo-fields.npz")
    valid = obs["detected"] & obs["available"] & np.isfinite(obs["centroid"])
    measured = np.where(valid, obs["centroid"], -999.0)
    np.testing.assert_array_equal(obs["minute"], np.arange(840, 1020))
    heights = obs["height_m"]
    dz = np.diff(heights).mean()
    np.testing.assert_allclose(
        heights, heights[0] + dz * np.arange(len(heights)), atol=0.01
    )
    med = []
    default = quantiles(v[k == 1], f[k == 1], 0.5)
    for minute in obs["minute"]:
        select = (k == 1) & (abs(t - (minute - 870 + 0.5)) <= 2)
        med.append(quantiles(v[select], f[select], 0.5) if select.any() else default)

    def d(x):
        return wp.array(
            np.ascontiguousarray(x, dtype="float64"), dtype=wp.float64, device=device
        )

    rows = []
    npaths = 0
    for dt in [10.0, 5.0, 2.5]:
        models = [
            (h, depth, w, a)
            for h in ["low_m", "central_m", "high_m"]
            for depth in [0.5, 1.0]
            for w in [0.0, 0.5, 1.0]
            for a in ([0, 1] if w else [0])
        ]
        layers = np.stack(
            [altitude(h, np.arange(301) / 2) * depth for h, depth, w, a in models]
        )
        shape = (len(models), len(k))
        out = wp.empty(shape, dtype=wp.float64, device=device)
        share = wp.empty(shape, dtype=wp.float64, device=device)
        a = wp.array(
            np.array([x[-1] for x in models], dtype="int32"),
            dtype=wp.int32,
            device=device,
        )
        wp.launch(
            trace,
            dim=shape,
            inputs=[
                d(t),
                d(k),
                d(v),
                d(measured),
                d(med),
                heights[0],
                dz,
                d(layers),
                d([x[-2] for x in models]),
                a,
                dt,
                int(np.ceil(210 * 60 / dt)) + 2,
                out,
                share,
            ],
            device=device,
        )
        src, obsfrac = out.numpy(), share.numpy()
        src[src < -900] = np.nan
        npaths += src.size
        for idx, (h, depth, w, anom) in enumerate(models):
            c = cases(True)[-1] | dict(track=h, depth=depth)
            s = src[idx]
            ss = obsfrac[idx]
            if w == 0:
                ref, _ = cpu_one(c, ev)
                assert np.sum(np.isfinite(ref) != np.isfinite(s)) <= 1
                # A coarse step can skip a very narrow pair of crossings inside
                # one step; compare the integrated scientific quantity too.
                check = totals(c, ev, ref, np.zeros(len(k)))
            r = totals(c, ev, s, np.zeros(len(k)))
            if w == 0:
                assert abs(r["late_over_early"] - check["late_over_early"]) < 0.001
            row = dict(
                contour=h,
                depth=depth,
                radar_weight=w,
                retain_camera_anomaly=anom,
                step_seconds=dt,
                early=r["early_ratio"],
                late=r["late_ratio"],
                late_over_early=r["late_over_early"],
            )
            for lo, label in [(0, "early"), (60, "late")]:
                pick = (k == 1) & (s >= lo) & (s < lo + 60)
                row[label + "_time_measured_fraction"] = np.average(
                    ss[pick], weights=f[pick]
                )
                row[label + "_median_travel_min"] = quantiles(
                    t[pick] - s[pick], f[pick], 0.5
                )
                row[label + "_mean_column_flux"] = r[label + "_sip"]
            row["fraction_unassigned_observed_crystal_flux"] = (
                f[(k == 1) & ~np.isfinite(s)].sum() / f[k == 1].sum()
            )
            rows.append(row)
    write_rows(dest / "measured-paths.csv", rows)
    json_dump(
        dest / "measured-paths-run.json",
        dict(
            scenarios=len(rows),
            trajectory_cases=npaths,
            seconds=perf_counter() - start,
            device=device.name,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=HERE)
    run(p.parse_args().dest)
