# %% Backtrack measured downward camera flux to a plane at radar-gate height.
"""Calculate class-specific source footprints and a time-dependent radar shift."""

import argparse
from pathlib import Path

import numpy as np
from wind_test import FIELDS, HERE, TARGET, agreement, make_sampler, write


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    return np.interp(q, np.cumsum(weights[order]) / sum(weights), values[order])


def integrate(east_north, times, heights, speed, arrival):
    dz = np.diff(heights)
    zm = (heights[:-1] + heights[1:]) / 2
    when = arrival - zm / speed / 60
    # At the height midpoints, interpolate the time history of each wind component.
    a = np.searchsorted(times, when).clip(1, len(times) - 1) - 1
    p = ((when - times[a]) / (times[a + 1] - times[a])).clip(0, 1)
    h = np.arange(len(zm))
    uv = (1 - p[:, None]) * east_north[a, h] + p[:, None] * east_north[a + 1, h]
    return -np.sum(uv * dz[:, None], axis=0) / speed / 1000


def run(out):
    w = np.load(HERE / "winds" / "hybrid-wind.npz")
    c = np.load(HERE.parent / "camera.npz")
    widths = c["right"].astype(float) - c["left"].astype(float)
    times = w["minute_utc"]
    alt = w["height_agl_m"]
    zi = np.argmin(abs(alt - TARGET))
    assert abs(alt[zi] - TARGET) < 0.01
    heights = alt[: zi + 1]
    ground_t = (
        c["time"].astype("datetime64[us]") - np.datetime64("2024-02-16T00:00")
    ).astype("timedelta64[s]").astype(float) / 60 - 0.5
    records = []
    results = []
    arch = np.load(HERE / "cband.npz")
    t = arch["time"]
    sample = make_sampler(arch)
    for model in ("sounding", "lower_offset_fades", "lower_offset_held"):
        field = w[model]
        if field.ndim == 2:
            field = np.broadcast_to(field, (len(times), *field.shape))
        layer = (field[:, :zi] + field[:, 1 : zi + 1]) / 2
        for ptype in ("sip", "hemisphere"):
            speeds = c[ptype + "_v"].astype(float)
            flux = c[ptype].astype(float) * widths * speeds
            for name, lo, hi in (
                ("onset", 915, 930),
                ("peak", 950, 960),
                ("decline", 1000, 1010),
            ):
                m, d = np.where(
                    (ground_t[:, None] >= lo)
                    & (ground_t[:, None] < hi)
                    & (flux > 0)
                    & (speeds > 0)
                )
                total = flux[m, d].sum()
                feasible = ground_t[m] - TARGET / speeds[m, d] / 60 >= times[0]
                m, d = m[feasible], d[feasible]
                weight = flux[m, d]
                points = np.array(
                    [
                        integrate(layer, times, heights, speeds[i, j], ground_t[i])
                        for i, j in zip(m, d)
                    ]
                )
                r = np.linalg.norm(points, axis=1)
                q = weighted_quantile(r, weight, [0.25, 0.5, 0.75])
                travel = weighted_quantile(TARGET / speeds[m, d] / 60, weight, 0.5)
                xy = [weighted_quantile(points[:, j], weight, 0.5) for j in (0, 1)]
                records.append(
                    dict(
                        wind=model,
                        population=ptype,
                        phase=name,
                        fraction_covered=weight.sum() / total,
                        range_q25=q[0],
                        range_median_km=q[1],
                        range_q75=q[2],
                        median_east_km=xy[0],
                        median_north_km=xy[1],
                        median_travel_min=travel,
                    )
                )
        for lag in (1, 2, 3):
            preds = []
            obs = []
            for i in range(lag, len(t)):
                # Integrate horizontal wind over actual time between scans at 409 m.
                grid = np.r_[
                    t[i - lag], times[(times > t[i - lag]) & (times < t[i])], t[i]
                ]
                uv = np.column_stack(
                    [np.interp(grid, times, field[:, zi, k]) for k in (0, 1)]
                )
                s = np.trapezoid(uv, x=grid * 60, axis=0)
                preds.append(sample(i - lag, *(-s)))
                obs.append(sample(i, 0, 0))
            for j, f in enumerate(FIELDS):
                n, mae, r = agreement(np.array(preds)[:, j], np.array(obs)[:, j])
                results.append(
                    dict(model=model, lead_min=lag * 5, field=f, n=n, mae=mae, rho=r)
                )
    write(out / "camera-crossings.csv", records)
    write(out / "changing-wind-test.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE)
    run(p.parse_args().out)
