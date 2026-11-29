# %% Compare mapped 409 m footprints of two different ground populations.
import argparse
from pathlib import Path

import numpy as np
from footprint import integrate, weighted_quantile
from wind_test import FIELDS, HERE, TARGET, make_sampler, write


def interpolate(sample, times, minute, point):
    i = np.searchsorted(times, minute)
    if not 0 < i < len(times):
        return np.full(3, np.nan)
    alpha = (minute - times[i - 1]) / (times[i] - times[i - 1])
    low, high = (sample(j, *(1000 * point)) for j in (i - 1, i))
    # Interpolate logarithmic quantities in linear power/ratio units.
    values = (1 - alpha) * 10 ** (low[:2] / 10) + alpha * 10 ** (high[:2] / 10)
    return np.r_[10 * np.log10(values), (1 - alpha) * low[2] + alpha * high[2]]


def run(out):
    w = np.load(HERE / "winds" / "hybrid-wind.npz")
    radar = np.load(HERE / "cband.npz")
    t = radar["time"]
    sample = make_sampler(radar)
    met = w["minute_utc"]
    z = w["height_agl_m"]
    zi = np.argmin(abs(z - TARGET))
    height = z[: zi + 1]
    c = np.load(HERE.parent / "camera.npz")
    m = (c["time"].astype("datetime64[us]") - np.datetime64("2024-02-16T00:00")).astype(
        "timedelta64[s]"
    ).astype(float) / 60 - 0.5
    width = c["right"].astype(float) - c["left"].astype(float)
    rows = []
    for kind in ("sounding", "lower_offset_fades", "lower_offset_held"):
        data = w[kind]
        if data.ndim == 2:
            data = np.broadcast_to(data, (len(met), *data.shape))
        layer = (data[:, :zi] + data[:, 1 : zi + 1]) / 2
        for start in range(890, 1020, 5):
            mid = start + 2.5
            hits = (m >= start) & (m < start + 5)
            groups = {}
            for k in ("sip", "hemisphere"):
                speed = c[k + "_v"][hits].astype(float)
                flux = c[k][hits].astype(float) * width * speed
                ok = np.isfinite(flux) & (flux > 0) & (speed > 0)
                groups[k] = (
                    flux[ok].sum() / 5,
                    weighted_quantile(speed[ok], flux[ok], [0.25, 0.5, 0.75]),
                )
            for j, q in enumerate((0.25, 0.5, 0.75)):
                loc = {}
                tm = {}
                for k, (total, s) in groups.items():
                    tm[k] = mid - TARGET / s[j] / 60
                    loc[k] = integrate(layer, met, height, s[j], mid)
                a, b = loc["sip"], loc["hemisphere"]
                tc, tp = tm["sip"], tm["hemisphere"]
                ice = interpolate(sample, t, tc, a)
                parent = interpolate(sample, t, tp, b)
                common = interpolate(sample, t, tc, b)
                rows.append(
                    dict(
                        wind=kind,
                        ground_start=start,
                        speed_quantile=q,
                        crystal_flux=groups["sip"][0],
                        pair_flux=groups["hemisphere"][0] / 2,
                        crystal_time=tc,
                        pair_time=tp,
                        crystal_e_km=a[0],
                        crystal_n_km=a[1],
                        parent_e_km=b[0],
                        parent_n_km=b[1],
                        separation_km=np.linalg.norm(a - b),
                        **{f"crystal_{f}": ice[k] for k, f in enumerate(FIELDS)},
                        **{f"parent_{f}": parent[k] for k, f in enumerate(FIELDS)},
                        **{
                            f"same_time_parent_{f}": common[k]
                            for k, f in enumerate(FIELDS)
                        },
                    )
                )
    write(out / "upwind-crossings.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE)
    run(p.parse_args().out)
