"""Check the sign and power magnitudes against the released radar moments."""

import csv
import subprocess
import tempfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from slow_echo import compute


def read_field(path, key, dtype):
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "values"
        subprocess.run(
            ["h5dump", "-d", key, "-b", "LE", "-o", str(binary), str(path)],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        a = np.fromfile(binary, dtype)
    return a


def camera(folder):
    times = read_field(folder / "sip.nc", "time", "<i8").astype("datetime64[us]")
    utc_min = (
        times.astype("datetime64[m]") - np.datetime64("2024-02-16T00:00", "m")
    ).astype(int)
    n = len(times)
    left, right = [
        read_field(folder / "sip.nc", k, "<f4").reshape(n, 300)
        for k in ("D_bins_left", "D_bins_right")
    ]
    psd = read_field(folder / "sip.nc", "PSD", "<f4").reshape(n, 5, 2, 300)[:, 0, 0]
    v = read_field(folder / "sip_vels.nc", "velocity_dist", "<f4").reshape(
        n, 4, 2, 4, 300
    )[:, 0, 0, 2]
    valid = (
        (psd > 0)
        & (v > 0)
        & np.isfinite(v)
        & np.isfinite(psd)
        & (psd < 1e20)
        & (v < 1e20)
    )
    mass = np.where(valid, psd * v * (right - left), 0)

    def median(j):
        if not np.any(mass[j] > 0):
            return np.nan
        ix = np.argsort(v[j])
        return np.interp(
            0.5,
            np.cumsum(mass[j, ix], dtype=float) / mass[j].sum(dtype=float),
            v[j, ix],
        )

    return dict(zip(utc_min - 1, [median(i) for i in range(n)], strict=True))


def run(src, radar_nc, data, out):
    d = np.load(src)
    m = d["minute"]
    z = d["height_m"]
    w = d["downspeed_m_s"]
    v = d["vv"]
    h = d["hh"]
    radar_time = read_field(radar_nc, "time", "<f4").astype("f8") * 60
    nt = len(radar_time)
    alt = read_field(radar_nc, "range", "<f4")
    assert np.allclose(alt[: len(z)], z, atol=0.01)
    own = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        own["v"] = -np.einsum("ijk,k->ij", v, w) / v.sum(
            axis=2
        )  # Cloudnet upward-positive.
        own["ldr"] = 10 * np.log10(h.sum(axis=2) / v.sum(axis=2))
    checks = []
    for k, est in own.items():
        obs = read_field(radar_nc, k, "<f4").reshape(nt, len(alt))[:, : len(z)]
        obs = np.where(abs(obs) < 1e10, obs, np.nan)
        obs = np.array(
            [
                np.nanmedian(obs[(radar_time >= t) & (radar_time < t + 1)], axis=0)
                for t in m
            ]
        )
        diff = (est - obs).ravel()
        ok = np.isfinite(diff)
        for key, n in [
            ("sample_points", ok.sum()),
            ("median_signed", np.nanmedian(diff)),
            ("MAE", np.nanmean(abs(diff))),
            ("p95_abs", np.nanpercentile(abs(diff), 95)),
            ("correlation", np.corrcoef(est.ravel()[ok], obs.ravel()[ok])[0, 1]),
        ]:
            checks.append((k, key, n))
    with (out / "radar-product-check.csv").open("w") as f:
        cw = csv.writer(f)
        cw.writerow(["variable", "statistic", "value"])
        cw.writerows(checks)
    speeds = camera(data)
    flags, vel, _ = compute(d, -22, 2, 3)
    roi = (m >= 930) & (m < 990)
    intervals = []
    for zz in (102, 204, 409, 511, 613, 690):
        j = np.argmin(abs(z - zz))
        for lag in [0, 10, 20]:
            cam = np.array([speeds.get(t + lag, np.nan) for t in m])
            good = roi & flags[:, j] & np.isfinite(cam)
            x = vel[good, j]
            y = cam[good]
            if len(x) == 0:
                continue
            intervals.append(
                (
                    z[j],
                    lag,
                    len(x),
                    np.median(x),
                    np.median(y),
                    np.median(x - y),
                    np.mean(x <= 0),
                    *np.percentile(x, [25, 75]),
                    *np.percentile(y, [25, 75]),
                )
            )
    with (out / "surface-speed-check.csv").open("w") as f:
        cw = csv.writer(f)
        cw.writerow(
            [
                "height_m",
                "camera_lag_min",
                "minutes",
                "radar_median",
                "camera_median",
                "paired_median_difference",
                "radar_fraction_up_or_stationary",
                "radar_q25",
                "radar_q75",
                "camera_q25",
                "camera_q75",
            ]
        )
        cw.writerows(intervals)
    return checks, intervals


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("radar_nc", type=Path)
    p.add_argument("event_directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.compact, args.radar_nc, args.event_directory, args.output)
