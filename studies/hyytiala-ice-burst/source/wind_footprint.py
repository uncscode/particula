"""Conditional upstream footprints under frozen horizontal wind and fall speed."""

import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from extract_radar import field


def weighted_quantiles(speed, weight):
    mask = (speed > 0) & (weight > 0) & np.isfinite(speed) & np.isfinite(weight)
    x, w = speed[mask], weight[mask]
    idx = np.argsort(x)
    return np.interp([0.25, 0.5, 0.75], np.cumsum(w[idx]) / w.sum(), x[idx])


def read_velocities(path, name, nt=209):
    psd = field(path / (name + ".nc"), "PSD").reshape(nt, 5, 2, 300)[:, 0, 0, :]
    speed = field(path / (name + "_vels.nc"), "velocity_dist").reshape(
        nt, 4, 2, 4, 300
    )[:, 0, 0, 2, :]
    left = field(path / (name + ".nc"), "D_bins_left").reshape(nt, 300)
    right = field(path / (name + ".nc"), "D_bins_right").reshape(nt, 300)
    gate = slice(100, 115)  # Ground-arrival minute end stamps from 16:11 through 16:25.
    return weighted_quantiles(speed[gate], (psd * speed * (right - left))[gate])


def run(path, out):
    # One ascending sounding. Wind components are east and north, metres per second.
    d = np.genfromtxt(
        path / "sonde.txt", usecols=(0, 3, 7, 8, 9), skip_header=1, encoding="latin1"
    )
    d = d[: np.nanargmax(d[:, -1]) + 1]
    d = d[(d[:, -1] < 1350) & (np.diff(d[:, -1], prepend=-np.inf) > 0)]
    z = d[:, -1] - 150.0
    with (out / "sounding-low-level.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "s_after_161836",
                "temperature_degC",
                "wind_U_m_s",
                "wind_V_m_s",
                "height_m_AGL",
            ]
        )
        w.writerows(np.column_stack([d[:, :4], z]))
    source = next(
        r
        for r in csv.DictReader((out / "radar-heights.csv").open())
        if r["utc_center"] == "2024-02-16T16:18:30"
    )
    speeds = {name: read_velocities(path, name) for name in ["sip", "hemisphere"]}
    with (out / "wind-footprints.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "interface_case",
                "height_m",
                "population",
                "ground_flux_speed_quantile",
                "speed_m_s",
                "travel_min",
                "source_east_km",
                "source_north_km",
                "range_km",
            ]
        )
        for label in ["low_m", "central_m", "high_m"]:
            top = float(source[label])
            grid = np.r_[0, z[(z > 0) & (z < top)], top]
            wind = np.array([np.interp(grid, z, d[:, i]) for i in [2, 3]])
            for name, qs in speeds.items():
                for q, speed in zip([0.25, 0.5, 0.75], qs, strict=True):
                    # Upwind source relative to the camera. First sounding level held to the ground.
                    xy = -np.trapezoid(wind, x=grid, axis=1) / speed / 1000
                    w.writerow(
                        (
                            label,
                            top,
                            name,
                            q,
                            speed,
                            top / speed / 60,
                            *xy,
                            np.linalg.norm(xy),
                        )
                    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="Directory containing extracted original event files"
    )
    parser.add_argument(
        "output", type=Path, help="Directory containing radar-heights.csv"
    )
    args = parser.parse_args()
    run(args.data, args.output)
