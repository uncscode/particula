"""Compare the selected radar speed passbands to the surface hemisphere flux."""

import argparse
import csv
from pathlib import Path

import numpy as np


def check(camera, out):
    with np.load(camera) as c:
        end = c["time"].astype("datetime64[us]").astype("datetime64[m]")
        start = (end - np.datetime64("2024-02-16T00:00", "m")).astype(int) - 1
        v = c["hemisphere_v"].astype(float)
        f = np.nan_to_num(
            c["hemisphere"].astype(float) * (c["right"] - c["left"]) * v, nan=0
        )
    valid = (f > 0) & np.isfinite(v) & (v > 0)
    with out.open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "start_utc_min",
                "end_utc_min",
                "speed_low_m_s",
                "speed_high_m_s",
                "fraction_downward_hemisphere_flux",
            ]
        )
        for lo, hi in [
            (900, 910),
            (915, 930),
            (950, 960),
            (1000, 1010),
            (1010, 1020),
            (870, 1020),
        ]:
            use = valid & (start[:, None] >= lo) & (start[:, None] < hi)
            den = f[use].sum()
            for v0, v1 in [(2, 6), (4, 8), (5, 9), (6, 9)]:
                writer.writerow(
                    [lo, hi, v0, v1, f[use & (v >= v0) & (v <= v1)].sum() / den]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("camera", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    check(a.camera, a.output)
