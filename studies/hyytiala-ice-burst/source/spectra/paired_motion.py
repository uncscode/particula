"""Test common short-period shifts of the slow polarimetric echo and bulk return."""

import argparse
import csv
from pathlib import Path

import numpy as np
from slow_echo import compute


def slope(x, y):
    return np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)


def run(src, out):
    d = np.load(src)
    cs = d["vv"]
    w = d["downspeed_m_s"]
    t = d["minute"]
    z = d["height_m"]
    rng = np.random.default_rng(39123)
    with np.errstate(invalid="ignore", divide="ignore"):
        bulk = np.einsum("ijk,k->ij", cs, w) / cs.sum(axis=2)
        outside = (w > 1.5) | (w < -0.5)
        outside_bulk = np.einsum("ijk,k->ij", cs[:, :, outside], w[outside]) / cs[
            :, :, outside
        ].sum(axis=2)
    keep = (t >= 930) & (t < 990)
    _, vel, _ = compute(d, -22, 2, 3)
    rows = []
    for gate in [358, 409, 511, 613, 690]:
        j = np.argmin(abs(z - gate))
        si = vel[keep, j]
        ba = bulk[keep, j]
        co = cs[keep, j]
        # First differences characterize changes between immediately adjacent minutes.
        mask = (
            np.isfinite(si[1:])
            & np.isfinite(si[:-1])
            & np.isfinite(ba[1:])
            & np.isfinite(ba[:-1])
        )
        ds = np.diff(si)
        db = np.diff(ba)
        if mask.sum() < 8:
            continue
        valid = co.sum(axis=-1) > 0
        frac = (
            co[:, (w >= -0.5) & (w <= 1.5)].sum(axis=1)[valid] / co.sum(axis=1)[valid]
        )
        dx, dy = db[mask], ds[mask]
        rr = np.corrcoef(dx, dy)[0, 1]
        # Moving-block bootstrap on the original paired-difference timeline. Mask after drawing.
        boots = []
        for _ in range(1000):
            starts = rng.integers(len(mask) - 4, size=12)
            ix = (starts[:, None] + np.arange(5)).ravel()[: len(mask)]
            ix = ix[mask[ix]]
            if len(ix) >= 4 and np.std(db[ix]) > 0:
                boots.append(slope(db[ix], ds[ix]))
        other = np.diff(outside_bulk[keep, j])[mask]
        rows.append(
            (
                z[j],
                len(dx),
                rr,
                slope(dx, dy),
                *np.percentile(boots, [2.5, 97.5]),
                np.median(frac),
                np.corrcoef(other, dy)[0, 1],
                slope(other, dy),
            )
        )
    with (out / "paired-motion.csv").open("w") as f:
        cw = csv.writer(f)
        cw.writerow(
            [
                "height_m",
                "paired_1min_differences",
                "correlation",
                "slope_slow_on_bulk",
                "five_minute_bootstrap_95_low",
                "five_minute_bootstrap_95_high",
                "median_fraction_copolar_power_in_slow_band",
                "corr_with_disjoint_speeds",
                "slope_with_disjoint_speeds",
            ]
        )
        cw.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.compact, args.output)
