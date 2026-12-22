"""Projection-preserving optical controls for the flaming particle.

The thicknesses and assignment of material to classes are hypotheses.
The site labels and outer support are read from the published image.
All lengths are nm unless marked otherwise. ADDA is optional for replay.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import polars as pl
from depth import directions, solve

from optics import SOOT, index

PITCH = 35.0


def layers(sites, refine, layout, load=2):
    """Voxelize a stepped surface and check the two column budgets."""
    if refine % 2 != 0 or refine <= 0:
        raise ValueError("Use even refinement for exact midplanes")
    if load not in (0, 1, 2, 3):
        raise ValueError("Loading must be in units of the site pitch")
    y, x, ec, sc = (
        sites.select("row", "column", "eligible", "soot").to_numpy().T
    )
    if not np.all((sc >= 0) & (sc <= ec) & (ec <= 1)):
        raise ValueError("Inconsistent class supports")
    rows = np.where(ec, 3, 1) * refine
    amount = sc * refine * load
    count = np.broadcast_to(
        np.arange(rows.max()) < rows[:, None, None, None],
        (len(x), refine, refine, rows.max()),
    )
    i, a, b, j = np.nonzero(count)
    # Center every column on the same plane. At fixed viewing direction
    # the three pairs of projected maps must agree site for site.
    outer = (rows.max() - rows) // 2
    if layout == "middle":
        soot = np.abs(2 * j + 1 - rows[i]) < amount[i]
    elif layout == "split":
        soot = np.abs(2 * j + 1 - rows[i]) > rows[i] - amount[i]
    else:
        raise ValueError(layout)
    np.testing.assert_array_equal(np.bincount(i), rows * refine**2)
    np.testing.assert_array_equal(
        np.bincount(i[soot], minlength=len(x)), amount * refine**2
    )
    geom = np.column_stack(
        [x[i] * refine + a, y[i] * refine + b, j + outer[i], 1 + soot]
    )
    geom[:, :3] -= geom[:, :3].min(axis=0)
    return geom


def design(order):
    """Return Lebedev weights with z reflections folded by mirror symmetry."""
    if order not in (6, 14, 26):
        raise ValueError(order)
    for i, (direction, _) in enumerate(list(directions())[:order]):
        if direction[2] < 0:
            continue
        w = {
            6: 1 / 6,
            14: 1 / 15 if i < 6 else 3 / 40,
            26: 1 / 21 if i < 6 else (9 / 280 if i < 14 else 4 / 105),
        }[order]
        yield i, tuple(map(int, direction)), w * (2 if direction[2] else 1)


def run(executable, folder, target, jobs):
    """Compute sequential directional cross sections in square micrometres."""
    t = pl.read_csv(folder / "flaming.csv")
    with target.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "wave layout refine load rule id dx dy dz voxels soot_voxels "
            "abs_um2 ext_um2 soot_um2".split()
        )
        for wave, layout, refine, load, order, start, rule in jobs:
            geom = layers(t, refine, layout, load)
            for i, vec, _ in design(order):
                if i < start:
                    continue
                before = time.monotonic()
                response = solve(
                    executable,
                    geom,
                    PITCH / refine,
                    wave,
                    [index(wave), SOOT],
                    vec,
                    rule,
                )
                writer.writerow(
                    [
                        wave,
                        layout,
                        refine,
                        load,
                        rule,
                        i,
                        *vec,
                        len(geom),
                        (geom[:, 3] == 2).sum(),
                        *response[:2],
                        response[2] if rule == "rrc" else None,
                    ]
                )
                f.flush()
                print(
                    wave,
                    layout,
                    refine,
                    load,
                    rule,
                    i,
                    response[:2],
                    round(time.monotonic() - before, 2),
                    flush=True,
                )


def primary():
    """Resolve angular structure on the 17.5 nm grid."""
    for w in [870, 450]:
        for layout in ["middle", "split"]:
            yield w, layout, 2, 2, 26, 0, "rrc"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    run(args.solver.resolve(), args.folder, args.target, primary())
