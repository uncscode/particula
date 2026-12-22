"""Independent numerical check of absorption in two concentric materials."""

import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from depth import solve
from dissipation import thermal

from optics import SOOT, index


def lattice(width, d, f, mode):
    """Voxelize both layers and compute the realized material fraction."""
    grid = np.indices((width,) * 3).reshape(3, -1).T
    r2 = ((2 * grid - width + 1) ** 2).sum(1)
    keep = r2 < width**2
    if mode == "core":
        soot = r2[keep] < (np.cbrt(f) * width) ** 2
    else:
        soot = r2[keep] >= (np.cbrt(1 - f) * width) ** 2
    step = np.cbrt(np.pi * d**3 / (6 * keep.sum()))
    return np.column_stack([grid[keep], 1 + soot]), step, soot.mean()


def control(exe, target, fine=False):
    """Solve the sphere with a separate numerical field solver."""
    with target.open("x", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            "width diameter wave share mode actual step "
            "total_um2 ext_um2 soot_um2".split()
        )
        widths, modes = (
            ([64, 80, 96, 112], ["skin"])
            if fine
            else ([16, 24, 32, 48], ["core", "skin"])
        )
        for width, mode, wave in product(widths, modes, [450, 870]):
            d, f = 200, 0.10
            geom, step, actual = lattice(width, d, f, mode)
            values = solve(
                exe, geom, step, wave, [index(wave), SOOT], [0, 0, 1]
            )
            w.writerow([width, d, wave, f, mode, actual, step, *values])
            out.flush()
            print(width, mode, wave, actual, values[2] / values[0], flush=True)


def compare(folder):
    """Check volume absorption against flux at the same fraction."""
    t = pl.concat(
        [
            pl.read_csv(folder / k)
            for k in ("sphere_grid.csv", "sphere_fine.csv")
        ]
    )
    rows = []
    for row in t.iter_rows(named=True):
        d, w, f, mode = [row[x] for x in ["diameter", "wave", "actual", "mode"]]
        total, soot = thermal(d, w, f, index(w), SOOT, mode)
        rate = row["soot_um2"] / row["total_um2"]
        rows.append(
            dict(
                **row,
                expected_um2=total * 1e12,
                expected_share=soot / total,
                dda_share=rate,
                bias=rate - soot / total,
                relative=row["total_um2"] / (total * 1e12) - 1,
            )
        )
    pl.DataFrame(rows).write_csv(folder / "sphere_compare.csv")


if __name__ == "__main__":
    control(Path(sys.argv[1]).resolve(), Path(sys.argv[2]) / "sphere_grid.csv")
    control(
        Path(sys.argv[1]).resolve(),
        Path(sys.argv[2]) / "sphere_fine.csv",
        fine=True,
    )
    compare(Path(sys.argv[2]))
