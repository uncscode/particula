"""Compare two depths at a fixed projected concentric map.

Size, every column length, and the inventory are identical. An eccentric
sphere has cylindrical symmetry in the continuum. Use the exact symmetries
of the voxel grid about the beam axis for Lebedev integration.
"""

import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from depth import solve
from rival import D, materials, result
from sphere_grid import lattice

from optics import index


def design(order):
    """Combine directions equivalent by rotations about the beam."""
    if order == 6:
        return [(0, 0, 1, 1 / 6), (0, 0, -1, 1 / 6), (1, 0, 0, 4 / 6)]
    if order == 14:
        return [
            (0, 0, 1, 1 / 15),
            (0, 0, -1, 1 / 15),
            (1, 0, 0, 4 / 15),
            (1, 1, 1, 3 / 10),
            (1, 1, -1, 3 / 10),
        ]
    if order == 26:
        return [
            (0, 0, 1, 1 / 21),
            (0, 0, -1, 1 / 21),
            (1, 0, 0, 4 / 21),
            (1, 1, 1, 9 / 70),
            (1, 1, -1, 9 / 70),
            (1, 1, 0, 16 / 105),
            (1, 0, 1, 16 / 105),
            (1, 0, -1, 16 / 105),
        ]
    raise ValueError(order)


def eccentric(width):
    """Translate a core in depth and verify every projected column."""
    a, step, actual = lattice(width, D, 0.10, "core")
    b = a.copy()
    shifted = b[b[:, 3] == 2, :3] + [0, 0, width // 5]
    mask = np.zeros((width, width, width), bool)
    mask[tuple(shifted.T)] = True
    b[:, 3] = 1 + mask[tuple(b[:, :3].T)]
    for v in [a, b]:
        np.testing.assert_equal(np.count_nonzero(v[:, 3] == 2), len(shifted))
    np.testing.assert_array_equal(a[:, :3], b[:, :3])
    group = a[:, 0] * width + a[:, 1]
    np.testing.assert_array_equal(
        np.bincount(group, weights=a[:, 3]), np.bincount(group, weights=b[:, 3])
    )
    return a, b, step, actual


def run(exe, folder):
    """Solve both material prescriptions at several voxel sizes."""
    with (folder / "offsets_dda.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "width wave model fraction offset dx dy dz "
            "abs_um2 ext_um2 core_um2".split()
        )
        for width, w, (label, g, ri) in product(
            [30, 40, 50, 60], [450, 870], materials()
        ):
            cent, shift, step, f = eccentric(width)
            indices = [index(w, ri), g]
            order = 26 if width in [30, 50] else 14
            for dx, dy, dz, _ in design(order):
                for level in (
                    [0.0, 0.40] if (dx, dy, dz) == (0, 0, 1) else [0.40]
                ):
                    x = solve(
                        exe,
                        cent if level == 0 else shift,
                        step,
                        w,
                        indices,
                        [dx, dy, dz],
                    )
                    writer.writerow([width, w, label, f, level, dx, dy, dz, *x])
                    stream.flush()
            print(width, w, label, "done", flush=True)


def aggregate(folder):
    """Compare weighted averages with the centered sphere and limits."""
    t = pl.read_csv(folder / "offsets_dda.csv")
    rows = []
    for x in t.partition_by("width", "wave", "model"):
        base = x.row(0, named=True)
        m, w, label, f = [
            base[j] for j in ["width", "wave", "model", "fraction"]
        ]
        _, g, ri = next(k for k in materials() if k[0] == label)
        a, sca, s, *_ = result(D, D * np.cbrt(f), w, index(w, ri), g)
        columns = ["abs_um2", "ext_um2", "core_um2"]
        b = x.select(columns).to_numpy()
        np.testing.assert_equal(base["offset"], 0.0)
        for order in [6, 14, 26]:
            if len(design(order)) >= len(b):
                continue
            vec = np.array(design(order))
            weight = vec[:, -1]
            np.testing.assert_allclose(weight.sum(), 1.0)
            np.testing.assert_array_equal(
                x.select("dx", "dy", "dz").to_numpy()[1 : 1 + len(weight)],
                vec[:, :3],
            )
            avg = weight @ b[1 : 1 + len(weight)]
            rows.append(
                dict(
                    width=m,
                    wave=w,
                    model=label,
                    fraction=f,
                    order=order,
                    center=b[0, 0],
                    center_share=b[0, 2] / b[0, 0],
                    reference=a,
                    reference_share=s,
                    normal=b[1, 0],
                    reverse=b[2, 0],
                    lateral=b[3, 0],
                    average=avg[0],
                    scatter=avg[1] - avg[0],
                    ratio=avg[0] / b[0, 0],
                    share=avg[2] / avg[0],
                )
            )
    pl.DataFrame(rows).write_csv(folder / "offset_summary.csv")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    aggregate(Path(sys.argv[2]))
