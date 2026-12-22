"""Two equal-volume, connected aggregates as morphology stress tests.

Lengths in nm, cross sections in µm². These deterministic clusters have
reflection and cyclic permutation symmetry. Neither is a fitted aerosol.
"""

import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from depth import solve
from rival import CORE, D

WAVES = [532, 450, 870]
DIRECTIONS = [(1, 0, 0), (1, 1, 1), (1, 1, 0)]


def centers(style):
    """Lay out axial arms with short or extended branches."""
    points = [(0, 0, 0)]
    for j in range(3):
        points.extend(np.roll((k, 0, 0), j) for k in [-2, -1, 1, 2])
        for a, b in product([-1, 1], repeat=2):
            points.append(np.roll((a * (2 if style == "open" else 1), b, 0), j))
    c = np.array(points)
    if len(np.unique(c, axis=0)) != 25:
        raise ArithmeticError("Repeated sites")
    return c


def ball(n):
    """Select a centered voxel grid inside one primary sphere."""
    v = np.indices((n, n, n)).reshape(3, -1).T - n // 2
    return v[((2 * v + 1) ** 2).sum(1) < n * n]


def shapes(n, style):
    """Hold total volume exactly and match soot volume between layouts."""
    block = ball(n)
    agg = (centers(style)[:, None, :] * n + block).reshape(-1, 3)
    if len(np.unique(agg, axis=0)) != len(agg):
        raise ArithmeticError("Overlapping spheres")
    side = n * 8
    solid = np.indices((side,) * 3).reshape(3, -1).T - side // 2
    rsq = ((2 * solid + 1) ** 2).sum(1)
    radii, count = np.unique(rsq, return_counts=True)
    limit = radii[np.argmin(abs(count.cumsum() - len(agg) * 10))]
    solid = solid[rsq <= limit]
    mask = np.zeros((side,) * 3, bool)
    mask[tuple((agg + side // 2).T)] = True
    dark = mask[tuple((solid + side // 2).T)]
    if dark.sum() != len(agg):
        raise ArithmeticError("Aggregate clipped")
    step = np.cbrt(np.pi * D**3 / 6 / len(solid))
    coated = np.column_stack([solid - solid.min(0), 1 + dark])
    bare = np.column_stack([agg - agg.min(0), np.ones(len(agg), int)])
    return coated, bare, step


def jobs(folder, n):
    """Run each symmetry class once for the two fixed optical inputs."""
    data = pl.read_csv(folder / "witnesses.csv")
    for style in ["close", "open"]:
        coated, bare, step = shapes(n, style)
        for w, model in product(WAVES, ["base", "third"]):
            r = data.filter(wave=w, model=model).row(0, named=True)
            g = complex(r["core_n"], r["core_k"])
            h = complex(r["host_n"], r["host_k"])
            if w == 532:
                yield (
                    style,
                    w,
                    model,
                    False,
                    bare,
                    CORE / np.cbrt(6 * len(bare) / np.pi),
                    [g],
                )
            yield style, w, model, True, coated, step, [h, g]


def run(exe, folder, target, widths=(8, 12)):
    """Save both polarizations averaged for each direction separately."""
    with target.open("x", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            (
                "width style wave model coated nodes dark pitch_nm "
                "dx dy dz a_um2 e_um2 core_um2"
            ).split()
        )
        for n in widths:
            for k, w, m, c, d, s, indices in jobs(folder, n):
                count = (d[:, 3] == 2).sum() if c else len(d)
                for direction in DIRECTIONS:
                    a, e, x = solve(exe, d, s, w, indices, direction)
                    out.writerow(
                        [
                            n,
                            k,
                            w,
                            m,
                            int(c),
                            len(d),
                            count,
                            s,
                            *direction,
                            a,
                            e,
                            x if c else a,
                        ]
                    )
                    stream.flush()
                print(n, k, w, m, c, count, len(d), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3]))
