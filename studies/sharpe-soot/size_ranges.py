"""How often can diameter uncertainty hide a difference in albedo?

Count finite parameter choices. There is no prior over this grid.
"""

from itertools import product

import numpy as np
from followup import cases

PATHS = range(750, 1001, 25)
FACTORS = np.arange(95, 106) / 100


def match(x, y):
    """Minimize the worst albedo difference after matching cross sections.

    Every row fixes one material, spectrum and path. Pair all choices of
    diameter. Screen one band at a time to avoid a large product array.
    """
    # x and y each have axes of material, response, diameter and band.
    m, n = len(x), len(y)
    r = len(FACTORS)
    left = x.transpose(0, 2, 1, 3).reshape(m * r, 2, 9)
    right = y.transpose(0, 2, 1, 3).reshape(n * r, 2, 9)
    a = left[:, None, 1, 0]
    b = right[None, :, 1, 0]
    i, j = np.nonzero(abs(a - b) <= 0.1 * (a + b))
    for wave in [0, 3, 1, 2, 4, 5, 6, 7]:
        for response in range(2):
            if wave == 0 and response == 1:
                continue
            u, v = left[i, response, wave], right[j, response, wave]
            keep = abs(u - v) <= 0.1 * (u + v)
            i, j = i[keep], j[keep]
        if not len(i):
            break
    u, v = left[i], right[j]
    gap = abs(u[:, 1] / u.sum(axis=1) - v[:, 1] / v.sum(axis=1))
    ninth = (
        abs(u[:, :, 8] - v[:, :, 8]) <= 0.1 * (u[:, :, 8] + v[:, :, 8])
    ).all(axis=1)
    results = np.full((2, 3, m, n), np.inf)
    for slot, count in enumerate([8, 9]):
        error = gap[:, :count].max(axis=1)
        if count == 9:
            error[~ninth] = np.inf
        same = (i % r) == (j % r)
        fixed = same & (i % r == r // 2)
        for kind, ok in enumerate([fixed, same, np.ones(len(i), bool)]):
            np.minimum.at(
                results[slot, kind], (i[ok] // r, j[ok] // r), error[ok]
            )
    return results


def evaluate(data, tables):
    """Separate sizes can take different offsets with the same material."""
    d, f = (
        tables["budget"]
        .filter(obj=7, x=0.2, scale=1, rho=1.8, hc=1)
        .select("d_nm", "f")
        .row(0)
    )
    for varied in (False, True):
        grid = cases(data, d, f, varied, scale=FACTORS, paths=PATHS)
        for fire, host in product(PATHS, repeat=2):
            x, y = grid[fire][0], grid[host][1]
            large, small = np.split(np.arange(x.shape[2]), 2)
            gap = np.maximum(
                *[match(x[:, :, idx], y[:, :, idx]) for idx in (large, small)]
            )
            prior = tables["hold_scan"].filter(
                varied=varied, trace=False, fire=fire / 1000, host=host / 1000
            )
            for slot, n in enumerate((8, 9)):
                for col, name in enumerate(("fixed", "same", "free")):
                    g = gap[slot, col]
                    valid = g[np.isfinite(g)]
                    if col == 0 and len(valid) != prior[f"pass_all{n}"].item():
                        raise ValueError("Fixed-diameter check failed")
                    yield dict(
                        varied=varied,
                        fire=fire / 1000,
                        host=host / 1000,
                        bands=n,
                        diameters=name,
                        choices=g.size,
                        overlap=len(valid),
                        best=min(valid, default=None),
                        narrow=int((g <= 0.04).sum()),
                        wide=int((g <= 0.06).sum()),
                    )
