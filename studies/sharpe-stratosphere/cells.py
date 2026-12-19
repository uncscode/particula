"""Transfer the label comparison to Romshoo et al.'s closed-cell archive."""

from itertools import combinations

import numpy as np
import polars as pl
from aggregates import range_pair
from design import BANDS
from evidence import DATA, read_table
from linkage import relative
from scipy.optimize import linprog


def grid(t):
    """Rows sharing the same N and coating have identical mass and diameters."""
    keys = t.select("n", "f_pct").to_numpy()
    _, first, j = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    df, index = np.unique(t["df"].to_numpy(), return_inverse=True)
    assert len(df) == 8 and len(first) == 267
    assert len(np.unique(j * 8 + index)) == len(t)
    shape = (len(first), len(df))
    y = np.full(shape, np.nan)
    y[j, index] = t["mac"].to_numpy()
    d, c, m, r = (
        t.select("host_radius_nm", "core_radius_nm", "volume_bc_nm3", "mr")
        .to_numpy()
        .T
    )
    for value in (d, c, m, r):
        assert np.all(value == value[first][j])
    # The source mass column is rounded. Use volume with their BC density.
    m = m * 1.5e-6
    assert (
        np.max(abs(t["absorption_um2"].to_numpy() * 1.0e3 / m - y[j, index]))
        < 1e-4
    )
    return df, y, 2 * d[first], 2 * c[first], m[first], r[first], j, index


def optimize(d, c, m, r, y, frequency, labels, test, tol):
    """Collapse identical-size shape alternatives analytically before solving."""
    band = np.digitize(d, BANDS)
    valid = (
        (band[:, None] == band[None, :])
        & (relative(d) <= tol)
        & (relative(c) <= tol)
    )
    a, b = np.where(valid)
    gains = []
    if test == "none":
        groups = [np.ones(len(labels), bool)]
    else:
        groups = [labels == tag for tag in np.unique(labels)]
    for k, g in enumerate(groups):
        for h, group in enumerate(groups):
            if test != "pooled" and k != h:
                continue
            # A class missing at a size cannot be used on that side.
            high = np.max(
                np.where(np.isfinite(y[:, g]), y[:, g], -np.inf), axis=1
            )
            low = np.min(
                np.where(np.isfinite(y[:, group]), y[:, group], np.inf), axis=1
            )
            diff = high[a] - low[b]
            sel = np.isfinite(diff)
            gains.append((a[sel], b[sel], diff[sel], np.full(sel.sum(), k - h)))
    a, b, objective, change = (
        np.concatenate(block) for block in zip(*gains, strict=True)
    )
    bands = np.equal.outer(np.arange(5), band[a])
    rows = [
        np.ones(len(a)),
        bands * (r[a] - r[b]),
        bands * (1 / m[a] - 1 / m[b]),
        (c[a] - c[b]) / 100,
        (bands - frequency[:, None]) / m[a],
        (bands - frequency[:, None]) / m[b],
    ]
    if test == "pooled":
        assert len(groups) == 2
        rows.append(change)
    matrix = np.vstack(rows)
    target = np.zeros(len(matrix))
    target[0] = 1.0
    fit = linprog(-objective, A_eq=matrix, b_eq=target)
    if not fit.success:
        raise ArithmeticError(fit.message)
    assert np.max(abs(matrix @ fit.x - target)) < 1.0e-6
    assert abs(fit.fun - fit.eqlin.marginals[0]) < 1.0e-6
    return -fit.fun


def alternate(study, source=DATA / "digitizations.zip"):
    table = read_table(source, "mstm_cells")
    freq = np.bincount(np.digitize(study.p.diameter, BANDS), study.p.weights)
    records = []
    partitions = []
    base = []
    for wave in (530, 467, 660):
        t = table.filter(pl.col("nm") == wave)
        df, y, d, c, m, r, j, index = grid(t)
        bands = np.equal.outer(np.arange(5), np.digitize(d[j], BANDS))
        keys = np.vstack([bands, bands / m[j], bands * r[j]])
        for name, key in [
            ("mass", keys),
            ("d43", np.vstack([keys, c[j] / 100])),
        ]:
            gap, _, _, _ = range_pair(key, y[j, index])
            base.append(dict(wave_nm=wave, test=name, width=gap))
        for tol in (0.0, 0.02):
            for name, tag in [
                ("two", df >= 2.7),
                ("one", df == 2.9),
                ("four", df >= 2.3),
                ("exact", df),
            ]:
                modes = {
                    "two": ["none", "pooled", "linked"],
                    "exact": ["linked"],
                }.get(name, ["pooled", "linked"])
                for mode in modes:
                    gap = optimize(d, c, m, r, y, freq, tag, mode, tol)
                    records.append(
                        dict(
                            wave_nm=wave,
                            n=len(t),
                            n_sizes=len(d),
                            min_load=1 / (1 + max(r)),
                            tol=tol,
                            classification=name,
                            test=mode,
                            width=gap,
                        )
                    )
        for low, high in combinations(df, 2):
            labels = (df == low) | (df == high)
            gap = optimize(d, c, m, r, y, freq, labels, "linked", 0.02)
            partitions.append(dict(wave_nm=wave, df1=low, df2=high, width=gap))
    return dict(
        cells=pl.DataFrame(records),
        partitions=pl.DataFrame(partitions),
        cells_base=pl.DataFrame(base),
    )
