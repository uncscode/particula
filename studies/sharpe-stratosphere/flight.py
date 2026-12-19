"""Keep flight membership and profile over an unknown common EC inventory."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from constraints import (
    RHO_EC,
    RHO_HOST,
    Constraints,
    indicator,
    matched,
    system,
)
from evidence import DATA, read_table
from scipy.sparse import block_diag, csr_matrix, hstack, vstack


@dataclass
class Flights:
    by_size: np.ndarray
    mean: np.ndarray
    rounding: np.ndarray
    minima: list


def flights(tables, source=DATA / "digitizations.zip"):
    """Rescale the within-flight EC size shapes to the S1 carrier counts."""
    records = read_table(source, "flights").sort("flight")
    strokes = read_table(source, "stripes")
    weights, means, ranges, minima = [], [], [], []
    for row in records.iter_rows(named=True):
        f = row["flight"]
        n = row["ec"]
        sizes = (
            tables["sizes"]
            .filter((pl.col("flight") == f) & pl.col("j").is_between(-16, -2))
            .sort("j")
        )
        counts = sizes["ec"].to_numpy()
        assert len(counts) == 15 and counts.sum() > 0
        weights.append(counts / counts.sum() * n / 135)
        means.append(row["ec_pct"] * 0.01 * row["n_stxm"] / n)
        ranges.append(0.0005 * row["n_stxm"] / n)
        # Aggressive sensitivity only. Adjacent raster columns can merge bars.
        heights = (
            strokes.filter(pl.col("flight") == f)["ec_px"].to_numpy() / 313
        )
        minima.append(
            [
                (z, np.sum(heights >= z + 0.025) / 135)
                for z in np.arange(0.025, 0.676, 0.025)
                if np.any(heights >= z + 0.025)
            ]
        )
    return Flights(
        np.asarray(weights), np.asarray(means), np.asarray(ranges), minima
    )


def assign(pop, grid, obs, rounding=True, strokes=False, bulk=None):
    """Couple the core diameter distribution to six flight × size tables.

    One auxiliary variable for each possible flight × host × core, summing
    out the position variable. These constraints do not require knowing the
    flight of any one projected offset.
    """
    i, c, _ = grid
    cells = np.unique(np.column_stack((i, c)), axis=0)
    z, j = np.where(obs.by_size[:, cells[:, 0].astype(int)] > 0)
    k = cells[j, 0].astype(int)
    q = cells[j, 1] / pop.diameter[k]
    load = RHO_EC * q**3 / (RHO_HOST + (RHO_EC - RHO_HOST) * q**3)
    totals = obs.by_size.sum(axis=1)
    mapping = csr_matrix(
        (np.ones(j.size), (j, np.arange(j.size))), shape=(len(cells), len(j))
    )
    eq = [hstack([indicator(i, c), -mapping])]
    target = [np.zeros(len(cells))]
    num = len(obs.by_size)
    idx = z * len(pop.weights) + k
    counts = csr_matrix(
        (np.ones(len(idx)), (idx, np.arange(len(idx)))),
        shape=(obs.by_size.size, len(idx)),
    )
    eq.append(hstack([csr_matrix((counts.shape[0], len(i))), counts]))
    target.append(obs.by_size.ravel())
    limits = []
    rows = []
    for f in range(num):
        use = z == f
        delta = obs.rounding[f] if rounding else 0.0
        if bulk is None:
            rows.extend([use * load, -(use * load)])
            limits.extend(
                [
                    (obs.mean[f] + delta) * totals[f],
                    (delta - obs.mean[f]) * totals[f],
                ]
            )
        else:
            # Alternative reading of S4 as a mass fraction of each whole
            # sample. Divide core volume by total volume in that flight.
            volume, mass_fraction = bulk[f]
            v = use * cells[j, 1] ** 3 / volume
            rows.extend([v, -v])
            for sign in (1, -1):
                e = mass_fraction + sign * 0.0005
                limits.append(
                    sign * e * RHO_HOST / (RHO_EC * (1 - e) + e * RHO_HOST)
                )
        if strokes:
            for threshold, minimum in obs.minima[f]:
                rows.append(-(use & (load >= threshold)).astype(float))
                limits.append(-minimum)
    ub = hstack([csr_matrix((len(rows), len(i))), csr_matrix(rows)])
    return Constraints(
        vstack(eq), np.concatenate(target), ub, np.asarray(limits)
    )


def embed(a, b):
    """Append unobserved flight assignments to a model of single or paired samples."""
    pad = b.eq.shape[1] - a.eq.shape[1]

    def extend(block, extra):
        return vstack(
            [hstack([block, csr_matrix((block.shape[0], pad))]), extra],
            format="csr",
        )

    return Constraints(
        extend(a.eq, b.eq),
        np.r_[a.target, b.target],
        extend(a.ub, b.ub),
        np.r_[a.limit, b.limit],
    )


def duplicate(extra, n):
    """Order the two copies as both state vectors, then both auxiliary vectors."""

    def doubled(mat):
        return hstack(
            [
                block_diag([mat.tocsr()[:, :n]] * 2),
                block_diag([mat.tocsr()[:, n:]] * 2),
            ]
        )

    return Constraints(
        doubled(extra.eq),
        np.tile(extra.target, 2),
        doubled(extra.ub),
        np.tile(extra.limit, 2),
    )


def profile(model, mass_rows):
    """Charnes–Cooper with one common scale and unit normalized EC mass each."""
    rhs = model.target.copy()
    target = np.zeros_like(rhs)
    assert np.all(rhs[mass_rows] == 1.0)
    rhs[mass_rows] = 0.0
    target[mass_rows] = 1.0
    return Constraints(
        hstack([model.eq, csr_matrix(-rhs[:, None])], format="csr"),
        target,
        hstack([model.ub, csr_matrix(-model.limit[:, None])], format="csr"),
        np.zeros_like(model.limit),
    )


def profile_pair(
    pop,
    grid,
    values,
    kind,
    extra=None,
    tolerance=0.116,
    base_settings=None,
    other=None,
    fixed=False,
    save=None,
    **kwargs,
):
    """Maximize absorption difference at a common but unspecified EC mass."""
    base = system(pop, grid, tolerance=tolerance, **(base_settings or {}))
    pair = matched(pop, grid, base, kind, **kwargs)
    n = len(grid[0])
    if extra is not None:
        pair = embed(pair, duplicate(extra, n))
    model = profile(pair, [0, len(base.target)])
    if fixed:
        row = csr_matrix(
            ([1.0], ([0], [model.eq.shape[1] - 1])),
            shape=(1, model.eq.shape[1]),
        )
        model = Constraints(
            vstack([model.eq, row], format="csr"),
            np.r_[model.target, 1.0],
            model.ub,
            model.limit,
        )
    cost = values[:, 0]
    low_cost = cost if other is None else other[:, 0]
    loss = np.r_[-cost, low_cost, np.zeros(model.eq.shape[1] - 2 * n)]
    vx = model.solve(loss)
    assert vx[-1] > 0
    a, b = np.split(vx[: 2 * n] / vx[-1], 2)
    if (base_settings or {}).get("level") != "bulk":
        assert np.allclose([a.sum(), b.sum()], 1, atol=1e-7, rtol=0)
    assert np.isclose((a - b) @ grid[1] ** 3 / pop.equivalent**3, 0, atol=1e-7)
    if save is not None:
        save.extend(np.split(vx[2 * n : -1] / vx[-1], 2))
    return a, b, vx[-1]


def fraction(pop, inv):
    """EC mass divided by EC plus matrix mass in the analyzed host bins."""
    v = pop.equivalent**3 / inv
    return (
        RHO_EC
        * v
        / (
            RHO_HOST * (pop.capacity @ pop.diameter**3)
            + (RHO_EC - RHO_HOST) * v
        )
    )
