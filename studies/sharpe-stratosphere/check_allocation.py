"""Recheck the area test with two separately normalized optical problems.

Unlike the main calculation this builds the complete one-population problem
on each side before coupling them. The mass unit is always the mass of a
100 nm core. Equal normalized numbers of carriers then match the inventories.
"""

from dataclasses import replace

import numpy as np
from allocation import allocations
from constraints import Constraints, spectra, system
from design import BANDS, Study
from estimator import features
from evidence import DATA, read_table
from flight import assign, embed, profile
from scipy.sparse import block_diag, hstack, vstack


def program(study, host, count, values):
    """Return the single-population constraints and an independently scaled cost."""
    pop = replace(
        study.p,
        equivalent=100.0,
        capacity=host.sum(0) / 135,
        weights=count.sum(0) / 135,
    )
    observations = replace(study.obs, by_size=count / 135)
    constraints = embed(
        system(pop, study.grid, tolerance=0.116),
        assign(pop, study.grid, observations),
    )
    base = profile(constraints, [0])
    bands = features(pop, study.grid, base, BANDS, add_mean=True)
    cost = np.zeros(base.eq.shape[1])
    cost[: len(study.grid[0])] = values[:, 0]
    return base, bands, cost


def gap(left, right, mean):
    """Check both signed endpoints and a dual certificate on each side."""
    a, u, x = left
    b, v, y = right
    if not mean:
        # Delete the D43 row and keep the inverse mass scale.
        u, v = (t[[0, 1, 2, 3, 5]] for t in (u, v))
    assert u.shape[0] == v.shape[0] == 5 + int(mean)
    coupled = Constraints(
        vstack([block_diag([a.eq, b.eq]), hstack([u, -v])], format="csr"),
        np.r_[a.target, b.target, np.zeros(u.shape[0])],
        block_diag([a.ub, b.ub], format="csr"),
        np.r_[a.limit, b.limit],
    )
    upper = []
    for direction in [1.0, -1.0]:
        values = direction * np.r_[x, -y]
        solution, prices = coupled.solve(-values, dual_rows=True)
        coeff = -prices[-u.shape[0] :]
        ra = direction * x - u.T @ coeff
        rb = direction * y - v.T @ coeff
        bound = a.solve(-ra) @ ra - b.solve(rb) @ rb
        assert abs(solution @ values - bound) < 1e-5
        upper.append(direction * bound)
    return np.array(upper)


def main():
    tables = {
        key: read_table(DATA / "figure-data.zip", key)
        for key in (
            "sizes",
            "offset",
            "whole_counts",
            "opportunities",
            "allocation",
            "crossed",
        )
    }
    study = Study(tables)
    values = spectra(replace(study.p, equivalent=100.0), study.grid)
    for side in ("minimum", "maximum"):
        models = {}
        for label, n, y in allocations(tables, side):
            if label not in ("bars", "cap"):
                continue
            models[label] = program(study, n, y, values)
            if label == "bars":
                original = y
            else:
                print(
                    side,
                    "equivalent shifted count",
                    np.abs((y - original).sum(0)).sum() / 2,
                )
                print(
                    "positive in previously empty bins",
                    y[:, original.sum(0) == 0].sum(),
                )
        for left, right in [("bars", "bars"), ("cap", "cap"), ("bars", "cap")]:
            for mean, key in [(False, "five_mass"), (True, "five_d43")]:
                endpoints = gap(models[left], models[right], mean)
                if left == right:
                    assert abs(endpoints.sum()) < 1e-5
                    if mean:
                        stored = tables["allocation"].filter(
                            case=f"allocation_{side}_{left}", test=key
                        )
                        assert abs(stored["width"].item() - endpoints[0]) < 1e-5
                else:
                    stored = tables["crossed"].filter(side=side, test=key)
                    prior = stored.select("upper", "lower").to_numpy()[0]
                    assert np.max(abs(endpoints - prior)) < 1e-5
                print(side, left, right, key, endpoints, flush=True)


if __name__ == "__main__":
    main()
