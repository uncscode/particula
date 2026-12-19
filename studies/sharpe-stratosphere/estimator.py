"""An affine estimate certified by optimizing the two residual signs separately."""

import numpy as np
from constraints import Constraints, indicator, system
from flight import embed, profile
from scipy.sparse import block_diag, csr_matrix, hstack, vstack


def features(pop, grid, model, bands, add_mean=True):
    """EC mass shares by host, pooled D43 and inverse relative mean core mass."""
    i, c, _ = grid
    v = (c / pop.equivalent) ** 3
    group = i if bands is None else np.digitize(pop.diameter[i], bands)
    m = indicator(group).multiply(v)
    h = vstack([m, csr_matrix(v * c)]) if add_mean else m
    # Remove the last mass share (determined by total EC mass).
    h = h.tocsr()[np.arange(h.shape[0]) != m.shape[0] - 1]
    keys = hstack([h, csr_matrix((h.shape[0], model.eq.shape[1] - len(i)))])
    t = csr_matrix(
        ([1.0], ([0], [model.eq.shape[1] - 1])), shape=(1, model.eq.shape[1])
    )
    return vstack([keys, t], format="csr")


def fit(pop, grid, values, extra, bands=None, tolerance=0.116, add_mean=True):
    """Return coefficients, intercept, certified absolute error and endpoint pair."""
    base = profile(embed(system(pop, grid, tolerance=tolerance), extra), [0])
    keys = features(pop, grid, base, bands, add_mean)
    pair = Constraints(
        vstack(
            [block_diag([base.eq] * 2), hstack([keys, -keys])], format="csr"
        ),
        np.r_[base.target, base.target, np.zeros(keys.shape[0])],
        block_diag([base.ub] * 2, format="csr"),
        np.tile(base.limit, 2),
    )
    x = np.zeros(base.eq.shape[1])
    x[: len(grid[0])] = values[:, 0]
    solution, shadow = pair.solve(np.r_[-x, x], dual_rows=True)
    coef = -shadow[-keys.shape[0] :]
    residual = x - keys.T @ coef
    hi = base.solve(-residual) @ residual
    lo = base.solve(residual) @ residual
    a, b = np.split(solution, 2)
    assert np.allclose(keys @ a, keys @ b, rtol=0, atol=1e-6)
    if abs((a - b) @ x - (hi - lo)) > 1e-5:
        raise ArithmeticError("the bound does not close")
    return coef, (hi + lo) / 2, (hi - lo) / 2, a, b
