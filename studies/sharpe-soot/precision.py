"""Estimate what measurement accuracy the phase decision could require.

Directly minimize a maximum mismatch. Each feasible solution witnesses
a possible ambiguity. A local search cannot certify exclusion of others.
"""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from rival import CORE, D
from scipy.optimize import minimize
from witnesses import powers

INDEX = ["core_n", "core_k", "host_n", "host_k"]
XT = ["total_abs", "total_sca", "bare_abs", "bare_sca"]
LIMITS = [(1.2, 2.6), (0.10, 1.50), (1.25, 1.8), (0.005, 0.3)]


def evaluate(wave, z):
    """Compute cross sections including possible number scale errors."""
    z = np.asarray(z)
    p = z[..., :-4].reshape(*z.shape[:-1], len(wave), 4)
    c, k, h, loss = np.moveaxis(p, -1, 0)
    x, y, coated, bare = np.moveaxis(z[..., -4:], -1, 0)[..., None]
    v = powers(wave, c + 1j * k, h + 1j * loss, CORE + 10 * x, D + 10 * y)
    v[..., :2] *= 1 + coated[..., None]
    v[..., 2:4] *= 1 + bare[..., None]
    return v


def solve(table, level, size, gains, channels):
    """Find witnesses with a common geometry at all selected wavelengths."""
    base = table.filter(model="base").sort("wave")
    wave = base["wave"].to_numpy()
    ref = base.select(XT).to_numpy()
    bounds = [
        *LIMITS * len(wave),
        *[(-size / 10, size / 10)] * 2,
        *[(-gains, gains)] * 2,
        (0.0, 1.0),
    ]

    def residual(z):
        t = evaluate(wave, z[..., :-1])
        err = (t[..., :channels] - ref[:, :channels]) / (
            t[..., :channels] + ref[:, :channels]
        )
        err = err.reshape(*z.shape[:-1], -1)
        cost = z[..., [-1]]
        return np.concatenate([level - t[..., 4], cost + err, cost - err], -1)

    @lru_cache(maxsize=2)
    def jac(point):
        a = np.array(point)
        h = 1e-6 * np.eye(len(a))
        return ((residual(a + h) - residual(a - h)) / 2e-6).T

    def attempt(label):
        initials = (
            table.filter(model=label).sort("wave").select(INDEX).to_numpy()
        )
        init = np.r_[initials.ravel(), np.zeros(4), 0.2]
        return minimize(
            lambda z: z[-1],
            init,
            jac=lambda z: np.r_[np.zeros(len(z) - 1), 1.0],
            method="SLSQP",
            constraints=[
                dict(type="ineq", fun=residual, jac=lambda z: jac(tuple(z)))
            ],
            bounds=bounds,
            options=dict(maxiter=180, ftol=2e-10),
        )

    trials = [attempt(label) for label in ["base", "fit", "third"]]
    good = [p for p in trials if residual(p.x).min() >= -1e-7 and p.success]
    if not good:
        raise ArithmeticError(str(trials))
    win = min(good, key=lambda a: a.fun)
    z = win.x[:-1]
    p = evaluate(wave, z)
    diff = (p[:, :4] - ref) / (p[:, :4] + ref)
    error = abs(diff[:, :channels]).max()
    if error > win.fun + 1e-7 or p[:, 4].max() > level + 1e-7:
        raise ArithmeticError("Failed constraints")
    for i, w in enumerate(wave):
        yield dict(
            bands=len(wave),
            wave=w,
            level=level,
            size=size,
            gain=gains,
            channels=channels,
            error=error,
            successful=len(good),
            spread=max(u.fun for u in good) - win.fun,
            dc=CORE + 10 * z[-4],
            d=D + 10 * z[-3],
            coated=z[-2],
            bare=z[-1],
            share=p[i, 4],
            **dict(zip(INDEX, z[4 * i : 4 * i + 4], strict=True)),
            **dict(zip(XT, diff[i], strict=True)),
        )


def sensitivity(data):
    """Linearized effects per unit fractional change in each cross section."""
    for row in data.iter_rows(named=True):
        wave = np.array([row["wave"]])
        v = np.array([row[k] for k in INDEX])

        def f(delta, v=v, wave=wave):
            z = np.r_[v * np.exp(delta), np.zeros(4)]
            u = evaluate(wave, z)[0]
            return np.r_[np.log(u[:4]), u[4]]

        h = np.eye(4) * 1e-5
        j = np.stack([(f(x) - f(-x)) / 2e-5 for x in h], axis=1)
        g = j[4] @ np.linalg.inv(j[:4])
        yield dict(
            wave=wave[0],
            model=row["model"],
            sigma_min=np.linalg.svd(j[:4], compute_uv=False).min(),
            independent=np.linalg.norm(g),
            common=g.sum(),
            separate=np.linalg.norm([g[:2].sum(), g[2:].sum()]),
            **dict(zip(XT, g, strict=True)),
        )


def main(folder):
    """Allow independent material indices at two bands and shared sizes."""
    t = pl.read_csv(folder / "witnesses.csv").filter(
        pl.col("wave").is_in([450.0, 870.0])
    )
    pl.DataFrame(list(sensitivity(t))).write_csv(folder / "sensitivity.csv")
    rows = []
    for level, (size, gain), channels in product(
        [0.4999, 0.45],
        [(0.0, 0.0), (2.0, 0.0), (5.0, 0.0), (2.0, 0.05)],
        [3, 4],
    ):
        for wave in [[450.0], [870.0], [450.0, 870.0]]:
            v = t.filter(pl.col("wave").is_in(wave))
            seq = list(solve(v, level, size, gain, channels))
            rows.extend(seq)
            print(
                level, size, gain, channels, wave, seq[0]["error"], flush=True
            )
    pl.DataFrame(rows).write_csv(folder / "precision.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
