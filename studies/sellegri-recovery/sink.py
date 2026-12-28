"""Compare ideal clean-air drying with both event 2 collector recoveries."""

from math import exp, log, pi

import numpy as np
import particula as par
import polars as pl
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import qmc
from simulate import A, L, U, data, lwc, matches, nodes, params, ph, sensitivity


def dry(
    i,
    d=12.0,
    alpha=0.1,
    scale=1.0,
    phshift=0.0,
    cap=1.0,
    sulfur=0.0,
    rate=800.0,
    tol=1e-6,
    method="BDF",
    enrich=1.0,
    base_alpha=None,
):
    """Integrate a drop in a perfect sink using initial-volume molarity."""
    n, a, s = np.array([L[i], A[i], sulfur * U[i]]) * enrich * 1e-6 / lwc[i]
    h0 = 10 ** (-ph[i] - phshift)
    ka, kb, ks, kw = 22.0, 1e-14 / 1.7e-5, 0.012, 1e-14

    def charge(h, nitrate, ammonium, w):
        return (
            w * (h - kw / h)
            + ammonium * h / (h + kb)
            - nitrate * ka / (ka + h)
            - s * (1 + ks / (ks + h))
        )

    fixed = -charge(h0, n, a, 1.0)
    # 298 K molecular transfer. 3D/c sets the mean free path.
    diffusion = np.array([1.2e-5, 2.1e-5])
    rt = 8.314462618 * 298.0
    path = 3 * diffusion / np.sqrt(8 * rt / (pi * np.array([0.063, 0.017])))
    r0 = d * 5e-7
    wend = (n + a + s + abs(fixed)) / cap
    if not (0 < wend < 1):
        raise RuntimeError("Invalid water floor")
    xe = -log(wend) / 3
    grid = np.linspace(0, xe, 513)
    r = r0 * np.exp(-grid)
    f = par.particles.get_vapor_transition_correction(
        path[:, None] / r, np.array([alpha, base_alpha or alpha])[:, None]
    )
    coeff = 3 * diffusion[:, None] * r * f / r0**3 / 1000
    gas = np.zeros(2)
    inv = 101325 / rt / np.array([4e5 * scale, 58.5])
    tau = d * d / rate  # diameter squared law in micrometres

    def rhs(t, y, wet):
        x = t if wet else xe
        w = exp(-3 * x)
        nitrate, ammonium = max(y[0], 0) * n, max(y[1], 0) * a
        h = brentq(
            lambda z: charge(z, nitrate, ammonium, w) + fixed,
            1e-16,
            100,
            xtol=1e-20,
            rtol=1e-12,
        )
        pressure = (nitrate * h / (ka + h), ammonium * kb / (kb + h))
        k1, k2 = (
            (np.interp(x, grid, row) for row in coeff) if wet else coeff[:, -1]
        )
        dt = 2 * tau * exp(-2 * x) if wet else 1.0
        return [
            dt * k1 * (gas[0] - inv[0] * pressure[0] / w) / n,
            dt * k2 * (gas[1] - inv[1] * pressure[1] / w) / a,
        ]

    def solve(y, wet, tt):
        sol = solve_ivp(
            rhs,
            (0, tt[-1]),
            y,
            args=(wet,),
            t_eval=tt,
            rtol=tol,
            atol=tol * 0.001,
            method=method,
        )
        if not (
            sol.success and np.isfinite(sol.y).all() and (sol.y.min() > -tol)
        ):
            raise RuntimeError((sol.message, i, d, sol.y))
        return sol.y

    end = solve([1, 1], True, [xe])
    post = solve(end[:, 0], False, [0.001, 0.01, 0.1, 1.0, 10.0])
    return np.column_stack((end, post))


def pair(row, sulfur, m=12, tol=1e-6):
    """Weight each drop after ten seconds at its own terminal volume."""
    ds, weights = nodes(m)
    runs = [
        dry(
            1,
            d,
            sulfur=sulfur,
            enrich=1.2 if k == 0 else 1.0,
            tol=tol,
            **params(row, 1),
        )[:, -1]
        for k, d in enumerate(ds)
    ]
    return (weights * np.r_[1.2, np.ones(m)]) @ np.array(runs)


def stats(values):
    """Report the tail count and minimum retained ammonium for each closure."""
    target = data["R"][1] / data["L"][1]
    return pl.DataFrame(
        dict(
            buffer=[0, 1],
            draws=[len(values)] * 2,
            nitrate_tail=(values[:, :, 0] <= target).sum(0),
            minimum_ammonium=values[:, :, 1].min(0),
            joint=matches(values).sum(0),
        )
    )


def replay():
    """Run the clean sink with and without explicit sulfate buffering."""
    blocks = []
    for seed in [410, 411, 413, 414, 416, 417, 418, 419]:
        rows = qmc.Sobol(6, seed=seed).random_base2(8 if seed < 416 else 7)
        block = np.array([[pair(row, s) for s in (0, 1)] for row in rows])
        if seed == 416:
            refined = np.array(
                [[pair(row, s, 24, 1e-8) for s in (0, 1)] for row in rows]
            )
            print("Maximum refinement change", abs(refined - block).max())
        blocks.append(block)
    values = np.concatenate(blocks)
    sensitivity(values, "Clean sink, buffer off and on")
    return stats(values)


if __name__ == "__main__":
    replay().write_csv("sink.csv")
