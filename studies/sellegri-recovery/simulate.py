"""Event 2 liquid drying experiment with an explicitly ventilated carrier."""

from math import pi
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import particula as par
import polars as pl
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import qmc

archive = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/sellegri-recovery/figure-data.zip"
)
with ZipFile(archive) as bundle, bundle.open("events.csv") as stream:
    data = pl.read_csv(stream)
L, A, U, ph, lwc = data.select("L", "A", "U", "pH", "lwc").to_numpy().T


def nodes(m):
    """Return diameters in µm and their water-volume weights."""
    x, w = np.polynomial.legendre.leggauss(m)
    d = 18.5 + 11.5 * x
    z = w * np.exp(-0.5 * (np.log(d / 13) / 0.31) ** 2) / d
    return np.r_[6.0, d], np.r_[0.05, 0.95 * z / z.sum()]


def params(row, i):
    """Transform one unit-cube point into physical parameters."""
    u, b, h, p, c, r = row
    return dict(
        alpha=10 ** (-2 * u),
        base_alpha=10 ** (-2 * b),
        scale=0.45 * (8 / 1.8) ** h,
        phshift=(2 * p - 1) * [0.5, 0.5, 0.3, 0.1, 0.4][i],
        cap=0.3 * 10**c,
        rate=400 * 4**r,
    )


def vent(
    i, row, m=5, carrier=0.05, flow=1.0, sulfur=1.0, tol=2e-6, method="BDF"
):
    """Integrate liquid, gas and exhaust fractions for one carrier."""
    ds, weights = nodes(m)
    p = params(row, i)
    mult = np.r_[1.2, np.ones(m)]
    n, a, s = (
        np.array([L[i], A[i], sulfur * U[i]])[:, None] * mult * 1e-6 / lwc[i]
    )
    h0 = 10 ** (-ph[i] - p["phshift"])
    ka, kb, ks, kw = 22.0, 1e-14 / 1.7e-5, 0.012, 1e-14

    def charge(h, nitrate, ammonium, w, sulfate):
        return (
            w * (h - kw / h)
            + ammonium * h / (h + kb)
            - nitrate * ka / (ka + h)
            - sulfate * (1 + ks / (ks + h))
        )

    fixed = -charge(h0, n, a, 1.0, s)
    rt = 8.314462618 * 298.0
    diffusion = np.array([1.2e-5, 2.1e-5])
    path = 3 * diffusion / np.sqrt(8 * rt / (pi * np.array([0.063, 0.017])))
    r0 = ds * 5e-7
    wend = (n + a + s + abs(fixed)) / p["cap"]
    if not (np.all((wend > 0) & (wend < 1))):
        raise RuntimeError("Invalid water floor")
    inv = 101325 / rt / np.array([4e5 * p["scale"], 58.5])
    tau = ds**2 / p["rate"]
    end = tau * (1 - wend ** (2 / 3))
    # interpolate native transition correction on radius grid
    rg = np.geomspace(min(r0 * wend ** (1 / 3)), max(r0), 2049)
    f = par.particles.get_vapor_transition_correction(
        path[:, None] / rg, np.array([p["alpha"], p["base_alpha"]])[:, None]
    )
    kk = 3 * diffusion[:, None] * rg * f / 1000
    initial = np.array([L[i], A[i]]) * 1e-9
    base = 0.0

    def rhs(t, y):
        vals = y.reshape(2, -1)
        rfac = np.sqrt(np.maximum(1 - t / tau, wend ** (2 / 3)))
        w = rfac**3
        radius = r0 * rfac
        nitrate, ammonium = np.maximum(vals[:, :-2], 0) * [n, a]
        h = np.array(
            [
                brentq(
                    lambda z, j=j: charge(
                        z, nitrate[j], ammonium[j], w[j], s[j]
                    )
                    + fixed[j],
                    1e-16,
                    100,
                    xtol=1e-20,
                    rtol=1e-12,
                )
                for j in range(len(n))
            ]
        )
        k = np.array([np.interp(radius, rg, v) for v in kk]) / r0**3
        vap = base + vals[:, -2] * initial / carrier
        eq = (
            np.array([nitrate * h / (ka + h), ammonium * kb / (kb + h)])
            * inv[:, None]
            / w
        )
        dy = k * (vap[:, None] - eq) / [n, a]
        export = flow * vals[:, -2]
        return np.column_stack(
            (dy, -dy @ (weights * mult) - export, export)
        ).ravel()

    y = np.ones((2, len(n) + 2))
    y[:, -2:] = 0
    clock = 30**2 / p["rate"] * (1 - wend[-1] ** (2 / 3))
    times = np.r_[0, end, clock + np.array([0.0, 0.1, 1.0, 10.0, 100.0])]
    points = []
    for j, (start, finish) in enumerate(
        zip(times[:-1], times[1:], strict=True)
    ):
        sol = solve_ivp(
            rhs,
            (start, finish),
            y.ravel(),
            rtol=tol,
            atol=tol * 0.001,
            method=method,
        )
        if not (sol.success):
            raise RuntimeError(sol.message)
        y = sol.y[:, -1].reshape(2, -1)
        gas = y[:, -2] + y[:, -1]
        liquid = y[:, :-2] @ (weights * mult)
        err = np.max(abs(liquid + gas - 1.01))
        if not (err < 1e-06 and np.isfinite(y).all() and (y.min() > -1e-06)):
            raise RuntimeError((err, y))
        if j > m:
            points.append([*liquid, *gas, err, *y[:, -1]])
    return np.array(points)


def matches(values, tolerance=0.10):
    """Require one common collector scale for both ion recoveries."""
    row = data.row(1, named=True)
    z = values / [row["R"] / row["L"], row["B"] / row["A"]]
    return np.maximum(0.85 / 1.3, z.max(-1) / (1 + tolerance)) <= np.minimum(
        1.15 / 0.7, z.min(-1) / (1 - tolerance)
    )


def sensitivity(values, label):
    """Count joint matches across draws at alternative per-ion tolerances."""
    for tolerance in (0, 0.05, 0.10, 0.15, 0.20, 0.25):
        print(label, tolerance, matches(values, tolerance).sum(axis=0))


def summarize(y):
    """Summarize paired slow and fast cases by hold duration."""
    rows = []
    for k, rate in enumerate([0.1, 10.0]):
        for t, seconds in enumerate([0, 0.1, 1, 10, 100]):
            ions = y[:, k, t, :2]
            rows.append(
                [
                    rate,
                    seconds,
                    *np.median(ions, axis=0),
                    int(matches(ions).sum()),
                ]
            )
    delta = y[:, 0, -1, 0] - y[:, 1, -1, 0]
    print(
        "Paired decreases",
        sum(delta > 0),
        np.quantile(delta, [0.05, 0.5, 0.95]),
    )
    print("Budget residual", y[..., 4].max())
    return pl.DataFrame(
        rows,
        schema=["rate", "seconds", "nitrate", "ammonium", "matches"],
        orient="row",
    )


def replay():
    """Integrate both ventilation rates for each scrambled Sobol point."""
    runs = []
    for seed in range(520, 525):
        design = qmc.Sobol(6, seed=seed).random_base2(6)
        for row in design:
            runs.append(
                [vent(1, row, 6, 0.05, k, 1, 1e-6) for k in [0.1, 10.0]]
            )
        print(seed, flush=True)
    y = np.array(runs)
    refined = np.array(
        [
            [vent(1, row, 12, 0.05, k, 1, 1e-7) for k in [0.1, 10.0]]
            for row in qmc.Sobol(6, seed=520).random_base2(5)
        ]
    )
    print("Maximum refinement change", abs(refined - y[:32]).max())
    if not (
        np.array_equal(matches(refined[..., :2]), matches(y[:32, ..., :2]))
    ):
        raise RuntimeError("Joint decisions changed under refinement")
    sensitivity(y[:, 1, 3:5, :2], "Fast ventilation, 10 and 100 s")
    return summarize(y)


if __name__ == "__main__":
    replay().write_csv("flow.csv")
