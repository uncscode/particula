"""Challenge independent coating measurements and organic-only controls.

At each wavelength, find attainable discrepancies under a wrong phase
assignment. This local minimization cannot certify a positive lower bound.
"""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from control import distance
from precision import INDEX, LIMITS, XT, evaluate
from rival import CORE, D
from scipy.optimize import minimize
from scipy.stats import qmc
from shape_limit import cap
from witnesses import powers

from optics import sphere


def design():
    """Compare absolute k, same-material additions and imperfect proxies."""
    for level in [0.4999, 0.45]:
        yield "strict", 0.0, 0.0, 0.0, level
        yield "control", D, 0.0, 0.0, level
        for size in [300.0, 400.0, 500.0]:
            yield "series", size, 0.0, 0.0, level
        for dn, dk in product(
            [0.0, 0.02], [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
        ):
            if dn == dk == 0 or (level == 0.45 and dk not in [0.15, 0.4]):
                continue
            yield "control", D, dn, dk, level


def accessory(wave, which, size, inputs):
    """Return absorption and scattering in an extra, counted arm."""
    c, k, h, b, x, y, _, _, d, g, n, r = np.moveaxis(inputs, -1, 0)
    if which == "series":
        return powers(
            wave, c + 1j * k, h + 1j * b, CORE + 10 * x, size + 10 * y
        )[..., :2] * (1 + g[..., None])
    if which == "control":
        a, e = sphere(D + 10 * d, wave, h + n + 1j * b * (1 + r))
        return 1e12 * np.stack([a, e - a], axis=-1) * (1 + g[..., None])
    return np.empty((*inputs.shape[:-1], 0))


def fit(w, t, which, size, dn, dk, level):
    """Use multiple initial materials, including a low-discrepancy grid."""
    row = t.filter(model="base").row(0, named=True)
    primary = np.array([row[k] for k in XT])
    original = np.r_[[row[k] for k in INDEX], np.zeros(8)]
    ref = accessory(w, which, size, original)
    limits = LIMITS.copy()
    if which == "strict":
        limits[3] = (0.85 * row["host_k"], 1.15 * row["host_k"])
    d = 0.2 if which == "control" else 0.0
    g = 0.05 if which != "strict" else 0.0
    bounds = [
        *limits,
        (-0.2, 0.2),
        (-0.2, 0.2),
        (-0.05, 0.05),
        (-0.05, 0.05),
        (-d, d),
        (-g, g),
        (-dn, dn),
        (-dk, dk),
        (0.0, 1.0),
    ]
    wave = np.array([w])

    def calc(z):
        p = evaluate(wave, z[..., :8])[..., 0, :]
        a = distance(p[..., :4], primary)
        b = distance(accessory(w, which, size, z[..., :12]), ref)
        return p[..., 4:5], np.concatenate([a, b], axis=-1)

    def residual(z):
        share, err = calc(z)
        v = z[..., -1:]
        return np.concatenate([level - share, v + err, v - err], axis=-1)

    @lru_cache(maxsize=2)
    def jac(point):
        a = np.array(point)
        h = 1e-6 * np.eye(len(a))
        return ((residual(a + h) - residual(a - h)) / 2e-6).T

    more = which == "strict" or (
        which == "control" and dk in [0.0, 0.15] and dn == 0.0
    )
    n = 8 if more else 0
    starts = t.select(INDEX).to_numpy()
    if n:
        pts = qmc.Sobol(4, scramble=True, seed=7784).random_base2(3)
        low, high = np.array(limits).T
        starts = np.vstack([starts, low + (high - low) * pts])
    trials = []
    for i, start in enumerate(starts):
        z = np.r_[start, np.zeros(8), 0.25]
        z[3] = np.clip(z[3], *limits[3])
        res = minimize(
            lambda z: z[-1],
            z,
            jac=lambda z: np.r_[np.zeros(12), 1.0],
            method="SLSQP",
            constraints=[
                dict(type="ineq", fun=residual, jac=lambda z: jac(tuple(z)))
            ],
            bounds=bounds,
            options=dict(maxiter=180, ftol=2e-10),
        )
        if res.success and residual(res.x).min() >= -2e-7:
            trials.append((res.fun, i, res.x))
    if not trials:
        raise ArithmeticError((w, which, size, dn, dk))
    opt, i, z = min(trials, key=lambda a: a[0])
    share, err = calc(z)
    np.testing.assert_allclose(abs(err).max(), opt, atol=2e-7)
    if share[0] > level + 2e-7:
        raise ArithmeticError("Majority constraint")
    return dict(
        wave=w,
        arm=which,
        size=size,
        dn=dn,
        dk=dk,
        level=level,
        error=opt,
        success=len(trials),
        attempts=len(starts),
        start=i,
        spread=max(x[0] for x in trials) - opt,
        share=share[0],
        k_factor=z[3] / row["host_k"],
        dc=CORE + 10 * z[4],
        d=D + 10 * z[5],
        coated=z[6],
        bare=z[7],
        other_d=0.0
        if which == "strict"
        else size + 10 * (z[5] if which == "series" else z[8]),
        other_gain=z[9],
        n_delta=z[10],
        k_delta=z[11],
        other_abs=err[4] if len(err) > 4 else None,
        other_sca=err[5] if len(err) > 4 else None,
        **dict(zip(INDEX, z[:4], strict=True)),
        **dict(zip(XT, err[:4], strict=True)),
    )


def neighbors(folder):
    """Test all 532 nm albedo bins, including the adjacent negative control."""
    t = pl.read_csv(folder / "witnesses.csv").filter(wave=532)
    q = pl.read_csv(folder / "seed_albedo.csv")
    for a, b in product(t.iter_rows(named=True), q.iter_rows(named=True)):
        m = complex(a["core_n"], a["core_k"])
        x = b["center"]
        for dx in [0.0, 0.09]:
            lim = cap((x + dx) * 532 / np.pi, 532, m)
            yield dict(
                figure=b["figure"],
                color=b["color"],
                model=a["model"],
                center=x,
                dx=dx,
                bound=lim,
                lower=b["lower"] / (1 - b["lower"]),
                low=1 / (1.05 * (1 - b["lower"])) - 1,
            )


def main(folder):
    """Record explicit solutions, including the failed discrimination."""
    pl.DataFrame(list(neighbors(folder))).write_csv(folder / "neighbor.csv")
    t = pl.read_csv(folder / "witnesses.csv")
    rows = []
    for w in [450, 870]:
        for case in design():
            r = fit(w, t.filter(wave=w), *case)
            rows.append(r)
            print(w, case, r["error"], r["share"], r["success"], flush=True)
    pl.DataFrame(rows).write_csv(folder / "host_test.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
