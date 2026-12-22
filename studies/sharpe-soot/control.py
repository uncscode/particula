"""Test sensitivity to charge admixture and a separate host measurement."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from precision import INDEX, LIMITS, XT, evaluate
from rival import CORE, D
from scipy.optimize import minimize
from shape_limit import cap

from optics import sphere


def charge(folder):
    """Use the same fraction of optical signal removed for A and E."""
    t = pl.read_csv(folder / "witnesses.csv").filter(wave=532)
    b = pl.read_csv(folder / "seed_albedo.csv").filter(center=0.54)
    for r in t.iter_rows(named=True):
        m = complex(r["core_n"], r["core_k"])
        for x, f, g in product(
            [0.54, 0.63], [0.0, 0.01, 0.05, 0.1], [1.0, 1.3, 2.0]
        ):
            d = 532 * x / np.pi
            mass = np.array([1.0, 4.0])
            w = np.array([1 - f, f])
            a, e = sphere(d * np.cbrt(mass), 532, m)
            scale = (w @ mass**2) / (w @ mass)
            ceiling = cap(d, 532, m) * scale * np.exp(np.log(g) ** 2)
            for s in b.iter_rows(named=True):
                bottom = s["lower"]
                yield dict(
                    model=r["model"],
                    figure=s["figure"],
                    color=s["color"],
                    x=x,
                    q2=f,
                    mass_gsd=g,
                    scale=scale,
                    bound=ceiling,
                    sphere_mono=(w @ e) / (w @ a) - 1,
                    obs=bottom / (1 - bottom),
                    low=1 / (1.05 * (1 - bottom)) - 1,
                    calibration=(1 + 1.25 * ceiling) * (1 - bottom),
                )


def distance(a, b):
    """Fractional tolerance on each of two predictions for overlap."""
    return (a - b) / (a + b)


def fit(w, t, mode, size, gain, level):
    """Seek an opposite majority under candidate controls at one band."""
    row = t.filter(model="base").row(0, named=True)
    ref = np.array([row[k] for k in XT])
    a, e = sphere(D, w, complex(row["host_n"], row["host_k"]))
    reference = np.array([a, e - a])
    wave = np.array([w])
    bounds = [
        *LIMITS,
        *[(-size / 10, size / 10)] * 2,
        *[(-gain, gain)] * 2,
        (0.0, 0.99),
    ]

    def calc(z):
        p = evaluate(wave, z[..., :-1])[..., 0, :]
        err = distance(p[..., :4], ref)
        loss = distance(z[..., 3:4], row["host_k"])
        a, e = sphere(D, w, z[..., 2] + 1j * z[..., 3])
        host = distance(np.stack([a, e - a], -1), reference)
        return p[..., 4:5], err, loss, host

    def residual(z):
        share, err, loss, host = calc(z)
        cost = z[..., -1:]
        if mode == "host":
            err = np.concatenate([err, host], -1)
        if mode == "k":
            return np.concatenate(
                [
                    level - share,
                    cost + err,
                    cost - err,
                    0.15 + loss,
                    0.15 - loss,
                ],
                -1,
            )
        return np.concatenate([level - share, cost + err, cost - err], -1)

    @lru_cache(maxsize=2)
    def jac(point):
        a = np.array(point)
        h = 1e-6 * np.eye(len(a))
        return ((residual(a + h) - residual(a - h)) / 2e-6).T

    runs = []
    for start in t.select(INDEX).iter_rows():
        r = minimize(
            lambda z: z[-1],
            np.r_[start, np.zeros(4), 0.2],
            jac=lambda z: np.r_[np.zeros(8), 1.0],
            method="SLSQP",
            constraints=[
                dict(type="ineq", fun=residual, jac=lambda z: jac(tuple(z)))
            ],
            bounds=bounds,
            options=dict(maxiter=180, ftol=2e-10),
        )
        if r.success and residual(r.x).min() >= -1e-7:
            runs.append(r)
    if not runs:
        raise ArithmeticError((w, mode, size, level))
    result = min(runs, key=lambda r: r.fun)
    z = result.x
    share, err, loss, host = calc(z)
    return dict(
        wave=w,
        mode=mode,
        size=size,
        gain=gain,
        level=level,
        error=result.fun,
        success=len(runs),
        share=share[0],
        k_ratio=z[3] / row["host_k"],
        k_error=loss[0],
        host_abs=host[0],
        host_sca=host[1],
        dc=CORE + 10 * z[4],
        d=D + 10 * z[5],
        coated=z[6],
        bare=z[7],
        **dict(zip(INDEX, z[:4], strict=True)),
        **dict(zip(XT, err, strict=True)),
    )


def main(folder):
    """Use both a material measurement and a pure-host particle."""
    pl.DataFrame(list(charge(folder))).write_csv(folder / "charge.csv")
    rows = []
    t = pl.read_csv(folder / "witnesses.csv")
    for w, mode, (size, gain), level in product(
        [450, 870],
        ["free", "k", "host"],
        [(0.0, 0.0), (2.0, 0.05)],
        [0.4999, 0.45],
    ):
        r = fit(w, t.filter(wave=w), mode, size, gain, level)
        rows.append(r)
        print(w, mode, size, level, r["error"], r["k_ratio"], flush=True)
    pl.DataFrame(rows).write_csv(folder / "host_control.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
