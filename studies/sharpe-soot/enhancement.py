"""Ask what a paired absorption measurement adds to the four absolute signals.

This is a relaxed one-band challenge. The isolated coating measurement,
the spectral smoothness constraint and dispersion budgets are all omitted.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from precision import INDEX, LIMITS, XT
from rival import CORE, D
from scipy.optimize import minimize
from scipy.stats import qmc
from witnesses import powers


def profile(data, wave):
    """Screen a Sobol design and refine selected points locally."""
    t = data.filter(wave=wave)
    ref = t.filter(model="base").select(XT).to_numpy()[0]
    bounds = [*LIMITS, (-0.2, 0.2), (-0.2, 0.2)]
    low, high = np.array(bounds).T
    points = qmc.scale(qmc.Sobol(6, seed=87021).random_base2(16), low, high)
    limit = 2 * np.arctanh(0.05)

    def optics(z):
        n, k, a, b, ds, dt = np.moveaxis(z, -1, 0)
        value = powers(
            wave, n + 1j * k, a + 1j * b, CORE + 10 * ds, D + 10 * dt
        )
        err = np.log(value[..., :4] / ref)
        return err, err[..., 0] - err[..., 2], value[..., 4]

    e, r, q = [
        np.concatenate(parts)
        for parts in zip(
            *(optics(batch) for batch in np.array_split(points, 64)),
            strict=True,
        )
    ]
    for cap in [0.4999, 0.45]:
        for gain in [None, 0.05, 0.1]:
            lo, hi = (
                (-1.0, 1.0)
                if gain is None
                else (np.log(1 - gain), np.log(1 + gain))
            )

            def slack(err, gain=gain, lo=lo, hi=hi):
                # Existence of a single multiplier for A and S in each arm.
                if gain is None:
                    return np.ones_like(err[..., :2])
                x = err.reshape(*err.shape[:-1], 2, 2)
                return np.minimum(hi, limit - x.max(-1)) - np.maximum(
                    lo, -limit - x.min(-1)
                )

            def residual(z, cap=cap, slack=slack):
                err, ratio, share = optics(z[..., :6])
                cost = z[..., 6]
                return np.concatenate(
                    [
                        np.stack([cap - share, cost - ratio, cost + ratio], -1),
                        slack(err),
                    ],
                    axis=-1,
                )

            @lru_cache(maxsize=2)
            def jac(values, residual=residual):
                z = np.array(values)
                step = 1e-6 * np.eye(7)
                return ((residual(z + step) - residual(z - step)) / 2e-6).T

            gap = slack(e).min(-1)
            ok = (gap >= 0) & (q <= cap)
            penalty = (
                abs(r) + 10 * np.maximum(0, q - cap) + 10 * np.maximum(0, -gap)
            )
            top = np.argsort(penalty)[:9]
            init = np.vstack(
                [
                    points[top],
                    np.column_stack(
                        [t.select(INDEX).to_numpy(), np.zeros((len(t), 2))]
                    ),
                ]
            )
            summary = []
            for j, start in enumerate(init):
                sol = minimize(
                    lambda z: z[-1],
                    np.r_[start, 0.3],
                    jac=lambda z: np.eye(7)[-1],
                    method="SLSQP",
                    bounds=[*bounds, (0.0, 3.0)],
                    constraints=[
                        dict(
                            type="ineq",
                            fun=residual,
                            jac=lambda z, jac=jac: jac(tuple(z)),
                        )
                    ],
                    options=dict(maxiter=120, ftol=2e-10),
                )
                a, b, f = optics(sol.x[:6])
                usable = sol.success and residual(sol.x).min() >= -1e-7
                g = a.reshape(2, 2)
                adj = (
                    np.clip(-g.mean(1), lo, hi)
                    if gain is not None
                    else np.zeros(2)
                )
                h = ref[0] / ref[2] * np.exp(b)
                np.testing.assert_allclose(
                    np.diff((g + adj[:, None])[:, 0] - adj)[0],
                    -b,
                    atol=1e-12,
                )
                if usable:
                    summary.append(np.expm1(abs(b)))
                yield dict(
                    wave=wave,
                    cap=cap,
                    gain=gain,
                    seed=j,
                    valid=usable,
                    status=sol.status,
                    grid=int(ok.sum()),
                    grid_best=np.expm1(np.abs(r[ok]).min())
                    if ok.any()
                    else None,
                    reference=ref[0] / ref[2],
                    factor=np.expm1(abs(b)),
                    H=h,
                    enhancement=f * h,
                    share=float(f),
                    dc=CORE + 10 * sol.x[4],
                    d=D + 10 * sol.x[5],
                    coat_gain=np.expm1(adj[0]),
                    bare_gain=np.expm1(adj[1]),
                    error=np.tanh(abs(g + adj[:, None]).max() / 2),
                    **dict(zip(INDEX, sol.x[:4], strict=True)),
                )
            print(
                wave,
                cap,
                gain,
                ok.sum(),
                len(summary),
                min(summary, default=None),
                flush=True,
            )


def main(folder):
    """Retain failed optimizations and individual starts alongside successes."""
    t = pl.read_csv(folder / "witnesses.csv")
    rows = [r for w in [870.0, 450.0] for r in profile(t, w)]
    pl.DataFrame(rows, infer_schema_length=None).write_csv(
        folder / "enhancement.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
