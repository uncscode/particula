"""How tightly can sparse samples bound a scan maximum?

Work in the convex cone spanned by a fixed library of jump-normalized
fitted curves. Use nonnegative weights throughout. Endmembers from other
sources are stress tests and carry no in-library guarantee.
"""

from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from spectra import BROWN, FLAMES, _solve, normalized, read_panels
from visibility import BANDS, E

IDS = FLAMES + BROWN


def candidates(v):
    """Drop energies weakly dominated by one other sampled energy."""
    weak = np.all(v[:, None, :] >= v[:, :, None], axis=0)
    strict = np.any(v[:, None, :] > v[:, :, None], axis=0)
    return np.flatnonzero(~np.any(weak & strict, axis=1))


def worst(v, keep, sampled):
    """Dual-check every extremum of full peak divided by sampled peak."""
    a = v[:, sampled].T
    best = (0.0, 0)
    for k in keep:
        res = _solve(-v[:, k], A_ub=a, b_ub=np.ones(len(sampled)))
        if not res.success:
            raise ArithmeticError(res.message)
        y = -res.ineqlin.marginals
        if (
            y.min() < -1e-7
            or (a.T @ y - v[:, k]).min() < -1e-7
            or abs(y.sum() + res.fun) > 1e-7
        ):
            raise ArithmeticError("No usable dual bound")
        best = max(best, (-res.fun, int(k)))
    return best


def design(v, keep):
    """Rank candidate extra bands by worst peak ratio, adding one at a time."""
    seen = list(BANDS)
    y, k = worst(v, keep, seen)
    yield dict(step=0, extra=0.0, bound=y, limiting=E[k], best=True)
    for step in [1, 2]:
        ranked = sorted(
            (worst(v, keep, seen + [j])[0], j) for j in keep if j not in seen
        )
        for rank, (bound, k) in enumerate(ranked):
            yield dict(
                step=step,
                extra=E[k],
                bound=bound,
                limiting=E[worst(v, keep, seen + [k])[1]] if not rank else None,
                best=rank == 0,
            )
        seen.append(ranked[0][1])


def index(t, band):
    """Four-energy index for the stated normalization window."""
    a, c, g, j = t[..., BANDS].T
    return g * a * (g - c) / (g + c) / j / t[..., band].max(-1)


def anchor(v, keep, h, equal):
    """Maximize peak ratio subject to exactly shared band readings."""
    n = len(v)
    rows = v[:, BANDS].T
    if equal:
        rows = np.vstack([rows, (np.arange(n) < len(FLAMES)).astype(float)])
    ab = np.hstack([rows, -rows])
    gate = 0.35 * h * v[:, 420] - v[:, 74]
    lhs = np.vstack(
        [np.c_[v[:, keep].T, np.zeros((len(keep), n))], np.r_[gate, gate]]
    )
    rhs = np.r_[np.ones(len(keep)), 0.0]
    best = None
    for k in keep:
        sol = _solve(
            -np.r_[np.zeros(n), v[:, k]],
            A_eq=ab,
            b_eq=np.zeros(len(ab)),
            A_ub=lhs,
            b_ub=rhs,
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        if best is None or sol.fun < best.fun:
            best = sol
    xy = best.x.reshape(2, -1)
    return xy / xy.sum(1, keepdims=True)


def witnesses(v, keep, h, equal):
    """Interpolate both spectra toward one common library member."""
    xy = anchor(v, keep, h, equal)

    def margin(w, t):
        z = (xy * (1 - w) + w * t) @ v
        a, b = index(z, slice(None))
        if z[0, 74] / h <= 0.35:
            return 1.0
        return -min(a - 0.1, 0.1 - b)

    cases = []
    for i, t in enumerate(np.eye(len(v))):
        z = minimize_scalar(
            margin,
            bounds=(0.0, 1.0),
            args=(t,),
            method="bounded",
            options={"xatol": 1e-12},
        )
        cases.append((z.fun, i, z.x))
    _, i, w = min(cases)
    pair = (1 - w) * xy + w * np.eye(len(v))[i]
    signals = pair @ v
    np.testing.assert_allclose(signals[0, BANDS], signals[1, BANDS], atol=1e-9)
    if equal:
        np.testing.assert_allclose(np.diff(pair[:, :4].sum(1)), 0.0, atol=1e-9)
    if np.min(signals[:, 74] / h) <= 0.35 or pair.min() < -1e-9:
        raise ArithmeticError("Invalid mixtures")
    return pair, signals


def performance(panels, extra):
    """Check all panel peaks, including sources outside the mixture cone."""
    for i, r in panels.items():
        group = "library" if i in IDS else "other" if i <= 37 else "heat"
        for dx in [-0.3, -0.1, 0.0, 0.1, 0.3]:
            v = normalized(r, E)
            bands = np.interp(E + dx, E, v)
            bands[-1] = v[-1]
            for n in range(3):
                loc = BANDS + extra[:n]
                m = bands[loc].max()
                yield dict(
                    panel=i,
                    group=group,
                    offset=dx,
                    step=n,
                    peak_ratio=v.max() / m,
                    full=index(v, slice(None)),
                    sparse=index(bands, loc),
                )


def main(folder):
    """Store the two mixtures and the conditional calibration limits."""
    r = read_panels(folder)
    v = np.stack([normalized(r[i], E) for i in IDS])
    h = normalized(r[3], E)[74]
    keep = candidates(v)
    data, curves = [], []
    for equal in [False, True]:
        pair, z = witnesses(v, keep, h, equal)
        for label, x, s in zip(["high", "low"], pair, z, strict=True):
            data.extend(
                dict(equal=equal, label=label, panel=i, weight=w)
                for i, w in zip(IDS, x, strict=True)
                if w > 0.0
            )
            curves.extend(
                dict(equal=equal, label=label, energy=e, signal=y)
                for e, y in zip(E, s, strict=True)
            )
            print(
                "equal",
                equal,
                label,
                x[:4].sum(),
                s[BANDS],
                E[s.argmax()],
                index(s, slice(None)),
                index(s, BANDS),
                flush=True,
            )
    pl.DataFrame(data).write_csv(folder / "peak_weights.csv")
    pl.DataFrame(curves).write_csv(folder / "peak_curves.csv")
    a = pl.DataFrame(list(design(v, keep)), infer_schema_length=None)
    extra = [
        int(np.argmin(abs(E - t))) for t in a.filter(best=True)["extra"][1:]
    ]
    a.write_csv(folder / "peak_design.csv")
    pl.DataFrame(list(performance(r, extra))).write_csv(
        folder / "peak_test.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
