"""Challenge the sparse peak approximation on mixtures and field spectra."""

from pathlib import Path

import numpy as np
import polars as pl
from normalizer import BANDS, IDS, E, candidates
from spectra import _solve, normalized, read_panels


def bounds(v, h):
    """Bound max signal on 421 energies for gate-passing mixtures."""
    bands = list(BANDS)
    gate = 0.35 * h * v[:, 420] - v[:, 74]
    for step, extra in enumerate([None, 190, 147]):
        if extra is not None:
            bands.append(extra)
        a = np.vstack([v[:, bands].T, gate])
        b = np.r_[np.ones(len(bands)), 0.0]
        bound = 0.0
        for k in candidates(v):
            res = _solve(-v[:, k], A_ub=a, b_ub=b)
            if not res.success:
                raise ArithmeticError(res.message)
            y = -res.ineqlin.marginals
            if (
                y.min() < -1e-7
                or (a.T @ y - v[:, k]).min() < -1e-7
                or abs(b @ y + res.fun) > 1e-7
            ):
                raise ArithmeticError("Bad gate dual")
            if -res.fun > bound:
                bound = -res.fun
                key = k
                z = res.x
                dual = y
        yield dict(
            step=step,
            bound=bound,
            limiting=E[key],
            primal=v[:, key] @ z,
            dual=b @ dual,
            aromatic=(z @ v[:, 74]) / (z @ v[:, 420]) / h,
        )


def main(folder):
    """Keep energy, composition and threshold choices distinct."""
    r = read_panels(folder)
    h = normalized(r[3], E)[74]
    rows = []
    for name, ids in [
        ("library", IDS),
        ("trim", [i for i in IDS if i not in (14, 15)]),
        ("original", range(1, 38)),
        ("plus_heat", range(1, 58)),
    ]:
        v = np.array([normalized(r[i], E) for i in ids])
        for row in bounds(v, h):
            rows.append(dict(set=name, **row))
    pl.DataFrame(rows).write_csv(folder / "peak_gate.csv")


def archive(raw, folder):
    """Compare sparse and full maxima on individual and averaged rays."""
    from mapped import read
    from scipy.interpolate import interp1d

    rows = []
    for field, e, od, mask, tag in read(raw):
        four = E[BANDS]
        bands = np.r_[four, 297.0, 292.7]
        for i, m in enumerate(mask):
            if not m.any():
                continue
            for scope, z in [("all", m), ("marked", m & tag)]:
                if not z.any():
                    continue
                stack = od[:, z] - od[0, z]
                for label, s in [
                    ("mean", stack.mean(1, keepdims=True)),
                    ("ray", stack),
                ]:
                    data = interp1d(e, s, axis=0)(bands)
                    a, c, g, j = data[:4]
                    use = (data[:4] > 0).all(0) & (a > 0.35 * 2.338 * j)
                    if not use.any():
                        continue
                    peak = s[:, use].max(0)
                    n = (
                        (a[use] / j[use])
                        * g[use]
                        * (g[use] - c[use])
                        / (g[use] + c[use])
                    )
                    for k in range(3):
                        mx = data[: 4 + k, use].max(0)
                        rows.append(
                            dict(
                                field=field,
                                particle=i + 1,
                                scope=scope,
                                scale=label,
                                step=k,
                                total=s.shape[1],
                                eligible=len(peak),
                                hits=np.sum(n / peak > 0.1),
                                added=np.sum(
                                    (n / peak <= 0.1) & (n / mx > 0.1)
                                ),
                                missed=np.sum(
                                    (n / peak > 0.1) & (n / mx <= 0.1)
                                ),
                                max_peak=max(peak / mx),
                                median_peak=np.median(peak / mx),
                                outside=np.sum(
                                    peak / mx
                                    > [2.051437, 1.140939, 1.105774][k]
                                ),
                            )
                        )
    pl.DataFrame(rows).write_csv(folder / "peak_archive.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        archive(Path(sys.argv[2]), Path(sys.argv[1]))
