"""Keep the signal, power and material axes separate in the synthetic map."""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from dissipation import thermal
from scipy.optimize import brentq
from visibility import PRIMARY, front, projection, references, score

from optics import CHAR, SOOT, index


def setup(folder):
    """Precompute the undominated energies and calibrated graphite score."""
    r = references(folder)
    s, b = [r[i] for i in PRIMARY]
    v = np.stack([s, b])[:, front(s, b)]
    return v, r[3][74]


def si(f, v, h, q, d=200, beam=35.0, offset=0.0, n=64):
    """Score the nearest site to the center for each peak convention."""
    r = np.array([np.sqrt(2) * offset * 35])
    od = projection(d, f, q, "core", r, v, beam=beam, n=n)
    ap, t, j = score(od, h)
    return dict(
        aromatic=ap[0],
        jump_od=j[0],
        peak=t[0],
        four=score(od, h, "four")[1][0],
        jump=score(od, h, "jump")[1][0],
    )


def trend(v, h):
    """Map the two optical and three spectral comparisons onto one grid."""
    f = np.arange(1, 501) / 1000
    data = {"fraction": f}
    for q in [1.0, 2.0, 3.0]:
        z = pl.DataFrame([si(t, v, h, q) for t in f])
        for col in z.columns:
            data[col + str(int(q))] = z[col]
    for w in [450, 870]:
        for label, m in [("central", index(w)), ("char", index(w, CHAR))]:
            a, c = thermal(200, w, f, m, SOOT, "core")
            data[label + str(w)] = c / a
            data[label + "_abs" + str(w)] = a * 1e12
    return pl.DataFrame(data)


def cases():
    """Vary size and jump ratio and check beam and quadrature sensitivity."""
    for d, q in product([100, 150, 200, 300, 400], [1.0, 2.0, 3.0]):
        for offset in [0.0, 0.5]:
            yield d, q, 35.0, offset, 64
    for n in [32, 128]:
        yield 200, 2.0, 35.0, 0.0, n
    for beam in [0.0, 25.0, 50.0, 70.0]:
        yield 200, 2.0, beam, 0.0, 64


def thresholds(v, h):
    """Find the first center-site crossing and count reversals."""
    g = np.linspace(1e-6, 1.0 - 1e-6, 101)
    for args in cases():
        d, q, beam, offset, n = args

        def signal(x, d=d, q=q, beam=beam, offset=offset, n=n):
            return si(x, v, h, q, d, beam, offset, n)

        full = [signal(f) for f in g]
        for key in ["peak", "four", "jump"]:

            def test(z, key=key):
                return min(
                    z["aromatic"] - 0.35, z["jump_od"] - 0.05, z[key] - 0.1
                )

            y = np.array([test(z) > 0 for z in full])
            steps = np.flatnonzero(np.diff(y))
            if y[0] or len(steps) != 1:
                raise ValueError("Unexpected crossings")
            k = steps[0]
            f = brentq(lambda x: test(signal(x)), g[k], g[k + 1])
            yield dict(
                diameter=d,
                q=q,
                beam=beam,
                offset=offset,
                nodes=n,
                scale=key,
                fraction=f,
            )


def main(folder):
    """Store both the plotting grid and the precise numerical roots."""
    v, h = setup(folder)
    trend(v, h).write_csv(folder / "crossover.csv")
    pl.DataFrame(list(thresholds(v, h))).write_csv(folder / "detection.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
