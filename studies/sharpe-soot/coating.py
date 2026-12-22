"""Independent chamber scale comparison with Schnaiter et al. (2005).

Table 1 contains a revision to the 2003 diesel indices. Paragraph 22
gives median composite sizes for experiment 4. A width of 1.2 at the
endpoint and a monodisperse fitted core are approximate. This does not
reconstruct a time series. The X-ray templates come from another study.
"""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtr, roots_legendre
from visibility import references, single

from optics import shell, sphere

DIESEL = {
    "revised": (1.8 + 0.9j, 1.9 + 1j, 2 + 1.1j),
    "original": (1.41 + 0.64j, 1.49 + 0.67j, 1.57 + 0.73j),
}
W = np.array([450, 550, 700])
# Figure 9 and paragraph 24, i.e. reported maxima, not record endpoints
MAXIMA = np.array([1.8, 2.0, 2.1])
ERROR = np.array([0.23, 0.18, 0.44])


def distribution(median, spread, core, order):
    """Truncated number distribution conditioned on a physical diameter."""
    if spread == 1:
        return np.array([median]), np.array([1.0]), 0.0
    low = max(-8.0, np.log(core / median) / np.log(spread))
    p, w = roots_legendre(order)
    z = low + (p + 1) * (8 - low) / 2
    weights = w * np.exp(-0.5 * z**2)
    return median * spread**z, weights / weights.sum(), ndtr(low)


def experiment(core, median, spread, model, order=128):
    """Integrate coated-sphere absorption over one size distribution."""
    d, weights, omitted = distribution(median, spread, core, order)
    m = np.array(DIESEL[model])
    bare = sphere(core, W, m)[0]
    a, e = shell(d[:, None], W, (core / d[:, None]) ** 3, m, 1.5 + 0j)
    return weights @ a / bare, 1 - weights @ a / (weights @ e), omitted, bare


def chamber():
    """Compare two sets of optical constants at the chamber size scale."""
    for core, median, spread, model in product(
        [144, 159, 169, 179], [320.0, 425.0], [1.0, 1.14, 1.2, 1.26], DIESEL
    ):
        gamma, ssa, miss, bare = experiment(core, median, spread, model)
        test = experiment(core, median, spread, model, 256)[0]
        np.testing.assert_allclose(test, gamma, rtol=2e-6)
        for i, w in enumerate(W):
            yield dict(
                core=core,
                median=median,
                spread=spread,
                model=model,
                wave=w,
                removed=miss,
                bare_um2=bare[i] * 1e12,
                gain=gamma[i],
                albedo=ssa[i],
                maximum=MAXIMA[i],
                reported_plusminus=ERROR[i],
                residual=gamma[i] - MAXIMA[i],
                quadrature=abs(test[i] - gamma[i]),
            )


def coating_sequence(refs):
    """Keep core size fixed while increasing the outer diameter."""
    for core in [144, 169]:
        for d in sorted(set(np.arange(180, 481, 5).tolist() + [core])):
            for q in [1.0, 2.0, 3.0]:
                res = single(d, (core / d) ** 3, q, "core", refs)
                # Single diameter, distinct from the chamber ensemble.
                amp = experiment(core, d, 1, "revised")[0]
                for row in res:
                    yield dict(
                        core=core,
                        **row,
                        **{
                            f"gain_{wave}": g
                            for wave, g in zip(W, amp, strict=True)
                        },
                    )


def main(folder):
    """Write the ensemble check and separate fixed-core trajectory."""
    pl.DataFrame(list(chamber())).write_csv(folder / "chamber.csv")
    pl.DataFrame(list(coating_sequence(references(folder)))).write_csv(
        folder / "coating.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
