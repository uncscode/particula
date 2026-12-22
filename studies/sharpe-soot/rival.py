"""Fit an optical rival and test it on distinct measurements and interventions.

The entire projected spectral field stays fixed by design. We allow
visible optical response to vary independently of the X-ray templates.
This constructs conditional alternatives, without inferring optical
constants from the images. All lengths are nm and cross sections µm².
"""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from dissipation import losses
from scipy.optimize import brentq

from optics import RICH, SOOT, index, sphere

D = 200.0
CORE = D * np.cbrt(0.1)
W = np.array([450, 550, 660, 870])
FIT = np.array([450, 870])
TEAM = np.array([405, 450, 550, 660, 870, 1064])
K_RIVAL = 0.50


def result(d, dc, w, h, g):
    """Compute total and part cross sections, scattering, bare and albedo."""
    a, e, c = losses(d, w, (dc / d) ** 3, g, h)
    bare = sphere(dc, w, g)[0]
    return np.stack([a * 1e12, (e - a) * 1e12, c / a, bare / a, 1 - a / e], -1)


def baseline(w, dc=CORE):
    """Compute the reference core and host observables."""
    return result(D, dc, w, index(w), SOOT)


def solve_host(w, g, n=1.49, dc=CORE, d=D):
    """Fit the positive, low-loss host root to one absorption total."""
    target = baseline(w)[0]

    def value(k):
        return result(d, dc, w, n + 1j * k, g)[0] - target

    if value(0.0) > 0 or value(0.3) < 0:
        return np.nan
    return brentq(value, 0.0, 0.3, xtol=1e-13)


def powerlaw(ks, n):
    """Interpolate positive loss using a two-point exponent."""
    alpha = np.log(ks[0] / ks[1]) / np.log(FIT[1] / FIT[0])
    return (n, ks[0] * (FIT[0] / 550) ** alpha, alpha)


def match(guest=1.95 + 1j * K_RIVAL, n=1.49, dc=CORE, d=D):
    """Fit host loss at the two selected wavelengths only."""
    return powerlaw([solve_host(w, guest, n, dc, d) for w in FIT], n)


def materials():
    """Return the reference and fitted rival."""
    yield "base", SOOT, RICH
    guest = 1.95 + 1j * K_RIVAL
    yield "fit", guest, match(guest)


def prediction():
    """Test both models on the same fitted and additional channels."""
    for label, g, ri in materials():
        x = result(D, CORE, TEAM, index(TEAM, ri), g)
        a = baseline(TEAM)
        np.testing.assert_allclose(x[[1, 4], 0], a[[1, 4], 0], rtol=1e-9)
        for i, w in enumerate(TEAM):
            host = index(w, ri)
            yield dict(
                model=label,
                wave=w,
                soot_n=g.real,
                soot_k=g.imag,
                host_n=host.real,
                host_k=host.imag,
                k550=ri[1],
                exponent=ri[2],
                used=w in FIT,
                abs_um2=x[i, 0],
                sca_um2=x[i, 1],
                share=x[i, 2],
                bare_ratio=x[i, 3],
                albedo=x[i, 4],
                abs_ratio=x[i, 0] / a[i, 0],
                sca_ratio=x[i, 1] / a[i, 1],
            )


def intervention():
    """Perturb absolute diameters and residual radial thickness."""
    for label, g, ri in materials():
        for size_delta, core_delta in product(
            [-10.0, -5.0, 0.0, 5.0, 10.0],
            [-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0],
        ):
            dc, d = CORE + core_delta, D + size_delta
            h = index(TEAM, ri)
            x = result(d, dc, TEAM, h, g)
            for left in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]:
                if left:
                    y = result(dc + 2 * left, dc, TEAM, h, g)[:, 0] / x[:, 0]
                else:
                    y = x[:, 3]
                for k, w in enumerate(TEAM):
                    yield dict(
                        model=label,
                        dd=size_delta,
                        dc=core_delta,
                        left=left,
                        wave=w,
                        ratio=y[k],
                        intact=x[k, 0],
                        core=x[k, 2],
                        before=x[k, 0] * y[k],
                    )


def phase_limits():
    """Exact core majority crossover on the weakly absorbing host branch."""
    for w in TEAM:

        def cross(k, w=w):
            return result(D, CORE, w, 1.49 + 1j * k, SOOT)[2] - 0.5

        k = brentq(cross, 0, 0.35)
        yield dict(wave=w, k=k, relative=k / index(w).imag)


def main(folder):
    """Write absorption matches and sensitivities to intervention."""
    for name, fn in [
        ("rival", prediction),
        ("intervene", intervention),
        ("phase_limits", phase_limits),
    ]:
        pl.DataFrame(list(fn())).write_csv(folder / (name + ".csv"))


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
