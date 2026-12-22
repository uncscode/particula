"""Resolve power absorbed in each concentric layer in a homogeneous medium.

Cross sections are returned in square metres. Diameters and wavelengths
are in nm. Closed shells have strictly positive volumes for both phases.
"""

from itertools import product

import numpy as np
import polars as pl

from optics import CHAR, LOW, RICH, SOOT, _shell, index, mix, sphere


def losses(diameter, wave, f, core, coat, extra=6):
    """Return total absorption, extinction and inward power at core surface."""
    args = np.broadcast_arrays(diameter, wave, f, core, coat)
    d, w, p, a, b = [z.ravel() for z in args]
    if np.any(
        (d <= 0) | (w <= 0) | (p <= 0) | (p >= 1) | (a.imag < 0) | (b.imag < 0)
    ):
        raise ValueError("Positive geometry and passive layers required")
    ans = np.array(_shell(np.pi * d / w, np.cbrt(p), a, b, extra, loss=True))
    if (
        not np.isfinite(ans).all()
        or np.any(ans[2] < -1e-10)
        or np.any(ans[2] > ans[0] + 1e-10)
    ):
        raise ArithmeticError("Nonphysical layer dissipation")
    return tuple((ans * np.pi * (d * 0.5e-9) ** 2).reshape((3, *args[0].shape)))


def thermal(d, w, f, host, soot, mode):
    """Return total absorption and soot contribution for each size."""
    if mode == "core":
        a, _, s = losses(d, w, f, soot, host)
    elif mode == "skin":
        a, _, o = losses(d, w, 1 - f, host, soot)
        s = a - o
    elif mode == "external":
        s = f * sphere(d, w, soot)[0]
        a = s + (1 - f) * sphere(d, w, host)[0]
    elif mode == "dispersed":
        # Electrostatic Maxwell Garnett model. The field in each inclusion
        # is local_field times the host field. Reconstruct the guest part of
        # Im(eps_eff) from the squared fields and verify the phase sum.
        h, g = host**2, soot**2
        m = mix(f, host, soot)
        local_field = 3 * h / (g + 2 * h)
        contrast = (g - h) / (g + 2 * h)
        den = np.abs(1 - f * contrast) ** 2
        guest = f * g.imag * np.abs(local_field) ** 2 / den
        organic = (1 - f) * h.imag * (1 + 2 * f * np.abs(contrast) ** 2) / den
        np.testing.assert_allclose(guest + organic, (m**2).imag, atol=1e-12)
        a = sphere(d, w, m)[0]
        s = a * guest / (m**2).imag
    else:
        raise ValueError(mode)
    return a, s


def checks():
    """Test flux additivity, lossless limits and homogeneous controls."""
    d, w, f = np.meshgrid(
        [35, 100, 150, 200, 300, 400, 600],
        [450, 550, 870],
        [0.001, 0.01, 0.05, 0.1, 0.333, 0.7, 0.9, 0.999],
    )
    b = index(w)
    tests = []

    def check(label, x, y):
        np.testing.assert_allclose(x, y, atol=1e-28, rtol=2e-8)
        tests.append(
            dict(name=label, n=x.size, maxerr_m2=np.max(np.abs(x - y)))
        )

    a, e, c = losses(d, w, f, SOOT, b.real)
    check("clear shell", a, c)
    a, e, c = losses(d, w, f, SOOT.real, b)
    check("clear core", c, np.zeros_like(c))
    for label, m in [("soot", SOOT), ("host", b)]:
        a, e, _ = losses(d, w, f, m, m)
        ref = sphere(d, w, m)
        check(label + " absorption", a, ref[0])
        check(label + " extinction", e, ref[1])
    a, e, c = losses(d, w, f, SOOT, 1.0 + 0j)
    check("air shell", c, sphere(d * np.cbrt(f), w, SOOT)[0])
    for name, m, n in [("dark core", SOOT, b), ("dark shell", b, SOOT)]:
        check(name, losses(d, w, f, m, n, 6)[2], losses(d, w, f, m, n, 12)[2])
    thermal(d, w, f, b, SOOT, "dispersed")
    return pl.DataFrame(tests)


if __name__ == "__main__":
    print(checks())

SIZES = [100, 150, 200, 300, 400]
WAVES = [450, 550, 660, 870]
TREATMENTS = ["core", "skin", "dispersed", "external"]


def ledger(folder):
    """Sweep geometry at identical total volume and phase fractions."""
    from budget import host_models

    fs = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.40, 0.60])
    d, f, w = np.meshgrid(SIZES, fs, WAVES, indexing="ij")
    calc = []
    # Keep the length grid consistent with budget.host_models.
    for label, host, guest in host_models(folder):
        h = host[None, None, :]
        ref = sphere(d, w, h)[0]
        naked = sphere(d * np.cbrt(f), w, guest)[0]
        for mode in TREATMENTS:
            a, s = thermal(d, w, f, h, guest, mode)
            tab = pl.DataFrame(
                {
                    name: np.asarray(values).ravel()
                    for name, values in dict(
                        diameter=d,
                        wave=w,
                        f=f,
                        abs_um2=a * 1e12,
                        soot_um2=s * 1e12,
                        share=s / a,
                        relative=a / ref,
                        per_core=s / naked,
                    ).items()
                }
            )
            calc.append(
                tab.with_columns(
                    pl.lit(label).alias("optics"), pl.lit(mode).alias("mode")
                )
            )
    return pl.concat(calc)


def thresholds():
    """Tabulate all majority crossings including possible re-entry."""
    from scipy.optimize import brentq

    grid = np.linspace(0.0001, 0.9999, 161)
    for d, w, mode, host, kind in product(
        SIZES, WAVES, TREATMENTS, ["Richland", "nanochar"], ["central", "low"]
    ):
        h = index(w, RICH if host == "Richland" else CHAR)
        g = SOOT if kind == "central" else LOW

        def metric(f, d=d, w=w, h=h, g=g, mode=mode):
            a, s = thermal(d, w, np.asarray(f), h, g, mode)
            return s / a - 0.5

        y = metric(grid)
        roots = np.flatnonzero(np.diff(y > 0))
        if not len(roots):
            raise ArithmeticError("No majority crossing")
        for i in roots:
            yield dict(
                diameter=d,
                wave=w,
                mode=mode,
                host=host,
                soot=kind,
                crossings=len(roots),
                fraction=brentq(metric, *grid[i : i + 2]),
            )


def main(folder):
    """Compute numerical checks, phase powers and majority crossings."""
    checks().write_csv(folder / "flux_checks.csv")
    ledger(folder).write_csv(folder / "phase_power.csv")
    pl.DataFrame(list(thresholds())).write_csv(folder / "majority.csv")
