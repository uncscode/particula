"""Test resolution transfer on an independently specified bimodal aerosol."""

import numpy as np
import polars as pl
from particula.dynamics import parcel
from scipy.special import ndtr


def population(bins, treatment):
    """Integrate both lognormal modes over common log-diameter bins."""
    edges = np.geomspace(10, 1800, bins + 1)
    d = np.sqrt(edges[:-1] * edges[1:])
    n = sum(
        number * np.diff(ndtr(np.log(edges / median) / np.log(width)))
        for number, median, width in [(6000, 95, 1.35), (1800, 210, 1.45)]
    )
    k = np.where(d < 170, 0.12, 0.65) if treatment else np.full_like(d, 0.4)
    return d, n, k


def merge(d, n, k):
    """Mix neighboring groups of eight at fixed number and dry volume."""
    idx = np.arange(0, len(n), 8)
    count = np.add.reduceat(n, idx)
    volume = np.add.reduceat(n * d**3, idx)
    occupied = count > 0
    return (
        np.cbrt(volume[occupied] / count[occupied]),
        count[occupied],
        np.add.reduceat(n * d**3 * k, idx)[occupied] / volume[occupied],
    )


def ascend(d, n, k, speed):
    """Return CCN at 0.02% and local wet count at 100 m, both per cm³."""
    t, p, rh = 288.15, 95000.0, 0.99
    vapor = rh * parcel._saturation_pressure(t)
    q = parcel.RD / parcel.RV * vapor / (p - vapor)
    dry = d * 5e-10
    mass = p / ((parcel.RD + q * parcel.RV) * t)
    # The CPU reference equations broadcast over class-specific kappa.
    initial = parcel.ParcelInitialState(dry, n * 1e6, k, p, t, q, mass)
    lo = dry.copy()
    hi = dry * np.cbrt(1 + k * rh / (1 - rh))
    for _ in range(60):
        mid = (lo + hi) / 2
        small = parcel._equilibrium(mid, dry, t, k) < rh
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    result = parcel._cpu_reference(
        initial, mid, np.array([0.0, 100 / speed]), speed, True
    )
    np.testing.assert_allclose(
        result.vapor + result.liquid, q + result.liquid[0], atol=1e-9, rtol=0
    )
    a = 2 * parcel.SIGMA / (parcel.RV * parcel.RHO_W * t)
    critical = np.sqrt(4 * a**3 / (27 * k * dry**3))
    return n[critical < np.log1p(0.0002)].sum(), n[
        result.wet_radius[-1] > 1e-6
    ].sum() / result.volume[-1]


def simulate():
    """Compare paired changes at fixed updraft across four resolutions."""
    rows = []
    for bins in (65, 129, 257, 513):
        for speed in (1.0, 2.0):
            pair = []
            for treatment in (False, True):
                state = population(513 if bins == 65 else bins, treatment)
                if bins == 65:
                    merged = merge(*state)
                    for d, n, k in (state, merged):
                        inventory = [n.sum(), n @ d**3, n @ (d**3 * k)]
                        if len(n) == 513:
                            original = inventory
                        else:
                            np.testing.assert_allclose(
                                inventory, original, rtol=1e-12
                            )
                    state = merged
                pair.append(ascend(*state, speed))
            rows.append((bins, speed, *np.subtract(pair[1], pair[0])))
    return pl.DataFrame(
        rows,
        schema=["classes", "speed", "ccn_change", "wet_change"],
        orient="row",
    )


if __name__ == "__main__":
    print(simulate().write_csv(), end="")
