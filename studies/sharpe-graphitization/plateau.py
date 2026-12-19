"""Residence-time sensitivity at settings from Poulain et al. (2014).

The synthetic mixture is deliberately simple and independent of their
ambient aerosol. No fit is made to observed volume ratios.
"""

import numpy as np
import polars as pl
from heating import INERT, T_REF, T_ROOM, Pathway, advance
from scipy.optimize import brentq
from tables import read


def exposure(times, rise):
    """Return a linear ramp and an isothermal hold, then freeze the mass."""
    return [(T_ROOM, T_REF, rise * times), (T_REF, T_REF, (1 - rise) * times)]


def test(archive, steps=384):
    """Match equal initial volumes at one setting only.

    The primary design uses 100 mg/m³ reference saturation, equal vapor
    enthalpy and conversion activation energy, and a 20% heating ramp.
    """
    ambient = read(archive, "poulain").sort("minimum_s")
    durations = ambient["minimum_s"].to_numpy()
    assert np.array_equal(durations, [0.9, 1.9, 3.1, 9.4])
    sizes = np.array([100.0, 200.0, 400.0])
    kwargs = dict(steps=steps, saturation=100e-6, activation=100000.0)

    def response(path):
        return advance(path, sizes, exposure(3.1, 0.2), **kwargs)[
            "volume"
        ].mean()

    anchor = response(INERT)
    rate = brentq(
        lambda r: response(Pathway("bulk", 0.1, 0.6, bulk=r)) - anchor,
        0.01,
        100.0,
        xtol=1e-12,
    )
    x, ramp, t = np.meshgrid(
        sizes, [0.0, 0.2, 0.5], np.r_[0.1, 0.3, durations], indexing="ij"
    )
    cases = []
    for name, sat, activation in (
        ("primary", 100.0, 100.0),
        ("slower_evaporation", 30.0, 100.0),
        ("higher_activation", 100.0, 120.0),
        ("lower_activation", 100.0, 80.0),
    ):
        for path in [INERT, Pathway("bulk", 0.1, 0.6, bulk=rate)]:
            profile = exposure(t.ravel(), ramp.ravel())
            settings = dict(saturation=sat * 1e-6, activation=activation * 1e3)
            result = advance(path, x.ravel(), profile, steps=steps, **settings)
            coarse = advance(
                path, x.ravel(), profile, steps=steps // 2, **settings
            )
            v = result["volume"].reshape(x.shape)
            product = result["product"].reshape(x.shape)
            error = np.max(abs(coarse["mass"] - result["mass"]))
            for j, frac in enumerate([0.0, 0.2, 0.5]):
                for k, d in enumerate([*sizes, 0.0]):
                    f = v[k, j] if d else v[:, j].mean(axis=0)
                    y = product[k, j] if d else product[:, j].mean(axis=0)
                    for h, seconds in enumerate(t[0, 0]):
                        cases.append(
                            dict(
                                case=name,
                                path=path.name,
                                rate=path.bulk,
                                rise=frac,
                                diameter_nm=d,
                                seconds=seconds,
                                remaining=f[h],
                                product=y[h],
                                relative=f[h] / f[4],
                                refinement=error,
                            )
                        )
    return pl.DataFrame(cases)


def accuracy(plateau):
    """Synthetic time-ratio benchmark with an independent time integrator."""
    from oracle import finite

    data = plateau.filter(
        (pl.col("case") == "primary")
        & (pl.col("rise") == 0.2)
        & (pl.col("diameter_nm") > 0)
    )
    mode = data["path"].to_numpy() == "bulk"
    mixture = (
        np.where(mode, 0.1, 0.46),
        np.where(mode, 60.0, 100.0),
        0.1,
        data["rate"].to_numpy(),
    )
    n = data.height
    m, p = finite(
        mixture,
        data["diameter_nm"].to_numpy(),
        np.zeros(n),
        np.zeros(n),
        np.zeros(n),
        data["seconds"].to_numpy(),
        spans=(0.2, 0.8, 0.0),
        activation=1e5,
    )
    mass_error = abs(data["remaining"].to_numpy() - m)
    product_error = abs(data["product"].to_numpy() - p)
    assert max(mass_error) < 1e-5 and max(product_error) < 3e-5
    return dict(mass_error=mass_error.max(), product_error=product_error.max())
