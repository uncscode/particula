"""Check interpolated wet cross sections against direct spectral Mie."""

import os
from pathlib import Path

import numpy as np
import pytest
from particula.coupling.eamxx_wet_optics import WetBandOptics
from particula.optics import get_mie_efficiencies
from scipy.io import netcdf_file


def test_optical_tables():
    """Recover dry tables and resolve representative wet SW and LW bands."""
    path = Path(
        os.environ.get(
            "EAMXX_COEFFICIENTS",
            "/home/kyle/Code/eamxx-local/inputdata/atm/scream/init",
        )
    )
    if not (path / "rrtmgp-data-sw-g112-210809.nc").exists():
        pytest.skip("requires pinned local CASS coefficients")
    optics = WetBandOptics(path)
    radii = np.array([104.0, 156.0, 276.0]) * 1e-9
    weights = np.array([1e10, 2e10, 5e10])
    dry = optics.layer_properties(radii[:, None], weights[:, None])
    zero = optics.wet_properties(radii, weights, np.zeros(3))
    for a, b in zip(dry, zero, strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-15)
    fraction = np.array([0.23, 0.61, 0.94])
    actual = optics.wet_properties(radii, weights, fraction)
    nodes, weights_q = np.polynomial.legendre.leggauss(8)
    for channel, kind, g, t, band in (
        (0, "sw", "g112", 5772.0, 9),
        (3, "lw", "g128", 280.0, 5),
    ):
        with netcdf_file(
            path / f"rrtmgp-data-{kind}-{g}-210809.nc", mmap=False
        ) as h:
            lo, hi = h.variables["bnd_limits_wavenumber"].data[band].copy()
        wn = (lo + hi + (hi - lo) * nodes) / 2
        w = weights_q * wn**3 / np.expm1(1.438776877 * wn / t)
        w /= w.sum()
        wave = 0.01 / wn
        for i, r in enumerate(radii):
            water = optics.water
            index = np.interp(wave * 1e6, water[0], water[1]) + 1j * np.interp(
                wave * 1e6, water[0], water[2]
            )
            # Independent volume mixing and direct Mie at the physical radius.
            d = (1.5 + 0.02j) ** 2
            polar = (1 - fraction[i]) * (d - 1) / (d + 2) + fraction[i] * (
                index**2 - 1
            ) / (index**2 + 2)
            eff = get_mie_efficiencies(
                r, wave, np.sqrt((1 + 2 * polar) / (1 - polar))
            )
            area = np.pi * r * r * weights[i]
            expected = (
                area * w @ (eff.extinction if channel == 0 else eff.absorption)
            )
            np.testing.assert_allclose(
                actual[channel][i, band, 0], expected, rtol=0.005
            )
            if channel == 0:
                np.testing.assert_allclose(
                    actual[1][i, band, 0],
                    (w @ eff.scattering) / (w @ eff.extinction),
                    rtol=0.005,
                )
                np.testing.assert_allclose(
                    actual[2][i, band, 0],
                    (w @ (eff.scattering * eff.asymmetry))
                    / (w @ eff.scattering),
                    rtol=0.005,
                )
