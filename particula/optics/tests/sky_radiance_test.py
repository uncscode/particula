"""Ground sky radiance in a scalar, plane-parallel column."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.optics import (
    SolarInput,
    SpectralColumn,
    lambertian_surface,
    sensor_band_radiance,
    solve_shortwave,
)

WAVE = np.array([870e-9])
SUN = SolarInput(WAVE, 0.5, 1.0, 0.0)
BLACK = lambertian_surface(WAVE, 0.0)


def _layer(tau, g):
    return SpectralColumn(
        WAVE, [1000, 0], [[tau]], [[1.0]], (g ** np.arange(65))[None, None]
    )


@pytest.mark.parametrize("azimuth", [0, 30, 90, 180])
def test_almucantar_single_scattering(azimuth):
    """Equal zeniths give the same attenuation along every broken ray."""
    tau, g, mu = 1e-4, 0.5, 0.5
    cosine = mu**2 + (1 - mu**2) * np.cos(np.deg2rad(azimuth))
    phase = (1 - g**2) / (4 * np.pi * (1 + g**2 - 2 * g * cosine) ** 1.5)
    expected = phase * tau / mu * np.exp(-tau / mu)
    out = solve_shortwave(
        _layer(tau, g),
        SUN,
        BLACK,
        streams=16,
        view_zenith_deg=60,
        relative_azimuth_deg=azimuth,
        include_sky_radiance=True,
    )
    assert_allclose(out.sky_radiance, [expected], rtol=1e-3)


@pytest.mark.parametrize("g", [0.0, 0.5])
def test_sky_hemisphere_flux(g):
    """Integrate the azimuth mean on a separate zenith quadrature."""
    column = _layer(0.5, g)
    reference = solve_shortwave(column, SUN, BLACK, streams=16)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    mu = (nodes + 1) / 2
    # Every nonzero Fourier harmonic integrates to zero over 2 pi.
    mean = [
        solve_shortwave(
            column,
            SUN,
            BLACK,
            streams=16,
            view_zenith_deg=np.rad2deg(np.arccos(cosine)),
            fourier_order=0,
            include_sky_radiance=True,
        ).sky_radiance
        for cosine in mu
    ]
    flux = 2 * np.pi * (mu * weights / 2) @ np.stack(mean)
    assert_allclose(flux, reference.diffuse_down[-1], rtol=5e-7)


def test_sky_reflecting_ground_convergence():
    """Check multiple scattering and reflected light against PythonicDISORT."""
    column = SpectralColumn(
        WAVE,
        [2000, 1000, 0],
        [[0.25], [0.55]],
        [[0.92], [0.75]],
        np.array([0.55, 0.30])[:, None, None] ** np.arange(65),
    )
    sun = SolarInput(WAVE, 0.65, 1.0, 0.0)
    surface = lambertian_surface(WAVE, 0.4)
    # PythonicDISORT 2.0.4, same layers with cumulative depths [0.25, 0.8],
    # HG coefficients g**arange(128), mu0=0.65, I0=1, phi0=0, BDRF=[0.4],
    # NQuad=128, NFourier=48, interpolate_mu=True, no delta scaling.
    # u(-cos(55 deg), 0.8, radians(37)) changed by < 3e-11 relatively
    # from NQuad=96. Particula relative errors were 6.67e-5, 9.31e-9,
    # and 3.07e-10 or less at 8, 16 and 32 streams per hemisphere.
    reference = 0.10199097543097944
    for streams, tolerance in [(8, 8e-5), (16, 2e-8), (32, 1e-9)]:
        out = solve_shortwave(
            column,
            sun,
            surface,
            streams=streams,
            view_zenith_deg=55,
            relative_azimuth_deg=37,
            include_sky_radiance=True,
        )
        assert_allclose(out.sky_radiance, [reference], rtol=tolerance)


def test_sky_excludes_direct_and_unresolved_forward_light():
    """Looking at the Sun still excludes the entire scaled beam."""
    for column in [_layer(0.0, 0.5), _layer(0.5, 1.0)]:
        out = solve_shortwave(
            column, SUN, BLACK, view_zenith_deg=60, include_sky_radiance=True
        )
        assert_array_equal(out.sky_radiance, [0.0])
        assert_allclose(out.direct_down + out.diffuse_down, SUN.mu0)


def test_sky_option_and_difference():
    """Keep top radiance, sensor response and all fluxes across chunks."""
    wave = np.linspace(400e-9, 700e-9, 19)
    sky = np.linspace(1, 2, wave.size)
    sun = SolarInput(wave, 0.5, 1.0, sky)
    surface = lambertian_surface(wave, 0.4)
    tau = np.linspace(0, 0.5, wave.size)[None]
    column = SpectralColumn(
        wave, [1000, 0], tau, np.zeros_like(tau), np.ones((*tau.shape, 1))
    )
    with pytest.raises(ValueError, match="view_zenith_deg"):
        solve_shortwave(column, sun, surface, include_sky_radiance=True)
    top = solve_shortwave(column, sun, surface, view_zenith_deg=60)
    assert top.sky_radiance is None
    both = solve_shortwave(
        column, sun, surface, view_zenith_deg=60, include_sky_radiance=True
    )
    assert both.view == top.view
    for field in (
        "radiance",
        "direct_down",
        "diffuse_down",
        "up",
        "actinic_flux",
    ):
        assert_array_equal(getattr(both, field), getattr(top, field))
    assert sensor_band_radiance(both, sky) == sensor_band_radiance(top, sky)
    expected = sky / np.pi * np.exp(-tau[0] / 0.5)
    assert_allclose(both.sky_radiance, expected, rtol=1e-12)
    dark = solve_shortwave(
        column,
        SolarInput(wave, 0.5, 1.0, 0.0),
        surface,
        view_zenith_deg=60,
        include_sky_radiance=True,
    )
    assert_allclose(dark.difference(both).sky_radiance, -expected, rtol=1e-12)
    assert both.difference(top).sky_radiance is None
    assert top.difference(both).sky_radiance is None
