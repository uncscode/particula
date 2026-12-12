"""Independent checks of shortwave spectral and angular boundary conditions."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.optics import solar
from particula.optics.radiative_transfer import (
    ShortwaveFlux,
    sensor_band_radiance,
)
from particula.optics.surface import _dot, _land_kernels, _shadow, ocean_surface
from particula.util.constants import BOLTZMANN_CONSTANT
from scipy.integrate import quad

NM = 1e-9
# Interpolating nanometre coordinates expressed as metres incurs roundoff.
RTOL = 2e-12


def test_solar_irradiance_interpolates_nm_and_returns_density_per_m(
    monkeypatch,
):
    """Check both slopes of a piecewise-linear spectrum and its SI Jacobian.

    The synthetic spectrum uses the density units of the TSIS-1 reference
    described by Coddington et al. (2021).
    https://doi.org/10.1029/2020GL091709
    """
    monkeypatch.setattr(
        solar,
        "_extraterrestrial",
        lambda: (np.array([400.0, 403.0, 411.0]), np.array([2.0, 8.0, 4.0])),
    )
    # Density in W m^-2 nm^-1 is multiplied by 10^9 to express it per metre.
    assert_allclose(
        solar.solar_irradiance(np.array([401.0, 407.0, 411.0]) * NM),
        np.array([4.0, 6.0, 4.0]) * 1e9,
        rtol=RTOL,
        atol=0,
    )


def test_solar_band_energy_counts_fractional_native_bins(monkeypatch):
    """Integrate synthetic 1 nm bin means by wavelength overlap.

    Coddington et al. (2021) describe the TSIS-1 irradiance reference.
    https://doi.org/10.1029/2020GL091709
    """
    monkeypatch.setattr(
        solar,
        "_extraterrestrial",
        lambda: (np.array([500.0, 501.0, 502.0]), np.array([0.8, 2.4, 1.6])),
    )
    bounds = np.array([[499.75, 500.25], [500.25, 501.75], [501.75, 502.4]])
    expected = [0.5 * 0.8, 0.25 * 0.8 + 2.4 + 0.25 * 1.6, 0.65 * 1.6]
    assert_allclose(
        solar._solar_band_energy(bounds * NM), expected, rtol=RTOL, atol=0
    )


def test_profile_grid_conserves_layer_depth_and_extends_by_pressure():
    """Check geometric overlaps aloft and pressure-weighted depth below sea."""
    reference = {
        "interface_height_m": np.array([1500.0, 500.0, 0.0]),
        "pressure_pa": np.array([60000.0, 90000.0, 100000.0]),
        "wavelength_m": np.array([450.0, 700.0]) * NM,
        "absorption_tau": np.array([[0.2, 0.8], [0.4, 0.1]]),
    }
    height = np.array([1500.0, 1000.0, 125.0, 0.0, -250.0])
    depth, pressure = solar._profile_grid(reference, height)

    # An exponential pressure profile continues below the last interface.
    underground_pressure = 100000.0 / np.sqrt(0.9)
    expected_pressure = [
        60000.0,
        np.sqrt(60000.0 * 90000.0),
        100000.0 * 0.9**0.25,
        100000.0,
        underground_pressure,
    ]
    lowest_layer_fraction = (underground_pressure - 100000.0) / 10000.0
    expected_depth = [
        [0.1, 0.4],
        [0.4, 0.475],
        [0.1, 0.025],
        [0.4 * lowest_layer_fraction, 0.1 * lowest_layer_fraction],
    ]
    assert_allclose(depth, expected_depth, rtol=RTOL, atol=0)
    assert_allclose(pressure, expected_pressure, rtol=RTOL, atol=0)


def test_gas_band_equivalent_preserves_solar_weighted_column_transmission(
    monkeypatch,
):
    """At each interface, average transmission across nodes of the same band.

    Gasteiger et al. (2014) describe the representative-wavelength method.
    The manufactured nodes check Particula's solar-weighted vertical limit.
    https://doi.org/10.1016/j.jqsrt.2014.06.024
    """
    first_band = [400.0, 600.0]
    second_band = [600.0, 800.0]
    reference = {
        "band_bounds_m": np.array([first_band, first_band, second_band]) * NM,
        "wavelength_m": np.array([450.0, 550.0, 700.0]) * NM,
        "weight_m": np.array([40.0, 80.0, 90.0]) * NM,
    }
    monkeypatch.setattr(
        solar,
        "solar_irradiance",
        lambda wave: np.interp(
            wave / NM, [450.0, 550.0, 700.0], [1.0, 3.0, 2.0]
        )
        * 1e9,
    )
    individual = np.array([[0.8, 0.2, 0.7], [0.5, 0.9, 0.4]])
    depth, bounds = solar._gas_band_equivalent(
        reference, -np.log(individual), np.array([425.0, 575.0, 750.0]) * NM
    )
    # Spectral node powers in the first band are in the ratio 1:6.
    upper_band = (0.8 + 6 * 0.2) / 7
    full_band = (0.8 * 0.5 + 6 * 0.2 * 0.9) / 7
    assert_allclose(
        np.exp(-np.cumsum(depth, axis=0)),
        [[upper_band, upper_band, 0.7], [full_band, full_band, 0.28]],
        rtol=RTOL,
        atol=0,
    )
    assert_array_equal(
        bounds, np.array([first_band, first_band, second_band]) * NM
    )


def test_profile_gas_optical_depth_integrates_each_species_number_density():
    """Two unequal layers have exact linear species integrals in molecules/m²."""
    temperature = np.array([260.0, 275.0, 300.0])
    total_number = np.array([1.8, 2.0, 2.4]) * 1e25
    absorber_number = np.array([[2.0, 1.0], [3.0, 4.0], [7.0, 8.0]]) * 1e21
    cross_section = np.array([[[2, 1], [1, 0]], [[3, 2], [0, 4]]]) * 1e-24
    depth = solar.profile_gas_optical_depth(
        [200.0, 150.0, 0.0],
        BOLTZMANN_CONSTANT * temperature * total_number,
        temperature,
        absorber_number / total_number[:, None],
        cross_section,
    )
    assert_allclose(depth, [[0.375, 0.125], [4.05, 3.6]], rtol=RTOL, atol=0)


def test_dot_retains_signed_horizontal_projection():
    """Coplanar and orthogonal azimuths give exact direction dot products."""
    incidence = np.array([[0.6], [0.8]])
    azimuth = [0.0, np.pi / 2, np.pi]
    assert_allclose(
        _dot(incidence, 0.8, azimuth),
        [[0.96, 0.48, 0.0], [1.0, 0.64, 0.28]],
        rtol=RTOL,
        atol=2e-15,
    )


def test_land_kernels_match_ross_li_in_two_closed_form_geometries():
    """Check coincident oblique rays and finite overlap at vertical incidence.

    Lucht et al. (2000) give the RossThick and LiSparseReciprocal kernels.
    https://doi.org/10.1109/36.841980
    """
    # At equal 60 degree zenith angles in the same direction, xi and the
    # projected shadow separation vanish.
    actual = _land_kernels(np.array([0.5, 1.0]), np.array([0.5, 0.8]), 0.0)
    # For vertical incidence and a 3-4-5 direction, the normalized shadow
    # separation in the overlap segment is 2/3.
    angle = np.arctan2(3.0, 4.0)
    segment = np.arccos(2 / 3) - 2 * np.sqrt(5) / 9
    expected_vol = ((np.pi / 2 - angle) * 0.8 + 0.6) / 1.8 - np.pi / 4
    expected_geo = 2.25 * segment / np.pi - 1.125
    assert_allclose(
        actual,
        [[np.pi / 4, expected_vol], [2.0, expected_geo]],
        rtol=RTOL,
        atol=0,
    )


def test_shadow_matches_projected_gaussian_tail():
    """Integrate the excess projected area of the normalized slope tail.

    Heitz (2014), equation 69, gives the isotropic Beckmann result.
    https://jcgt.org/published/0003/02/03/

    Smith (1967) derives the Gaussian rough-surface shadowing model.
    https://doi.org/10.1109/TAP.1967.1138991
    """
    cosine = np.array([0.05, 0.2, 0.4])
    variance = 0.05
    expected = []
    for zenith in np.arccos(cosine):
        threshold = 1 / (np.tan(zenith) * np.sqrt(variance))
        tail, _ = quad(
            lambda slope, limit: (slope / limit - 1)
            * np.exp(-(slope**2))
            / np.sqrt(np.pi),
            threshold,
            np.inf,
            args=(threshold,),
            epsabs=1e-15,
            epsrel=2e-13,
        )
        expected.append(tail)
    assert_allclose(_shadow(cosine, variance), expected, rtol=RTOL, atol=0)


def test_ocean_surface_glint_peak_scales_with_total_slope_variance():
    """At nadir the flat-facet density is inversely proportional to variance.

    Cox and Munk (1954) give the wind-dependent clean-water mean-square
    slopes used to compute the reference ratio.
    https://doi.org/10.1364/JOSA.44.000838
    """
    wavelength = np.array([425.0, 700.0]) * NM
    index = [1.35, 1.32]
    low = ocean_surface(wavelength, wind_speed=3.0, refractive_index=index)
    high = ocean_surface(wavelength, wind_speed=12.0, refractive_index=index)
    # Cox-Munk clean-water mean-square slopes for 3 and 12 m/s.
    expected_ratio = 0.06444 / 0.01836
    assert_allclose(
        low.brdf(1.0, 1.0, np.pi) / high.brdf(1.0, 1.0, np.pi),
        [expected_ratio, expected_ratio],
        rtol=RTOL,
        atol=0,
    )


@pytest.fixture
def flux():
    """Provide separate spectral irradiances and a directional radiance."""
    return ShortwaveFlux(
        wavelength_m=np.array([450.0, 520.0, 660.0]) * NM,
        interface_height_m=np.array([600.0, 0.0]),
        direct_down=np.array([[10.0, 20.0, 30.0], [8.0, 16.0, 24.0]]) * 1e9,
        diffuse_down=np.array([[3.0, 4.0, 5.0], [2.0, 3.0, 4.0]]) * 1e9,
        up=np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]) * 1e9,
        radiance=np.array([2.0, 4.0, 9.0]) * 1e8,
        quadrature_weights_m=np.array([40.0, 10.0, 70.0]) * NM,
        sources=("reference",),
        view=(40.0, 60.0),
    )


def test_flux_difference_keeps_signed_physical_components(flux):
    """A radiative perturbation can dim the beam while brightening diffuse flux."""
    direct = np.array([[0.0, 0.0, 0.0], [-1.0, -2.0, -3.0]]) * 1e9
    diffuse = np.array([[0.0, 0.0, 0.0], [0.25, 0.5, 0.75]]) * 1e9
    upward = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]) * 1e9
    radiance = np.array([0.6, -0.8, 1.0]) * 1e8
    case = replace(
        flux,
        direct_down=flux.direct_down + direct,
        diffuse_down=flux.diffuse_down + diffuse,
        up=flux.up + upward,
        radiance=flux.radiance + radiance,
    )
    difference = case.difference(flux)
    assert_allclose(difference.direct_down, direct, rtol=RTOL, atol=0)
    assert_allclose(difference.diffuse_down, diffuse, rtol=RTOL, atol=0)
    assert_allclose(difference.up, upward, rtol=RTOL, atol=0)
    assert_allclose(difference.radiance, radiance, rtol=RTOL, atol=0)
    assert_allclose(difference.absorption, [[0.55e9, 1.1e9, 1.65e9]], rtol=RTOL)


def test_sensor_band_radiance_weights_both_response_and_node_width(flux):
    """Nonuniform spectral nodes give a response-weighted radiance density."""
    response = np.array([0.5, 1.0, 0.75])
    # Width times response gives 20, 10 and 52.5 nm of effective weight.
    expected = (20 * 2 + 10 * 4 + 52.5 * 9) * 1e8 / (20 + 10 + 52.5)
    assert_allclose(sensor_band_radiance(flux, response), expected, rtol=RTOL)
    assert_allclose(
        sensor_band_radiance(flux, 3 * response), expected, rtol=RTOL
    )
