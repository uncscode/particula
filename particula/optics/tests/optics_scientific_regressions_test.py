"""Analytical limits for particle, population and column optics."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.testing import assert_allclose, assert_array_equal
from particula.optics.column import SpectralColumn, get_column_optics
from particula.optics.humidity import hydrate_index
from particula.optics.mie import get_mie_coefficients
from particula.optics.polarization import apply_mueller_matrix, rotate_stokes
from particula.optics.population import PopulationOptics
from particula.optics.radiative_transfer import ShortwaveFlux
from particula.optics.solar import molecular_column
from particula.optics.surface import ocean_surface

WAVELENGTHS = np.array([500e-9, 1000e-9])


def test_lossless_mie_conserves_energy_in_each_multipole():
    """For a lossless sphere each electric and magnetic mode is unitary."""
    coefficients = get_mie_coefficients([1.33, 1.55, 0.85], [0.7, 3.0, 8.0])
    # For either coefficient c, the partial-wave scattering eigenvalue is
    # 1 - 2c. Its modulus is one in a real, nonabsorbing medium and particle.
    # Absolute tolerance allows a few double-precision rounding steps at 1.
    for multipoles in (coefficients.electric, coefficients.magnetic):
        assert_allclose(abs(1 - 2 * multipoles), 1.0, rtol=0, atol=3e-15)


def test_stokes_rotation_has_signed_double_angle():
    """A positive 45-degree rotation sends positive Q to negative U."""
    # A partially polarized beam with a circular component, in the same
    # arbitrary irradiance units for all four Stokes parameters.
    result = rotate_stokes([5.0, 3.0, 0.0, 2.0], [np.pi / 4, -np.pi / 4])
    assert_allclose(
        result,
        [[5.0, 0.0, -3.0, 2.0], [5.0, 0.0, 3.0, 2.0]],
        rtol=0,
        atol=3e-15,
    )


def test_mueller_polarizer_uses_distinct_incident_and_exit_frames():
    """An ideal analyzer transmits aligned light and blocks crossed light."""
    polarizer = np.zeros((4, 4))
    polarizer[:2, :2] = 0.5
    beams = [[2.0, 0.0, 2.0, 0.0], [3.0, 0.0, -3.0, 0.0]]
    result = apply_mueller_matrix(
        polarizer, beams, input_rotation=np.pi / 4, output_rotation=-np.pi / 8
    )
    # The first field exits at +22.5 degrees to the reported frame, so its
    # Q and U each carry 2/sqrt(2). The second field is extinguished.
    expected = [[2.0, np.sqrt(2), np.sqrt(2), 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert_allclose(result, expected, rtol=0, atol=3e-15)


def test_hydrated_index_conserves_complex_volume_refractivity():
    """Volume-additive refractivity dilutes the absorbing dry material."""
    dry, water = 1.60 + 0.04j, 1.33
    wet = hydrate_index(dry, water, [0.5, 4.0])
    # For the Lorentz–Lorenz effective medium, normalized polarizability is
    # (epsilon - 1)/(epsilon + 2) = 1 - 3/(epsilon + 2), with epsilon = n².
    # Half and four dry volumes of water leave dry fractions 2/3 and 1/5.
    water_refractivity = 1 - 3 / (water**2 + 2)
    dry_contrast = (1 - 3 / (dry**2 + 2)) - water_refractivity
    actual_contrast = 1 - 3 / (wet**2 + 2) - water_refractivity
    expected_contrast = np.array([2 / 3, 1 / 5]) * dry_contrast
    # Separate comparisons keep the smaller absorbing component visible.
    assert_allclose(actual_contrast.real, expected_contrast.real, rtol=3e-13)
    assert_allclose(actual_contrast.imag, expected_contrast.imag, rtol=3e-13)


def test_slant_column_attenuates_along_layer_axis():
    """A 60-degree beam traverses twice each vertical layer thickness."""
    extinction = 1e-4 * np.array([[1, 4, 7], [1, 2, 3]])  # m⁻¹
    slant_path = [[200.0], [600.0]]  # m, from 100 m and 300 m thick layers
    column = get_column_optics(extinction, slant_path, layer_axis=0)
    assert_allclose(
        column.layer_optical_depth,
        [[0.02, 0.08, 0.14], [0.06, 0.12, 0.18]],
        rtol=2e-15,
    )
    assert_allclose(column.optical_depth, [0.08, 0.20, 0.32], rtol=2e-15)
    assert_allclose(
        column.transmission, np.exp([-0.08, -0.20, -0.32]), rtol=2e-15
    )


def test_population_column_uses_box_mapping_and_hg_moments():
    """A remapped box supplies the extinction and phase for its layer."""
    extinction = 1e-3 * np.array([[1, 2], [3, 4]])
    albedo = np.array([[0.3, 0.4], [0.5, 0.6]])
    asymmetry = np.array([[0.5, 0.25], [-0.5, 0.0]])
    scattering = extinction * albedo
    population = PopulationOptics(
        extinction=extinction,
        scattering=scattering,
        absorption=extinction - scattering,
        backscatter=np.zeros_like(extinction),
        radiation_pressure=extinction - asymmetry * scattering,
        single_scattering_albedo=albedo,
        asymmetry=asymmetry,
        extinction_valid=extinction > 0,
        scattering_valid=scattering > 0,
    )
    column = SpectralColumn.from_population(
        WAVELENGTHS,
        [400.0, 100.0, 0.0],
        population,
        box_indices=[1, 0],
        hg_order=3,
    )
    assert_allclose(column.optical_depth, [[0.9, 1.2], [0.1, 0.2]], rtol=2e-15)
    assert_array_equal(
        column.single_scattering_albedo, [[0.5, 0.6], [0.3, 0.4]]
    )
    # HG gives g, g² and g³ for the first three moments. Backward scattering
    # retains the sign of g at odd orders.
    assert_array_equal(
        column.phase_moments,
        [
            [[1.0, -0.5, 0.25, -0.125], [1.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.5, 0.25, 0.125], [1.0, 0.25, 0.0625, 0.015625]],
        ],
    )


def test_column_mixture_conserves_scattering_optical_depth_and_moments():
    """Independent constituents mix phase moments by scattering depth."""
    height = [800.0, 0.0]
    aerosol = SpectralColumn(
        WAVELENGTHS,
        height,
        [[0.4, 0.8]],
        [[0.5, 0.25]],
        [[[1.0, 0.6, 0.36], [1.0, -0.3, 0.09]]],
    )
    other = SpectralColumn(
        WAVELENGTHS,
        height,
        [[0.6, 0.2]],
        [[0.1, 1.0]],
        [[[1.0, 0.1], [1.0, 0.5]]],
    )
    mixed = aerosol.plus(other)
    assert_allclose(mixed.optical_depth, [[1.0, 1.0]], rtol=2e-15)
    assert_allclose(mixed.single_scattering_albedo, [[0.26, 0.40]], rtol=2e-15)
    # Compare unnormalized scattering moments. The shorter expansion has
    # no P2 contribution, but still contributes to the scattering depth.
    scattering_depth = mixed.optical_depth * mixed.single_scattering_albedo
    assert_allclose(
        scattering_depth[..., None] * mixed.phase_moments,
        [[[0.26, 0.126, 0.072], [0.40, 0.04, 0.018]]],
        rtol=2e-15,
    )


def test_column_scaling_preserves_intensive_optics():
    """Tripling the abundance triples scattering and absorption depths."""
    original = SpectralColumn(
        WAVELENGTHS,
        [1000.0, 0.0],
        [[0.1, 0.5]],
        [[0.2, 0.8]],
        [[[1.0, -0.3], [1.0, 0.6]]],
    )
    scaled = original.scaled(3.0)
    omega, depth = scaled.single_scattering_albedo, scaled.optical_depth
    assert_allclose(omega * depth, [[0.06, 1.2]], rtol=2e-15)
    assert_allclose((1 - omega) * depth, [[0.24, 0.3]], rtol=2e-15)
    assert_array_equal(scaled.phase_moments, original.phase_moments)
    assert_array_equal(original.optical_depth, [[0.1, 0.5]])


def test_molecular_column_uses_pressure_mass_and_rayleigh_phase():
    """Hydrostatic layer mass sets molecular scattering at each wavelength."""
    gas = np.array([[0.007, 0.06], [0.1, 0.0]])
    column = molecular_column(
        WAVELENGTHS, [18000.0, 3000.0, 0.0], [0.0, 25331.25, 101325.0], gas
    )
    # Sea-level depths at 0.5 and 1 µm, evaluated from Hansen & Travis
    # (1974), Eq. 2.30, and rounded to eight significant digits. The layers
    # carry 1/4 and 3/4 of the atmospheric mass, despite their thicknesses.
    sea_level = np.array([0.14358628, 0.0086669437])
    expected_scattering = np.array([[0.25], [0.75]]) * sea_level
    assert_allclose(column.optical_depth, expected_scattering + gas, rtol=1e-7)
    assert_allclose(
        column.optical_depth * column.single_scattering_albedo,
        expected_scattering,
        rtol=1e-7,
    )
    # Project the normalized scalar Rayleigh phase function (3/4)(1 + μ²)
    # onto P0, P1 and P2. Three Gauss nodes integrate these polynomials exactly.
    mu, weights = leggauss(3)
    phase = 0.75 * (1 + mu**2)
    legendre = np.stack([np.ones_like(mu), mu, (3 * mu**2 - 1) / 2])
    moments = 0.5 * (legendre @ (weights * phase))
    assert_allclose(
        column.phase_moments,
        np.broadcast_to(moments, (2, 2, 3)),
        rtol=0,
        atol=2e-15,
    )


def test_ocean_brdf_matches_normal_incidence_fresnel_limit():
    """At the zenith the facet is flat and both Fresnel powers coincide."""
    index = np.array([1.34, 1.37])
    surface = ocean_surface(WAVELENGTHS, wind_speed=4.0, refractive_index=index)
    fresnel_power = ((index - 1) / (index + 1)) ** 2
    # At normal incidence the Gaussian slope PDF samples its peak, masking
    # is unity, and the half-vector Jacobian is 1/4. The prescribed Cox–Munk
    # total mean square slope at 4 m/s is 0.02348.
    expected = fresnel_power / (4 * np.pi * 0.02348)
    assert_allclose(surface.brdf(1.0, 1.0, 0.0), expected, rtol=5e-15)


def test_shortwave_absorption_closes_atmosphere_and_surface_budget():
    """Layer heating is the convergence of total net flux at each interface."""
    # Prescribed direct, diffuse and upward irradiance densities [W m⁻² m⁻¹].
    # The last interface exchanges energy with the surface.
    scale = 1e8
    flux = ShortwaveFlux(
        wavelength_m=WAVELENGTHS,
        interface_height_m=np.array([1800.0, 900.0, 0.0]),
        direct_down=scale * np.array([[8, 10], [5, 8], [2, 4]]),
        diffuse_down=scale * np.array([[0, 0], [2, 1], [2, 2]]),
        up=scale * np.array([[2, 1], [2, 2], [1, 2]]),
        radiance=None,
        quadrature_weights_m=None,
        sources=(),
        view=None,
    )
    assert_array_equal(flux.absorption, scale * np.array([[1, 2], [2, 3]]))
    # Atmospheric absorption plus the net flux into the surface equals
    # incoming irradiance minus reflected irradiance at the top.
    assert_array_equal(
        flux.absorption.sum(axis=0) + scale * np.array([3, 4]),
        scale * np.array([6, 9]),
    )
