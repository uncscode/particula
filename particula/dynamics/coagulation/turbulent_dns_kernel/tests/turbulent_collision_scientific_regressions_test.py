"""Analytical limits for the turbulent collision parameterization."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.testing import assert_allclose
from particula.dynamics.coagulation.turbulent_dns_kernel.g12_radial_distribution_ao2008 import (
    get_g12_radial_distribution_ao2008,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.psi_ao2008 import (
    get_psi_ao2008,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.radial_velocity_module import (
    get_radial_relative_velocity_dz2002,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.turbulent_dns_kernel_ao2008 import (
    get_turbulent_dns_kernel_ao2008,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.velocity_correlation_f2_ao2008 import (
    get_f2_longitudinal_velocity_correlation,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.velocity_correlation_terms_ao2008 import (
    compute_b1,
    compute_b2,
    compute_c2,
    compute_d1,
    compute_d2,
    compute_e2,
)
from scipy.constants import g
from scipy.special import ndtr

_SMALL_SCALE_RATIO = np.array([3e-9, 2e-5])
# The omitted relative term is at most 1.5 times the squared ratio.
_SMALL_SCALE_RTOL = 1e-9
_ROUNDOFF = 3e-14


def _clustering_exponent(stokes, reynolds, gravity_ratio):
    """Evaluate the published fit using Horner's rule (Ayala et al. Eq. 85)."""
    inertial_factor = stokes * (
        5.3406 + stokes * (-4.2942 + stokes * (1.5275 - 0.1988 * stokes))
    )
    gravity_exponent = 0.1886 * np.exp(20.306 / reynolds)
    return inertial_factor / gravity_ratio**gravity_exponent


def test_dodin_elperin_velocity_matches_orientation_averaged_folded_normal():
    """A Gaussian radial fluctuation is shifted by gravity at each angle."""
    response_time = np.array([2e-3, 6e-3, 2e-3])
    dispersion = np.array(
        [[0.012, 0.016, 0.020], [0.016, 0.018, 0.025], [0.020, 0.025, 0.012]]
    )
    # cos(theta) is uniform on the sphere. Symmetry permits integrating [0, 1].
    nodes, weights = leggauss(20)
    vertical_difference = g * np.abs(
        response_time[:, None] - response_time[None, :]
    )
    shift = vertical_difference[..., None] * (nodes + 1) / 2
    standardized_shift = shift / dispersion[..., None]
    folded_mean = np.sqrt(2 / np.pi) * dispersion[..., None] * np.exp(
        -0.5 * standardized_shift**2
    ) + shift * (2 * ndtr(standardized_shift) - 1)
    expected = folded_mean @ (weights / 2)
    result = get_radial_relative_velocity_dz2002(dispersion, response_time)
    assert_allclose(result, expected, rtol=2e-12, atol=0.0)


def test_bidisperse_clustering_is_independent_of_pair_order():
    """Both orders of an unequal-size pair use the larger Stokes number."""
    radii = np.array([13e-6, 26e-6])
    stokes = np.array([0.035, 0.14])
    eta = 0.8e-3
    timescale = 0.06
    velocity_scale = eta / timescale
    reynolds = 72.0
    acceleration_variance = 2.0
    gravity_ratio = g / (velocity_scale / timescale)
    exponent = _clustering_exponent(0.14, reynolds, gravity_ratio)
    # Use the nondimensional r_c²/eta² to evaluate Eqs. 87–90.
    effective_acceleration = (
        acceleration_variance + np.pi * gravity_ratio**2 / 8
    )
    diffusion_ratio = (
        0.105 * 20.115 * np.sqrt(effective_acceleration / reynolds)
    )
    contact_ratio_squared = (39e-6 / eta) ** 2
    expected = (
        (1 + diffusion_ratio) / (contact_ratio_squared + diffusion_ratio)
    ) ** (exponent / 2)
    actual = get_g12_radial_distribution_ao2008(
        radii,
        stokes,
        eta,
        reynolds,
        acceleration_variance,
        velocity_scale,
        timescale,
    )
    assert_allclose(
        actual[[0, 1], [1, 0]], [expected, expected], rtol=_ROUNDOFF, atol=0
    )


def test_monodisperse_turbulent_kernel_matches_contact_flux():
    """At equal settling speeds, only the folded turbulent velocity drives flux."""
    radius = 15e-6
    dispersion = 3e-4
    response_time = 0.003
    timescale = 0.06
    eta = 1e-3
    speed = eta / timescale
    reynolds = 72.0
    stokes = response_time / timescale
    exponent = _clustering_exponent(stokes, reynolds, g * timescale / speed)
    contact = 2 * radius
    # For an equal-Stokes pair, r_c=0. The inward half of the Gaussian velocity
    # flux crosses the 4*pi*R² contact sphere.
    expected = 4 * np.pi * contact**2 * dispersion / np.sqrt(2 * np.pi)
    expected *= (eta / contact) ** exponent
    actual = get_turbulent_dns_kernel_ao2008(
        np.array([radius]),
        dispersion,
        np.array([response_time]),
        np.array([stokes]),
        eta,
        reynolds,
        2.0,
        speed,
        timescale,
    )
    assert_allclose(actual, [[expected]], rtol=_ROUNDOFF, atol=0.0)


def test_psi_approaches_the_integral_of_two_exponential_memories():
    """With negligible drift, independent memories decay at the sum of rates."""
    turbulence_time = 0.12
    response_time = np.array([0.04, 0.08])
    correlation_length = 0.04
    negligible_speed = 1e-8
    # Each velocity correction is O((v/phi)*min(alpha,tau)); allowing 3e-8
    # bounds the omitted terms for both lanes.
    expected = np.array([0.030, 0.048])
    result = get_psi_ao2008(
        turbulence_time, correlation_length, response_time, negligible_speed
    )
    assert_allclose(result, expected, rtol=3e-8, atol=0.0)


def test_longitudinal_correlation_recovers_taylor_microscale_curvature():
    """The isotropic correlation loses R²/(2 lambda²) near contact."""
    integral_length = 0.08
    taylor_length = 0.4 * integral_length
    relative_distance = np.array([2e-4, 4e-4, 8e-4])
    observed = get_f2_longitudinal_velocity_correlation(
        relative_distance * taylor_length, taylor_length, integral_length
    )
    # At these separations the dimensionless cubic correction to the loss
    # is at most 7e-4 relative to its quadratic term.
    curvature = 2 * (1 - observed) / relative_distance**2
    assert_allclose(curvature, np.ones(3), rtol=8e-4, atol=0.0)


def test_temporal_long_mode_weight_normalizes_zero_lag():
    """With zero initial slope, the time correlation normalizes to one."""
    long_fraction = np.array([0.75, 0.85])
    short_fraction = 1 - long_fraction
    z = np.sqrt(2 * long_fraction * short_fraction)
    long_weight = compute_b1(z)
    # The zero-slope short weight is the long weight times c2/c1.
    at_zero = long_weight * (1 - short_fraction / long_fraction)
    assert_allclose(at_zero, np.ones(2), rtol=_ROUNDOFF, atol=0.0)


def test_temporal_short_mode_weight_has_quadratic_small_ratio_limit():
    """A small nonzero Lagrangian Taylor scale gives a positive fast weight."""
    result = compute_b2(_SMALL_SCALE_RATIO)
    assert_allclose(
        result, 0.5 * _SMALL_SCALE_RATIO**2, rtol=_SMALL_SCALE_RTOL, atol=0.0
    )


def test_temporal_short_memory_scales_with_taylor_time_squared():
    """The short time is asymptotically tau_T squared divided by 2 T_L."""
    integral_time = np.array([0.7, 1.2])
    taylor_time = _SMALL_SCALE_RATIO * integral_time
    result = compute_c2(_SMALL_SCALE_RATIO, integral_time)
    assert_allclose(
        result,
        taylor_time**2 / (2 * integral_time),
        rtol=_SMALL_SCALE_RTOL,
        atol=0.0,
    )


def test_spatial_long_mode_weight_preserves_the_integral_length():
    """The signed integral of the two spatial exponential modes equals L_e."""
    integral_length = 0.12
    long_fraction = np.array([0.75, 0.90])
    short_fraction = 1 - long_fraction
    beta = np.sqrt(2 * long_fraction * short_fraction)
    long_weight = compute_d1(beta)
    attained_integral = integral_length * (
        long_weight * long_fraction - (long_weight - 1) * short_fraction
    )
    assert_allclose(
        attained_integral, np.full(2, integral_length), rtol=_ROUNDOFF, atol=0
    )


def test_spatial_short_mode_weight_has_quadratic_small_ratio_limit():
    """A small nonzero spatial Taylor scale gives a positive fast weight."""
    result = compute_d2(_SMALL_SCALE_RATIO)
    assert_allclose(
        result, 0.5 * _SMALL_SCALE_RATIO**2, rtol=_SMALL_SCALE_RTOL, atol=0.0
    )


def test_spatial_short_length_scales_with_taylor_length_squared():
    """The fast spatial length approaches lambda squared divided by L_e."""
    integral_length = np.array([0.08, 0.15])
    taylor_length = _SMALL_SCALE_RATIO * integral_length / np.sqrt(2)
    result = compute_e2(_SMALL_SCALE_RATIO, integral_length)
    assert_allclose(
        result,
        taylor_length**2 / integral_length,
        rtol=_SMALL_SCALE_RTOL,
        atol=0.0,
    )
