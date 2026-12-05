"""Thermodynamic identities and limits for binary organic–water activity."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.activity.activity_coefficients import (
    get_bat_activity_coefficients,
)
from particula.activity.bat_blending import get_bat_blending_weights
from particula.activity.bat_coefficients import (
    G19_FIT_HIGH,
    get_bat_fit_coefficient,
)
from particula.activity.gibbs import get_gibbs_free_energy_of_mixing
from particula.activity.gibbs_mixing import (
    get_bat_excess_gibbs_energy_and_derivative,
    get_blended_bat_excess_gibbs_energy_and_derivative,
)
from particula.activity.phase_separation import (
    get_bat_alpha_phase_fraction,
    get_organic_water_miscibility_threshold,
)
from particula.activity.water_activity import get_bat_phases_at_water_activity


def test_ideal_gibbs_has_pure_endpoints_and_equimolar_minimum():
    """Ideal binary mixing has zero pure-state energy and a -ln(2) minimum."""
    fraction = np.array([0.0, 0.5, 1.0])
    excess = np.array([0.0, 0.125, 0.0])  # normalized by RT
    ideal, real = get_gibbs_free_energy_of_mixing(fraction, excess)
    minimum = -np.log(2)
    assert_allclose(ideal, [0.0, minimum, 0.0], rtol=2e-15, atol=0)
    assert_allclose(real, [0.0, minimum + 0.125, 0.0], rtol=2e-15, atol=0)


def test_bat_coefficients_keep_the_two_descriptor_exponents_separate():
    """Equation (18) gives different exponential responses to O:C and Mw/Mo."""
    # Synthetic fit constants make the two exponentials exact powers of two
    # and three. The paired perturbations isolate each dimensionless axis.
    fit = [2.0, 2 * np.log(2), -1.0, 10 * np.log(3)]
    coefficient = get_bat_fit_coefficient(
        np.array([0.1, 0.1, 0.2]), np.array([0.5, 1.0, 0.5]), fit
    )
    assert_allclose(coefficient, [4 - 3, 8 - 3, 4 - 9], rtol=4e-15, atol=0)


def test_bat_gibbs_derivative_is_with_respect_to_organic_mole_fraction():
    """Differentiate the normalized excess energy on the mole-fraction scale."""
    fraction = np.array([0.13, 0.36, 0.68])
    step = 1e-5

    def evaluate(x):
        return get_bat_excess_gibbs_energy_and_derivative(
            0.09, x, 0.82, 1450.0, G19_FIT_HIGH
        )

    _, analytical = evaluate(fraction)
    low_energy, _ = evaluate(fraction - step)
    high_energy, _ = evaluate(fraction + step)
    # The central difference includes the scaled-volume Jacobian (Eq. 17).
    # Allow O(step²) truncation and float64 cancellation after differencing.
    assert_allclose(
        analytical, (high_energy - low_energy) / (2 * step), rtol=0, atol=2e-8
    )


def test_bat_regime_weights_form_a_normalized_local_blend():
    """Low/mid and mid/high transitions each conserve a unit fit weight."""
    ratios = np.array([0.075, 0.20, 0.15])
    oxygen = np.array([0.05, 0.23, 0.90])
    weights = get_bat_blending_weights(ratios, oxygen)
    assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=2e-15)
    assert_array_equal(
        weights > 0,
        [[True, True, False], [False, True, True], [False, False, True]],
    )
    assert_array_equal(weights[2], [0.0, 0.0, 1.0])


def test_batched_gibbs_uses_the_unblended_high_fit_for_each_high_oc_species():
    """High-O:C species keep their own limiting fit beside a low-O:C species."""
    ratios = np.array([0.10, 0.10, 0.18])
    oxygen = np.array([0.10, 0.90, 1.10])
    fraction = np.array([0.20, 0.40, 0.70])
    density = np.array([1200.0, 1450.0, 1600.0])
    # For the high-O:C samples the high-region equation applies alone.
    expected = get_bat_excess_gibbs_energy_and_derivative(
        ratios[1:], fraction[1:], oxygen[1:], density[1:], G19_FIT_HIGH
    )
    actual = get_blended_bat_excess_gibbs_energy_and_derivative(
        ratios, fraction, oxygen, density
    )
    for value, high_fit in zip(actual, expected, strict=True):
        assert_allclose(np.asarray(value)[1:], high_fit, rtol=3e-15, atol=0)


def test_bat_activity_coefficients_satisfy_gibbs_duhem():
    """Sum the composition-weighted changes of both ln(gamma) at fixed T,p."""
    fraction = np.array([0.13, 0.36, 0.68])
    step = 1e-5  # mole fraction

    def log_gamma(x):
        result = get_bat_activity_coefficients(0.09, x, 0.85, 1300.0)
        return np.log(np.asarray(result[-2:]))

    derivative = (log_gamma(fraction + step) - log_gamma(fraction - step)) / (
        2 * step
    )
    # Eq. (11) vanishes apart from central-difference truncation.
    residual = (1 - fraction) * derivative[0] + fraction * derivative[1]
    assert_allclose(residual, 0.0, rtol=0, atol=2e-8)


def test_miscibility_threshold_has_the_calibrated_anchor_and_direction():
    """The OH miscibility threshold falls as water/organic molar mass rises."""
    crossover = get_organic_water_miscibility_threshold(
        np.array([0.05, 0.12, 0.22])
    )
    # The fitted sigmoid denominator uses a base of exactly two at Mw/Mo=0.12.
    middle = 0.225 + 0.205 / 2**0.843
    assert_allclose(crossover[1], middle, rtol=3e-15, atol=0)
    assert 0.225 < crossover[2] < crossover[1] < crossover[0] < 0.430


def test_phase_allocation_treats_each_miscibility_regime_independently():
    """Use complete miscibility, ordinary transition, and minimum width together."""
    separation = np.array([[0.0], [0.8], [1.0]])
    activity = np.array(
        [[0.1, 0.9, 1.0], [0.6, 0.8, 1.0], [0.999999, 1.0, 1.0]]
    )
    fraction = get_bat_alpha_phase_fraction(separation, activity)
    assert_array_equal(fraction[0], [1.0, 1.0, 1.0])
    # Equations (20)–(21) give odds 1 at the midpoint, 99 at crossover,
    # and 99² one width above. The minimum width is 1e-6.
    assert_allclose(fraction[1], [0.5, 0.99, 9801 / 9802], rtol=0, atol=3e-15)
    # Subtraction near unit activity magnifies float64 rounding by 1/width.
    assert_allclose(fraction[2], [0.5, 0.99, 0.99], rtol=0, atol=1e-9)
    assert_array_equal(
        get_bat_alpha_phase_fraction(np.zeros(2), 0.5), [1.0, 1.0]
    )


def test_fixed_humidity_recovers_the_requested_miscible_water_activity():
    """A hygroscopic binary phase equilibrates with each prescribed humidity."""
    target = np.array([0.18, 0.48, 0.81, 0.96])
    phase, beta, alpha_fraction = get_bat_phases_at_water_activity(
        target, 0.09, 0.85, 1300.0
    )
    assert beta is None
    assert_array_equal(alpha_fraction, [1.0] * 4)
    # Error is O(dx²) for linear inversion on the 500-point mole grid.
    assert_allclose(phase[0], target, rtol=0, atol=8e-6)
    assert np.all(np.diff(phase[2]) > 0)
    assert_allclose(phase[2] + phase[3], 1.0, rtol=0, atol=2e-15)
