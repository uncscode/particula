"""Test for water activity calculation."""

import numpy as np
import pytest
from particula.activity.activity_coefficients import (
    get_bat_activity_coefficients,
)
from particula.activity.bat_coefficients import (
    INTERPOLATE_WATER_FIT,
    LOWEST_ORGANIC_MOLE_FRACTION,
)
from particula.activity.water_activity import (
    get_bat_biphasic_water_activity,
    get_bat_phases_at_water_activity,
)


def test_bat_branch_limits_are_inclusive_in_both_sweep_directions():
    """Only branches bracketing the requested activity receive organics."""
    args = (18.015 / 200, 0.25, 1072.0)
    grid = np.linspace(1, LOWEST_ORGANIC_MOLE_FRACTION, INTERPOLATE_WATER_FIT)
    # For this binary the alpha slice starts at sample 491 and the beta
    # slice stops just before 294. Use forward activities for exact endpoints.
    water = np.asarray(
        get_bat_activity_coefficients(args[0], grid, *args[1:])[0]
    )
    low, high = water[491], water[293]
    targets = np.array(
        [
            0,
            0.985,
            np.nextafter(low, 0),
            low,
            0.993,
            high,
            np.nextafter(high, 1),
            0.997,
            1,
        ]
    )
    alpha, beta, q = get_bat_phases_at_water_activity(targets, *args)
    assert beta is not None
    np.testing.assert_array_equal(q[:3], 0)
    np.testing.assert_array_equal(q[6:], 1)
    assert np.all((q[3:6] > 0) & (q[3:6] < 1))
    assert q[3] == pytest.approx(0.99)
    assert q[4] == pytest.approx(0.99729710554)
    for phase, occupied in ((alpha, q > 0), (beta, q < 1)):
        # The largest interpolation residual here is 2.31e-5 on alpha.
        np.testing.assert_allclose(
            phase[0][occupied], targets[occupied], rtol=0, atol=3e-5
        )
    reverse = get_bat_phases_at_water_activity(targets[::-1], *args)
    for values, reversed_values in zip((alpha, beta, q), reverse, strict=True):
        np.testing.assert_array_equal(values[..., ::-1], reversed_values)


def test_bat_resolves_targets_between_selected_interpolation_ranges():
    """The last beta interval brackets the gap from 0.99467 to 0.99814."""
    targets = np.array([0.999, 0.997, 0.996, 0.995, 0.99])
    alpha, beta, q = get_bat_phases_at_water_activity(
        targets, 18.015 / 200, 0.2, 1000.0
    )
    assert beta is not None
    np.testing.assert_array_equal(q, [1, 0, 0, 0, 0])
    np.testing.assert_allclose(alpha[0][0], targets[0], rtol=0, atol=4e-5)
    np.testing.assert_allclose(beta[0][1:4], targets[1:4], rtol=0, atol=1e-9)
    np.testing.assert_allclose(beta[0][-1], targets[-1], rtol=0, atol=3e-5)
    # Check the organic-rich root independently of the allocation.
    np.testing.assert_allclose(
        beta[1][2] / beta[5][2], 0.520364546, rtol=0, atol=1e-9
    )


def test_bat_rejects_inversion_across_an_interior_turn():
    """A later rise past 0.5 is disconnected from the dry increasing tail."""
    # Stress the interpolation logic with a multi-turn curve. The first
    # maximum is near 0.425 and the selected alpha window is near 1.
    with pytest.raises(ValueError, match="Cannot bracket"):
        get_bat_phases_at_water_activity(0.5, 18.015 / 1200, 0.35, 700.0)


def test_steep_beta_boundary_preserves_unordered_targets():
    """Adjacent float64 mole fractions differ by about 3e-8 in activity."""
    targets = np.array([0.1, 0.9, 0.5, 0.1])
    _, beta, q = get_bat_phases_at_water_activity(
        targets, 18.015 / 60, 0.0, 1500.0
    )
    assert beta is not None
    np.testing.assert_array_equal(q, 0)
    np.testing.assert_allclose(beta[0], targets, rtol=0, atol=1e-7)


def test_steep_beta_boundary_uses_closer_adjacent_composition():
    """A rounded midpoint can fail the tolerance while its neighbor passes."""
    _, beta, q = get_bat_phases_at_water_activity(
        0.15, 18.015 / 60, 0.0, 1600.0
    )
    assert beta is not None and q == 0
    np.testing.assert_allclose(beta[0], 0.15, rtol=0, atol=2e-9)


def test_unresolved_beta_boundary_rejects_whole_sweep():
    """Neither adjacent float recovers 0.15 on this extremely steep curve."""
    with pytest.raises(ValueError, match="Cannot resolve"):
        get_bat_phases_at_water_activity(
            np.array([0.0, 0.15, 1.0]), 18.015 / 60, 0.0, 1800.0
        )


@pytest.mark.parametrize("target", [-0.01, 1.01, np.nan])
def test_bat_rejects_invalid_activity_in_a_sweep(target):
    """An invalid target cannot be replaced by a pure endpoint."""
    with pytest.raises(ValueError, match="water_activity"):
        get_bat_phases_at_water_activity(
            np.array([0.8, target]), 18.015 / 200, 0.25, 1072.0
        )


def test_bat_alpha_includes_sampled_minimum_after_separation_index():
    """The candidate alpha slice starts one sample before its minimum."""
    ratio = 18.015 / 200
    grid = np.linspace(1, LOWEST_ORGANIC_MOLE_FRACTION, INTERPOLATE_WATER_FIT)
    water = np.asarray(get_bat_activity_coefficients(ratio, grid, 0.3, 1200)[0])
    assert water[479] < min(water[478], water[480])
    low = water[479]
    alpha, _, q = get_bat_phases_at_water_activity(
        np.array([np.nextafter(low, 0), low]), ratio, 0.3, 1200
    )
    assert q[0] == 0 < q[1]
    np.testing.assert_allclose(alpha[0], low, rtol=0, atol=2e-15)


def test_fixed_water_activity():
    """Test for get_bat_phases_at_water_activity function."""
    molar_mass_ratio = 18.016 / 250
    water_activity_desired = np.linspace(0.1, 0.9999, 1000)
    oxygen2carbon = 0.3
    density = 1500

    result = get_bat_phases_at_water_activity(
        water_activity=water_activity_desired,
        molar_mass_ratio=molar_mass_ratio,
        oxygen2carbon=oxygen2carbon,
        density=density,
    )

    assert isinstance(result, tuple)
    assert len(result) == 3
    alpha, beta, allocation = result
    assert beta is not None
    # Inside the overlap both branches recover the same prescribed humidity
    # at different compositions. Allow interpolation on the 500-point grid.
    overlap = (water_activity_desired > 0.99) & (water_activity_desired < 0.995)
    assert np.all(alpha[2][overlap] > beta[2][overlap])
    # Linear interpolation error scales as max|a_w''| × dx² / 8. A dense
    # mole-fraction scan around the two roots gives curvature below 40
    # (alpha) and 8 (beta) for this mixture.
    for phase, curvature in ((alpha, 40), (beta, 8)):
        np.testing.assert_allclose(
            phase[0][overlap],
            water_activity_desired[overlap],
            rtol=0,
            atol=curvature / (8 * 499**2),
        )
        np.testing.assert_allclose(phase[2] + phase[3], 1, rtol=0, atol=2e-15)
    assert allocation[0] < 0.01 and allocation[-1] > 0.99
    assert np.all(np.diff(allocation) >= 0)


def test_biphasic_water_activity_point():
    """Test for get_bat_biphasic_water_activity function."""
    oxygen2carbon = 0.3
    hydrogen2carbon = 0.3
    molar_mass_ratio = 18 / 250

    # single entry
    activity_point = get_bat_biphasic_water_activity(
        oxygen2carbon=oxygen2carbon,
        hydrogen2carbon=hydrogen2carbon,
        molar_mass_ratio=molar_mass_ratio,
        functional_group=None,
    )
    assert np.all(activity_point >= 0)

    # array entry
    oxygen2carbon_array = np.linspace(0, 0.6, 10)
    hydrogen2carbon_array = np.linspace(0, 0.6, 10)
    molar_mass_ratio_array = 18 / np.linspace(200, 500, 10)
    activity_point = get_bat_biphasic_water_activity(
        oxygen2carbon=oxygen2carbon_array,
        hydrogen2carbon=hydrogen2carbon_array,
        molar_mass_ratio=molar_mass_ratio_array,
        functional_group=None,
    )
    assert np.all(activity_point >= 0)

    # edge cases
    activity_point = get_bat_biphasic_water_activity(
        oxygen2carbon=1.0,
        hydrogen2carbon=1.0,
        molar_mass_ratio=1.0,
        functional_group=None,
    )
    assert np.all(activity_point >= 0)


@pytest.mark.parametrize("oxygen2carbon", [0.25, 0.5])
def test_sweep_order_preserves_each_phase_property(oxygen2carbon):
    """Reversing humidity reverses each quantity along its sample axis."""
    desired = np.array([0.3, 0.6, 0.9])
    args = (0.09008, oxygen2carbon, 1243.49)
    ascending = get_bat_phases_at_water_activity(desired, *args)
    descending = get_bat_phases_at_water_activity(desired[::-1], *args)
    for left, right in zip(ascending, descending, strict=True):
        if left is None:
            assert right is None
        else:
            np.testing.assert_allclose(right, np.asarray(left)[..., ::-1])
    assert ascending.alpha is ascending[0]
    assert (ascending.beta is None) == (oxygen2carbon == 0.5)
    np.testing.assert_array_equal(ascending.q_alpha, ascending[-1])
