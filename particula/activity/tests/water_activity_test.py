"""Test for water activity calculation."""

import numpy as np
import pytest
from particula.activity.water_activity import (
    get_bat_biphasic_water_activity,
    get_bat_phases_at_water_activity,
)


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
