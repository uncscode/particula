"""Tests verifying activity package exports and get_bat_alpha_phase_fraction helpers.

This suite makes sure the activity package exposes the intended public
APIs, that convenience imports resolve correctly, and that the get_bat_alpha_phase_fraction
helper behaves over the minimum allowed spread.
"""

from importlib import reload

import numpy as np
import particula.activity as activity


def test_activity_module_exports_present_and_non_none():
    """Ensure each export listed in __all__ exists and is not None.

    Reloading the activity package refreshes module attributes to catch
    dynamic exports that might be added or modified during import-time
    side effects.

    Raises:
        AssertionError: If an export is missing or resolves to None.
    """
    reload(activity)
    for name in activity.__all__:
        assert hasattr(activity, name), f"Missing export: {name}"
        assert getattr(activity, name) is not None, f"Export {name} is None"


def test_activity_convenience_imports():
    """Validate that core helpers import cleanly via particula.activity.

    Downstream consumers should be able to rely on the tops-level activity
    namespace rather than internal module layout.
    """
    from particula.activity import (
        MIN_SPREAD_IN_AW,
        Q_ALPHA_AT_1PHASE_AW,
        get_activity_phase_separation_indices,
        get_bat_activity_coefficients,
        get_bat_alpha_phase_fraction,
        get_bat_blending_weights,
        get_bat_excess_gibbs_energy_and_derivative,
        get_bat_fit_coefficient,
        get_binary_phase_separation,
        get_blended_bat_excess_gibbs_energy_and_derivative,
        get_gibbs_free_energy_of_mixing,
        get_molar_mass_from_ratio,
        get_molar_mass_ratio,
    )

    assert callable(get_bat_activity_coefficients)
    assert callable(get_bat_blending_weights)
    assert callable(get_bat_fit_coefficient)
    assert callable(get_binary_phase_separation)
    assert callable(get_activity_phase_separation_indices)
    assert callable(get_gibbs_free_energy_of_mixing)
    assert callable(get_blended_bat_excess_gibbs_energy_and_derivative)
    assert callable(get_bat_excess_gibbs_energy_and_derivative)
    assert isinstance(MIN_SPREAD_IN_AW, float)
    assert isinstance(Q_ALPHA_AT_1PHASE_AW, float)
    assert callable(get_bat_alpha_phase_fraction)
    assert callable(get_molar_mass_ratio)
    assert callable(get_molar_mass_from_ratio)


def test_q_alpha_min_spread_shape_and_finiteness():
    """Check get_bat_alpha_phase_fraction stays finite and preserves shape near MIN_SPREAD.

    Passing the MIN_SPREAD_IN_AW value ensures the transition width stays above
    the enforced minimum while exercising the logistic curve.

    Raises:
        AssertionError: If the result contains infinities, changes shape, or
            leaves the expected bounds.
    """
    activities = np.linspace(0.5, 1.0, 5)
    separation_activity = np.array(activity.MIN_SPREAD_IN_AW, dtype=np.float64)
    result = activity.get_bat_alpha_phase_fraction(
        separation_activity, activities
    )
    assert result.shape == activities.shape
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0)
    assert np.all(result <= 1)
