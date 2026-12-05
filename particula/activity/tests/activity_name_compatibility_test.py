"""Verify the old activity names forward with the 0.5.0 removal warning."""

from importlib import import_module

import numpy as np
import particula.activity as activity
import pytest
from numpy.testing import assert_equal

FRACTIONS = np.array([0.1, 0.3, 0.6])
ACTIVITIES = np.array([0.2, 0.3, 0.4, 0.35, 0.5, 0.6, 0.9])
MIXTURE = (0.09, FRACTIONS, 0.5, 1400.0)


@pytest.mark.parametrize(
    ("module_name", "old_name", "new_name", "args", "kwargs"),
    [
        (
            "activity_coefficients",
            "bat_activity_coefficients",
            "get_bat_activity_coefficients",
            MIXTURE,
            {},
        ),
        (
            "bat_blending",
            "bat_blending_weights",
            "get_bat_blending_weights",
            (0.09,),
            {"oxygen2carbon": 0.5},
        ),
        (
            "bat_coefficients",
            "coefficients_c",
            "get_bat_fit_coefficient",
            (0.09, 0.5, activity.G19_FIT_HIGH.a1),
            {},
        ),
        (
            "convert_functional_group",
            "convert_to_oh_equivalent",
            "get_bat_hydroxyl_equivalent_descriptors",
            (0.5, 0.09),
            {"functional_group": "ether"},
        ),
        (
            "gibbs",
            "gibbs_free_energy",
            "get_gibbs_free_energy_of_mixing",
            (FRACTIONS,),
            {"gibbs_mix": np.zeros_like(FRACTIONS)},
        ),
        (
            "gibbs",
            "gibbs_free_engery",
            "get_gibbs_free_energy_of_mixing",
            (FRACTIONS, np.zeros_like(FRACTIONS)),
            {},
        ),
        (
            "gibbs_mixing",
            "gibbs_of_mixing",
            "get_bat_excess_gibbs_energy_and_derivative",
            MIXTURE,
            {"fit_dict": activity.G19_FIT_HIGH},
        ),
        (
            "gibbs_mixing",
            "gibbs_mix_weight",
            "get_blended_bat_excess_gibbs_energy_and_derivative",
            MIXTURE,
            {},
        ),
        (
            "phase_separation",
            "organic_water_single_phase",
            "get_organic_water_miscibility_threshold",
            (np.array([0.09, 0.14]),),
            {},
        ),
        (
            "phase_separation",
            "find_phase_sep_index",
            "get_activity_phase_separation_indices",
            (),
            {"activity_data": ACTIVITIES},
        ),
        (
            "phase_separation",
            "find_phase_separation",
            "get_binary_phase_separation",
            (ACTIVITIES, 1 - ACTIVITIES),
            {},
        ),
        (
            "phase_separation",
            "q_alpha",
            "get_bat_alpha_phase_fraction",
            (0.8, ACTIVITIES),
            {},
        ),
        (
            "ratio",
            "to_molar_mass_ratio",
            "get_molar_mass_ratio",
            (0.18,),
            {"other_molar_mass": 0.018},
        ),
        (
            "ratio",
            "from_molar_mass_ratio",
            "get_molar_mass_from_ratio",
            (0.09,),
            {"other_molar_mass": 0.018},
        ),
        (
            "water_activity",
            "biphasic_water_activity_point",
            "get_bat_biphasic_water_activity",
            (0.5, 1.8, 0.09),
            {},
        ),
        (
            "water_activity",
            "fixed_water_activity",
            "get_bat_phases_at_water_activity",
            (ACTIVITIES, 0.09, 0.5, 1400.0),
            {},
        ),
    ],
)
def test_deprecated_activity_name_warns_and_forwards(
    module_name, old_name, new_name, args, kwargs
):
    """Check both import paths and the user-facing warning on each old call."""
    module = import_module(f"particula.activity.{module_name}")
    old = getattr(module, old_name)
    new = getattr(module, new_name)
    if module_name != "water_activity" and old_name != "gibbs_free_engery":
        assert getattr(activity, old_name) is old
        assert getattr(activity, new_name) is new
        assert {old_name, new_name} <= set(activity.__all__)
    expected = new(*args, **kwargs)
    with pytest.warns(DeprecationWarning) as caught:
        result = old(*args, **kwargs)
    assert len(caught) == 1
    assert str(caught[0].message) == (
        f"{old_name} is deprecated and will be removed in Particula 0.5.0. "
        f"Use {new_name} instead."
    )
    assert caught[0].filename == __file__
    assert_equal(result, expected)


def test_old_phase_fraction_accepts_the_original_keyword():
    """Preserve the old spelling and expose the corrected keyword on the new API."""
    threshold = np.array([[0.0], [0.8]])
    expected = activity.get_bat_alpha_phase_fraction(
        separation_activity=threshold, activities=ACTIVITIES
    )
    with pytest.warns(DeprecationWarning, match="q_alpha is deprecated"):
        actual = activity.q_alpha(
            seperation_activity=threshold, activities=ACTIVITIES
        )
    assert_equal(actual, expected)
