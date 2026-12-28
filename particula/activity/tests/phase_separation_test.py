"""test for phase_separation.py."""

import numpy as np
import pytest
from particula.activity.phase_separation import (
    get_activity_phase_separation_indices,
    get_bat_alpha_phase_fraction,
    get_binary_phase_separation,
    get_organic_water_miscibility_threshold,
)


def test_organic_water_single_phase():
    """Test for get_organic_water_miscibility_threshold function."""
    # Test with positive values
    assert np.all(get_organic_water_miscibility_threshold([1, 2, 3]) >= 0)

    # Test with large values
    assert np.all(
        get_organic_water_miscibility_threshold([1000, 2000, 3000]) >= 0
    )


@pytest.mark.parametrize(
    "activity",
    [
        0.25,
        np.array(0.25),
        np.array([]),
        np.array([0.25]),
        np.array([0.25, 0.5]),
        np.array([0.25, 0.5, 0.25]),
        np.ones((2, 2)),
    ],
)
def test_insufficient_activity_curve(activity):
    """Reject undersampled or non-vector data before reporting any flags."""
    with pytest.raises(ValueError, match="one-dimensional.*at least 4"):
        get_activity_phase_separation_indices(activity)
    with pytest.raises(ValueError, match="one-dimensional.*at least 4"):
        get_binary_phase_separation(activity, 1 - activity)


def test_unpaired_activity_curves():
    """Organic indices must refer to the same samples as water indices."""
    water = np.array([0.1, 0.5, 0.4, 0.8])
    with pytest.raises(ValueError, match="at least 4"):
        get_binary_phase_separation(water, 0.5)
    with pytest.raises(ValueError, match="same length"):
        get_binary_phase_separation(water, np.linspace(0, 1, 5))


@pytest.mark.parametrize(
    ("water", "flag", "bounds", "binary_indices"),
    [
        (np.array([0.1, 0.3, 0.5, 0.8]), 0, (3, 3), (2, 2, 2)),
        (np.array([0.1, 0.4, 0.4, 0.8]), 1, (0, 1), (0, 1, 3)),
        (np.array([0.1, 0.5, 0.4, 0.8]), 1, (0, 1), (0, 1, 3)),
        (np.array([0.1, 0.8, 0.4, 0.6]), 1, (0, 1), (0, 1, 0)),
        (np.array([0.8, 0.4, 0.5, 0.1]), 1, (0, 1), (1, 0, 1)),
    ],
)
def test_four_sample_curves(water, flag, bounds, binary_indices):
    """Check the minimum grid with and without changes in slope sign."""
    assert get_activity_phase_separation_indices(water) == {
        "phase_sep_activity": 0,
        "phase_sep_curve": flag,
        "index_phase_sep_starts": bounds[0],
        "index_phase_sep_end": bounds[1],
    }
    result = get_binary_phase_separation(water, 1 - water)
    assert result["phase_sep_check"] == flag
    for key, expected in zip(
        ("lower_seperation", "upper_seperation", "matching_upper_seperation"),
        binary_indices,
        strict=True,
    ):
        index = result[f"{key}_index"]
        assert index == expected
        assert result[key] == water[index]


def test_find_phase_sep_index():
    """Test for get_activity_phase_separation_indices function."""
    # Test with positive values
    activity = [0.2, 0.3, 0.4, 0.35, 0.5, 0.6, 0.9]
    sep_dic = get_activity_phase_separation_indices(activity_data=activity)

    assert sep_dic == {
        "phase_sep_activity": 0,
        "phase_sep_curve": 1,
        "index_phase_sep_starts": 1,
        "index_phase_sep_end": 2,
    }

    # Test with values above 1
    activity = [0.2, 0.3, 0.4, 1, 1.2, 1.3, 1.2, 1.1, 1.0]
    sep_dic = get_activity_phase_separation_indices(activity_data=activity)
    assert sep_dic == {
        "phase_sep_activity": 1,
        "phase_sep_curve": 1,
        "index_phase_sep_starts": 4,
        "index_phase_sep_end": 8,
    }


def test_find_phase_separation():
    """Test for get_binary_phase_separation function."""
    # Test with positive values

    activity_water = np.array([0.2, 0.3, 0.4, 0.35, 0.5, 0.6, 0.9])
    activity_org = np.array([0.8, 0.7, 0.6, 0.65, 0.5, 0.4, 0.1])
    sep_dic = get_binary_phase_separation(
        activity_water=activity_water, activity_org=activity_org
    )

    assert sep_dic == {
        "phase_sep_check": 1,
        "lower_seperation_index": 1,
        "upper_seperation_index": 2,
        "matching_upper_seperation_index": 4,
        "lower_seperation": 0.3,
        "upper_seperation": 0.4,
        "matching_upper_seperation": 0.5,
    }


def test_q_alpha():
    """Test for get_bat_alpha_phase_fraction function."""
    # Test with positive values
    assert np.all(
        get_bat_alpha_phase_fraction(
            separation_activity=0.5,
            activities=np.array([0.2, 0.3, 0.4, 0.35, 0.5, 0.6, 0.9]),
        )
        >= 0
    )
