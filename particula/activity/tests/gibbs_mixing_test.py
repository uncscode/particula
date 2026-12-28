"""Gibbs mixing test."""

import unittest

import numpy as np
from particula.activity.bat_coefficients import (
    G19_FIT_HIGH,
    G19_FIT_LOW,
    G19_FIT_MID,
)
from particula.activity.gibbs_mixing import (
    get_bat_excess_gibbs_energy_and_derivative,
    get_blended_bat_excess_gibbs_energy_and_derivative,
)


# pylint: disable=too-many-instance-attributes
class TestGibbsMixing(unittest.TestCase):
    """Tests for Gibbs mixing functions."""

    def setUp(self) -> None:
        """Set up test variables."""
        self.molar_mass_ratio = 18.016 / 250
        self.organic_mole_fraction = np.linspace(0.1, 1, 10)
        self.oxygen2carbon = 0.3
        self.density = 2500
        self.molar_mass_ratio_array = np.array([18.016 / 250, 18.016 / 200])
        self.organic_mole_fraction_array = np.array([0.1, 0.2])
        self.oxygen2carbon_array = np.array([0.3, 0.4])
        self.density_array = np.array([2500.0, 2600.0])

    def test_gibbs_of_mixing(self) -> None:
        """Test for get_bat_excess_gibbs_energy_and_derivative function."""
        for fit_dict in [G19_FIT_LOW, G19_FIT_MID, G19_FIT_HIGH]:
            gibbs_mix, derivative_gibbs = (
                get_bat_excess_gibbs_energy_and_derivative(
                    molar_mass_ratio=self.molar_mass_ratio,
                    organic_mole_fraction=self.organic_mole_fraction,
                    oxygen2carbon=self.oxygen2carbon,
                    density=self.density,
                    fit_dict=fit_dict,
                )
            )
            self.assertTrue(np.all(gibbs_mix >= 0))
            self.assertTrue(np.all(derivative_gibbs**2 >= 0))

        gibbs_mix, derivative_gibbs = (
            get_bat_excess_gibbs_energy_and_derivative(
                molar_mass_ratio=self.molar_mass_ratio_array,
                organic_mole_fraction=self.organic_mole_fraction_array,
                oxygen2carbon=self.oxygen2carbon_array,
                density=self.density_array,
                fit_dict=G19_FIT_LOW,
            )
        )
        self.assertTrue(np.all(gibbs_mix >= 0))
        self.assertTrue(np.all(derivative_gibbs**2 >= 0))

        # shape check for array inputs
        self.assertEqual(
            np.shape(gibbs_mix), np.shape(self.organic_mole_fraction_array)
        )
        # derivative can be negative; ensure finite values
        assert np.all(np.isfinite(derivative_gibbs))

    def test_gibbs_mix_weight(self) -> None:
        """Test for get_blended_bat_excess_gibbs_energy_and_derivative function."""
        gibbs_mix, derivative_gibbs = (
            get_blended_bat_excess_gibbs_energy_and_derivative(
                molar_mass_ratio=self.molar_mass_ratio,
                organic_mole_fraction=self.organic_mole_fraction,
                oxygen2carbon=self.oxygen2carbon,
                density=self.density,
            )
        )
        self.assertTrue(np.all(gibbs_mix >= 0))
        self.assertTrue(np.all(derivative_gibbs**2 >= 0))

        gibbs_mix, derivative_gibbs = (
            get_blended_bat_excess_gibbs_energy_and_derivative(
                molar_mass_ratio=self.molar_mass_ratio,
                organic_mole_fraction=self.organic_mole_fraction,
                oxygen2carbon=self.oxygen2carbon,
                density=self.density,
                functional_group="alcohol",
            )
        )
        self.assertTrue(np.all(gibbs_mix >= 0))
        self.assertTrue(np.all(derivative_gibbs**2 >= 0))

        gibbs_mix, derivative_gibbs = (
            get_blended_bat_excess_gibbs_energy_and_derivative(
                molar_mass_ratio=self.molar_mass_ratio_array,
                organic_mole_fraction=self.organic_mole_fraction_array,
                oxygen2carbon=self.oxygen2carbon_array,
                density=self.density_array,
            )
        )
        self.assertTrue(np.all(gibbs_mix >= 0))
        self.assertTrue(np.all(derivative_gibbs**2 >= 0))

        self.assertEqual(
            np.shape(gibbs_mix), np.shape(self.organic_mole_fraction_array)
        )
        self.assertEqual(
            np.shape(derivative_gibbs),
            np.shape(self.organic_mole_fraction_array),
        )


def test_gibbs_derivative_with_pure_water_in_a_vector_of_mixtures():
    """Each descriptor set retains its own derivative on a mixed batch."""
    x = np.array([0.0, 0.25, 1.0])
    density = np.array([1100.0, 1200.0, 1300.0])
    _, derivative = get_bat_excess_gibbs_energy_and_derivative(
        0.09, x, 0.5, density, G19_FIT_MID
    )
    for i, fraction in enumerate(x):
        _, expected = get_bat_excess_gibbs_energy_and_derivative(
            0.09, fraction, 0.5, density[i], G19_FIT_MID
        )
        np.testing.assert_allclose(derivative[i], expected, rtol=1e-14)
