"""Equilibrium water and solute volume budgets across κ and activity axes."""

import numpy as np
from numpy.testing import assert_allclose
from particula.particles.properties.convert_kappa_volumes import (
    get_solute_volume_from_kappa,
    get_water_volume_from_kappa,
)


def test_solute_volume_partitions_each_wet_volume_at_its_own_activity():
    """Recover dry volume from a prescribed wet volume in m³.

    Petters and Kreidenweis (2007), equation 2, gives the ratio
    V_water/V_dry = κ a_w/(1 - a_w). Adding one gives V_wet/V_dry.
    Synthetic activities run down rows and κ runs across columns.
    https://doi.org/10.5194/acp-7-1961-2007
    """
    wet = np.array([[5.0, 9.0], [12.0, 4.0], [3.0, 11.0]]) * 1e-21
    kappa = np.array([0.25, 0.50])
    activity = np.array([[0.5], [0.8], [0.0]])
    expected = np.array([[4.0, 6.0], [6.0, 4 / 3], [3.0, 11.0]]) * 1e-21
    assert_allclose(
        get_solute_volume_from_kappa(wet, kappa, activity),
        expected,
        rtol=2e-14,
        atol=0,
    )


def test_water_volume_adds_the_correct_growth_to_each_dry_volume():
    """Recover water volume in m³ on a broadcast grid with a dry row.

    Petters and Kreidenweis (2007), equation 2, gives water/dry ratios
    of (1/4, 1/2) at activity 1/2 and (1, 2) at activity 4/5 for the
    synthetic κ columns. In the dry limit both ratios are zero.
    https://doi.org/10.5194/acp-7-1961-2007
    """
    dry = np.array([[4.0, 6.0], [6.0, 2.0], [3.0, 11.0]]) * 1e-21
    kappa = np.array([0.25, 0.50])
    activity = np.array([[0.5], [0.8], [0.0]])
    expected = np.array([[1.0, 3.0], [6.0, 4.0], [0.0, 0.0]]) * 1e-21
    assert_allclose(
        get_water_volume_from_kappa(dry, kappa, activity),
        expected,
        rtol=2e-14,
        atol=0,
    )
