"""Scientific checks for ideal and κ-based particle activities."""

import numpy as np
from numpy.testing import assert_allclose
from particula.particles.properties.activity_module import (
    get_ideal_activity_volume,
    get_kappa_activity,
    get_surface_partial_pressure,
)


def test_volume_ideal_activity_tracks_each_species_partial_volume() -> None:
    """Equal mass does not imply equal volume for unequal densities."""
    density = np.array([1000.0, 2500.0, 5000.0])
    mass_concentration = np.array([[1.0, 5.0, 0.0], [3.0, 0.0, 5.0]]) * 1e-12
    # The partial volumes are [1, 2, 0] and [3, 0, 1] in units of 1e-15.
    expected = np.array([[1 / 3, 2 / 3, 0], [3 / 4, 0, 1 / 4]])
    assert_allclose(
        get_ideal_activity_volume(mass_concentration, density),
        expected,
        rtol=2e-15,
        atol=0,
    )


def test_kappa_activity_adds_solute_hygroscopic_volumes() -> None:
    """Water volume competes with the sum of each dry volume times κ."""
    density = np.array([2000.0, 1000.0, 3000.0])
    mass_concentration = np.array([[2.0, 4.0, 9.0], [6.0, 2.0, 3.0]]) * 1e-15
    activity = get_kappa_activity(
        mass_concentration,
        kappa=np.array([0.2, 0.0, 0.6]),
        density=density,
        molar_mass=np.array([0.098, 0.018, 0.150]),
        water_index=1,
    )
    # Petters and Kreidenweis (2007), Eqs. 2 and 7. Water volumes are 4 and 2,
    # while the κ-weighted sums of dry volumes are 2 and 1.2, all in 1e-18.
    assert_allclose(activity[:, 1], [2 / 3, 5 / 8], rtol=2e-15, atol=0)


def test_surface_partial_pressure_preserves_species_activity_scale() -> None:
    """An absent species gives zero Pa and a nonideal activity can exceed one."""
    pure_pressure = np.array([3200.0, 0.5, 2.0])
    activity = np.array([[0.5, 1.2, 0.0], [1.0, 0.0, 0.25]])
    expected = np.array([[1600.0, 0.6, 0.0], [3200.0, 0.0, 0.5]])
    assert_allclose(
        get_surface_partial_pressure(pure_pressure, activity),
        expected,
        rtol=2e-15,
        atol=0,
    )
