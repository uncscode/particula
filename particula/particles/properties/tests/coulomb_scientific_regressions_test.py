"""Analytical checks for the Coulomb collision limits and contact energy."""

import numpy as np
from numpy.testing import assert_allclose
from particula.particles.properties.coulomb_enhancement import (
    get_coulomb_continuum_limit,
    get_coulomb_enhancement_ratio,
    get_coulomb_kinetic_limit,
)
from particula.util.constants import ELECTRIC_PERMITTIVITY
from scipy.constants import elementary_charge, k


def test_coulomb_contact_energy_uses_sign_and_pair_separation():
    """The contact potential is symmetric and vanishes for a neutral partner."""
    radius = np.array([30e-9, 90e-9, 300e-9])
    charge = np.array([-3.0, 5.0, 0.0])
    temperature = 280.0
    result = get_coulomb_enhancement_ratio(radius, charge, temperature)
    energy_scale = elementary_charge**2 / (4 * np.pi * ELECTRIC_PERMITTIVITY)
    thermal_energy = k * temperature
    # At contact the unlike pair is 120 nm apart, with sign opposite to the
    # self pairs of separations 60 and 180 nm. No pair reaches the lower clip.
    signed_pairs_per_metre = 1e9 * np.array(
        [[-9 / 60, 15 / 120, 0.0], [15 / 120, -25 / 180, 0.0], [0.0, 0.0, 0.0]]
    )
    assert_allclose(
        result,
        signed_pairs_per_metre * energy_scale / thermal_energy,
        rtol=2e-14,
        atol=0.0,
    )


def test_coulomb_kinetic_limit_resolves_strong_repulsion():
    """The ballistic barrier gives Boltzmann suppression even far below 1."""
    potential = np.array([-45.0, -12.0, 0.0, 12.0, 45.0])
    expected = [np.exp(-45), np.exp(-12), 1.0, 13.0, 46.0]
    assert_allclose(
        get_coulomb_kinetic_limit(potential), expected, rtol=2e-14, atol=0.0
    )


def test_coulomb_continuum_limit_obeys_attraction_repulsion_identity():
    """Changing the sign of the potential adds a Boltzmann factor to the flux."""
    potential = np.array([0.4, np.log(2), 1.3])
    attraction = get_coulomb_continuum_limit(potential)
    repulsion = get_coulomb_continuum_limit(-potential)
    assert_allclose(
        repulsion / attraction, np.exp(-potential), rtol=2e-14, atol=0.0
    )
    assert_allclose(attraction[1], 2 * np.log(2), rtol=2e-14, atol=0.0)
