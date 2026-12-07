"""Independent charged continuum reference for ion attachment."""

import numpy as np
from numpy.testing import assert_allclose
from particula.dynamics.ions.mobility_attachment import (
    get_ion_attachment_coefficient_via_mobility,
)
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
)


def test_coulomb_continuum_attachment_ratio():
    """Opposite contact energies give a Boltzmann ratio of steady fluxes."""
    radius, ion_radius, temperature = 200e-9, 0.25e-9, 285.0
    potential = ELEMENTARY_CHARGE_VALUE**2 / (
        4
        * np.pi
        * ELECTRIC_PERMITTIVITY
        * (radius + ion_radius)
        * BOLTZMANN_CONSTANT
        * temperature
    )
    # Integrating the steady radial diffusion resistance in a 1/r
    # potential gives a flux factor x/(1 - exp(-x)). The ratio for
    # contact energies -x and +x cancels the diffusion prefactor.
    attractive, repulsive = get_ion_attachment_coefficient_via_mobility(
        radius,
        4 * np.pi / 3 * radius**3 * 1000,
        np.array([-2, 2]),
        temperature,
        1e12,
        2e-25,
        1.4e-4,
        1,
        ion_radius,
    )
    # This formal high-pressure limit makes the diffusive Knudsen number
    # below 3e-5. The fitted transition correction is below 0.03%.
    assert_allclose(
        attractive / repulsive, np.exp(2 * potential), rtol=3e-4, atol=0
    )
