"""Published pure-water references for the optional thermodynamic backend."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.util.chemical.chemical_surface_tension import (
    get_chemical_surface_tension,
)
from particula.util.chemical.chemical_vapor_pressure import (
    get_chemical_vapor_pressure,
)


def test_chemical_vapor_pressure_agrees_with_ordinary_water_saturation():
    """Check liquid-water saturation pressure in Pa through the boiling range.

    Wagner and Pruss (1993), equation 1, supplies these rounded pressures.
    https://doi.org/10.1063/1.555926
    """
    pytest.importorskip("thermo")
    temperature = np.array([[293.15, 323.15, 373.15]])
    reference_pa = [[2339.0, 12352.0, 101418.0]]
    # Allow 0.2% for the backend's choice of water correlation and rounding.
    assert_allclose(
        get_chemical_vapor_pressure("water", temperature),
        reference_pa,
        rtol=2e-3,
        atol=0,
    )


def test_chemical_surface_tension_agrees_with_pure_water_interface():
    """Check the liquid–vapor interface tension in N/m on a warm-water grid.

    IAPWS (2014), R1-76, equation 1, uses critical temperature 647.096 K.
    The correlation's prefactor is converted from mN/m to N/m.
    https://iapws.org/technical-guidance/release/Surf-H2O
    """
    pytest.importorskip("thermo")
    temperature = np.array([298.15, 348.15, 373.15])
    reduced = 1 - temperature / 647.096
    reference_n_per_m = 0.2358 * reduced**1.256 * (1 - 0.625 * reduced)
    # A 1% tolerance allows differences among water correlations in thermo.
    assert_allclose(
        get_chemical_surface_tension("water", temperature),
        reference_n_per_m,
        rtol=0.01,
        atol=0,
    )
