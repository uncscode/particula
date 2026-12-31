"""Independent vapor pressure, gas concentration, and saturation checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.gas.vapor_pressure_strategies import (
    ArblasterLiquidVaporPressureStrategy,
    ConstantVaporPressureStrategy,
    LiquidClausiusHybridStrategy,
    TableVaporPressureStrategy,
)
from particula.util.constants import GAS_CONSTANT

# All expectations in this module use simple Float64 arithmetic.
RTOL = 2e-13


def test_partial_pressure_resolves_species_and_absolute_temperature():
    """At fixed molar densities, dilute-gas partial pressures scale with T.

    OpenStax Chemistry 2e (2019), sections 9.2–9.3, gives the ideal gas law
    componentwise. The synthetic rows use distinct molar densities.
    https://openstax.org/books/chemistry-2e/pages/9-summary
    """
    strategy = ConstantVaporPressureStrategy(2000.0)
    molar_mass = np.array([0.018, 0.074])
    moles_per_volume = np.array([0.15, 0.42])
    temperature = np.array([240.0, 320.0])
    pressure = strategy.partial_pressure(
        moles_per_volume * molar_mass, molar_mass, temperature[:, None]
    )
    expected = GAS_CONSTANT * np.outer(temperature, moles_per_volume)
    assert_allclose(pressure, expected, rtol=RTOL, atol=0)


def test_concentration_recovers_each_species_mass_per_unit_volume():
    """One mole of each dilute vapor occupies pV = RT at its own pressure.

    OpenStax Chemistry 2e (2019), section 9.2, gives the ideal gas law.
    Each synthetic species' mass per volume is its molar mass divided by V.
    https://openstax.org/books/chemistry-2e/pages/9-summary
    """
    strategy = ConstantVaporPressureStrategy(2000.0)
    pressure = np.array([250.0, 900.0])
    molar_mass = np.array([0.02, 0.09])
    temperature = np.array([250.0, 325.0])
    volume_per_mole = GAS_CONSTANT * temperature[:, None] / pressure
    expected = molar_mass / volume_per_mole
    assert_allclose(
        strategy.concentration(pressure, molar_mass, temperature[:, None]),
        expected,
        rtol=RTOL,
        atol=0,
    )


def test_saturation_ratio_resolves_under_and_supersaturated_species():
    """Use actual partial pressure divided by pure saturation pressure.

    OpenStax Chemistry 2e (2019), section 9.3, gives the component ideal
    gas law. The manufactured partial pressures lie on both sides of
    the supplied saturation pressure for each species.
    https://openstax.org/books/chemistry-2e/pages/9-summary
    """
    saturation_pa = np.array([800.25, 1200.75])
    strategy = ConstantVaporPressureStrategy(saturation_pa)
    partial_pa = np.array([[400.125, 1801.125], [1200.375, 600.375]])
    temperature = np.array([[290], [315]])
    molar_mass = np.array([0.02, 0.05])
    mass_per_volume = (partial_pa / (GAS_CONSTANT * temperature)) * molar_mass
    assert_allclose(
        strategy.saturation_ratio(mass_per_volume, molar_mass, temperature),
        [[0.5, 1.5], [1.5, 0.5]],
        rtol=RTOL,
        atol=0,
    )


def test_saturation_concentration_uses_each_temperature_specific_pressure():
    """Recover saturation mass density independently at two table nodes.

    OpenStax Chemistry 2e (2019), section 9.2, gives the ideal gas law.
    The two saturation pressures are manufactured Pa values.
    https://openstax.org/books/chemistry-2e/pages/9-summary
    """
    temperature = np.array([280.0, 320.0])
    saturation_pa = np.array([700.0, 1700.0])
    molar_mass = np.array([0.02, 0.05])
    strategy = TableVaporPressureStrategy(saturation_pa, temperature)
    molar_volume = GAS_CONSTANT * temperature / saturation_pa
    expected = molar_mass / molar_volume
    assert_allclose(
        strategy.saturation_concentration(molar_mass, temperature),
        expected,
        rtol=RTOL,
        atol=0,
    )


def test_table_vapor_pressure_preserves_nonuniform_intervals_and_endpoints():
    """Use local secants in T and hold the terminal Pa values outside the table."""
    strategy = TableVaporPressureStrategy(
        np.array([1400.0, 200.0, 500.0]),
        np.array([350.0, 290.0, 310.0]),
    )
    result = strategy.pure_vapor_pressure(
        np.array([275.0, 300.0, 330.0, 365.0])
    )
    assert_allclose(result, [200.0, 350.0, 950.0, 1400.0], rtol=RTOL, atol=0)


def test_arblaster_pressure_polynomial_keeps_all_five_terms_and_bar_scale():
    """Evaluate three analytical values of the full log-pressure polynomial.

    Arblaster (2007), equation (i), gives the fit in bar. Convert to Pa.
    The synthetic coefficients give residual exponents of 0, 1/12, and
    -1/2 after taking out the linear-in-temperature prefactor.
    https://doi.org/10.1595/147106707X213830
    """
    strategy = ArblasterLiquidVaporPressureStrategy(
        (np.log(0.001), 1.0, -1000.0, 2e-3, -1e-6)
    )
    expected_pa = 1e5 * np.array([1, 1.5 * np.exp(1 / 12), 2 * np.exp(-0.5)])
    result = strategy.pure_vapor_pressure(np.array([1000.0, 1500.0, 2000.0]))
    assert_allclose(result, expected_pa, rtol=RTOL, atol=0)


@pytest.mark.parametrize("width", [0.01, np.finfo(float).tiny])
def test_liquid_hybrid_narrow_transition_limits(width):
    """Both tails saturate even if the distance in transition widths overflows."""
    law = LiquidClausiusHybridStrategy(
        (-14.5, 0.0, -120.0, 0.0, 0.0), 40000.0, 298.15, 0.1, 300.0, width
    )
    # At ±707 widths the small weight is nonzero, but multiplying it by
    # the corresponding pressure can underflow on either side.
    temperatures = np.array([290.0, 292.93, 300.0, 307.07, 310.0])
    liquid = law.liquid_strategy.pure_vapor_pressure(temperatures)
    clausius = law.clausius_strategy.pure_vapor_pressure(temperatures)
    expected = [*liquid[:2], (liquid[2] + clausius[2]) / 2, *clausius[3:]]
    with np.errstate(all="raise"):
        assert_allclose(
            law.pure_vapor_pressure(temperatures), expected, rtol=RTOL
        )
        assert_allclose(law.pure_vapor_pressure(290.0), liquid[0], rtol=RTOL)
        assert_allclose(law.pure_vapor_pressure(307.07), clausius[3], rtol=RTOL)
        assert np.geterr()["under"] == "raise"


def test_liquid_hybrid_assigns_logistic_pressure_weights_on_both_sides(
    monkeypatch,
):
    """Manufactured flat branches receive weights 1/4, 1/2 and 3/4.

    The two off-center temperatures are one log-odds factor of three away
    from Particula's transition midpoint. The blend uses linear Pa.
    """
    midpoint = 1200.0
    width = 25.0
    temperature = midpoint + width * np.log(3.0) * np.array([-1.0, 0.0, 1.0])
    strategy = LiquidClausiusHybridStrategy(
        coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        latent_heat=25000.0,
        temperature_initial=midpoint,
        pressure_initial=1e5,
        boiling_point=midpoint,
        transition_width=width,
    )
    monkeypatch.setattr(
        strategy.liquid_strategy, "pure_vapor_pressure", lambda _: 3e4
    )
    monkeypatch.setattr(
        strategy.clausius_strategy, "pure_vapor_pressure", lambda _: 13e4
    )
    assert_allclose(
        strategy.pure_vapor_pressure(temperature),
        [55000.0, 80000.0, 105000.0],
        rtol=RTOL,
        atol=0,
    )
