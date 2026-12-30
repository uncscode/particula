"""Scientific regression tests for gas properties in SI units."""

from math import log10
from textwrap import dedent

import numpy as np
import pytest
from particula.gas.properties.concentration_function import (
    get_concentration_from_pressure,
)
from particula.gas.properties.kinematic_viscosity import (
    get_kinematic_viscosity_via_system_state,
)
from particula.gas.properties.mean_free_path import get_molecule_mean_free_path
from particula.gas.properties.pressure_function import (
    get_partial_pressure,
    get_saturation_ratio_from_pressure,
)
from particula.gas.properties.vapor_pressure_module import (
    get_antoine_vapor_pressure,
    get_buck_vapor_pressure,
    get_clausius_clapeyron_vapor_pressure,
)
from particula.util.constants import (
    AVOGADRO_NUMBER,
    BOLTZMANN_CONSTANT,
    GAS_CONSTANT,
)


@pytest.mark.parametrize(
    ("function", "expected", "digits", "unit"),
    [
        # Ideal gas law with R = 8.31446261815324 J/(mol·K).
        (get_concentration_from_pressure, 1.184121069848, 6, "kg/m³"),
        (get_partial_pressure, 102632.09638424573, 1, "Pa"),
    ],
)
def test_ideal_gas_example_output(function, expected, digits, unit):
    """Check each standalone call and its rounded SI output."""
    block = function.__doc__.split("```")[1]
    code = dedent(block.split("\n", 1)[1]).strip()
    setup, call, output = code.splitlines()
    namespace = {}
    exec(setup, namespace)  # noqa: S102 - trusted package docstring
    value = eval(call, namespace)  # noqa: S307 - trusted package docstring

    assert value == pytest.approx(expected, rel=1e-12, abs=0)
    assert output == f"# Output: ≈ {value:.{digits}f} {unit}"


def test_concentration_preserves_dilute_vapor():
    """Recover the mass of a dilute ideal gas from its molecular pressure."""
    temperature = 298.15  # K
    molar_mass = 0.100  # kg/mol
    number_density = 2.5e14  # molecules/m³, about 10 ppt at 1 atm
    partial_pressure = number_density * BOLTZMANN_CONSTANT * temperature
    molecular_mass = molar_mass / AVOGADRO_NUMBER

    mass_density = get_concentration_from_pressure(
        partial_pressure, molar_mass, temperature
    )

    assert mass_density == pytest.approx(
        number_density * molecular_mass, rel=1e-12, abs=0.0
    )


def test_partial_pressure_counts_molecules_of_each_species():
    """Equal molecular abundances give equal pressure and absence gives zero."""
    temperature = 298.15  # K
    molar_mass = np.array([0.028, 0.044, 0.018])  # kg/mol
    number_density = np.array([2.5e14, 2.5e14, 0.0])  # molecules/m³
    molecular_mass = molar_mass / AVOGADRO_NUMBER

    pressure = get_partial_pressure(
        number_density * molecular_mass, molar_mass, temperature
    )

    np.testing.assert_allclose(
        pressure,
        number_density * BOLTZMANN_CONSTANT * temperature,
        rtol=1e-12,
        atol=0.0,
    )


def test_saturation_ratio_retains_supersaturation():
    """Check subsaturation, equilibrium and supersaturation by species."""
    ratio = get_saturation_ratio_from_pressure(
        partial_pressure=np.array([1000.0, 500.0, 200.0]),  # Pa
        pure_vapor_pressure=np.array([2000.0, 500.0, 100.0]),  # Pa
    )

    np.testing.assert_allclose(ratio, [0.5, 1.0, 2.0], rtol=1e-12, atol=0.0)


def test_mean_free_path_responds_to_supplied_viscosity_and_pressure():
    """At fixed temperature and composition the path scales as μ / p."""
    state = {"temperature": 300.0, "molar_mass": 0.029}
    baseline = get_molecule_mean_free_path(
        **state, pressure=100_000.0, dynamic_viscosity=1.8e-5
    )
    longer = get_molecule_mean_free_path(
        **state, pressure=100_000.0, dynamic_viscosity=3.6e-5
    )
    shorter = get_molecule_mean_free_path(
        **state, pressure=200_000.0, dynamic_viscosity=1.8e-5
    )

    np.testing.assert_allclose(
        [longer / baseline, shorter / baseline],
        [2.0, 0.5],
        rtol=1e-12,
        atol=0.0,
    )


def test_system_state_kinematic_viscosity_at_reference_temperature():
    """At the calibration temperature Sutherland's factor is unity."""
    result = get_kinematic_viscosity_via_system_state(
        temperature=310.0,  # K
        fluid_density=1.1,  # kg/m³
        reference_viscosity=2.2e-5,  # Pa·s
        reference_temperature=310.0,  # K
    )

    assert result == pytest.approx(2.0e-5, rel=1e-12, abs=0.0)  # m²/s


def test_antoine_vapor_pressure_matches_liquid_water_reference():
    """Compare the Antoine fit with NISTIR 5078 Table 1 at 80 and 90 °C."""
    # NIST WebBook fit for 344–373 K, adapted from bar to mmHg and T+C to T-c.
    pascals_per_mmhg = 133.322387415
    pressure = get_antoine_vapor_pressure(
        a=5.08354 + log10(1e5 / pascals_per_mmhg),
        b=1663.125,
        c=45.622,
        temperature=np.array([353.15, 363.15]),
    )

    # Allow 0.2% between the empirical fit and the IAPWS-95 reference.
    np.testing.assert_allclose(pressure, [47_414, 70_182], rtol=0.002, atol=0.0)


def test_clausius_clapeyron_log_pressure_slope_across_reference():
    """Recover the molar latent heat from warming and cooling slopes."""
    reference_temperature = 293.15  # K
    reference_pressure = 2339.3  # Pa, water at 20 °C (NISTIR 5078)
    latent_heat = 44_000.0  # J/mol, treated as constant over this interval
    temperature = np.array([288.15, 293.15, 298.15])

    pressure = get_clausius_clapeyron_vapor_pressure(
        latent_heat, reference_temperature, reference_pressure, temperature
    )

    assert pressure[1] == reference_pressure
    # The slopes of ln(p) against inverse temperature are -L/R on both sides.
    inferred_latent_heat = (
        -GAS_CONSTANT * np.diff(np.log(pressure)) / np.diff(1.0 / temperature)
    )
    np.testing.assert_allclose(
        inferred_latent_heat, [latent_heat, latent_heat], rtol=1e-12, atol=0.0
    )


def test_buck_vapor_pressure_matches_ice_and_liquid_references():
    """Check ice at 230 K and liquid water at 298.15 K in one call."""
    pressure = get_buck_vapor_pressure(np.array([230.0, 298.15]))

    # IAPWS R14-08(2011) Table 3 (ice) and NISTIR 5078 Table 1 (liquid).
    # Allow 0.2% for the empirical fit across the two reference points.
    np.testing.assert_allclose(
        pressure, [8.94735, 3169.9], rtol=0.002, atol=0.0
    )


@pytest.mark.parametrize(
    "phase,buck,murphy_koop",
    [
        (
            "liquid",
            [191.4104668745323, 125.5840895151181],
            [191.31009, 125.50417],
        ),
        ("ice", [165.3369500136649, 103.2859444852003], [165.29049, 103.25246]),
    ],
)
def test_supercooled_buck_references(phase, buck, murphy_koop):
    """Compare Buck with Murphy & Koop (2005), Eqs. 10 and 7, in Pa."""
    # Independent scalar fits, DOI 10.1256/qj.04.94, at -15 and -20 °C.
    temperatures = np.array([258.15, 253.15])
    actual = get_buck_vapor_pressure(temperatures, phase=phase)
    np.testing.assert_allclose(actual, buck, rtol=1e-13, atol=0)
    np.testing.assert_allclose(actual, murphy_koop, rtol=0.001, atol=0)


def test_buck_switch_and_fixed_surfaces_at_freezing():
    """Default switches at exactly 0 °C. Explicit ice extrapolates above it."""
    temperature = np.array(
        [[np.nextafter(273.15, 0), 273.15], [258.15, 278.15]]
    )
    c = temperature - 273.15
    ice = 6.1115 * np.exp((23.036 - c / 333.7) * c / (279.82 + c)) * 100
    liquid = 6.1121 * np.exp((18.678 - c / 234.5) * c / (257.14 + c)) * 100
    expected = np.where(c < 0, ice, liquid)
    np.testing.assert_array_equal(
        get_buck_vapor_pressure(temperature), expected
    )
    for phase, reference in (
        ("auto", expected),
        ("ice", ice),
        ("liquid", liquid),
    ):
        np.testing.assert_array_equal(
            get_buck_vapor_pressure(temperature, phase=phase), reference
        )
        scalar = get_buck_vapor_pressure(273.15, phase=phase)
        assert np.isscalar(scalar)
        assert scalar == reference[0, 1]
