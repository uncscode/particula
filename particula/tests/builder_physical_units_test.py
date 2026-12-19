"""Physical balances after non-SI inputs pass through Particula builders."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.dynamics.wall_loss.wall_loss_builders import (
    ChargedWallLossBuilder,
    CylindricalWallLossBuilder,
)
from particula.gas.vapor_pressure_builders import (
    SaturationConcentrationVaporPressureBuilder,
    TableVaporPressureBuilder,
)
from particula.particles.surface_builders import SurfaceStrategyMolarBuilder

pytest.importorskip("pint")

# A few float64 conversions and products. No absolute floor for trace vapor.
_RTOL = 1e-14


def test_material_volume_and_amount_per_species():
    """Recover each synthetic material's volume and amount independently.

    BIPM (2026), SI Brochure §2.3.1 and Tables 5, 7
    https://doi.org/10.59161/AUEZ1291
    Each 6 g sample occupies 5 or 3 cm³ (mass divided by density) and
    supplies 0.1 or 0.025 mol (mass divided by molar mass). Checking both
    prevents a shared mass conversion error cancelling in molar volume.
    """
    surface = (
        SurfaceStrategyMolarBuilder()
        .set_density(np.array([1.2, 2.0]), "g/cm^3")
        .set_molar_mass(np.array([60.0, 240.0]), "g/mol")
        .set_surface_tension(np.array([0.05, 0.07]), "N/m")
        .build()
    )
    mass_kg = 0.006
    assert_allclose(mass_kg / surface.density, [5e-6, 3e-6], rtol=_RTOL)
    assert_allclose(mass_kg / surface.molar_mass, [0.1, 0.025], rtol=_RTOL)


def test_surface_force_keeps_species_columns():
    """Check force along a 2 cm contact line on a single interface.

    BIPM (2026), SI Brochure Tables 6 and 7
    https://doi.org/10.59161/AUEZ1291
    At 280 K, halfway along the first synthetic segment, the two surface
    tensions are 74 and 46 mN/m. At 310 K, two thirds along the second
    segment, they are 200/3 and 41 mN/m. Force is tension times length.
    """
    surface = (
        SurfaceStrategyMolarBuilder()
        .set_density(np.array([1000.0, 1200.0]), "kg/m^3")
        .set_molar_mass(np.array([0.02, 0.06]), "kg/mol")
        .set_surface_tension(np.array([0.07, 0.04]), "N/m")
        .set_temperature_table(np.array([270.0, 290.0, 320.0]))
        .set_surface_tension_table(
            np.array([[76.0, 49.0], [72.0, 43.0], [64.0, 40.0]]), "mN/m"
        )
        .build()
    )
    surface.update_surface_tension(280.0)
    assert_allclose(
        surface.surface_tension * 0.02, [1.48e-3, 9.2e-4], rtol=_RTOL
    )
    surface.update_surface_tension(310.0)
    assert_allclose(
        surface.surface_tension * 0.02, [0.004 / 3, 8.2e-4], rtol=_RTOL
    )


def test_trace_saturation_pressure_below_freezing():
    """Check the ideal pressure of a synthetic trace vapor at −23.15 °C.

    BIPM (2026), SI Brochure §2.3.1 and Tables 1, 5, 7
    https://doi.org/10.59161/AUEZ1291
    IUPAC (2025), Gold Book, ideal gas
    https://doi.org/10.1351/goldbook.I02935
    In 1 m³, 0.025 µg is 2.5e-11 kg or 1e-10 mol at 0.25 kg/mol.
    Adding 273.15 gives 250 K. Substituting the exact SI values of
    N_A and k_B into p = (n/V) N_A k_B T gives 2.07861565453831e-7 Pa.
    """
    builder = (
        SaturationConcentrationVaporPressureBuilder()
        .set_molar_mass(0.25, "kg/mol")
        .set_saturation_concentration(0.025, "ug/m^3")
        .set_temperature(-23.15, "degC")
    )
    assert_allclose(
        builder.saturation_concentration, 2.5e-11, rtol=_RTOL, atol=0
    )
    assert_allclose(builder.temperature, 250.0, rtol=_RTOL)
    pressure = builder.build().pure_vapor_pressure(250.0)
    assert_allclose(pressure, 2.07861565453831e-7, rtol=_RTOL, atol=0)


def test_pressure_interpolation_across_celsius_zero():
    """Preserve unequal temperature intervals and absolute vapor pressures.

    BIPM (2026), SI Brochure §2.3.1 and Tables 4, 7
    https://doi.org/10.59161/AUEZ1291
    The synthetic table spans −20 to 0 to 10 °C. At −5 and 5 °C the
    linear weights toward the next knot are 3/4 and 1/2. The results
    are 5 and 9 hPa, with 100 Pa per hPa.
    """
    vapor = (
        TableVaporPressureBuilder()
        .set_temperature_table(np.array([-20.0, 0.0, 10.0]), "degC")
        .set_vapor_pressure_table(np.array([2.0, 6.0, 12.0]), "hPa")
        .build()
    )
    assert_allclose(vapor.temperatures, [253.15, 273.15, 283.15], rtol=_RTOL)
    assert_allclose(vapor.vapor_pressures, [200, 600, 1200], rtol=_RTOL)
    pressure = vapor.pure_vapor_pressure(np.array([268.15, 278.15]))
    assert_allclose(pressure, [500, 900], rtol=_RTOL)


def test_fahrenheit_scale_and_offset():
    """Recover the same synthetic vapor temperatures on a non-unit scale.

    Thompson and Taylor (2008), NIST SP 811, Appendix B.8
    https://doi.org/10.6028/NIST.SP.811e2008
    Subtract 32 and divide by 1.8 to get Celsius, then add 273.15 for
    kelvin. Thus −9.67 °F gives 250 K, and the table spans −20, 0, 10 °C.
    """
    scalar = SaturationConcentrationVaporPressureBuilder().set_temperature(
        -9.67, "degF"
    )
    table = TableVaporPressureBuilder().set_temperature_table(
        np.array([-4.0, 32.0, 50.0]), "degF"
    )
    assert_allclose(scalar.temperature, 250.0, rtol=_RTOL)
    assert_allclose(
        table.temperature_table, [253.15, 273.15, 283.15], rtol=_RTOL
    )


def test_cylindrical_deposition_areas_per_air_volume():
    """Distinguish the curved wall and floor of a synthetic upright cylinder.

    BIPM (2026), SI Brochure Tables 5 and 7
    https://doi.org/10.59161/AUEZ1291
    Divide 2πrh and πr² separately by πr²h. At radius 250 mm and
    height 800 mm, the area densities are 8 and 1.25 m⁻¹.
    """
    chamber = (
        CylindricalWallLossBuilder()
        .set_wall_eddy_diffusivity(0.001)
        .set_chamber_radius(250.0, "mm")
        .set_chamber_height(800.0, "mm")
        .build()
    )
    assert_allclose(2 / chamber.chamber_radius, 8.0, rtol=_RTOL)
    assert_allclose(1 / chamber.chamber_height, 1.25, rtol=_RTOL)


def test_rectangular_field_voltage_by_axis():
    """Recover each synthetic voltage drop along a rectangular chamber axis.

    BIPM (2026), SI Brochure Tables 4, 6 and 7
    https://doi.org/10.59161/AUEZ1291
    For uniform components the drop magnitude is field times distance.
    Along 40, 25 and 60 cm the fields 1.5, 0.8 and 0.25 V/cm give 60,
    20 and 15 V. Check lengths separately to catch cancelling scale errors.
    """
    chamber = (
        ChargedWallLossBuilder()
        .set_wall_eddy_diffusivity(0.001)
        .set_chamber_geometry("rectangular")
        .set_chamber_dimensions((400.0, 250.0, 600.0), "mm")
        .set_wall_electric_field((1.5, 0.8, 0.25), "V/cm")
        .build()
    )
    lengths = np.asarray(chamber.chamber_dimensions)
    assert_allclose(lengths, [0.4, 0.25, 0.6], rtol=_RTOL)
    assert_allclose(
        lengths * chamber.wall_electric_field, [60, 20, 15], rtol=_RTOL
    )


def test_spherical_wall_potential_keeps_polarity():
    """Preserve the sign of the potential energy change for a positive charge.

    BIPM (2026), SI Brochure Tables 4, 6 and 7
    https://doi.org/10.59161/AUEZ1291
    In the synthetic chamber, moving from zero to −125 mV changes
    electric potential energy per coulomb by −0.125 J/C. The separately
    supplied scalar field magnitude of 0.3 V/cm is 30 V/m.
    """
    chamber = (
        ChargedWallLossBuilder()
        .set_wall_eddy_diffusivity(0.001)
        .set_chamber_geometry("spherical")
        .set_chamber_radius(0.5)
        .set_wall_potential(-125.0, "mV")
        .set_wall_electric_field(0.3, "V/cm")
        .build()
    )
    assert_allclose(chamber.wall_potential, -0.125, rtol=_RTOL)
    assert_allclose(chamber.wall_electric_field, 30.0, rtol=_RTOL)
