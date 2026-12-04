"""Analytical checks for prescribed atmospheric fields and terrain winds."""

import numpy as np
from numpy.testing import assert_allclose
from particula.flow.fields import SoundingAir
from particula.flow.kinematic.dune import DuneWind
from particula.flow.profiles import VocalsProfile
from particula.flow.sounding import Sounding


def _sloping_sounding():
    """Return an SI column with independently varying wind and scalars."""
    return Sounding(
        height=np.array([0.0, 40.0]),
        temperature=np.array([290.0, 286.0]),
        pressure=np.array([100000.0, 99600.0]),
        vapor=np.array([0.012, 0.004]),
        east=np.array([3.0, 7.0]),
        north=np.array([-2.0, 0.0]),
    )


def test_sounding_air_preserves_geometric_wind_shear():
    """Interpolate both horizontal components at height on the sounding datum."""
    air = SoundingAir(_sloping_sounding())
    # z=10 and 30 m give the quarter and three-quarter levels, irrespective
    # of the horizontal location. A column with horizontal shear has w=0.
    actual = air.sample([[10, 30, 10], [12, 5, 30]], 60)
    expected = [
        [4.0, -1.5, 0.0, 289.0, 99900.0, 0.010],
        [6.0, -0.5, 0.0, 287.0, 99700.0, 0.006],
    ]
    assert_allclose(actual, expected, rtol=2e-15, atol=0)


def test_dune_velocity_is_tangent_to_bed_and_level_lid():
    """An attached flow has zero normal velocity at both boundaries."""
    # At x=±20 m, the Gaussian bed is at 10 m and has slopes ±1/2.
    dune = DuneWind(_sloping_sounding(), 10 * np.exp(0.5), 20.0, 40.0)
    # 40 m of reference passage compresses to 30 m, so 3 m/s becomes 4.
    # Use the represented bed height for the inclusive boundary query.
    bed = float(dune.ground(20.0))
    air = np.stack([dune.velocity(-20.0, bed), dune.velocity(20.0, bed)])
    assert_allclose(air, [[4, -2, 2], [4, -2, -2]], rtol=3e-15, atol=0)
    assert_allclose(dune.velocity(20.0, 40.0)[2], 0.0, rtol=0, atol=2e-15)


def test_dune_sample_uses_geometric_height_for_thermodynamics():
    """Terrain raises the streamline without changing the scalar height datum."""
    dune = DuneWind(_sloping_sounding(), 10 * np.exp(0.5), 20.0, 40.0)
    # The streamline halfway through the 30 m passage has reference height
    # 20 m but world height 25 m. Wind follows the former and scalars the latter.
    sample = dune.sample([[20.0, 0.0, 25.0]], 0)
    expected = [[20 / 3, -1, -5 / 3, 287.5, 99750.0, 0.007]]
    assert_allclose(sample, expected, rtol=3e-15, atol=0)


def test_vocals_density_uses_dry_partial_pressure():
    """Recover kg of dry air per m³ from Dalton's law at a humid surface."""
    pressure, temperature, mixing_ratio = 100000.0, 298.0, 0.018
    profile = VocalsProfile(
        potential_temperature=temperature,
        surface_pressure=pressure,
        vapor_mixing_ratio=mixing_ratio,
    )
    # At the reference pressure and z=0, T equals theta. Convert the mass
    # mixing ratio to partial pressure using the benchmark's molar masses.
    dry_molar_mass, water_molar_mass = 0.02897, 0.018  # kg/mol
    vapor_pressure = (
        pressure
        * mixing_ratio
        / (water_molar_mass / dry_molar_mass + mixing_ratio)
    )
    expected = (
        (pressure - vapor_pressure) * dry_molar_mass / (8.3144621 * temperature)
    )
    assert_allclose(profile.density(0.0), expected, rtol=3e-15, atol=0)
