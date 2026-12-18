"""Synthetic compact spheres with known diameters and constituent masses."""

import numpy as np
from numpy.testing import assert_allclose
from particula.particles.distribution_strategies import (
    MassBasedMovingBin,
    ParticleResolvedSpeciatedMass,
    RadiiBasedMovingBin,
    SpeciatedMassMovingBin,
)

# Allow float64 rounding in the sphere volume and fractional power at
# nanometre scales, with no absolute floor on masses or radii.
_RTOL = 1e-14


def test_radius_bins_preserve_mass_under_density_compensation() -> None:
    """Trade material density against synthetic sphere size at fixed mass.

    IUPAC (2025), density, https://doi.org/10.1351/goldbook.D01590.
    A 100 nm diameter sphere occupies π/6 × 10⁻²¹ m³. Doubling radius
    and reducing density eightfold conserves mass. Doubling just radius
    multiplies it by eight.
    """
    radii = 1e-9 * np.array([50, 100, 100])
    density = np.array([8000.0, 1000.0, 8000.0])
    masses = RadiiBasedMovingBin().get_species_mass(radii, density)
    expected = (np.pi / 6 * 1e-18) * np.array([8, 8, 64])
    assert_allclose(masses, expected, rtol=_RTOL, atol=0)


def test_mass_bins_distinguish_equal_mass_and_equal_volume() -> None:
    """Recover synthetic sphere radii from equal masses at two densities.

    IUPAC (2025), density, https://doi.org/10.1351/goldbook.D01590.
    At 1000 kg/m³ a 200 nm diameter sphere weighs 8π/6 fg (π d³/6
    times density). Eightfold density at fixed mass halves the radius.
    Multiplying mass by 27 at this higher density triples the radius.
    """
    masses = (np.pi / 6 * 1e-18) * np.array([8, 8, 216])
    density = np.array([1000.0, 8000.0, 8000.0])
    radii = MassBasedMovingBin().get_radius(masses, density)
    assert_allclose(radii, [100e-9, 50e-9, 150e-9], rtol=_RTOL, atol=0)


def test_speciated_bins_preserve_size_on_material_exchange() -> None:
    """Exchange synthetic constituents at fixed additive volume.

    IUPAC (2025), density, https://doi.org/10.1351/goldbook.D01590.
    A 100 nm diameter sphere of the first material weighs π/6 fg.
    In units of that sphere's volume, the three recipes supply 8,
    1 + 3 + 4 and 2 + 25. The first two radii must coincide despite
    different masses. The third requires three times the unit radius.
    A single material in separate bins must preserve both sizes too.
    """
    density = np.array([1000.0, 2000.0, 3000.0])
    masses = (np.pi / 6 * 1e-18) * np.array([[8, 0, 0], [1, 6, 12], [0, 4, 75]])
    radii = SpeciatedMassMovingBin().get_radius(masses, density)
    assert_allclose(radii, [100e-9, 100e-9, 150e-9], rtol=_RTOL, atol=0)
    single = (np.pi / 6 * 1e-18) * np.array([8, 27])
    assert_allclose(
        SpeciatedMassMovingBin().get_radius(single, density[:1]),
        [100e-9, 150e-9],
        rtol=_RTOL,
        atol=0,
    )


def test_resolved_coalescence_adds_volumes_across_materials() -> None:
    """Check a synthetic compact product alongside its two parents.

    IUPAC (2025), density, https://doi.org/10.1351/goldbook.D01590.
    A 50 nm radius sphere at 1000 kg/m³ weighs π/6 fg. The second
    parent supplies seven times its volume at twice its density.
    Without voids or volume change on mixing, the product has double
    the first radius. The unoccupied slot contributes no volume.
    """
    density = np.array([1000.0, 2000.0])
    masses = (np.pi / 6 * 1e-18) * np.array([[1, 0], [0, 14], [1, 14], [0, 0]])
    radii = ParticleResolvedSpeciatedMass().get_radius(masses, density)
    assert_allclose(
        radii, [50e-9, 50e-9 * np.cbrt(7), 100e-9, 0], rtol=_RTOL, atol=0
    )
    # Equivalent homogeneous spheres of the denser material.
    single = (np.pi / 6 * 1e-18) * np.array([2, 14, 16, 0])
    assert_allclose(
        ParticleResolvedSpeciatedMass().get_radius(single, density[1:]),
        [50e-9, 50e-9 * np.cbrt(7), 100e-9, 0],
        rtol=_RTOL,
        atol=0,
    )
