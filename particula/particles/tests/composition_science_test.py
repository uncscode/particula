"""Independent composition budgets for synthetic aerosol mixtures."""

import numpy as np
from numpy.testing import assert_allclose
from particula.particles.particle_data import ParticleData
from particula.particles.properties.convert_mass_concentration import (
    get_mass_fraction_from_mass,
    get_mole_fraction_from_mass,
    get_volume_fraction_from_mass,
)
from particula.particles.properties.convert_mole_fraction import (
    get_mass_fractions_from_moles,
)

# A few float64 operations on positive quantities, including a cube root.
# Keep the bound relative even for trace species and require exact zeros.
_RTOL = 1e-14


def test_mole_fraction_counts_trace_molecules() -> None:
    """Resolve one trace molecule per ten billion in a synthetic mixture.

    IUPAC (2025), amount fraction, https://doi.org/10.1351/goldbook.A00296
    equates mole and number fractions. With molar masses in the ratio
    1:2:5, the first mass recipe represents 3 billion, 1 and 6,999,999,999
    molecules per ten billion. The second has two light per heavy molecule.
    """
    # Component mass concentrations in kg/m³.
    masses = 1e-19 * np.array([[3e9, 2, 34_999_999_995], [2, 0, 5]])
    molar = np.array([0.02, 0.04, 0.10])  # kg/mol
    expected = np.array([[0.3, 1e-10, 0.6999999999], [2 / 3, 0, 1 / 3]])
    assert_allclose(
        get_mole_fraction_from_mass(masses, molar), expected, rtol=_RTOL, atol=0
    )
    assert_allclose(
        get_mole_fraction_from_mass(masses[0], molar),
        expected[0],
        rtol=_RTOL,
        atol=0,
    )


def test_volume_fraction_uses_unmixed_material_volumes() -> None:
    """Recover synthetic constituent volumes after dilution in air.

    IUPAC (2025), volume fraction, https://doi.org/10.1351/goldbook.V06643
    uses volumes before mixing. At 800, 1600 and 2400 kg/m³, masses of
    4, 4 and 12 ng occupy 5, 2.5 and 5 pL. Changing air volume leaves
    these proportions intact. The last sample contains only materials 2
    and 3 in a 3:1 volume ratio.
    """
    # Mass concentrations in kg/m³, first sample in 1 m³ of air.
    masses = 1e-12 * np.array([[4, 4, 12], [4e-4, 4e-4, 12e-4], [0, 2, 1]])
    density = np.array([800.0, 1600.0, 2400.0])
    expected = np.array([[0.4, 0.2, 0.4], [0.4, 0.2, 0.4], [0, 0.75, 0.25]])
    assert_allclose(
        get_volume_fraction_from_mass(masses, density),
        expected,
        rtol=_RTOL,
        atol=0,
    )
    assert_allclose(
        get_volume_fraction_from_mass(masses[1], density),
        expected[1],
        rtol=_RTOL,
        atol=0,
    )


def test_mass_fraction_preserves_dilute_and_absent_species() -> None:
    """Separate a synthetic trace constituent from an absent one.

    IUPAC (2025), mass fraction, https://doi.org/10.1351/goldbook.M03722
    uses each mixture's own mass. One part in a billion must survive
    alongside a true zero, even when a much heavier sample shares the batch.
    """
    # Component mass concentrations in kg/m³.
    masses = np.array([[1e-21, 0, 999_999_999e-21], [3e-9, 7e-9, 0]])
    expected = np.array([[1e-9, 0, 0.999999999], [0.3, 0.7, 0]])
    assert_allclose(
        get_mass_fraction_from_mass(masses), expected, rtol=_RTOL, atol=0
    )
    assert_allclose(
        get_mass_fraction_from_mass(masses[0]), expected[0], rtol=_RTOL, atol=0
    )


def test_mole_recipes_recover_component_masses() -> None:
    """Check individual mass shares for two synthetic mole recipes.

    IUPAC (2025), mass fraction, https://doi.org/10.1351/goldbook.M03722.
    Four, two and one mol contribute 80 g each. In the second recipe,
    one mol each of the first two and two of the third give 20, 40 and
    160 g. Both mixtures normalize even if species are misassigned.
    """
    amounts = np.array([[4 / 7, 2 / 7, 1 / 7], [0.25, 0.25, 0.5]])
    molar = np.array([0.02, 0.04, 0.08])
    expected = np.array([[1 / 3] * 3, [1 / 11, 2 / 11, 8 / 11]])
    assert_allclose(
        get_mass_fractions_from_moles(amounts, molar),
        expected,
        rtol=_RTOL,
        atol=0,
    )
    assert_allclose(
        get_mass_fractions_from_moles(amounts[1], molar),
        expected[1],
        rtol=_RTOL,
        atol=0,
    )


def _mixtures() -> ParticleData:
    """Use one 50 nm radius sphere of the lightest material as a mass unit."""
    return ParticleData(
        masses=(np.pi / 6 * 1e-18)
        * np.array(
            [
                [[1, 0, 0], [6, 4, 0], [9, 18, 36]],
                [[0, 0, 32], [0, 1, 2], [0, 0, 0]],
            ]
        ),
        population=np.array([[3.0, 0.5, 11.0], [4.0, 2.0, 0.0]]),
        charge=np.zeros((2, 3)),
        density=np.array([1000.0, 2000.0, 4000.0]),
        volume=np.array([0.25, 2.0]),
        distribution_type="discrete",
    )


def test_mass_per_member_excludes_bin_weights() -> None:
    """Count synthetic mass units per particle across two air volumes.

    IUPAC (2025), mass fraction, https://doi.org/10.1351/goldbook.M03722
    defines the denominator as the mass of all constituents. A single
    particle in the half-count bin contains 6 + 4 units, and one in
    the eleven-count bin contains 9 + 18 + 36. Each unit is π/6 fg.
    """
    expected = np.array([[1, 10, 63], [32, 3, 0]]) * (np.pi / 6 * 1e-18)
    assert_allclose(_mixtures().total_mass, expected, rtol=_RTOL, atol=0)


def test_particle_mass_shares_preserve_species_order() -> None:
    """Distinguish synthetic mixtures by species mass.

    IUPAC (2025), mass fraction, https://doi.org/10.1351/goldbook.M03722.
    Equal material volumes give mass ratios 1:2:4 for all three species
    and 1:2 for the heavier pair. The light pair has mass ratio 3:2.
    Particula leaves an empty slot zero.
    """
    expected = np.array(
        [
            [[1, 0, 0], [0.6, 0.4, 0], [1 / 7, 2 / 7, 4 / 7]],
            [[0, 0, 1], [0, 1 / 3, 2 / 3], [0, 0, 0]],
        ]
    )
    assert_allclose(_mixtures().mass_fractions, expected, rtol=_RTOL, atol=0)


def test_mixture_density_weights_materials_by_volume() -> None:
    """Use volume shares to predict synthetic particle density in kg/m³.

    IUPAC (2025), density, https://doi.org/10.1351/goldbook.D01590.
    With additive volumes, equal-volume constituents contribute equally
    to density. The light binary mixture has 6 parts at 1000
    and 2 at 2000 kg/m³, giving 1250 kg/m³.
    The empty slot has Particula's zero sentinel.
    """
    expected = np.array([[1000, 1250, 7000 / 3], [4000, 3000, 0]])
    assert_allclose(_mixtures().effective_density, expected, rtol=_RTOL, atol=0)


def test_particle_radii_follow_volume_across_boxes() -> None:
    """Recover synthetic compact spheres with the same size across boxes.

    IUPAC (2025), density, https://doi.org/10.1351/goldbook.D01590.
    One mass unit of the lightest material fills a 100 nm diameter
    sphere (π d³/6). With additive volumes the two rows contain 1, 8,
    27 and 8, 1, 0 such volumes. Doubling radius takes eight volumes.
    """
    expected = 1e-9 * np.array([[50, 100, 150], [100, 50, 0]])
    assert_allclose(_mixtures().radii, expected, rtol=_RTOL, atol=0)
