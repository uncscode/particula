"""Independent particle budgets for exact rows and evolved size profiles."""

import numpy as np
import pytest
from particula.particles import (
    ParticleData,
    StatisticalParticleBox,
    StatisticalParticleData,
)
from particula.particles._statistical import condensation_shape as shape
from particula.particles._statistical import packet_ops
from particula.particles.statistical_observations import get_counter_response

# Dyadic kg and multiplicities keep quarter-fraction ties and sums exact.
_KG = 2.0**-60
_VOLUME = _KG / 1000  # m³ at the density of material A
# Allow fp64 rounding through cube roots, cubing and partial integrals.
_RTOL = 3e-14


@pytest.fixture
def exact():
    """Fit two synthetic boxes with an interior vacancy and water in lane 1."""
    masses = np.array(
        [[3, 9, 1], [0, 0, 0], [0, 7, 2], [2, 1, 6], [2, 3, 2], [8, 0, 8]]
    )
    source = ParticleData(
        masses=np.stack([masses, masses[[2, 1, 0, 3, 4, 5]]]) * _KG,
        population=np.array([[0.5, 0, 3, 1.25, 2, 1], [4, 0, 1.5, 2, 0.25, 3]]),
        charge=np.array([[-2.0, 0, 1, 3, -1, 0], [1, 0, -2, 0, 3, -1]]),
        density=np.array([1000.0, 1000.0, 2000.0]),
        volume=np.array([0.25, 2.0]),
        distribution_type="particle_resolved",
    )
    return StatisticalParticleData.from_resolved(
        source, species=("A", "B"), water_index=1, capacity=5
    )


def test_active_slots_keep_water_charge_and_weight(exact):
    """Removing a synthetic vacancy must leave every active tuple intact.

    Particula contributors (2026), Statistical particle storage
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/data-model/construction.md#statistical-particle-storage
    Each active member retains its own kg, signed elementary charges
    and extensive count. Neither box volume nor count rescales member kg.
    """
    box = exact.boxes[0]
    np.testing.assert_array_equal(box.weight, [0.5, 3, 1.25, 2, 1])
    np.testing.assert_array_equal(box.packet["charge"], [-2, 1, 3, -1, 0])
    np.testing.assert_array_equal(box.packet["water"] / _KG, [9, 7, 1, 3, 0])
    np.testing.assert_array_equal(
        box.packet["exact_mass"] / _KG, [[3, 1], [0, 2], [2, 6], [2, 2], [8, 8]]
    )


def test_singleton_diameters_recover_additive_dry_volume(exact):
    """Invert the equivalent sphere to recover synthetic dry volumes.

    Particula contributors (2026), Statistical particle storage
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/data-model/construction.md#statistical-particle-storage
    At 1000 and 2000 kg/m³ a unit of B occupies half the volume of A.
    Thus the first dry sphere displaces 3 + 1/2 units despite 9 of water.
    """
    diameter = exact.boxes[0].packet["target"]
    np.testing.assert_allclose(
        np.pi * diameter**3 / 6,
        _VOLUME * np.array([3.5, 1, 5, 3, 12]),
        rtol=_RTOL,
        atol=0,
    )


def test_exact_cumulative_species_at_fraction_ties(exact):
    """Count synthetic members by size and kg by each species' own fraction.

    Particula contributors (2026), Statistical particle storage
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/data-model/construction.md#statistical-particle-storage
    In increasing size order the weighted (A, B) masses in test units
    are (0,6), (4,4), (1.5,0.5), (2.5,7.5), (8,8). Both 50/50 members
    enter together at 1/2. Use stored diameters for exact equality cuts.
    """
    cuts = np.sort(exact.boxes[0].packet["target"])
    curves = exact.get_distributions(0, cuts, [0, 0.25, 0.5, 0.75, 1])
    np.testing.assert_array_equal(curves["number"], [3, 5, 5.5, 6.75, 7.75])
    np.testing.assert_array_equal(curves["dry_mass"] / _KG, [6, 14, 16, 26, 42])
    np.testing.assert_array_equal(
        curves["species_by_size"] / _KG,
        [[0, 4, 5.5, 8, 16], [6, 10, 10.5, 18, 26]],
    )
    np.testing.assert_array_equal(
        curves["species_by_fraction"] / _KG,
        [[0, 2.5, 14.5, 16, 16], [0, 0.5, 12.5, 20, 26]],
    )


def test_exact_bins_exclude_underflow_and_overflow(exact):
    """A synthetic member on an edge belongs to the bin on its left.

    Particula contributors (2026), Sample statistical particles
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/processes/ccn-retrieval.md#sample-statistical-particles
    Use the actual stored edges to avoid cube-root roundoff. The smallest
    member sits on the excluded lower bound and the largest is above range.
    Removing the lowest edge puts the smallest member strictly below range.
    """
    box = exact.boxes[0]
    edges = np.sort(box.packet["target"])[:-1]
    counts = packet_ops.get_diameter_bin_counts(box.packet, edges, box.weight)
    np.testing.assert_array_equal(counts, [2, 0.5, 1.25])
    trimmed = packet_ops.get_diameter_bin_counts(
        box.packet, edges[1:], box.weight
    )
    np.testing.assert_array_equal(trimmed, [0.5, 1.25])


def test_counter_rates_in_two_occupied_boxes(exact):
    """Sample different fractions per second of two synthetic populations.

    Particula contributors (2026), Sample statistical particles
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/processes/ccn-retrieval.md#sample-statistical-particles
    Dry volume cuts at 2, 4 and 8 units give counts (3, 2.5, 1.25) and
    (4, 1.75, 2). Sum each channel's detected share and multiply by
    sampled m³/s divided by box m³. The largest member is out of range.
    """
    edges = np.cbrt(6 * _VOLUME * np.array([0, 2, 4, 8]) / np.pi)
    rates = get_counter_response(
        exact, edges, [[0, 0.25, 1], [0.5, 1, 0.25]], flow=[2e-5, 6e-5]
    )
    np.testing.assert_allclose(
        rates,
        [[1.875 * 8e-5, 4.3125 * 8e-5], [2.4375 * 3e-5, 4.25 * 3e-5]],
        rtol=_RTOL,
        atol=0,
    )


def test_resolved_draw_preserves_wet_member_associations(exact):
    """Reconstruct synthetic wet members of the second box without dilution.

    Particula contributors (2026), Statistical particle storage
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/data-model/construction.md#statistical-particle-storage
    In 2 m³ each row keeps its count and signed charge per particle.
    Moving water last must also move its density so the first member's
    wet volume is (0 + 1 + 7) units and the last is (8 + 4) units.
    """
    draw = exact.materialize(1, seed=7)
    np.testing.assert_array_equal(draw.volume, [2])
    np.testing.assert_array_equal(draw.population, [[4, 1.5, 2, 0.25, 3]])
    np.testing.assert_array_equal(draw.charge, [[1, -2, 0, 3, -1]])
    np.testing.assert_array_equal(draw.density, [1000, 2000, 1000])
    np.testing.assert_array_equal(
        draw.masses[0] / _KG,
        [[0, 2, 7], [3, 1, 9], [2, 6, 1], [2, 2, 3], [8, 8, 0]],
    )


def _evolved_box(weights, copies):
    """Repeat a synthetic population before applying its physical weights."""
    packet = shape._get_shape_packet(
        registry=np.array([7, 11]),
        density=np.array([1000.0, 2000.0]),
        row=np.array([0, 0, 1, 1]),
        charge=np.array([-2, 1, 3, -1]) * copies,
        group=np.array([0, 0, 1, 2, 3]),
        mass=np.array(
            [
                [[1, 2, 4], [3, 6, 1]],
                [[5, 2, 7], [1, 2, 3]],
                [[4, 2, 3], [2, 6, 5]],
                [[0, 0, 0], [2, 1, 9]],
                [[0, 0, 2], [0, 0, 0]],
            ]
        )
        * _KG,
        count=copies
        * np.array([[1, 2], [2, 4], [2, 2], [0, 5], [3, 0]], dtype=float),
        draws=np.array([6, 9, 7, 4, 2]),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=weights)
    box.role[1] = 3  # Incoming material occupies the buffer.
    return box


@pytest.fixture
def evolved():
    """Double both endpoint counts and particle charges in the second box."""
    boxes = (_evolved_box([0.5, 2.5], 1), _evolved_box([1.25, 0.25], 2))
    return StatisticalParticleData(
        boxes, ("A", "B"), np.array([0.25, 2.0]), capacity=1, buffer_capacity=2
    )


def test_opposite_volume_slopes_at_one_dry_cut(evolved):
    """Integrate synthetic rising and falling dry volumes at their midpoint.

    Particula contributors (2026), Fixed steps with statistical particles
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/processes/condensation.md#fixed-steps-with-statistical-particles
    The first two flanks have volumes 2+4t and 6-4t in test units.
    The 1:2 endpoint counts give linear number density 2t on [0,1].
    Integrating 2t and 2t² up to 1/2 gives 1/4 and 1/12. Subtract
    from 1 and 2/3 for the descending flank. The third stays at 5,
    while the two survivors have dry volumes 2.5 and zero.

    The direct check weights each charge group separately. The public
    distribution instead uses the box weights shared within each row.
    Integrating each affine mass with those row weights gives
    (5/8, 5/4) and (17/4, 9/2) weighted mass units. The surviving
    dry members add (25, 12.5), yielding (29.875, 18.25).
    """
    cut = np.cbrt(6 * _VOLUME * 4 / np.pi)
    _, _, counts, prob, first = shape._get_shape_size_moments(
        evolved.boxes[0].packet, np.array([cut]), np.array([0.5, 1.5, 2.5, 3.5])
    )
    np.testing.assert_array_equal(counts, [1.5, 3, 6, 12.5, 10.5])
    np.testing.assert_allclose(
        prob[:, 0], [0.25, 0.75, 0, 1, 1], rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(
        first[:3, 0], [1 / 12, 7 / 12, 0], rtol=_RTOL, atol=0
    )
    curves = evolved.get_distributions(0, [cut], [1])
    np.testing.assert_allclose(
        curves["species_by_size"][:, 0] / _KG,
        [29.875, 18.25],
        rtol=_RTOL,
        atol=0,
    )


def test_evolved_bins_retain_rare_large_particles(evolved):
    """Keep a synthetic size interval below the spacing of total counts.

    Particula contributors (2026), Sample statistical particles
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/processes/ccn-retrieval.md#sample-statistical-particles
    At volume 4, the two triangles put 1/4 and 3/4 of their counts
    below the cut. The upper bin gets 1.5×3/4 + 3×1/4 + 2 = 3.875.
    Only the lower bin sees the 12.5 dry survivors. Water-only drops
    sit on the open zero edge. Raising the buffer weight to 2**56
    makes the lower count so large that subtracting box totals loses
    the entire upper bin in float64.
    """
    edges = np.cbrt(6 * _VOLUME * np.array([0, 4, 8]) / np.pi)
    box = evolved.boxes[0]
    counts = packet_ops.get_diameter_bin_counts(box.packet, edges, box.weight)
    np.testing.assert_allclose(counts, [15.125, 3.875], rtol=_RTOL, atol=0)
    rare = packet_ops.get_diameter_bin_counts(
        box.packet, edges, np.array([0.5, 2.0**56])
    )
    np.testing.assert_allclose(rare, [5 * 2.0**56, 3.875], rtol=_RTOL, atol=0)


def test_subgroups_combine_flanks_before_row_weighting(evolved):
    """Keep synthetic dry and liquid kg separate by charge subgroup.

    Particula contributors (2026), Fixed steps with statistical particles
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/processes/condensation.md#fixed-steps-with-statistical-particles
    At unit weight the first two flanks contribute (7,14,6) and
    (14,12,26) in mass units to the same subgroup. The last subgroup
    retains only three water drops of two mass units each.
    """
    dry, water = packet_ops.get_subgroup_inventory(evolved.boxes[0].packet)
    np.testing.assert_array_equal(
        dry / _KG, [[21, 26], [12, 16], [10, 5], [0, 0]]
    )
    np.testing.assert_array_equal(water / _KG, [32, 16, 45, 6])


def test_row_counts_include_water_only_survivors(evolved):
    """Weight synthetic physical counts independently of diagnostic draws.

    Particula contributors (2026), Fixed steps with statistical particles
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/processes/condensation.md#fixed-steps-with-statistical-particles
    The core holds 3+6+4 particles per source unit. The incoming row
    holds 5+3 including water-only survivors. Box two doubles
    those counts before weighting. Spare capacity is empty.
    """
    np.testing.assert_array_equal(
        evolved.population, [[6.5, 20, 0], [32.5, 4, 0]]
    )


def test_dry_species_inventory_by_live_row(evolved):
    """Recover synthetic dry kg separately in core and incoming rows.

    Particula contributors (2026), Statistical particle storage
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/data-model/construction.md#statistical-particle-storage
    Core subgroups give (21,26)+(12,16) units. The incoming dry subgroup
    contributes (10,5), regardless of its accompanying water. Apply
    each row's weight to one copy in box one and two copies in box two.
    """
    np.testing.assert_array_equal(
        evolved.boxes[0].get_row_inventory() / _KG, [[16.5, 21], [25, 12.5]]
    )
    np.testing.assert_array_equal(
        evolved.boxes[1].get_row_inventory() / _KG, [[82.5, 105], [5, 2.5]]
    )


def test_water_inventory_includes_buffered_drops(evolved):
    """Retain synthetic liquid kg even when the dry core has evaporated.

    Particula contributors (2026), Fixed steps with statistical particles
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/processes/condensation.md#fixed-steps-with-statistical-particles
    The core holds 32+16 water units and the buffer holds 5×9+3×2.
    Weight one copy by (1/2, 5/2) and two by (5/4, 1/4), independent of m³.
    """
    np.testing.assert_array_equal(
        evolved.water_mass_inventory / _KG, [151.5, 145.5]
    )


def test_charge_inventory_uses_each_subgroup_sign(evolved):
    """Sum signed elementary charges before combining synthetic rows.

    Particula contributors (2026), Statistical particle storage
    https://github.com/uncscode/particula/blob/5815d5630a94596245f4c9f3463d4a17e5b3e27f/docs/guide/data-model/construction.md#statistical-particle-storage
    Nine doubly negative and four singly positive members carry -14
    charges per core unit. Five triply positive and three singly negative
    members carry +12 per incoming unit. Box two doubles both counts and
    charges per member, quadrupling those sums before weighting.
    """
    np.testing.assert_array_equal(evolved.charge_inventory, [23, -58])
