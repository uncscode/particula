"""Analytical checks for fitting synthetic, equal-count particle populations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.particles._statistical import (
    composition,
    mass_triangle,
    partition,
    subgroups,
)

# A binary mass unit keeps boundary ratios exact at aerosol scales.
_KG = 2.0**-60
# Allow roundoff in short float64 sums, divisions and cube roots.
_RTOL = 1e-14


def test_priority_counts_disagreements_between_mass_pairs():
    """Count dry-mass pairs separated by inclusive fraction cuts.

    Particula contributors (2026), fraction priority
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/partition.py#L29-L52

    For synthetic member pairs AB, AC and BC the two species differ at
    1, 3 and 2 cuts respectively (counting both species together).
    Weight each pair by the product of its dry masses in common units.
    The three edges weigh 2, 15 and 20. Each endpoint gets that edge's
    weight. Without disagreements only the mass shares remain.
    """
    mass = np.array([1, 2, 5]) * _KG
    fractions = np.array([[0, 1], [0.25, 0.75], [0.75, 0.25]])
    priority = partition._get_fraction_priority(mass, fractions, [0, 0.25, 1])
    assert_allclose(priority, np.array([17, 22, 35]) / 74, rtol=_RTOL, atol=0)
    identical = np.full_like(fractions, 0.5)
    assert_array_equal(
        partition._get_fraction_priority(mass, identical, [0, 0.25, 1]),
        np.array([1, 2, 5]) / 8,
    )


def test_equal_volume_members_keep_distinct_masses():
    """Distinguish dry volume ties from mass ties.

    Particula contributors (2026), volume sort precision
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/partition.py#L55-L76

    Synthetic densities 1024 and 2048 kg/m³ make two units of B
    displace one of A. Adding 2⁻⁴⁴ mass units to A at volume 3 moves
    the key by 128 binary64 steps, inside the 12-bit tie interval.
    An increment of 3072 steps rounds up to 4096. Only the volume
    key may lose precision. All values are dyadic.
    """
    delta = 2.0**-44
    dry = (
        np.array([[3, 0], [1 + delta, 4], [0, 6], [2, 4], [3 + 24 * delta, 0]])
        * _KG
    )
    mass, volume = partition._get_sort_coordinates(dry, [1024, 2048])
    assert_array_equal(
        mass, np.array([3, 5 + delta, 6, 6, 3 + 24 * delta]) * _KG
    )
    assert_array_equal(
        volume, np.array([3, 3, 3, 4, 3 + 32 * delta]) * (_KG / 1024)
    )


def test_cloud_priority_and_wet_diameter_classes():
    """Resolve both cloud size boundaries and the liquid share of priority.

    Particula contributors (2026), cloud allocation
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/partition.py#L93-L191

    At 1000 kg/m³ the 2 and 100 µm spheres weigh πd³ρ/6 ≈ 4.19
    and 523599 pg. Each synthetic member already has 2 pg of dry
    material. Identical dry members at full cloud blend share 96% of
    the priority equally. The remaining 0.8 × 0.05 follows liquid kg.
    Only the middle class has three members and earns the extra row.
    In the second case a 5 pg dry particle exceeds 2 µm but enters
    the cloud class only when it carries liquid water.
    """
    water = np.array([0, 2, 2.3, 6, 520000, 530000, 800000]) * 1e-15
    group, priority, rows = partition._get_class_allocations(
        np.full((7, 1), 2e-15),
        water,
        np.zeros(7),
        np.array([1000.0]),
        blend=1,
        row_budget=4,
    )
    expected = np.array([0, 0, 1, 1, 1, 2, 2])
    assert_array_equal(group[:, None] == group, expected[:, None] == expected)
    assert_array_equal(rows[group], [1, 1, 2, 2, 2, 1, 1])
    assert_allclose(
        priority, 0.96 / 7 + 0.04 * water / water.sum(), rtol=_RTOL, atol=0
    )

    group, _, _ = partition._get_class_allocations(
        np.array([[5], [2], [5]]) * 1e-15,
        np.array([0, 0, 1]) * 1e-15,
        np.zeros(3),
        np.array([1000.0]),
        blend=1,
        row_budget=2,
    )
    assert group[0] == group[1] != group[2]


def test_chemistry_split_removes_between_population_variance():
    """Separate two composition levels in each eligible synthetic row.

    Particula contributors (2026), chemistry split
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/partition.py#L194-L277

    Square roots of dry fractions change by 0.6 and -0.2. Only the
    more variable axis rises for the mixture. Within each population
    variance vanishes, so the decrease in squared error is the reduced
    mass M₁M₂/(M₁+M₂) times 0.6². The second row swaps species. A
    seven-member copy falls below the eight-member eligibility limit.
    """
    mixed = np.array([1, 0, 0, 1, 0, 0, 1, 0], dtype=bool)
    high = np.tile(mixed, 3)[:-1]
    roots = np.array([[0, 1], [0.6, 0.8]])[high.astype(int)]
    roots[8:16] = roots[8:16, ::-1]
    mass = np.where(high, 2.0, 1.0) * _KG
    mass[8:16] *= 3
    counts = np.array([8, 8, 7])
    upper, gain = partition._get_chemistry_split(
        np.add.reduceat,
        roots,
        mass,
        np.repeat([0, 1, 2], counts),
        counts,
        np.array([0, 8, 16]),
    )
    assert_array_equal(upper, np.r_[mixed, mixed, np.zeros(7, dtype=bool)])
    assert_allclose(
        gain[:2],
        np.array([1, 3]) * (5 * 6 / 11) * 0.6**2 * _KG,
        rtol=_RTOL,
        atol=0,
    )
    assert gain[2] < 0


def test_charge_subgroups_keep_rows_and_order_by_dry_volume():
    """Keep equal charges local to a row and sort by volume within a charge.

    Particula contributors (2026), charge-pure storage and diameter order
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/partition.py#L280-L342

    Synthetic A occupies twice the volume per kg of B. In row zero
    negative members 0 and 2 occupy 4 and 3 volume units, respectively,
    despite the opposite mass order. The second row also has charge -1
    and must keep its own members. IDs index the original population.
    """
    dry = np.array([[2, 0], [0, 2], [0, 3], [1, 2], [1, 0], [0, 1]]) * _KG
    order, counts, owners = partition._get_chemistry_subgroups(
        np.add.reduceat,
        dry,
        np.array([1000, 2000]),
        np.array([3, 0, 2, 1, 4, 5]),
        np.array([4, 2]),
        split=True,
        charge=np.array([-1, 1, -1, 1, -1, 0]),
    )
    groups = np.split(order, counts.cumsum()[:-1])
    # Subgroup numbering is arbitrary. Within each group keep diameter order.
    actual = sorted(
        (row, list(ids)) for row, ids in zip(owners, groups, strict=True)
    )
    assert actual == [(0, [1, 3]), (0, [2, 0]), (1, [4]), (1, [5])]


def test_dry_mass_windows_compete_for_rows_across_charges():
    """Require three rows even though there are just two charge classes.

    Particula contributors (2026), Statistical particle storage
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/docs/guide/data-model/construction.md#statistical-particle-storage

    Negative synthetic members span 1 to 4.5 mass units. Two windows
    of ratio two must be [1, 2] and [2.25, 4.5], including both endpoints.
    The heavier positive class gets more initial priority, but its
    four members fit together even with unequal water masses.
    Each member must occur once. Two rows cannot satisfy both constraints.
    """
    dry = np.array([2.25, 2, 1, 4.5, 3.5, 3.5, 3.5, 3.5])[:, None] * _KG
    data = (dry, np.arange(8) * _KG, np.repeat([-1, 1], 4))
    args = (
        data,
        np.array([1500.0]),
        0.0,
        2.0,
        np.argsort(np.argsort(dry, axis=0), axis=0),
    )
    order, counts, _ = partition._partition_members(*args, budget=3)
    rows = np.split(order, counts.cumsum()[:-1])
    assert sorted(sorted(row) for row in rows) == [[0, 3], [1, 2], [4, 5, 6, 7]]
    with pytest.raises(ValueError, match="mass windows"):
        partition._partition_members(*args, budget=2)


def test_species_closure_preserves_mass_at_each_offset():
    """Close fractions to unity and signed composition slopes to zero.

    Particula contributors (2026), dependent species coordinates
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/mass_triangle.py#L70-L93

    In synthetic ternary mixtures with different omitted species, each
    omitted fraction is the rest of one. Its response must cancel the
    other two so any linear perturbation conserves total fraction.
    These binary fractions and their sums are exact.
    """
    dependent = np.array([1, 0, 2])
    free = np.array([[2, 1], [1, 3], [0, 2]]) / 8
    response = np.array([[2, -1], [-1, -2], [0, 1]]) / 16
    fractions = mass_triangle._get_closed_species_columns(free, dependent, 1)
    slopes = mass_triangle._get_closed_species_columns(response, dependent, 0)
    assert_array_equal(fractions * 8, [[2, 5, 1], [4, 1, 3], [0, 2, 6]])
    assert_array_equal(slopes * 16, [[2, -1, -1], [3, -1, -2], [0, 1, -1]])


def test_constant_core_implies_negative_fraction_slope():
    """Fit a synthetic fixed core and variable shell by dry mass.

    Particula contributors (2026), subgroup moments and residual fractions
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/subgroups.py#L15-L121

    A weighs 1/2 unit in members of dry mass 1, 2, 3. Thus A's pooled
    share is 1/4 and at relative mass offset x its fraction is
    1/[4(1+x)] = 1/4 - (1/4)x/(1+x). No residual spread remains.
    The mass CV is √(2/3)/2 and symmetry centers the triangle. In
    units of one mass unit divided by 2000 kg/m³ the dry volumes
    are 1.5, 2.5 and 3.5. Average sphere diameters with weights 1:2:3.
    A pure A singleton and an equal-mass pair of pure A and pure B
    complete the row. Only that pair differs from its fitted fractions,
    by ±1/2 for each species.
    """
    packet = subgroups._fit_subgroup_triangles(
        species_masses=np.array(
            [[2, 0], [0.5, 1.5], [0.5, 2.5], [0.5, 0.5], [0, 2], [2, 0]]
        )
        * _KG,
        water=np.array([4, 0, 2, 1, 0, 1]) * _KG,
        charge=np.array([-1, 2, 2, 2, 0, 0]),
        species_density=np.array([1000.0, 2000.0]),
        registry=np.array([5, 9]),
        order=np.array([3, 1, 2, 0, 4, 5]),
        row_counts=np.array([6]),
        subgroup_counts=np.array([3, 1, 2]),
        subgroup_rows=np.array([0, 0, 0]),
    )
    assert_array_equal(packet["total"], np.array([6, 2, 4]) * _KG)
    assert_array_equal(packet["water"], np.array([3, 4, 1]) * _KG)
    assert_array_equal(packet["charge"], [2, -1, 0])
    assert_array_equal(packet["dom"][:2], [1, 0])
    assert_array_equal(packet["free"], [[0.25], [0], [0.5]])
    assert_array_equal(packet["slopes"], [[-0.25], [0], [0]])
    assert_array_equal(packet["mode"][0], 0.5)
    # The packet stores CV in binary32. Residuals cancel in binary64.
    assert_allclose(packet["cv"], [1 / np.sqrt(6), 0, 0], rtol=6e-8, atol=0)
    residual = packet["residual"][0]
    assert_allclose(
        np.sort(residual[:, 0]), [-0.5, *([0] * 7), 0.5], rtol=0, atol=2e-16
    )
    assert_allclose(residual.sum(axis=1), 0, rtol=0, atol=2e-16)
    diameters = (
        np.array([1.5, 2.5, 3.5, 4, 2]) * (6 * _KG / (2000 * np.pi))
    ) ** (1 / 3)
    assert_allclose(
        packet["target"],
        [
            (diameters[0] + 2 * diameters[1] + 3 * diameters[2]) / 6,
            diameters[3],
            (diameters[3] + diameters[4]) / 2,
        ],
        rtol=_RTOL,
        atol=0,
    )


def test_trace_species_keeps_a_share_without_filling_empty_slots():
    """Apportion synthetic dry material and water independently.

    Particula contributors (2026), occupied shares and stable remainders
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/composition.py#L12-L102

    Each occupied slot gets one of 65535 shares before proportional
    allocation. A splits 1:3, so the last share goes to the 3/4 slot.
    B's 2⁻²⁰ trace receives just the reserved share. Water splits
    equally, so the earlier wet slot gets the odd share. Row two has
    only B. Units are kg and the independent fraction is binary32.

    In units of one mass unit divided by 2000 kg/m³, volumes 4+t,
    2 and 1-t carry dry masses 2+t, 4 and 1-t respectively (t is the
    trace). The parcel mean weights sphere diameters by these masses.
    """
    trace = 2.0**-20
    dry = np.array([[2, trace], [0, 2], [1, 0], [0, 1 - trace], [1, 0]]) * _KG
    packet = dict(
        registry=np.array([5, 9]),
        rho=np.array([1000.0, 2000.0]),
        _order=np.array([2, 0, 4, 3, 1]),
        row=np.array([0, 0, 0, 1]),
        count=np.array([1, 2, 1, 1]),
        water=np.array([1, 0, 1, 0]) * _KG,
        dom=np.array([0, 0, 1, 1]),
    )
    composition._pack_row_inventories(packet, dry)
    assert_array_equal(packet["total"], np.array([5, 2]) * _KG)
    assert_array_equal(packet["water"], np.array([2, 0]) * _KG)
    assert_array_equal(packet["dom"], [0, 1])
    assert_array_equal(packet["slope_dom"], [0, 0, 1, 1])
    volumes = np.array([4 + trace, 2, 1 - trace]) * (_KG / 2000)
    diameters = (6 * volumes / np.pi) ** (1 / 3)
    mean = np.dot([2 + trace, 4, 1 - trace], diameters) / 7
    assert_allclose(packet["parcel_d"], mean, rtol=_RTOL, atol=0)
    assert_allclose(packet["free"], [[0.2], [0]], rtol=6e-8, atol=0)
    assert_array_equal(
        packet["shares"],
        [
            [[16384, 0, 32768], [49151, 1, 0], [0, 65534, 32767]],
            [[0, 65535, 0], [0, 0, 0], [0, 0, 0]],
        ],
    )


def test_decode_fifth_subgroup_by_species_remainder():
    """Recover a synthetic omitted slot without using the packet encoder.

    Particula contributors (2026), subgroup inventory recovery
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/composition.py#L105-L150

    A and B have 45 and 15 mass units. Blocks of 4369 shares give 1/15
    of a species, so A contributes 3,6,9,12,15 and B contributes
    5,4,3,2,1. Water splits into 15 equal units. The independent
    coordinate names the species opposite the stored slope reference.
    Row two starts afresh with only B and no liquid.
    """
    packet = dict(
        rho=np.array([1000, 2000]),
        total=np.array([60, 7]) * _KG,
        free=np.array([[0.25], [0.0]]),
        dom=np.array([0, 1]),
        slope_dom=np.array([1, 0, 0, 0, 0, 1]),
        water=np.array([15, 0]) * _KG,
        row=np.array([0, 0, 0, 0, 0, 1]),
        shares=np.array(
            [
                [[1, 5, 0], [2, 4, 2], [3, 3, 1], [4, 2, 5]],
                [[0, 15, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            ],
            dtype=np.uint16,
        )
        * 4369,
    )
    decoded = composition._get_subgroup_inventories(packet)
    assert_array_equal(decoded["dom"], [1, 0, 0, 0, 0, 1])
    assert_allclose(
        decoded["total"],
        np.array([8, 10, 12, 14, 16, 7]) * _KG,
        rtol=_RTOL,
        atol=0,
    )
    assert_allclose(
        decoded["water"], np.array([0, 2, 1, 5, 7, 0]) * _KG, rtol=_RTOL, atol=0
    )
    assert_allclose(
        decoded["free"][:, 0],
        [3 / 8, 4 / 10, 3 / 12, 2 / 14, 1 / 16, 0],
        rtol=_RTOL,
        atol=0,
    )


def test_repair_conserves_each_species_in_affected_subgroups():
    """Restore two invalid synthetic draws without mixing their inventories.

    Particula contributors (2026), subgroup mass repair
    https://github.com/uncscode/particula/blob/ba2e0550357128b04e75557995d7534b91d80fe9/particula/particles/_statistical/composition.py#L295-L327

    Replace the negative draw by the subgroup mean (2,3,0). This
    splits A in ratio 2:5 and B in ratio 3:2. Replacing a massless
    member in the second pair leads to a 1:2 split for both present
    species. Preserve every structural zero and leave the valid pair
    untouched even if its target A total differs by one rounding step.
    """
    dry = (
        np.array(
            [[-1, 4, 0], [5, 2, 0], [0, 0, 0], [0, 4, 8], [2, 0, 1], [1, 2, 3]]
        )
        * _KG
    )
    target = np.array([[4, 6, 0], [0, 4, 8], [3, 2, 4]]) * _KG
    target[2, 0] = np.nextafter(target[2, 0], np.inf)
    untouched = dry[4:].copy()
    repaired = composition._repair_member_masses(
        dry,
        target,
        np.repeat([0, 1, 2], 2),
        np.array([0, 2, 4]),
        np.array([2, 2, 2]),
    )
    assert_allclose(
        repaired.reshape(3, 2, 3).sum(1), target, rtol=_RTOL, atol=0
    )
    assert_allclose(
        repaired[:4],
        np.array(
            [
                [8 / 7, 18 / 5, 0],
                [20 / 7, 12 / 5, 0],
                [0, 4 / 3, 8 / 3],
                [0, 8 / 3, 16 / 3],
            ]
        )
        * _KG,
        rtol=_RTOL,
        atol=0,
    )
    assert_array_equal(repaired[4:], untouched)
