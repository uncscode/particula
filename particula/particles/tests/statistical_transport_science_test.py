"""Analytical checks for closed exchange and direct parcel transport."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.particles import (
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical.transport_layout import (
    _get_mandatory_starts,
    _move_boundary,
)
from particula.particles.statistical_exchange import (
    StatisticalExchange,
    _group_products,
    mix_statistical_particles,
)
from particula.particles.tests.statistical_transport_test import _fit_parcel

# Exact singleton fits and binary count fractions. Allow a few fp64 operations
# on kilograms, with no absolute floor that could hide a missing material.
RTOL = 2e-14


def test_parallel_routes_share_one_donor_budget():
    """Sum simultaneous fluxes against the initial count.

    Particula (2026), Closed statistical exchange
    https://particula.science/guide/gpu/support/#closed-statistical-exchange
    In a synthetic 2 s step, box 41 sends 1/8 + 1/4 to 9 and 1/2 to 3.
    Only the original particles in 9 can travel on to 3 during this step.
    """
    routes = ((41, 9, 1 / 16), (41, 3, 1 / 4), (9, 3, 1 / 8), (41, 9, 1 / 8))
    transfer = StatisticalExchange(routes).matrix((9, 41, 3), 2)
    assert_array_equal(
        transfer, [[0.75, 0.375, 0], [0, 0.125, 0], [0.25, 0.5, 1]]
    )
    with pytest.raises(ValueError, match="overdraw"):
        StatisticalExchange(routes + ((41, 3, 0.125),)).matrix((9, 41, 3), 2)


def test_product_centers_weight_flanks_by_physical_count():
    """Recover member wet mass from extensive flank masses.

    Particula (2026), Closed statistical exchange
    https://particula.science/guide/gpu/support/#closed-statistical-exchange
    Synthetic origin 8 carries 1.5 + 15 attograms on 0.5 + 2.5 members.
    Its mean must give back the original kg when multiplied by three.
    Origin 2 is interleaved and contributes to a separate balance.
    """
    _, group, center = _group_products(
        np.array([8, 2, 8]),
        np.array([1.5, 8, 15]) * 1e-21,
        np.array([0.5, 4, 2.5]),
    )
    assert_allclose(
        center[group], np.array([5.5, 2, 5.5]) * 1e-21, rtol=RTOL, atol=0
    )


def test_closed_mixture_conserves_each_donor_column():
    """Distinguish conserved counts from conserved concentrations.

    Particula (2026), Closed statistical exchange
    https://particula.science/guide/gpu/support/#closed-statistical-exchange
    Synthetic boxes exchange two of eight and one of two members. Thus
    seven and three remain in 0.25 and 2 m³. Transposing the matrix would
    conserve a uniform input but create members from these unequal counts.
    """
    sources = [
        _fit_parcel(
            ("salt",),
            (1,),
            [[1e-18, water]],
            [charge],
            volume,
            1,
            0,
            weights=[count],
        )
        for water, charge, volume, count in [
            (2e-18, -1, 0.25, 8),
            (5e-18, 2, 2, 2),
        ]
    ]
    particles = StatisticalParticleData(
        tuple(source.boxes[0] for source in sources),
        ("salt",),
        np.array([0.25, 2.0]),
        1,
        0,
        (41, 9),
    )
    weights = np.array([[0.75, 0.5], [0.25, 0.5]])
    with pytest.raises(ValueError, match="transfer weights"):
        mix_statistical_particles(particles, weights.T)
    result = mix_statistical_particles(particles, weights)
    assert_array_equal(result.number_density, [28, 1.5])
    assert_array_equal(result.charge_inventory, [-4, 0])
    assert_allclose(
        result.water_mass_inventory,
        np.array([17, 9]) * 1e-18,
        rtol=RTOL,
        atol=0,
    )
    assert_array_equal(particles.number_density, [32, 1])


@pytest.fixture
def mixed_pair():
    """Move 1.5 synthetic negative members into three positive ones."""
    donor = _fit_parcel(
        ("organic", "salt"),
        (7, 2),
        [[3e-18, 1e-18, 8e-18]],
        [-2],
        0.25,
        1,
        1,
        weights=[6],
    )
    receiver = _fit_parcel(
        ("salt",), (2,), [[32e-18, 2e-18]], [1], 2, 1, 1, weights=[3]
    )
    pair = StatisticalParticleTransport.from_populations(donor, receiver)
    pair.exchange(0, 0.25)
    return pair


def test_return_flow_transfers_only_the_current_charge(mixed_pair):
    """Return half a neutral mixture without changing either net charge.

    Particula (2026), Regroup a fitted parcel
    https://particula.science/guide/data-model/construction/
    The synthetic receiver has 3 - 2(1.5) = 0 elementary charges.
    Returning 2.25 particles raises the donor count to 6.75 while leaving
    its charge at -9. Each count density uses the local air volume.
    """
    mixed_pair.exchange(1, 0.5)
    for index, expected in enumerate([(6.75, 27, -9), (2.25, 1.125, 0)]):
        inventory = mixed_pair.get_inventory(index)
        assert (
            inventory["number"],
            inventory["number_density"],
            inventory["charge"],
        ) == expected


def test_opposite_charge_rows_keep_their_own_liquid(mixed_pair):
    """Resolve signed elementary charge and liquid kg before cancellation.

    Particula (2026), Regroup a fitted parcel
    https://particula.science/guide/data-model/construction/
    The 1.5 synthetic arrivals carry 8e-18 kg of water and -2
    charges each. Three residents carry 2e-18 kg and +1 each. Total
    charge alone cannot detect a swap between the two populations.
    """
    rows = mixed_pair.get_row_inventories(1)
    order = np.argsort(rows["number"])
    assert_array_equal(rows["number"][order], [1.5, 3])
    assert_array_equal(rows["charge"][order], [-3, 3])
    assert_allclose(rows["water"][order], [12e-18, 6e-18], rtol=RTOL, atol=0)


def test_dry_size_and_composition_cuts_after_exchange(mixed_pair):
    """Integrate two synthetic point masses on independent dry axes.

    Particula (2026), Statistical particle storage
    https://particula.science/guide/data-model/construction/#statistical-particle-storage
    From sphere volume pi D³/6 = sum(m/rho), dry densities 1470 and
    1420 kg/m³ give about 174 and 350 nm. Only the smaller members pass
    200 nm, even though their water alone would exceed that diameter.
    Their dry salt and organic shares are exactly 1/4 and 3/4.
    """
    curves = mixed_pair.get_distributions(1, [200e-9, 500e-9], [0.25, 0.75, 1])
    assert mixed_pair.species == ("salt", "organic")
    assert_array_equal(curves["number"], [1.5, 4.5])
    assert_allclose(curves["dry_mass"], [6e-18, 102e-18], rtol=RTOL, atol=0)
    assert_allclose(
        curves["species_by_size"],
        np.array([[1.5, 97.5], [4.5, 4.5]]) * 1e-18,
        rtol=RTOL,
        atol=0,
    )
    assert_allclose(
        curves["species_by_fraction"],
        np.array([[1.5, 1.5, 97.5], [0, 4.5, 4.5]]) * 1e-18,
        rtol=RTOL,
        atol=0,
    )


def test_native_handoff_preserves_material_density_and_mass(mixed_pair):
    """Align synthetic dry masses with material IDs and liquid separately.

    Particula (2026), Regroup a fitted parcel
    https://particula.science/guide/data-model/construction/
    In the receiver's 2 m³ the salt contribution is (3*32 + 1.5*1)
    and organic is 1.5*3 in units of 1e-18 kg. Reordering by ID must
    also move the densities, or subsequent particle volumes change.
    """
    particles = mixed_pair.to_statistical_particles(1)
    assert particles.species == ("salt", "organic")
    assert_array_equal(particles.density, [1420, 1470])
    assert_allclose(
        particles.species_mass_density,
        [[48.75e-18, 2.25e-18]],
        rtol=RTOL,
        atol=0,
    )
    assert_allclose(particles.water_mass_inventory, [18e-18], rtol=RTOL, atol=0)


def test_wet_size_classes_use_dry_and_liquid_volume():
    """Separate both wet thresholds even for identical dry cores.

    Particula (2026), Regroup a fitted parcel
    https://particula.science/guide/data-model/construction/
    Synthetic 1.8 µm cores have dry volume pi D³/6. Fill the difference
    to each wet volume with water at 1000 kg/m³. At 2.1 µm neither
    component alone reaches the 2 µm boundary. A single receiving core
    row forces all compatible members to share it or a buffer row.
    """
    core = np.pi / 6 * (1.8e-6) ** 3
    wet = np.pi / 6 * (np.array([1.9, 2.1, 99, 101]) * 1e-6) ** 3
    donor = _fit_parcel(
        ("salt",),
        (2,),
        np.column_stack((np.full(4, 1420 * core), 1000 * (wet - core))),
        np.zeros(4),
        1,
        4,
        0,
        weights=[1, 2, 4, 8],
    )
    empty = _fit_parcel(("salt",), (2,), [[0, 0]], [0], 1, 1, 3, weights=[0])
    pair = StatisticalParticleTransport.from_populations(donor, empty)
    pair.exchange(0, 1)
    assert_array_equal(
        np.sort(pair.get_row_inventories(1)["number"]), [1, 6, 8]
    )


def test_cloud_target_counts_transferred_members():
    """Resolve the interior of the cloud allocation curve.

    Particula (2026), Regroup a fitted parcel
    https://particula.science/guide/data-model/construction/
    One synthetic droplet (1e-14 kg of water, diameter above 2 µm)
    joins 49 dry particles, themselves larger than 2 µm. Only one in 50
    counts as cloud. This is a quarter of the 8% saturation fraction.
    The cubic with flat tangents at (0,0) and (1,1) gives 5/32 there.
    """
    wet = _fit_parcel(
        ("salt",), (2,), [[1e-18, 1e-14]], [0], 1, 1, 0, weights=[4]
    )
    dry = _fit_parcel(("salt",), (2,), [[1e-14, 0]], [0], 1, 1, 1, weights=[49])
    pair = StatisticalParticleTransport.from_populations(wet, dry)
    pair.exchange(0, 0.25)
    assert pair.regroup(1, threshold=0).gap == 40 * (5 / 32)


def test_diameter_cap_is_joint_across_active_members():
    """Prevent a chain of close neighbours from spanning a broad mode.

    Particula (2026), Regroup a fitted parcel
    https://particula.science/guide/data-model/construction/
    Synthetic 100, 108 and 116 nm representatives differ by less than
    10% pairwise along the chain but span 16% together. An unoccupied
    40 nm class cannot consume any of that range.
    """
    starts = _get_mandatory_starts(
        np.array([False, True, True, True]),
        np.zeros(4, dtype=int),
        np.array([40, 100, 108, 116]) * 1e-9,
        ratio=1.10,
        limit=8,
    )
    assert_array_equal(starts, [False, True, False, True])


def test_regroup_cannot_merge_across_charge_classes():
    """Spend a row on a compatible merge even when mixing charges costs less.

    Particula (2026), Regroup a fitted parcel
    https://particula.science/guide/data-model/construction/
    Synthetic charge-pure rows have equal dry diameters. Only the last
    two have matching charge. Reducing three rows to two must leave
    the negative class separate despite its low allocation priority.
    """
    starts = np.ones(3, dtype=bool)
    moved = _move_boundary(
        [np.array([i]) for i in range(3)],
        starts,
        np.array([0.01, 0.04, 0.95]),
        np.array([-1, 1, 1]),
        np.full(3, 100e-9),
        ratio=1.10,
        limit=8,
        core=2,
    )
    assert moved
    assert_array_equal(starts, [True, True, False])
