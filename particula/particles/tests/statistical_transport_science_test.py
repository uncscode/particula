"""Analytical checks for closed exchange and direct parcel transport."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import Aerosol
from particula.gas import EnvironmentData, GasData
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical.transport_layout import (
    _get_mandatory_starts,
    _move_boundary,
)
from particula.particles.properties.ccn import CCNConfig, evaluate_ccn
from particula.particles.statistical_exchange import (
    StatisticalExchange,
    _close_exchange_counts,
    _group_products,
    _pack_exchange_counts,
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


def test_shared_flank_sum_preserves_one_member():
    """Both endpoints round-trip at weight 45 but their relative sum does not."""
    counts = np.array([[0.0, 45.0], [0.375, 0.625], [0.0, 47.0]])
    rows = np.array([0, 0, 1])
    weights = np.array([45.0, 47.0])
    relative = _pack_exchange_counts(
        counts, counts.sum(1), rows, weights, np.ones((*counts.shape, 1))
    )
    assert_array_equal(relative * weights[rows, None], counts)
    assert_array_equal(relative.sum(1) * weights[rows], [45.0, 1.0, 47.0])
    assert weights[1] == 47.0


def test_shared_row_population_sums_each_subgroup_first():
    """Already sorted flanks still need the packet's two reductions."""
    totals = np.array([36.0, 11.0, 50.0, 8.0])
    counts = np.column_stack((np.zeros(4), totals))
    masses = np.zeros((4, 2, 2))
    masses[:, 1, 0] = np.arange(1, 5) * 1e-18
    masses[:, 1, 1] = (
        np.array([31, 16, 31, 23]) * np.finfo(float).smallest_subnormal
    )
    groups = np.array([0, 1, 1, 2])
    weights = np.array([36.0])
    relative = _pack_exchange_counts(
        counts,
        totals,
        np.zeros(4, dtype=int),
        weights,
        masses,
        edge_group=groups,
    )
    assert_array_equal(relative * weights[0], counts)
    published = np.bincount(groups, weights=relative.sum(1))
    assert published.sum() * weights[0] == 105.0


def _range_parcels(masses, counts, *, water_index=None, charge=None):
    """Fit one point in each box for the float64 storage limits."""
    species = ("dry", "trace", "other")[
        : len(masses[0]) - int(water_index is not None)
    ]
    density = np.full(len(masses[0]), 1500.0)
    if water_index is not None:
        density[water_index] = 1000.0
    resolved = ParticleData(
        masses=np.array(masses)[:, None, :],
        population=np.array(counts)[:, None],
        density=density,
        charge=np.zeros((len(counts), 1))
        if charge is None
        else np.asarray(charge, dtype=float)[:, None],
        volume=np.ones(len(counts)),
        distribution_type="particle_resolved",
    )
    return StatisticalParticleData.from_resolved(
        resolved,
        species=species,
        water_index=water_index,
        capacity=1,
        buffer_capacity=0,
    )


@pytest.mark.parametrize(
    "mass,count",
    [(1.0, 1e-16), (10.0, 1e-16), (10.0, 1.0), (10.0, np.nextafter(1.0, 0.0))],
)
def test_shared_row_transition_range(mass, count):
    """A trial weight can exceed float64 even for finite dry inventories."""
    particles = _range_parcels([[1e-18, 0.0], [mass, 0.0]], [1e308, count])
    with np.errstate(over="raise", invalid="raise"):
        StatisticalExchange(((1, 0, 1.0),)).apply(particles, 1.0)
    box = particles.boxes[0]
    nodes = box.packet["node_count"]
    assert_array_equal(nodes.sum(1) * box.weight[0], [1e308, count])
    assert box.weight[0] <= count / np.finfo(float).tiny
    # The receiver dominates the total, so check donor mass separately.
    dry = (nodes * box.packet["node_mass"][:, :, 0]).sum(1)
    assert dry[1] * box.weight[0] == count * mass
    np.testing.assert_array_max_ulp(
        particles.species_mass_inventory[0, 0], 1e308 * 1e-18, maxulp=1
    )
    assert_array_equal(particles.population[:, 0], [1e308, 0.0])
    assert np.isfinite(box.packet["target"]).all()


def test_shared_row_transition_moment_overflow_rolls_back():
    """A finite trial cannot make a genuinely overflowing moment valid."""
    counts = [1e308, 1e-16, 49.0, np.finfo(float).tiny]
    particles = _range_parcels(
        [[1e-18], [10.0], [6.630141492790389e231], [1.2]], counts
    )
    original = particles.boxes
    inventory = particles.species_mass_inventory.copy()
    # The last endpoint caps the weight at one, which overflows the
    # diameter moment of the 49-member group.
    exchange = StatisticalExchange(((1, 0, 1.0), (2, 0, 1.0), (3, 0, 1.0)))
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(FloatingPointError, match="overflow"):
            exchange.apply(particles, 1.0)
    assert particles.boxes is original
    assert_array_equal(particles.population[:, 0], counts)
    assert_array_equal(particles.species_mass_inventory, inventory)


@pytest.mark.parametrize(
    "local,multiple",
    [(49, None), (49, 20), (49, 49), (49, 49.9), (49, 50), (64, 20)],
)
@pytest.mark.parametrize("trace", [0, 1])
def test_shared_row_diameter_moment_range(multiple, trace, local):
    """Weight 32 overflows the moment and 64 can lose a normal endpoint."""
    mass = 6.630141492790389e231
    if multiple == 20:
        mass *= 0.5
    masses, counts, edges = (
        [[mass], [0.9 * mass]],
        [float(local), 2.0],
        [(1, 0, 0.5)],
    )
    if multiple:
        masses.append([1.2])
        counts.append(multiple * np.finfo(float).tiny)
        edges.append((2, 0, 1.0))
    unit = np.finfo(float).smallest_subnormal
    if trace:
        masses = [[m[0], unit if i == 0 else 0.0] for i, m in enumerate(masses)]
    particles = _range_parcels(masses, counts)
    with np.errstate(over="raise", invalid="raise"):
        if local == 64 and trace:
            # A finite moment requires a weight above 19, the endpoint
            # at most 20. No whole number of trace units in that interval
            # can scale back to 64. The detached candidate must fail.
            original = particles.boxes
            with pytest.raises(FloatingPointError, match="overflow"):
                StatisticalExchange(tuple(edges)).apply(particles, 1.0)
            assert particles.boxes is original
            assert_array_equal(particles.population[:, 0], counts)
            assert particles.species_mass_inventory[0, 1] == local * unit
            return
        StatisticalExchange(tuple(edges)).apply(particles, 1.0)
    assert_array_equal(particles.population[:2, 0], [local + 1, 1])
    assert_allclose(
        particles.species_mass_inventory[:2, 0],
        np.array([local + 0.9, 0.9]) * mass,
        rtol=RTOL,
        atol=0,
    )
    box = particles.boxes[0]
    assert np.isfinite(box.packet["target"]).all()
    if trace:
        assert particles.species_mass_inventory[0, 1] == local * unit
    assert_array_equal(
        box.packet["node_count"].sum(1) * box.weight[0],
        [local, 1.0, *counts[2:]],
    )
    if multiple:
        assert particles.population[2, 0] == 0
        assert box.packet["node_count"][-1, 1] >= np.finfo(float).tiny


@pytest.mark.parametrize("water_index", [None, 1])
@pytest.mark.parametrize(
    "local,units", [(49, 50), (49, 51), (49, 65), (49, 100), (47, 50)]
)
def test_shared_row_incoming_trace_moment(water_index, local, units):
    """An incoming trace can require a scale above the old receiver weight."""
    mass = 6.630141492790389e231
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [[mass, 0.0], [0.9 * mass, units * unit]],
        [float(local), 2.0],
        water_index=water_index,
    )
    with np.errstate(over="raise", invalid="raise"):
        StatisticalExchange(((1, 0, 0.5),)).apply(particles, 1.0)
    box = particles.boxes[0]
    assert np.isfinite(box.packet["target"]).all()
    assert_array_equal(
        box.packet["node_count"].sum(1) * box.weight[0], [local, 1]
    )
    assert_array_equal(particles.population[:, 0], [local + 1, 1])
    assert_allclose(
        particles.species_mass_inventory[:, 0],
        np.array([local + 0.9, 0.9]) * mass,
        rtol=RTOL,
        atol=0,
    )
    trace = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(trace / unit, [units, units])


@pytest.mark.parametrize("water_index", [None, 1])
@pytest.mark.parametrize(
    "counts,units",
    [
        ([2.5, 1.0, 1.0], [0, 3, 2]),
        ([49.3, 49.0, 49.0], [0, 1, 1]),
        ([49.4, 1.0, 49.0], [0, 51, 38]),
    ],
)
def test_shared_row_trace_sum_before_weight(water_index, counts, units):
    """Scaling the row sum can lose a unit even when each flank is exact."""
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [
            [mass, n * unit]
            for mass, n in zip([1e-18, 2e-18, 3e-18], units, strict=True)
        ],
        counts,
        water_index=water_index,
    )
    expected = np.array(counts) * units
    StatisticalExchange(((1, 0, 1.0), (2, 0, 1.0))).apply(particles, 1.0)
    box = particles.boxes[0]
    nodes = box.packet["node_count"]
    assert_array_equal(nodes.sum(1) * box.weight[0], counts)
    assert_array_equal(particles.population[:, 0], [sum(counts), 0, 0])
    stored = (box.packet["node_mass"][:, :, 1] * nodes).sum(1)
    assert_array_equal(stored * box.weight[0] / unit, expected)
    trace = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(trace / unit, [expected.sum(), 0, 0])


@pytest.mark.parametrize("water_index", [None, 1])
@pytest.mark.parametrize(
    "counts,units",
    [
        ([57.0, 95.0, 54.0], [3, 28, 24]),
        ([37.0, 30.0, 51.0, 7.0], [43, 25, 45, 14]),
        ([57.0, 95.0, 54.0], [0, 0, 0]),
    ],
)
def test_shared_row_published_population(water_index, counts, units):
    """Receiver-first flanks publish their subgroups in origin order."""
    unit = np.finfo(float).smallest_subnormal
    masses = [[(i + 1) * 1e-18, n * unit] for i, n in enumerate(units)]
    particles = _range_parcels(masses, counts, water_index=water_index)
    last = len(counts) - 1
    edges = tuple((i, last, 1.0) for i in range(last))
    StatisticalExchange(edges).apply(particles, 1.0)
    box = particles.boxes[last]
    assert_array_equal(
        box.packet["node_count"].sum(1) * box.weight[0],
        [counts[-1], *counts[:-1]],
    )
    trace = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(trace / unit, [0.0] * last + [np.dot(counts, units)])
    assert_array_equal(particles.population[:, 0], [0.0] * last + [sum(counts)])


@pytest.mark.parametrize("water_index", [None, 1])
@pytest.mark.parametrize(
    "order",
    [[0, 1, 2, 3, 4], [2, 4, 1, 3, 0], [0, 1, 2, 4, 3]],
)
def test_shared_row_fractional_target(water_index, order):
    """The physical target rounds to 10.625 in every subgroup order."""
    unit = np.finfo(float).smallest_subnormal
    counts = np.array([0.2, 3.5, 3.65, 4.6, 0.6])
    masses = np.column_stack(
        (np.arange(1, 6) * 1e-18, np.array([32, 35, 39, 46, 12]) * unit)
    )
    particles = _range_parcels(
        masses[order], counts[order], water_index=water_index
    )
    receiver = order.index(4)
    edges = tuple(
        (order.index(i), receiver, rate)
        for i, rate in enumerate([0.5, 1.0, 0.5, 1.0])
    )
    StatisticalExchange(edges).apply(particles, 1.0)
    box = particles.boxes[receiver]
    assert_array_equal(
        np.sort(box.packet["node_count"].sum(1) * box.weight[0]),
        [0.1, 0.6, 1.825, 3.5, 4.6],
    )
    trace = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(trace / unit, np.array([3, 0, 71, 0, 416])[order])
    assert_array_equal(
        particles.population[:, 0],
        np.array([0.1, 0.0, 1.825, 0.0, 10.625])[order],
    )


def test_shared_row_target_overflow_preserves_finite_flanks():
    """The tiny incoming flank forces a trial on a row too large to sum."""
    counts = [1.7e308, 1.7e308, 1e-16]
    particles = _range_parcels([[1e-18], [2e-18], [10.0]], counts)
    StatisticalExchange(((1, 0, 1.0), (2, 0, 1.0))).apply(particles, 1.0)
    box = particles.boxes[0]
    assert_array_equal(box.packet["node_count"].sum(1) * box.weight[0], counts)
    assert np.isfinite(particles.species_mass_inventory).all()


@pytest.mark.parametrize("water_index", [None, 1])
def test_shared_row_trace_crosses_normal_range(water_index):
    """Four subnormal stored amounts sum beyond one-unit spacing."""
    from fractions import Fraction

    counts = [48.0, 32.0, 50.0, 29.0]
    trace = [
        1.0082365921360756e-308,
        1.5123548882041115e-308,
        9.67907128450632e-309,
        1.668805393880402e-308,
    ]
    expected = sum(
        Fraction(m) * Fraction(n) for m, n in zip(trace, counts, strict=True)
    )
    particles = _range_parcels(
        np.column_stack((np.arange(1, 5) * 1e-18, trace)),
        counts,
        water_index=water_index,
    )
    StatisticalExchange(((0, 3, 1.0), (1, 3, 1.0), (2, 3, 1.0))).apply(
        particles, 1.0
    )
    inventory = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(inventory, [0, 0, 0, float(expected)])
    assert particles.population[3, 0] == 159.0


@pytest.mark.parametrize(
    "counts,trace,retained",
    [
        ([56, 32, 16], [36, 42, 12], 0.75),
        ([56, 32, 16], [36, 42, 12], 0.375),
        ([118, 61, 134], [2, 49, 40], 0.75),
        ([127, 26, 46], [57, 36, 46], 0.6),
    ],
)
def test_shared_row_retained_population(counts, trace, retained):
    """Scaling a valid weight can change the row sum but no flank."""
    unit = np.finfo(float).smallest_subnormal
    counts = np.array(counts, dtype=float)
    trace = np.array(trace)
    particles = _range_parcels(
        np.column_stack((np.arange(1, 4) * 1e-18, trace * unit)), counts
    )
    StatisticalExchange(((1, 0, 1.0), (2, 0, 1.0))).apply(particles, 1.0)
    assert particles.population[0, 0] == counts.sum()
    weight = particles.boxes[0].weight[0]
    StatisticalExchange(((0, 1, 1 - retained),)).apply(particles, 1.0)
    box = particles.boxes[0]
    if retained == 0.6:
        # Scaling 199 by float64 0.6 needs rounding. The flank sum may
        # differ by one step without warranting a new storage weight.
        assert box.weight[0] == weight * retained
    assert_array_equal(
        box.packet["node_count"].sum(1) * box.weight[0], counts * retained
    )
    shares = np.array([retained, 1 - retained, 0.0])
    assert_array_equal(particles.population[:, 0], counts.sum() * shares)
    assert_array_equal(
        particles.species_mass_inventory[:, 1] / unit,
        np.rint((counts @ trace) * shares),
    )


def test_shared_row_reunited_subgroup_count():
    """After growth the 42 and 6 flanks carry one subgroup's charge."""
    unit = np.finfo(float).smallest_subnormal
    totals = np.array([78.0, 42.0, 35.0, 6.0])
    groups = np.array([1, 0, 2, 0])
    weights = np.array([78.0])
    masses = np.zeros((4, 2, 2))
    masses[:, 1, 0] = np.arange(1, 5) * 1e-18
    masses[:, 1, 1] = np.array([44, 38, 2, 38]) * unit
    relative = _pack_exchange_counts(
        np.column_stack((np.zeros(4), totals)),
        totals,
        np.zeros(4, dtype=int),
        weights,
        masses,
        edge_group=groups,
    )
    published = np.bincount(groups, weights=relative.sum(1))
    assert_array_equal(relative.sum(1) * weights[0], totals)
    assert_array_equal(published * weights[0], [48, 78, 35])
    assert published.sum() * weights[0] == 161


@pytest.mark.parametrize(
    "counts,trace,charge,retained",
    [
        ([106, 72, 15, 0], [1, 2, 60, 0], [3, -4, -2, 0], 0.375),
        ([106, 72, 15, 0], [1, 2, 60, 0], [0, 1, 0, 0], 0.375),
        ([176, 288, 48, 0], [18, 5, 3, 0], [0, 1, 0, 0], 0.75),
    ],
)
@pytest.mark.parametrize("water_index", [None, 1])
def test_shared_row_retained_subgroup_charge(
    counts, trace, charge, retained, water_index
):
    """Retained flanks must sum to exactly 27 or 216 charged members."""
    from particula.dynamics import CondensationIsothermal, MassCondensation
    from particula.dynamics.condensation.species_mapping import (
        CondensationSpeciesMap,
    )
    from particula.gas.vapor_pressure_strategies import (
        ConstantVaporPressureStrategy,
    )
    from particula.particles import ActivityIdealMass, SurfaceStrategyVolume

    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        np.column_stack(([1e-18, 2e-18, 3e-18, 0.0], np.array(trace) * unit)),
        np.array(counts, dtype=float),
        charge=charge,
        water_index=water_index,
    )
    StatisticalExchange(((1, 3, 0.125),)).apply(particles, 1.0)
    # Different growth keeps two flanks within the same charged origin.
    growth = MassCondensation(
        CondensationIsothermal(
            molar_mass=0.1,
            update_gases=False,
            species_map=CondensationSpeciesMap(("dry",), ((0, 0),)),
            activity_strategy=ActivityIdealMass(),
            surface_strategy=SurfaceStrategyVolume(),
            vapor_pressure_strategy=ConstantVaporPressureStrategy(1e-12),
        ),
        statistical_water_index=water_index,
    )
    growth.execute(
        Aerosol(
            particles=particles,
            gas=GasData(
                name=["dry"],
                molar_mass=np.array([0.1]),
                concentration=np.array([[0.0], [0.0], [0.0], [1e-6]]),
                partitioning=np.array([True]),
            ),
            environment=EnvironmentData(
                temperature=np.full(4, 298.15),
                pressure=np.full(4, 101325.0),
                saturation_ratio=np.array([[0.0], [0.0], [0.0], [2.0]]),
            ),
        ),
        1e-3,
    )
    StatisticalExchange(((1, 0, 1.0), (3, 0, 1.0), (2, 0, 1.0))).apply(
        particles, 1.0
    )
    shares = np.array([retained, 1 - retained, 0.0, 0.0])
    total_charge = np.dot(charge, counts)
    assert particles.charge_inventory[0] == total_charge
    StatisticalExchange(((0, 1, 1 - retained),)).apply(particles, 1.0)
    flanks = [counts[0], counts[1] * 0.875, counts[2], counts[1] * 0.125]
    for box, share in zip(particles.boxes[:2], shares[:2], strict=True):
        assert_array_equal(
            box.packet["node_count"].sum(1) * box.weight[0],
            np.array(flanks) * share,
        )
    assert_array_equal(particles.population[:, 0], sum(counts) * shares)
    inventory = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(
        inventory / unit, np.rint(np.dot(counts, trace) * shares)
    )
    assert_array_equal(particles.charge_inventory, total_charge * shares)


@pytest.mark.parametrize("scale", [1.5, 3.0])
def test_shared_row_repaired_product_overflow(scale):
    """A finite stored split can overflow when scaled back to members."""
    maximum = np.finfo(float).max
    relative = maximum / scale * np.array([[0.4, 0.6]])
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(ValueError, match="unrepresentable"):
            _close_exchange_counts(
                relative, np.array([maximum]), np.array([scale])
            )


@pytest.mark.parametrize("receiver", [1e308, 1.2e308])
def test_shared_row_nonfinite_trial_rolls_back(receiver):
    """A subunit scale can overflow the receiving flank during refinement."""
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [[1e-18, unit], [2e-18, unit], [3e-18, unit], [4e-18, 0.0]],
        [3.0, 3.0, 3.0, receiver],
    )
    StatisticalExchange(((1, 0, 1.0), (2, 0, 1.0))).apply(particles, 1.0)
    original = particles.boxes
    before = particles.species_mass_inventory.copy()
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(ValueError, match="unrepresentable"):
            StatisticalExchange(((0, 3, 0.5),)).apply(particles, 1.0)
    assert particles.boxes is original
    assert_array_equal(particles.population[:, 0], [9, 0, 0, receiver])
    assert_array_equal(particles.species_mass_inventory, before)


@pytest.mark.parametrize(
    "counts,trace,water,expected",
    [
        ([10.5, 11.0], [1, 7], [7, 0], [88, 74]),
        ([7.0, 21.0, 36.5, 59.5], [9, 8, 12, 4], [8, 12, 3, 2], [907, 536]),
        # The ordinary trials can exhaust the budget. Unit storage loses
        # half units before summation, while a half-unit scale keeps them.
        (
            [14.0, 2.5, 13.0, 28.5, 4.0],
            [13, 8, 1, 7, 0],
            [3, 9, 7, 11, 3],
            [414, 481],
        ),
    ],
)
def test_shared_row_mixed_trace_progress(counts, trace, water, expected):
    """A stalled trace must not override progress elsewhere on its row."""
    unit = np.finfo(float).smallest_subnormal
    masses = [[0.0, 0.0, 0.0]] + [
        [(i + 1) * 1e-18, dry * unit, wet * unit]
        for i, (dry, wet) in enumerate(zip(trace, water, strict=True))
    ]
    particles = _range_parcels(masses, [0.0, *counts], water_index=2)
    edges = tuple((i, 0, 1.0) for i in range(1, len(masses)))
    StatisticalExchange(edges).apply(particles, 1.0)
    box = particles.boxes[0]
    nodes = box.packet["node_count"]
    assert_array_equal(nodes.sum(1) * box.weight[0], counts)
    assert_array_equal(
        particles.population[:, 0], [sum(counts), *np.zeros(len(counts))]
    )
    stored = (box.packet["node_mass"][:, :, 1:] * nodes[:, :, None]).sum(1)
    assert_array_equal(
        stored * box.weight[0],
        np.column_stack((trace, water)) * unit * np.array(counts)[:, None],
    )
    # Round each physical row sum once, independently of the flank checks.
    assert_array_equal(
        [
            particles.species_mass_inventory[0, 1],
            particles.water_mass_inventory[0],
        ],
        np.array(expected) * unit,
    )


@pytest.mark.parametrize(
    "local,mass,local_trace,incoming,water",
    [
        (50, 1e231, 0, 147, 143),
        (60, 1e-18, 0, 147, 143),
        (74, 1e-18, 5997, 6423, 2330),
    ],
)
def test_shared_row_final_weight_trial(
    local, mass, local_trace, incoming, water
):
    """Check both accepting and rejecting the last candidate weight.

    The final trial near 3.986 preserves 51 but changes 61. Falling back
    unconditionally would overflow the first row's diameter moment.
    The third case would instead change a constituent count.
    """
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [
            [mass, local_trace * unit, 0.0],
            [1.1 * mass, incoming * unit, water * unit],
        ],
        [float(local), 2.0],
        water_index=2,
    )
    with np.errstate(over="raise", invalid="raise"):
        StatisticalExchange(((1, 0, 0.5),)).apply(particles, 1.0)
    box = particles.boxes[0]
    assert np.isfinite(box.packet["target"]).all()
    nodes = box.packet["node_count"]
    assert_array_equal(nodes.sum(1) * box.weight[0], [local, 1])
    assert_array_equal(particles.population[:, 0], [local + 1, 1])
    stored = (box.packet["node_mass"][:, :, 1:] * nodes[:, :, None]).sum(1)
    assert_array_equal(
        stored * box.weight[0] / unit,
        [[local * local_trace, 0], [incoming, water]],
    )
    assert_array_equal(
        particles.species_mass_inventory[:, 1] / unit,
        [local * local_trace + incoming, incoming],
    )
    assert_array_equal(particles.water_mass_inventory / unit, [water, water])


@pytest.mark.parametrize("water_index", [None, 1])
@pytest.mark.parametrize(
    "share,receiver,units",
    [
        (1.5, 1.5, 3),
        (2.5, 0.0, 5),
        (4.5, 0.0, 9),
        (2.5, 1.0, 5),
        (4.5, 1.0, 9),
        (1.4, 0.5, 3),
    ],
)
def test_shared_row_fractional_trace_sum(water_index, share, receiver, units):
    """Equal contributions change together when a trace gains a stored unit."""
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [[1e-18, unit], [2e-18, unit], [3e-18 if receiver else 0.0, 0.0]],
        [2 * share, 2 * share, receiver],
        water_index=water_index,
    )
    for edge, expected in (
        ((1, 0, 1.0), [2 * units, 0, 0]),
        ((0, 2, 0.5), [units, 0, units]),
    ):
        StatisticalExchange((edge,)).apply(particles, 1.0)
        trace = (
            particles.species_mass_inventory[:, 1]
            if water_index is None
            else particles.water_mass_inventory
        )
        assert_array_equal(trace / unit, expected)
    assert_array_equal(
        particles.population[:, 0], [2 * share, 0.0, 2 * share + receiver]
    )
    for index in (0, 2):
        box = particles.boxes[index]
        nodes = box.packet["node_count"]
        local = [receiver] if index == 2 and receiver else []
        assert_array_equal(nodes.sum(1) * box.weight[0], [*local, share, share])
        trace_mass = (nodes * box.packet["node_mass"][:, :, 1]).sum(1)
        assert_array_equal(trace_mass[-2:] * box.weight[0], unit * share)


@pytest.mark.parametrize("water_index", [None, 1])
@pytest.mark.parametrize(
    "shares,receiver,initial",
    [
        # Each subunit share rounds to one unit, as does their sum.
        ((0.55, 0.55), 0.0, 2),
        ((0.6, 0.6), 0.0, 2),
        ((0.65, 0.65), 0.0, 3),
        ((0.7, 0.7), 0.0, 3),
        ((0.6, 0.6), 1.0, 2),
        ((0.65, 0.65), 1.0, 3),
        ((0.7, 0.7), 2.0, 3),
        ((0.6, 0.7), 1.0, 3),
        ((0.51, 0.55), 1.5, 2),
        ((0.51, 0.69), 3.0, 2),
        ((np.nextafter(0.75, 0.0),) * 2, 1.5, 3),
    ],
)
def test_shared_row_subunit_trace(water_index, shares, receiver, initial):
    """Check rounded mass before splitting and in each resulting row."""
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [[1e-18, unit], [2e-18, unit], [3e-18 if receiver else 0.0, 0.0]],
        [2 * shares[0], 2 * shares[1], receiver],
        water_index=water_index,
    )
    for edge, expected in (
        ((1, 0, 1.0), [initial, 0, 0]),
        ((0, 2, 0.5), [1, 0, 1]),
    ):
        StatisticalExchange((edge,)).apply(particles, 1.0)
        trace = (
            particles.species_mass_inventory[:, 1]
            if water_index is None
            else particles.water_mass_inventory
        )
        assert_array_equal(trace / unit, expected)
    assert particles.population[2, 0] == sum(shares) + receiver
    for index in (0, 2):
        box = particles.boxes[index]
        nodes = box.packet["node_count"]
        local = [receiver] if index == 2 and receiver else []
        assert_array_equal(nodes.sum(1) * box.weight[0], [*local, *shares])
        trace_mass = (nodes * box.packet["node_mass"][:, :, 1]).sum(1)
        assert_array_equal(trace_mass[-2:] * box.weight[0], [unit, unit])


def test_shared_row_two_trace_materials():
    """One and two stored units can jointly recover 65 and 129 units."""
    unit = np.finfo(float).smallest_subnormal
    mass = 6.630141492790389e231
    particles = _range_parcels(
        [
            [mass, 0.0, 0.0],
            [0.9 * mass, 65 * unit, 0.0],
            [0.8 * mass, 0.0, 129 * unit],
        ],
        [49.0, 2.0, 2.0],
    )
    with np.errstate(over="raise", invalid="raise"):
        StatisticalExchange(((1, 0, 0.5), (2, 0, 0.5))).apply(particles, 1.0)
    box = particles.boxes[0]
    assert np.isfinite(box.packet["target"]).all()
    assert_array_equal(
        box.packet["node_count"].sum(1) * box.weight[0], [49, 1, 1]
    )
    assert_array_equal(
        particles.species_mass_inventory[:, 1:] / unit,
        [[65, 129], [65, 0], [0, 129]],
    )


@pytest.mark.parametrize("water_index", [None, 1])
def test_shared_row_retained_trace_after_repeated_exchange(water_index):
    """A correct retained count can still round 24 trace units up to 25."""
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [[1e-18, 0.0], [2e-18, unit]], [49.2, 49.0], water_index=water_index
    )
    StatisticalExchange(((1, 0, 1.0),)).apply(particles, 1.0)
    fraction = 0.5019
    StatisticalExchange(((0, 1, fraction),)).apply(particles, 1.0)
    trace = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(trace / unit, [24, 25])
    for box, share in zip(
        particles.boxes, [1 - fraction, fraction], strict=True
    ):
        assert_array_equal(
            box.packet["node_count"].sum(1) * box.weight[0],
            np.array([49.2, 49.0]) * share,
        )


@pytest.mark.parametrize("water_index", [None, 1])
@pytest.mark.parametrize("local,incoming", [(1, 0), (0, 1), (1, 1)])
def test_shared_row_trace_inventory(water_index, local, incoming):
    """Count the smallest positive kg units separately from bulk mass."""
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels(
        [[1e-18, local * unit], [2e-18, incoming * unit]],
        [49.0, 2.0],
        water_index=water_index,
    )
    StatisticalExchange(((1, 0, 0.5),)).apply(particles, 1.0)
    trace = (
        particles.species_mass_inventory[:, 1]
        if water_index is None
        else particles.water_mass_inventory
    )
    assert_array_equal(trace / unit, [49 * local + incoming, incoming])
    assert_array_equal(particles.population[:, 0], [50, 1])


def test_shared_row_trace_underflow_rolls_back():
    """Half a minimum positive kg unit cannot survive a split."""
    unit = np.finfo(float).smallest_subnormal
    particles = _range_parcels([[1e-18, 0.0], [2e-18, unit]], [49.0, 1.0])
    original = particles.boxes
    with pytest.raises(
        ValueError, match="unrepresentable statistical exchange inventory"
    ):
        StatisticalExchange(((1, 0, 0.5),)).apply(particles, 1.0)
    assert particles.boxes is original
    assert_array_equal(particles.species_mass_inventory[:, 1] / unit, [0, 1])
    assert_array_equal(particles.population[:, 0], [49, 1])


def test_shared_row_small_endpoint():
    """A higher binary weight must not make a live endpoint subnormal."""
    tiny = np.finfo(float).tiny
    counts = np.array([[0.0, 49 * tiny], [0.0, 1.0]])
    rows = np.array([0, 0])
    weights = np.array([49.0])
    relative = _pack_exchange_counts(
        counts, counts.sum(1), rows, weights, np.ones((*counts.shape, 1))
    )
    assert relative[0, 1] >= tiny
    assert_array_equal(relative * weights[rows, None], counts)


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


@pytest.mark.parametrize("regroup", [False, True])
def test_detach_preserves_fitted_composition_and_ccn(regroup):
    """Check activation and composition across a change in material order.

    Salt coatings vary within a narrow size range. Compare against the fit
    so that its initial approximation is separate from the transport step.
    """
    n = 144
    diameter = np.linspace(96e-9, 104e-9, n)
    salt = np.random.default_rng(123).permutation(np.linspace(0.01, 0.49, n))
    volume = np.pi / 6 * diameter**3
    fit = _fit_parcel(
        ("soot", "salt"),
        (7, 2),
        np.column_stack(
            (1470 * volume * (1 - salt), 1420 * volume * salt, np.zeros(n))
        ),
        np.zeros(n),
        volume=2,
        core=3,
        buffer=0,
        weights=np.full(n, 1e6),
    )
    # Give the first row enough weight to trigger a split and a merge.
    fit.boxes[0].weight[0] *= 20
    session = StatisticalParticleTransport.from_populations(fit)
    if regroup:
        assert session.regroup(0, target=1, threshold=2).moved > 0
    detached = session.to_statistical_particles(0)
    assert (detached.capacity, detached.buffer_capacity) == (3, 0)
    assert detached.species == ("salt", "soot")
    assert_array_equal(detached.density, [1420, 1470])
    assert_allclose(
        detached.number_density, fit.number_density, rtol=RTOL, atol=0
    )
    assert_allclose(
        detached.species_mass_inventory,
        fit.species_mass_inventory[:, ::-1],
        rtol=RTOL,
        atol=0,
    )

    def ccn(particles, kappa):
        """Evaluate CCN per cubic metre with salt in its local lane."""
        state = Aerosol(
            particles=particles,
            gas=GasData(["water"], [0.018], [[0.01]], [True]),
            environment=EnvironmentData([298.15], [101325.0], [[1.0]]),
        )
        config = CCNConfig(
            saturation_ratios=(1.0021, 1.005),
            water_index=2,
            material_kappa=kappa,
        )
        return evaluate_ccn(state, config).equilibrium_ccn_number_concentration

    expected = ccn(fit, (0, 1.2, 0))
    assert 0 < expected[0, 0] < expected[0, 1] < fit.number_density[0]
    assert_allclose(ccn(detached, (1.2, 0, 0)), expected, rtol=RTOL, atol=0)
    grids = (np.array([50e-9, 100e-9, 150e-9]), np.linspace(0.05, 0.95, 19))
    fitted = fit.get_distributions(0, *grids)
    live = session.get_distributions(0, *grids)
    result = detached.get_distributions(0, *grids)
    for key in ("species_by_fraction", "species_by_size"):
        assert_allclose(live[key], fitted[key][::-1], rtol=1e-12, atol=0)
        assert_allclose(result[key], live[key], rtol=1e-12, atol=0)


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
