"""Population, shape, conservation and continuation oracles for weighted collisions."""

import warnings
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from particula.dynamics import (
    BrownianCoagulationStrategy,
    ChargedCoagulationStrategy,
    Coagulation,
    CoulombDyachkov2007KernelStrategy,
    Dilution,
    DilutionStrategy,
    SphericalWallLossStrategy,
    WallLoss,
)
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
    _cohort_scale_limits,
    _collide_cohorts_with_delta,
    _get_pair_race,
    _parent_wet_means,
    _scale_receiving_rows,
)
from particula.particles import (
    StatisticalParticleBox,
    StatisticalParticleData,
    create_resolved_particle_data,
)
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)
from particula.particles.statistical_archive import (
    load_statistical_particles,
    save_statistical_particles,
)
from particula.particles.tests.statistical_condensation_shape_test import (
    _one_flank,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)


class _UnitKernel(BrownianCoagulationStrategy):
    """Constant encounter law (1 m³/s) with an analytic number-loss rate."""

    def kernel(self, particle, temperature, pressure):
        """Return the unit encounter rate for each occupied pair."""
        return np.ones((particle.n_particles, particle.n_particles))


def _process(**options):
    """Build a native process using the analytically soluble encounter law."""
    return Coagulation(_UnitKernel("particle_resolved"), **options)


def _two_modes(count, **fit_options):
    """Build a carbon/water cohort, a sulfate-rich cohort, and an empty box."""
    source = _make_singleton_fixture()
    source.population[0, :2] = count
    fit = _fit_test_population(source, capacity=2, **fit_options)
    return _build_test_aerosol(fit)


def _inventory(data):
    """Read dry mass and water mass (kg), then signed elementary charge."""
    return np.column_stack(
        (
            data.species_mass_inventory,
            data.water_mass_inventory,
            data.charge_inventory,
        )
    )


@pytest.mark.parametrize("intervals", [1, 2, 9])
@pytest.mark.parametrize("members", [1, 2, 7])
def test_refinement_preserves_finite_pair_count(members, intervals):
    """A single group represents exactly N(N-1)/2 possible encounters."""
    fit = _one_flank()
    fit.volume[:] = 2
    fit.boxes[0].weight[:] = members
    aerosol = _build_test_aerosol(fit)
    process = _process(statistical_flank_intervals=intervals)
    original = fit.boxes[0]
    np.testing.assert_allclose(
        process.rate(aerosol), [-members * (members - 1) / 8], atol=1e-15
    )
    assert fit.boxes[0] is original
    if members == 1:
        process.execute(aerosol, 200)
        assert fit.boxes[0].clock == 200
        np.testing.assert_array_equal(fit.boxes[0].rng, original.rng)
        np.testing.assert_array_equal(
            fit.boxes[0].packet["node_mass"], original.packet["node_mass"]
        )


def test_fractional_transfer_uses_available_parent_measure():
    """One cross collision transfers 0.25 members, retaining 0.75 of a parent."""
    aerosol = _two_modes([0.25, 1.0], buffer_capacity=1)
    process = _process()
    original = _inventory(aerosol.particles)
    np.testing.assert_array_equal(process.rate(aerosol), [-0.25 / 0.5**2, 0])
    process.execute(aerosol, 100)
    data = aerosol.particles
    np.testing.assert_array_equal(data.population.sum(1), [1.0, 0])
    np.testing.assert_allclose(_inventory(data), original, rtol=3e-15, atol=0)
    layout = StatisticalCoagulationLayout.from_particles(data)
    mass, count, charge, _ = layout.box_arrays(0)
    np.testing.assert_array_equal(count, [0.75, 0.25])
    np.testing.assert_array_equal(charge, [-2, -1])
    np.testing.assert_allclose(mass[1], np.array([3, 3, 1]) * 1e-18, atol=0)
    assert data.boxes[0].role[-1] == 1
    assert data.boxes[0].packet["controller"]
    assert data.boxes[0].rng[1] == 2
    assert data.boxes[1].rng[1] == 0


def _fractional_race(mode, second_debit=0.35, max_events=4096):
    """Build the five-cohort charged race with a known ticket stream."""
    resolved = create_resolved_particle_data(
        masses=[4e-19, 8e-19, 8e-19, 4e-19, 6e-19],
        population=[0.75, 0.2, 0.2, second_debit, 1.2],
        density=1000.0,
        charge=[-5, 1, 2, 2, -1],
        volume=1e-12,
    )
    data = StatisticalParticleData.from_resolved(
        resolved, species=("A",), capacity=5, buffer_capacity=24, attempts=0
    )
    data.boxes[0].rng[0] = 60
    aerosol = _build_test_aerosol(data)
    aerosol.environment.temperature[:] = 298.15
    aerosol.environment.pressure[:] = 101325.0
    process = Coagulation(
        ChargedCoagulationStrategy(
            "particle_resolved", CoulombDyachkov2007KernelStrategy()
        ),
        algorithm_mode=mode,
        statistical_max_events=max_events,
    )
    return aerosol, process


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("duration", [500, 730, 749.16])
def test_fractional_race_exhausts_parent(mode, duration):
    """Events 1, 2 and 5 consume the entire −5 e parent by 464.36736 s."""
    aerosol, process = _fractional_race(mode)
    process.execute(aerosol, duration)
    data = aerosol.particles
    mass, count, charge, _ = StatisticalCoagulationLayout.from_particles(
        data
    ).box_arrays(0)
    assert Fraction(0.75) == 2 * Fraction(0.2) + Fraction(0.35)
    other = Fraction(1.2) - 2 * Fraction(0.2)
    np.testing.assert_array_equal(count, [float(other), 0.2, 0.35, 0.2])
    np.testing.assert_array_equal(charge, [-1, -3, -3, -6])
    np.testing.assert_allclose(
        mass[:, 0], [6e-19, 1.2e-18, 8e-19, 2.4e-18], rtol=1e-15, atol=0
    )
    np.testing.assert_allclose(
        data.number_density * data.volume, [1.55], rtol=1e-15, atol=0
    )
    np.testing.assert_allclose(
        _inventory(data), [[1.48e-18, 0, -3.65]], rtol=1e-15, atol=0
    )
    # Five waiting times and selections, then the wait to 749.16525 s.
    np.testing.assert_array_equal(data.boxes[0].rng, [60, 11])
    assert data.boxes[0].clock == duration


@pytest.mark.parametrize("mode", ["optimized", "reference"])
def test_fractional_race_retains_real_remainder(mode):
    """One smaller input leaves exactly the size of the spurious survivor."""
    smaller = np.nextafter(0.35, 0.0)
    aerosol, process = _fractional_race(mode, smaller)
    process.execute(aerosol, 500)
    _, count, charge, _ = StatisticalCoagulationLayout.from_particles(
        aerosol.particles
    ).box_arrays(0)
    remaining = Fraction(0.75) - 2 * Fraction(0.2) - Fraction(smaller)
    assert remaining == 2**-54
    np.testing.assert_array_equal(count[charge == -5], [float(remaining)])


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize(
    "amount, duration, limit, error, message",
    [
        (0.35, 464.37, 4, RuntimeError, "event budget"),
        (0.35, 749.17, 5, RuntimeError, "event budget"),
        (np.nextafter(0.35, 0.0), 730, 6, ValueError, "parent debit"),
    ],
)
def test_fractional_race_rollback(
    mode, amount, duration, limit, error, message
):
    """Reject excess events or a real debit below the other parent's ULP."""
    aerosol, process = _fractional_race(mode, amount, limit)
    box = aerosol.particles.boxes[0]
    before = deepcopy(box)
    with pytest.raises(error, match=message):
        process.execute(aerosol, duration)
    assert aerosol.particles.boxes[0] is box
    assert box.clock == before.clock
    np.testing.assert_array_equal(box.rng, before.rng)
    np.testing.assert_array_equal(box.weight, before.weight)
    for field in before.packet:
        np.testing.assert_array_equal(box.packet[field], before.packet[field])


@pytest.mark.parametrize("diagonal", [False, True])
def test_fractional_daughter_carries_rounded_transfer(diagonal):
    """A daughter and a fresh parent can round to the same count but differ."""
    initial = 1.75 if diagonal else 0.75
    exact = (Fraction(initial) - Fraction(0.2)) / (2 if diagonal else 1)
    rounded = float(exact)
    difference = Fraction(rounded) - exact
    assert difference > 0
    state = (
        np.ones((4, 2)),
        np.array([initial, 0.2, rounded, rounded]),
        np.zeros(4, dtype=int),
        np.arange(4),
        np.arange(4),
    )
    balances = {}
    # Debit 0.2, then transfer the rounded survivor (half on the diagonal).
    # Finally collide that daughter with a different, exactly stored parent.
    for left, right, amount in [
        (0, 1, 0.2),
        (0, int(not diagonal), rounded),
        (1, 3, rounded),
    ]:
        state = _collide_cohorts_with_delta(
            *state, left, right, amount, False, balances=balances
        )[:5]
    expected = [
        rounded if diagonal else float(difference),
        float(difference),
        0.2,
        rounded,
    ]
    np.testing.assert_array_equal(state[1], expected)


@pytest.mark.parametrize("right", [0, 1])
def test_fractional_parent_cannot_be_overdrawn(right):
    """Even a one-ULP excess over a single or double debit must fail."""
    amount = np.nextafter(0.25 if right == 0 else 0.5, 1.0)
    with pytest.raises(ValueError, match="parent debit"):
        _collide_cohorts_with_delta(
            np.ones((2, 2)),
            np.array([0.5, 1.0]),
            np.zeros(2, dtype=int),
            np.arange(2),
            np.arange(2),
            0,
            right,
            amount,
            False,
        )


@pytest.mark.parametrize(
    "parents, dtype",
    [
        ((1, -2), np.int32),
        ((2**30, 2**30), np.int32),
        ((-(2**30), -(2**30) - 1), np.int32),
        ((2**63 - 2, 1), np.int64),
        ((-(2**63) + 1, -1), np.int64),
        ((1, 2**63 - 2), np.uint64),
    ],
)
def test_daughter_charge_preserves_signed_sum(parents, dtype):
    """Keep the survivor and the exact signed sum, including int64 limits."""
    _, count, charge, *_, daughter_charge = _collide_cohorts_with_delta(
        mass=np.array([[1e-18, 0.0], [2e-18, 0.0]]),
        count=np.array([1.0, 2.0]),
        charge=np.array(parents, dtype=dtype),
        subgroup=np.arange(2),
        origin=np.arange(2),
        left=0,
        right=1,
        transferred=1.0,
        size_first=False,
    )
    np.testing.assert_array_equal(count, [1.0, 1.0])
    assert charge.dtype == np.int64
    assert daughter_charge == sum(parents)
    np.testing.assert_array_equal(charge, [parents[1], sum(parents)])


@pytest.mark.parametrize("parents", [(2**63 - 1, 1), (-(2**63), -1)])
def test_daughter_charge_overflow_rejects_substep(parents):
    """An unrepresentable signed sum leaves both parents and RNG intact."""
    aerosol = _two_modes([1, 1])
    box = aerosol.particles.boxes[0]
    box.packet["charge"] = np.array(parents, dtype=np.int64)
    with pytest.raises(OverflowError, match="daughter charge outside int64"):
        _process().execute(aerosol, 100)
    assert aerosol.particles.boxes[0] is box
    np.testing.assert_array_equal(box.packet["charge"], parents)
    np.testing.assert_array_equal(aerosol.particles.population.sum(1), [2, 0])
    assert box.clock == box.rng[1] == 0


def test_unsigned_survivor_cannot_wrap_to_negative_charge():
    """Reject an out-of-range spectator when another cohort self-collides."""

    class _DiagonalKernel(_UnitKernel):
        def kernel(self, particle, temperature, pressure):
            return np.eye(particle.n_particles)

    aerosol = _two_modes([2, 1])
    box = aerosol.particles.boxes[0]
    charges = np.array([1, 2**63 + 1], dtype=np.uint64)
    box.packet["charge"] = charges.copy()
    process = Coagulation(_DiagonalKernel("particle_resolved"))
    with pytest.raises(OverflowError, match="cohort charge outside int64"):
        process.execute(aerosol, 100)
    assert aerosol.particles.boxes[0] is box
    np.testing.assert_array_equal(box.packet["charge"], charges)
    np.testing.assert_array_equal(aerosol.particles.population.sum(1), [3, 0])
    assert box.clock == box.rng[1] == 0


def test_daughter_generations_close_all_material_and_charge_without_buffer():
    """Four events reduce five original members to one mixed descendant."""
    aerosol = _two_modes([3, 2], buffer_capacity=0)
    process = _process()
    original = _inventory(aerosol.particles)
    process.execute(aerosol, 500)
    fit = aerosol.particles
    np.testing.assert_allclose(_inventory(fit), original, rtol=3e-15, atol=0)
    np.testing.assert_array_equal(fit.population.sum(1), [1, 0])
    np.testing.assert_array_equal(fit.charge_inventory, [-1, 0])
    assert fit.boxes[0].rng[1] == 8
    assert len(fit.boxes[0].row_ids) == 1
    np.testing.assert_array_equal(fit.boxes[0].role, [0])
    assert process.rate(aerosol)[0] == 0


@pytest.mark.parametrize("loss", ["dilution", "wall"])
@pytest.mark.parametrize(
    "members, seed, capacity, events",
    [
        (35, 9, 16, 3),
        (49, 7, 1, 2),
        (64, 7, 1, 4),
        (35.5, 9, 16, 3),
        (np.nextafter(35.0, 36.0), 9, 16, 3),
    ],
)
def test_brownian_cohorts_before_binomial_loss(
    members, seed, capacity, events, loss
):
    """Keep discrete parents and dimers eligible, even in a shared row."""
    resolved = create_resolved_particle_data(
        masses=[[1e-18]],
        density=[1000.0],
        charge=[-1.0],
        population=[members],
        volume=1e-12,
    )
    data = StatisticalParticleData.from_resolved(
        resolved,
        species=("core",),
        capacity=capacity,
        buffer_capacity=0 if capacity == 1 else 16,
    )
    data.boxes[0].rng[0] = seed
    aerosol = _build_test_aerosol(data)
    aerosol.environment.temperature[:] = 298.15
    aerosol.environment.pressure[:] = 101325.0
    coag = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    coag.execute(aerosol, time_step=2.5)

    box = data.boxes[0]
    mass, count, charge, _ = StatisticalCoagulationLayout.from_particles(
        data
    ).box_arrays(0)
    np.testing.assert_array_equal(count, [members - 2 * events] + [1] * events)
    np.testing.assert_array_equal(charge, [-1] + [-2] * events)
    np.testing.assert_array_equal(mass[:, 0], -charge * 1e-18)
    np.testing.assert_allclose(
        data.species_mass_inventory, [[members * 1e-18]], rtol=1e-15, atol=0
    )
    np.testing.assert_array_equal(data.charge_inventory, [-members])
    np.testing.assert_array_equal(box.rng, [seed, 2 * events + 1])
    assert box.clock == 2.5
    assert len(box.row_ids) == (1 if capacity == 1 else events + 1)

    if loss == "dilution":
        process = Dilution(
            DilutionStrategy(0.1), statistical_survival="binomial"
        )
    else:
        process = WallLoss(
            SphericalWallLossStrategy(
                chamber_radius=0.4,
                wall_eddy_diffusivity=0.031,
                distribution_type="particle_resolved",
            ),
            statistical_survival="binomial",
        )
    if members != int(members):
        with pytest.raises(ValueError, match="requires integral cohort counts"):
            process.execute(aerosol, time_step=2.5)
        assert data.boxes[0] is box
        assert box.clock == 2.5
        np.testing.assert_array_equal(box.rng, [seed, 2 * events + 1])
        return
    process.execute(aerosol, time_step=2.5)
    assert data.boxes[0].clock == 5.0
    assert data.boxes[0].rng[1] == 2 * events + 1 + members - events
    sink = process.last_statistical_sink
    assert data.population.sum() + sink["number"][0] == members - events
    assert data.charge_inventory[0] + sink["charge"][0] == -members


def _two_row_aerosol(masses, counts, weight, colliders):
    """Build a specified flank and a separate point cohort."""
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.arange(2),
        np.zeros(2, dtype=int),
        np.arange(2),
        np.array([[[masses[0], 0], [masses[1], 0]], [[0, 0], [2e-18, 0]]]),
        np.array([counts, [0, colliders]]),
        np.ones(2, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[weight, 1.0])
    data = StatisticalParticleData((box,), ("organic",), np.array([1.0]), 2, 0)
    return _build_test_aerosol(data)


def _selective_collision(masses, counts, weight, colliders):
    """Collide only the second row, leaving a specified first flank."""

    class SelectiveKernel(_UnitKernel):
        def kernel(self, particle, temperature, pressure):
            active = particle.masses[0, :, 0] == 2e-18
            return 10.0 * np.outer(active, active)

    aerosol = _two_row_aerosol(masses, counts, weight, colliders)
    process = Coagulation(SelectiveKernel("particle_resolved"))
    process.execute(aerosol, time_step=2.5)
    return aerosol.particles


@pytest.mark.parametrize(
    "members, mass, colliders", [(5, 1e-18, 2), (3, 1.5, 2), (5, 4e-18, 3)]
)
def test_collision_preserves_extreme_row(members, mass, colliders):
    """Keep relative counts, row totals and dry mass caches representable."""
    weight = 1.5 * np.finfo(float).tiny
    data = _selective_collision(
        [0, mass], [0, members / weight], weight, colliders
    )

    layout = StatisticalCoagulationLayout.from_particles(data)
    # With three colliders a monomer survives, so the dimer joins row 0.
    shared = colliders == 3
    np.testing.assert_array_equal(
        layout.box_arrays(0)[1], [members, 1, 1] if shared else [members, 1]
    )
    np.testing.assert_array_equal(data.population, [[members + shared, 1]])
    np.testing.assert_allclose(
        data.boxes[0].get_row_inventory(),
        [[members * mass + shared * 4e-18], [2e-18 if shared else 4e-18]],
        rtol=1e-15,
        atol=0,
    )


def test_collision_preserves_unchanged_flank_at_endpoint_floor():
    """Repartitioning this spectator would push one endpoint below normal."""
    counts = [np.finfo(float).tiny, float.fromhex("0x1.2147ae147ae15p-1022")]
    data = _selective_collision([1.0, 3.0], counts, 1.0, 2)
    packet = data.boxes[0].packet
    np.testing.assert_array_equal(packet["node_count"][0], counts)
    np.testing.assert_array_equal(packet["node_mass"][0, :, 0], [1.0, 3.0])
    np.testing.assert_array_equal(data.population, [[sum(counts), 1.0]])


class _SelfKernel(_UnitKernel):
    """Trigger only the five-kilogram cohort on a shared row."""

    def kernel(self, particle, temperature, pressure):
        active = particle.masses[0, :, 0] == 5
        return 10.0 * np.outer(active, active)


@pytest.mark.parametrize(
    "reverse, steps",
    [(False, 0), (True, 0), (False, 1), (True, 1), (False, None)],
)
@pytest.mark.parametrize(
    "buffer, members, duration, scale, draws",
    [
        (0, 2, 2.5, 1.0, 2),  # Daughter promoted onto the shared row.
        (1, 5, 2.5, 1.0, 4),  # Second daughter promoted.
        (1, 5, 0.005, 0.0625, 3),  # Three survivors need a binary scale.
        (1, 2, 2.5, None, 2),  # No change to the spectator's row.
    ],
)
def test_rescaled_spectator_at_physical_floor(
    reverse, steps, buffer, members, duration, scale, draws
):
    """A collision in the same row changes storage but debits no spectator."""
    if steps is None:
        # Both endpoints decode to tiny, but their total is one float
        # below twice tiny. Promotion to unit weight would lose a member share.
        weight = float.fromhex("0x1.5d459ca054100p-5")
        left = right = float.fromhex("0x1.7745a6f85119cp-1018")
        if scale == 1.0:
            scale = 0.5
    else:
        weight = float.fromhex("0x1.7bacd5e0b881ep-5")
        left = float.fromhex("0x1.5938b0a0d72cbp-1018")
        right = float.fromhex("0x1.02ea8478a1633p-1017")
        left += steps * np.spacing(left)
        right -= steps * np.spacing(right)
    counts = [right, left] if reverse else [left, right]
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.array([0, 0]),
        np.array([2, 3]),
        np.arange(2),
        np.array([[[1, 0], [3, 0]], [[0, 0], [5, 0]]], dtype=float),
        np.array([counts, [0, members / weight]]),
        np.ones(2, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[weight])
    data = StatisticalParticleData(
        (box,), ("organic",), np.array([1.0]), 1, buffer
    )
    before = _inventory(data)
    Coagulation(_SelfKernel("particle_resolved")).execute(
        _build_test_aerosol(data), time_step=duration
    )

    result = data.boxes[0]
    endpoints = result.packet["node_count"][0]
    assert result.weight[0] == (weight if scale is None else scale)
    if scale is None:
        np.testing.assert_array_equal(endpoints, counts)
    assert endpoints.sum() * result.weight[0] == (left + right) * weight
    assert endpoints[int(reverse)] * result.weight[0] == left * weight
    np.testing.assert_array_equal(result.rng, [0, draws])
    np.testing.assert_array_equal(_inventory(data), before)


def _shared_row_at_count_floor(weight, members, count, mass):
    """Build a minimal split, a self-colliding point and a spectator point."""
    total = np.nextafter(2 * np.finfo(float).tiny, 0.0)
    endpoint = total / weight / 2
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.zeros(3, dtype=int),
        np.array([2, 3, 0]),
        np.arange(3),
        np.array([[[1, 0], [3, 0]], [[0, 0], [5, 0]], [[0, 0], [mass, 0]]]),
        np.array([[endpoint, endpoint], [0, members / weight], [0, count]]),
        np.ones(3, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[weight])
    return StatisticalParticleData((box,), ("organic",), np.array([1.0]), 1, 0)


@pytest.mark.parametrize(
    "weight, members, count, mass",
    [
        (0.55, 2, float.fromhex("0x1.fp+1023"), 0.1),  # Count overflow.
        (0.55, 2, float.fromhex("0x1.fp+1022"), 2.0),  # Dry mass overflow.
        (0.559, 3, 8.0, 2.0),  # One member cannot round-trip at this scale.
    ],
)
def test_shared_row_preserves_both_count_extremes(weight, members, count, mass):
    """A tiny split and a large point must coexist with the new dimer."""
    tiny = np.finfo(float).tiny
    total = np.nextafter(2 * tiny, 0.0)
    data = _shared_row_at_count_floor(weight, members, count, mass)
    before = _inventory(data)
    Coagulation(_SelfKernel("particle_resolved")).execute(
        _build_test_aerosol(data), time_step=2.5
    )
    result = data.boxes[0]
    data.validate_representation()
    _, counts, charges, _ = StatisticalCoagulationLayout.from_particles(
        data
    ).box_arrays(0)
    if members == 3:
        assert result.weight[0] == 0.5
        np.testing.assert_array_equal(counts, [total, 1, count * weight, 1])
        np.testing.assert_array_equal(charges, [2, 3, 0, 6])
    else:
        assert result.weight[0] == weight
        np.testing.assert_array_equal(counts, [total, count * weight, 1])
        np.testing.assert_array_equal(charges, [2, 0, 6])
    np.testing.assert_array_equal(
        result.packet["node_count"][0] * result.weight[0], [tiny, tiny]
    )
    np.testing.assert_array_equal(result.rng, [0, 2])
    np.testing.assert_allclose(_inventory(data), before, atol=0, rtol=1e-15)


@pytest.mark.parametrize("mode", ["default", "error"])
@pytest.mark.parametrize(
    "count, mass",
    [(float.fromhex("0x1.fp+1023"), 0.1), (float.fromhex("0x1.fp+1022"), 2.0)],
)
def test_shared_row_rejects_overflow_without_warnings(count, mass, mode):
    """Half-unit storage overflows the count or the cached mass after a debit."""
    data = _shared_row_at_count_floor(0.559, 3, count, mass)
    aerosol = _build_test_aerosol(data)
    box = data.boxes[0]
    before = deepcopy(box)
    process = Coagulation(_SelfKernel("particle_resolved"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(mode, RuntimeWarning)
        with pytest.raises(ValueError, match="invalid statistical shape"):
            process.execute(aerosol, time_step=2.5)
    assert not caught
    assert data.boxes[0] is box
    assert box.clock == before.clock
    for key in ("weight", "role", "row_ids", "allocation", "rng"):
        np.testing.assert_array_equal(getattr(box, key), getattr(before, key))
    for key, value in before.packet.items():
        np.testing.assert_array_equal(box.packet[key], value)


def test_parent_wet_means_across_count_and_mass_scales():
    """Recover row centers even when products vanish or sums overflow."""
    tiny = np.finfo(float).tiny
    largest = np.finfo(float).max
    rows = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    counts = np.array([tiny, 1e308, tiny, 0.5, 3 * tiny, 1e308, 1e30, 0.9])
    masses = np.array([1e-21, 1.0, 1e100, largest, 5e-21, 3.0, 1e-250, largest])
    expected = []
    for row in range(4):
        weights = list(map(Fraction, counts[rows == row]))
        members = map(Fraction, masses[rows == row])
        inventory = sum(n * m for n, m in zip(weights, members, strict=True))
        expected.append(float(inventory / sum(weights)))
    with np.errstate(all="raise"):
        centers = _parent_wet_means(rows, counts, masses)
    np.testing.assert_allclose(centers, expected, rtol=5e-16, atol=0)


def test_trace_receivers_keep_headroom_for_counts_and_inventory():
    """Large daughters must not overflow a trace row's relative caches."""
    tiny = np.finfo(float).tiny
    weights = np.full(4, tiny)
    daughters = np.array([0, 1, 2])
    rows = np.concatenate((np.arange(4), daughters))
    counts = np.array([tiny] * 4 + [1.0, 1e200, 1.0])
    masses = np.array([1e-21, 1.0, 1.0, 1e-21, 1e-21, 1e-21, 1e200])
    with np.errstate(all="raise"):
        _scale_receiving_rows(
            weights,
            rows,
            daughters,
            counts,
            masses,
            np.zeros(4),
            np.full_like(masses, np.cbrt(np.finfo(float).max)),
        )
        relative = counts / weights[rows]
        np.testing.assert_array_equal(relative * weights[rows], counts)
        assert np.isfinite(relative * masses).all()
    # Each row uses its own bound. Even the largest finite diameter
    # factor must fit alongside the relative inventory.
    assert np.isfinite(
        relative[4:] * masses[4:] * np.cbrt(np.finfo(float).max)
    ).all()
    assert tiny < weights[0] < weights[1] < weights[2] < 1.0
    assert weights[3] == tiny


@pytest.mark.parametrize(
    "masses, counts, physical",
    [
        ([0, 4e-18], [0, 1e-150], 1e-300),
        ([4e-18, 4e-18], [5e-151, 5e-151], 1e-300),
        ([4e-18, 4e-18], [5e-149, 5e-149], 1e-298),
    ],
)
def test_trace_receiver_uses_surviving_counts_after_dilution(
    masses, counts, physical
):
    """A row weight alone does not reveal a tiny surviving subgroup."""
    # A diluted cohort has both a small relative count and a small row
    # weight. A dimer from the other row has the same per-member mass.
    data = _selective_collision(masses, counts, 1e-150, 3)
    box = data.boxes[0]
    packet = box.packet
    np.testing.assert_array_equal(packet["row"], [0, 0, 1])
    np.testing.assert_array_equal(
        packet["count"] * box.weight[packet["row"]], [physical, 1, 1]
    )
    diameter = np.cbrt(6 / np.pi * 4e-18 / 1500)
    np.testing.assert_allclose(
        packet["target"][:2], diameter, rtol=2e-15, atol=0
    )


@pytest.mark.parametrize(
    "mass, count",
    [
        (1e-200, 1e4 * np.finfo(float).tiny),
        (1e-200, 1e-100),
        (1e118, 1e4 * np.finfo(float).tiny),
    ],
)
def test_trace_receiver_preserves_diameter_moment(mass, count):
    """Keep the parent and dimer diameters when their moments span scales."""

    class MonomerKernel(_UnitKernel):
        def kernel(self, particle, temperature, pressure):
            active = particle.masses[0, :, 0] == mass
            return 10.0 * np.outer(active, active)

    source = create_resolved_particle_data(
        masses=[mass, 2 * mass],
        population=[3, count],
        density=1500.0,
        charge=[1, -3],
        volume=1.0,
    )
    fit = StatisticalParticleData.from_resolved(
        source, species=("org",), capacity=2, buffer_capacity=0
    )
    process = Coagulation(MonomerKernel("particle_resolved"))
    process.execute(_build_test_aerosol(fit), time_step=2.5)
    packet = fit.boxes[0].packet
    np.testing.assert_array_equal(packet["row"], [0, 1, 1])
    np.testing.assert_array_equal(packet["charge"], [1, -3, 2])
    np.testing.assert_allclose(
        packet["target"],
        np.cbrt(6 / np.pi * np.array([1, 2, 2]) * mass / 1500),
        rtol=2e-15,
        atol=0,
    )


@pytest.mark.parametrize("weight, buffer", [(1.0, 0), (1e5, 0), (1e5, 1)])
def test_trace_daughter_keeps_count_and_diameter(weight, buffer):
    """Store a tiny dimer on a matching core or in a fresh buffer."""
    trace = 2e4 * np.finfo(float).tiny
    mass = 1e-21
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.arange(2),
        np.array([1, -3]),
        np.arange(2),
        np.array([[[0, 0], [mass, 0]], [[0, 0], [2 * mass, 0]]]),
        np.array([[0.0, 3.0], [0.0, 1.0]]),
        np.ones(2, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[trace, weight])
    data = StatisticalParticleData(
        (box,), ("organic",), np.array([1.0]), 2, buffer
    )
    layout = StatisticalCoagulationLayout.from_particles(data)
    result = layout.restore_box(
        0,
        np.array([[mass, 0], [2 * mass, 0], [2 * mass, 0]]),
        np.array([trace, weight, trace]),
        np.array([1, -3, 2]),
        np.array([0, 1, -1]),
        elapsed=1.0,
    )
    packet = result.packet
    np.testing.assert_array_equal(packet["row"], [0, 1, 1 + buffer])
    np.testing.assert_array_equal(
        packet["count"] * result.weight[packet["row"]], [trace, weight, trace]
    )
    np.testing.assert_allclose(
        packet["target"][1:],
        np.cbrt(12 * mass / np.pi / 1500),
        rtol=2e-15,
        atol=0,
    )


def test_trace_daughter_shares_only_row_with_large_spectator():
    """A much larger spectator still leaves room for the dimer moment."""
    weight = 2.0**-960
    mass, trace = 1e-220, 1e-300
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.zeros(2, dtype=int),
        np.array([-3, 1]),
        np.arange(2),
        np.array([[[0, 0], [1e-21, 0]], [[0, 0], [mass / 2, 0]]]),
        np.array([[0.0, 1.0], [0.0, 2 * trace]]) / weight,
        np.ones(2, dtype=int),
    )
    assert packet["target"][1] > 0
    box = StatisticalParticleBox.from_packet(packet, weight=[weight])
    data = StatisticalParticleData((box,), ("organic",), np.array([1.0]), 1, 0)
    layout = StatisticalCoagulationLayout.from_particles(data)
    result = layout.restore_box(
        0,
        np.array([[1e-21, 0], [mass, 0]]),
        np.array([1.0, trace]),
        np.array([-3, 2]),
        np.array([0, -1]),
        elapsed=1.0,
    )
    packet = result.packet
    np.testing.assert_array_equal(packet["row"], [0, 0])
    np.testing.assert_array_equal(
        packet["count"] * result.weight[0], [1.0, trace]
    )
    np.testing.assert_allclose(
        packet["target"],
        np.cbrt(6 / np.pi * np.array([1e-21, mass]) / 1500),
        rtol=2e-15,
        atol=0,
    )


@pytest.mark.parametrize("daughter", [[1e-21, 0.0], [1.0, 1e-22]])
def test_floor_split_preserves_trace_daughter(daughter):
    """An unchanged split cannot override a smaller storage weight."""
    tiny = np.finfo(float).tiny
    trace = 1e4 * tiny
    data = _shared_row_at_count_floor(0.559, 2, 8.0, 2.0)
    layout = StatisticalCoagulationLayout.from_particles(data)
    mass, count, charge, _ = layout.box_arrays(0)
    result = layout.restore_box(
        0,
        np.vstack([mass, daughter]),
        np.append(count, trace),
        np.append(charge, -1),
        np.array([0, 1, 2, -1]),
        elapsed=1.0,
    )
    packet = result.packet
    np.testing.assert_array_equal(
        packet["node_count"][0] * result.weight[0], [tiny, tiny]
    )
    assert packet["count"][-1] * result.weight[0] == trace
    np.testing.assert_allclose(
        packet["target"][-1],
        np.cbrt(6 / np.pi * daughter[0] / 1500),
        rtol=2e-15,
        atol=0,
    )
    assert packet["water"][0] / packet["count"][-1] == daughter[1]


@pytest.mark.parametrize(
    "unit, right, weight, remaining",
    [
        (np.finfo(float).tiny, 2.0, 10.0, 4),
        (np.finfo(float).tiny, np.nextafter(2.0, np.inf), 100.0, 12),
        (1.0, np.nextafter(2.0, np.inf), 100.0, 6),
    ],
)
def test_debited_split_keeps_both_relative_endpoints_normal(
    unit, right, weight, remaining
):
    """A row weight that fits the flank total can lose the smaller endpoint."""
    tiny = np.finfo(float).tiny
    data = _two_row_aerosol(
        [8.0, 12.0], [unit, right * unit], weight, 2
    ).particles
    layout = StatisticalCoagulationLayout.from_particles(data)
    mass, count, charge, _ = layout.box_arrays(0)
    count[0] = remaining * tiny
    result = layout.restore_box(
        0,
        np.vstack([mass, mass[0]]),
        np.append(count, 1.0),
        np.append(charge, 2),
        np.array([0, 1, -1]),
        elapsed=1.0,
    )
    assert (result.packet["node_count"][0] >= tiny).all()
    assert result.packet["count"][0] * result.weight[0] == count[0]


def test_relative_cache_bounds_avoid_intermediate_overflow():
    """Scale before multiplying a count and mass whose product overflows."""
    mass = np.array([[1e120, 0], [1e-21, 0], [1e-245, 0]])
    count = np.array([1e200, 1e-110, 1.0])
    rows = np.array([0, 0, 1])
    weights = np.array([1e200, 1.0])
    with np.errstate(all="raise"):
        upper, diameter = _cohort_scale_limits(mass, count, np.array([1500.0]))
        _scale_receiving_rows(
            weights,
            rows,
            rows[1:],
            count,
            mass[:, 0],
            np.array([min(upper[:2]), upper[2]]),
            diameter,
        )
        relative = count[:2] / weights[0]
        inventory = relative * mass[:2, 0]
        np.testing.assert_array_equal(relative * weights[0], count[:2])
    # The moment may round into the upper half of the subnormal range.
    moment = inventory * diameter[:2]
    assert (moment >= np.finfo(float).tiny / 2).all()
    np.testing.assert_allclose(
        moment / inventory, diameter[:2], rtol=3e-16, atol=0
    )
    # A zero per-member moment cannot be recovered by rescaling counts.
    assert weights[1] == 1.0


def test_changed_flank_respects_endpoint_floor():
    """A proportional debit can reach the endpoint floor but cannot cross it."""
    tiny = np.finfo(float).tiny
    counts = np.array([tiny, float.fromhex("0x1.2147ae147ae15p-1022")])
    data = _selective_collision([1.0, 3.0], 2 * counts, 1.0, 2)
    layout = StatisticalCoagulationLayout.from_particles(data)
    mass, count, charge, _ = layout.box_arrays(0)
    count[0] = counts.sum()
    restored = layout.restore_box(
        0, mass, count, charge, np.arange(2), elapsed=1
    )
    assert restored.packet["node_count"][0, 0] == tiny
    assert restored.packet["node_count"][0].sum() == count[0]
    count[0] = tiny
    with pytest.raises(ValueError, match="invalid statistical shape"):
        layout.restore_box(0, mass, count, charge, np.arange(2), elapsed=1)
    np.testing.assert_array_equal(
        data.boxes[0].packet["node_count"][0], 2 * counts
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "left_steps, right_steps, weight_steps, expected_steps",
    [
        (0, 0, 0, 0),
        (1, -1, 0, 1),
        (2, -2, 0, 2),
        (-2, 2, 0, -1),
        (-1, 7, -2, -1),  # Separate rounding used to admit this debit.
    ],
)
def test_cross_collision_near_endpoint_floor(
    reverse, left_steps, right_steps, weight_steps, expected_steps
):
    """A one-member debit leaves six members on a barely normal flank."""

    class CrossKernel(_UnitKernel):
        def kernel(self, particle, temperature, pressure):
            point = particle.masses[0, :, 0] == 2e-18
            return 10.0 * np.logical_xor.outer(point, point)

    # Shift each input by ULPs while keeping the same seven members.
    step = np.finfo(float).smallest_subnormal
    weight = float.fromhex("0x1.2959311052fd1p+1023")
    weight += weight_steps * np.spacing(weight)
    counts = [
        float.fromhex("0x1.2aaaaaaaaaaabp-1022") + left_steps * step,
        float.fromhex("0x1.d8bcf9364d778p-1022") + right_steps * step,
    ]
    if reverse:
        counts.reverse()
    aerosol = _two_row_aerosol([1.0, 3.0], counts, weight, 1)
    data = aerosol.particles
    original = data.boxes[0]
    np.testing.assert_array_equal(data.population, [[7, 1]])
    process = Coagulation(CrossKernel("particle_resolved"))
    if expected_steps < 0:
        # The exact smaller share rounds one ULP below the allowed minimum.
        with pytest.raises(ValueError, match="invalid statistical shape"):
            process.execute(aerosol, time_step=2.5)
        assert data.boxes[0] is original
        assert original.clock == original.rng[1] == 0
        np.testing.assert_array_equal(original.packet["node_count"][0], counts)
        return

    process.execute(aerosol, time_step=2.5)
    expected = [
        np.finfo(float).tiny + expected_steps * step,
        float.fromhex("0x1.953443531dd42p-1022") - expected_steps * step,
    ]
    if reverse:
        expected.reverse()
    np.testing.assert_array_equal(
        data.boxes[0].packet["node_count"][0], expected
    )
    np.testing.assert_array_equal(data.population, [[6, 1]])
    loss = Dilution(DilutionStrategy(0.1), statistical_survival="binomial")
    loss.execute(aerosol, time_step=2.5)
    assert data.population.sum() + loss.last_statistical_sink["number"][0] == 7


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "steps, point", [(-1, False), (0, False), (1, False), (0, True)]
)
def test_fractional_collision_near_physical_floor(reverse, steps, point):
    """A valid stored split must also survive multiplication by its weight."""

    class CrossKernel(_UnitKernel):
        def kernel(self, particle, temperature, pressure):
            mass = particle.masses[0, :, 0]
            pair = np.outer(mass < 4, mass == 5)
            return (pair | pair.T) * 2.0**1023

    weight = float.fromhex("0x1.7bacd5e0b881ep-5")
    left = float.fromhex("0x1.0a7b4cf0f0a23p-1017")
    right = float.fromhex("0x1.5b1a7ed33164ep-1017")
    target = float.fromhex("0x1.26b9b129cc3cbp-1021")
    target += steps * np.spacing(target)
    debit = weight * (left + right) - target
    counts = [0.0, left + right] if point else [left, right]
    masses = [[0.0 if point else 1.0, 0.0], [3.0, 0.0]]
    if reverse:
        counts.reverse()
        masses.reverse()
    # The third row keeps the box above the single-member collision limit.
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.arange(3),
        np.array([2, 3, -1]),
        np.arange(3),
        np.array([masses, [[0, 0], [5, 0]], [[0, 0], [13, 0]]]),
        np.array([counts, [0, debit], [0, 2]]),
        np.ones(3, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[weight, 1, 1])
    data = StatisticalParticleData((box,), ("organic",), np.array([1.0]), 3, 0)
    aerosol = _build_test_aerosol(data)
    process = Coagulation(CrossKernel("particle_resolved"))
    if steps < 0:
        with pytest.raises(ValueError, match="below MIN_POSITIVE_COUNT"):
            process.execute(aerosol, time_step=2.5)
        assert data.boxes[0] is box
        assert box.clock == box.rng[1] == 0
        np.testing.assert_array_equal(box.packet["node_count"][0], counts)
        return

    process.execute(aerosol, time_step=2.5)
    result = data.boxes[0]
    endpoints = result.packet["node_count"][0]
    assert result.weight[0] == weight
    if point:
        assert endpoints[int(reverse)] == 0
    else:
        # At zero steps the exact physical share is 0.4844 ULP below tiny.
        # Its nearest relative float decodes below tiny, its neighbor at tiny.
        expected = (
            np.finfo(float).tiny + steps * np.finfo(float).smallest_subnormal
        )
        assert endpoints[int(reverse)] * weight == expected
    np.testing.assert_array_equal(data.population, [[target, 2, debit]])
    np.testing.assert_array_equal(result.packet["charge"], [2, -1, 5])
    np.testing.assert_array_equal(result.rng, [0, 2])


@pytest.mark.parametrize("members", [6, 9])
def test_overflow_preserves_daughter_subgroup_and_parent_flank(members):
    """A full single-row parcel retains both parent shape and daughter point."""
    fit = replace(_one_flank(), capacity=1, buffer_capacity=0)
    fit.boxes[0].weight[:] = members
    layout = StatisticalCoagulationLayout.from_particles(fit)
    mass, _, charge, _ = layout.box_arrays(0)
    box = layout.restore_box(
        0,
        np.vstack((mass, 2 * mass)),
        np.array([members - 2.0, 1.0]),
        np.r_[charge, 2 * charge],
        np.array([0, -1]),
        elapsed=1.0,
    )
    result = replace(fit, boxes=(box,))
    np.testing.assert_array_equal(box.row_ids, fit.boxes[0].row_ids)
    np.testing.assert_array_equal(box.packet["row"], [0, 0])
    np.testing.assert_array_equal(
        box.packet["node_mass"][0], fit.boxes[0].packet["node_mass"][0]
    )
    np.testing.assert_array_equal(box.packet["charge"], [1, 2])
    counts = StatisticalCoagulationLayout.from_particles(result).box_arrays(0)[
        1
    ]
    np.testing.assert_array_equal(counts, [members - 2, 1])
    np.testing.assert_array_equal(result.population.sum(1), [members - 1])
    np.testing.assert_allclose(_inventory(result), _inventory(fit), atol=0)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_archive_restarts_a_seeded_collision_sequence(tmp_path, batch_size):
    """An archive taken mid-trajectory preserves the next physical collision."""
    aerosol = _two_modes([10, 6], buffer_capacity=2)
    process = _process(statistical_max_batch_size=batch_size)
    process.execute(aerosol, 0.1)
    assert 1 < aerosol.particles.population.sum() < 16
    path = tmp_path / "collision.npz"
    save_statistical_particles(path, aerosol.particles)
    restored = _build_test_aerosol(load_statistical_particles(path))
    for state in (aerosol, restored):
        process.execute(state, 0.3, sub_steps=3)
        layout = StatisticalCoagulationLayout.from_particles(state.particles)
        counts = layout.box_arrays(0)[1]
        np.testing.assert_array_equal(counts, np.floor(counts))
    for actual, expected in zip(
        aerosol.particles.boxes, restored.particles.boxes, strict=True
    ):
        assert actual.clock == expected.clock
        for field in ("role", "rng", "weight", "row_ids", "allocation"):
            np.testing.assert_array_equal(
                getattr(actual, field), getattr(expected, field)
            )
        for field in expected.packet:
            np.testing.assert_array_equal(
                actual.packet[field], expected.packet[field]
            )


def test_multi_box_budget_error_preserves_prior_state():
    """A later parcel exceeding its event cap rolls back the whole substep."""
    batch = _two_modes([2, 3], buffer_capacity=0)
    first, _ = batch.particles.boxes
    second = batch.particles.copy().boxes[0]
    first.weight[:] = 1.0
    batch.particles.boxes = (first, second)
    before = batch.particles.population.copy()
    with pytest.raises(RuntimeError, match="event budget"):
        _process(statistical_max_events=1).execute(batch, 300)
    assert batch.particles.boxes[0] is first
    assert batch.particles.boxes[1] is second
    np.testing.assert_array_equal(batch.particles.population, before)
    for box in batch.particles.boxes:
        assert box.clock == box.rng[1] == 0


def test_work_limits_are_explicit_and_zero_duration_is_identity():
    """Reject a too-large active pair matrix before changing clocks or RNG."""
    aerosol = _two_modes([2, 3], buffer_capacity=0)
    box = aerosol.particles.boxes[0]
    process = _process(statistical_max_pair_evaluations=1)
    assert process.execute(aerosol, 0) is aerosol
    with pytest.raises(OverflowError, match="pair budget"):
        process.execute(aerosol, 1)
    assert aerosol.particles.boxes[0] is box
    assert box.rng[1] == box.clock == 0
    with pytest.raises(ValueError, match="positive integer"):
        _process(statistical_max_events=True).execute(aerosol, 1)


def test_flank_budget_is_checked_before_subdivision():
    """An infeasible refinement must fail before constructing expanded geometry."""
    aerosol = _build_test_aerosol(_one_flank())
    process = _process(
        statistical_flank_intervals=10**20, statistical_max_pair_evaluations=20
    )
    with pytest.raises(OverflowError, match="pair budget"):
        process.rate(aerosol)


def test_zero_event_clock_cannot_stagnate_silently():
    """A time interval below the parcel clock precision fails atomically."""
    aerosol = _build_test_aerosol(_one_flank())
    initial = aerosol.particles.boxes[0]
    initial.clock = 1e20
    with pytest.raises(ValueError, match="clock cannot advance"):
        _process().execute(aerosol, 1)
    assert aerosol.particles.boxes[0] is initial


def test_broad_flank_rate_converges_to_integrated_nonlinear_kernel():
    """Equal-number subdivisions recover a continuous finite-cohort integral."""

    class QuadraticDryMass(_UnitKernel):
        """Size-sensitive oracle giving each member an analytic collision weight."""

        def kernel(self, particle, temperature, pressure):
            """Use dry mass in units of 10⁻¹⁸ kg to define a quadratic pair law."""
            dry_squared = (particle.masses[0, :, 0] / 1e-18) ** 2
            return dry_squared[:, None] + dry_squared[None, :]

    fit = _one_flank()
    fit.boxes[0].weight[:] = 12
    aerosol = _build_test_aerosol(fit)
    # The endpoint coordinate t has density 2t. E[(1+7t)^2] follows directly
    # from E[t]=2/3 and E[t²]=1/2. All distinct-member pairs have this law.
    exact = 12 * 11 * (1 + 14 * 2 / 3 + 49 / 2)
    errors = []
    for intervals in (1, 4, 16, 32):
        process = Coagulation(
            QuadraticDryMass("particle_resolved"),
            statistical_flank_intervals=intervals,
        )
        errors.append(abs(process.rate(aerosol)[0] + exact) / exact)
    assert np.all(np.diff(errors) < 0)
    assert errors[0] > 0.05
    assert errors[-1] < 2e-4


@pytest.mark.parametrize("counts", [(0.25, 0.25), (0.25, 0.75)])
def test_two_fractional_subgroups_cannot_collide_below_the_parcel_floor(counts):
    """A combined measure of at most one member consumes no random tickets."""
    aerosol = _two_modes(counts)
    expected = aerosol.particles.copy()
    process = _process()
    np.testing.assert_array_equal(process.rate(aerosol), [0, 0])
    process.execute(aerosol, 500)
    np.testing.assert_array_equal(
        aerosol.particles.population, expected.population
    )
    for initial, final in zip(
        expected.boxes, aerosol.particles.boxes, strict=True
    ):
        np.testing.assert_array_equal(initial.rng, final.rng)
        assert initial.clock + 500 == final.clock


def test_asymmetric_custom_law_fails_before_sampling():
    """An unordered physical encounter rate must be invariant to parent order."""

    class Asymmetric(_UnitKernel):
        def kernel(self, particle, temperature, pressure):
            """Return a deliberately order-dependent pair matrix."""
            return np.triu(super().kernel(particle, temperature, pressure))

    process = Coagulation(Asymmetric("particle_resolved"))
    aerosol = _two_modes([2, 2])
    with pytest.raises(ValueError, match="symmetric"):
        process.execute(aerosol, 500)
    assert aerosol.particles.boxes[0].clock == 0


@pytest.mark.parametrize("cap", [1, 2, 4, 32])
def test_batch_drift_and_jump_variance(cap):
    """The unit kernel has exactly 9 choose 2 encounters per cubic metre."""
    aerosol = _two_modes([6, 3])
    particles = aerosol.particles
    layout = StatisticalCoagulationLayout.from_particles(particles)
    process = _process(statistical_max_batch_size=cap)
    _, _, amount, hazard = _get_pair_race(
        process.coagulation_strategy,
        layout.box_arrays(0),
        np.r_[particles.density, 1000.0],
        290.0,
        1e5,
        0.5,
        6,
        max_batch_size=cap,
    )
    # Self pairs debit two members, leaving one in the odd cohort.
    np.testing.assert_array_equal(amount, [min(cap, 3), min(cap, 3), 1])
    physical = np.array([15, 18, 3]) / 0.5
    np.testing.assert_allclose(amount * hazard, physical, rtol=1e-15)
    assert hazard @ amount**2 == pytest.approx(66 * min(cap, 3) + 6)
    np.testing.assert_allclose(process.rate(aerosol), [-144, 0])
    assert particles.boxes[0].rng[1] == 0


class _CrossKernel(BrownianCoagulationStrategy):
    """Only the original +1 and -2 cohorts can collide."""

    def kernel(self, particle, temperature, pressure):
        """Return 1 m³/s between unlike original members."""
        charge = particle.charge[0]
        return (np.multiply.outer(charge, charge) == -2).astype(float)


@pytest.mark.parametrize("smaller", [8, 8.25])
def test_batch_exhaustion_and_work(smaller):
    """Transfer eight pairs at once, then any fractional tail, with no buffer."""
    for cap in [1, 2, 4, 8, 16]:
        aerosol = _two_modes([13, smaller], buffer_capacity=0)
        data = aerosol.particles
        before = _inventory(data)
        events = int(np.ceil(8 / cap)) + int(smaller > 8)
        process = Coagulation(
            _CrossKernel("particle_resolved"),
            statistical_max_batch_size=cap,
            statistical_max_events=events,
        )
        process.execute(aerosol, 100)
        np.testing.assert_allclose(_inventory(data), before, atol=0, rtol=3e-15)
        assert data.population.sum() == 13
        assert data.boxes[0].rng[1] == 2 * events
        mass, count, charge, _ = StatisticalCoagulationLayout.from_particles(
            data
        ).box_arrays(0)
        assert count[charge == 1].sum() == 13 - smaller
        assert count[charge == -1].sum() == smaller
        assert not np.any(charge == -2)
        for daughter in mass[charge == -1]:
            np.testing.assert_allclose(
                daughter, np.array([3, 3, 1]) * 1e-18, rtol=1e-15, atol=0
            )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_brownian_batches_and_atomic_event_limit(mode):
    """Both kernel paths group encounters and roll back a rejected substep."""
    aerosol = _two_modes([128, 64], buffer_capacity=1)
    data = aerosol.particles
    data.volume[0] = 1e-14
    original = data.boxes
    inventory = _inventory(data)
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_max_batch_size=8,
        statistical_max_events=1,
        algorithm_mode=mode,
    )
    with pytest.raises(RuntimeError, match="event budget"):
        process.execute(aerosol, 1)
    assert data.boxes is original
    assert data.boxes[0].rng[1] == 0
    process.statistical_max_events = 128
    process.execute(aerosol, 0.02)
    events = int(data.boxes[0].rng[1]) // 2
    assert events > 0
    assert 192 - data.population.sum() == events * 8
    np.testing.assert_allclose(_inventory(data), inventory, rtol=3e-15, atol=0)


@pytest.mark.parametrize("cap", [0, -1, 1.5, True, np.bool_(True), 2**53 + 1])
def test_invalid_batch_size(cap):
    """Reject invalid or inexact integer caps before consuming tickets."""
    aerosol = _two_modes([6, 3])
    process = _process(statistical_max_batch_size=cap)
    with pytest.raises(ValueError, match="statistical_max_batch_size"):
        process.execute(aerosol, 0)
    assert aerosol.particles.boxes[0].rng[1] == 0


def test_batch_requires_statistical_full_pairs():
    """Do not silently drop an explicit approximation on another path."""
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_max_batch_size=4,
    )
    for aerosol, sampler in (
        (_build_test_aerosol(_make_singleton_fixture()), "full_pairs"),
        (_two_modes([6, 3]), "size_first"),
    ):
        process.statistical_sampler = sampler
        with pytest.raises(ValueError, match="StatisticalParticleData"):
            process.rate(aerosol)
        with pytest.raises(ValueError, match="StatisticalParticleData"):
            process.execute(aerosol, 1)


@pytest.mark.slow
def test_batch_refinement_against_unit_kernel_death_process():
    """Compare 128 fixed streams to the exact finite-box number law."""
    from scipy.linalg import expm

    # Unit kernel in 0.5 m³ gives a pure death chain at n(n-1) per second.
    n = np.arange(97)
    rates = n * (n - 1)
    generator = np.diag(-rates) + np.diag(rates[1:], -1)
    probability = expm(0.003 * generator)[-1]
    mean = probability @ n
    sigma = np.sqrt(probability @ (n - mean) ** 2)
    source = _two_modes([64, 32], buffer_capacity=0)
    deviations = []
    work = []
    for cap in (1, 2, 4, 8, 16):
        process = _process(statistical_max_batch_size=cap)
        counts = []
        events = []
        for seed in range(128):
            aerosol = deepcopy(source)
            aerosol.particles.boxes[0].rng[0] = seed
            process.execute(aerosol, 0.003)
            counts.append(aerosol.particles.population.sum())
            # Two tickets per jump and at most one final waiting ticket.
            events.append(int(aerosol.particles.boxes[0].rng[1]) // 2)
        spread = np.std(counts, ddof=1)
        deviations.append(abs(spread - sigma))
        work.append(np.mean(events))
        if cap == 1:
            assert abs(np.mean(counts) - mean) < 4 * sigma / np.sqrt(128)
            assert deviations[-1] < 0.25 * sigma
        # Limit mean error for this ensemble separately from the noise
        # inflation, which is an expected consequence of grouping.
        assert abs(np.mean(counts) - mean) < 0.05 * mean
    assert np.all(np.diff(deviations) > 0)
    assert np.all(np.diff(work) < 0)
    assert work[-1] < work[0] / 10


@pytest.mark.parametrize("diagonal", [False, True])
def test_batch_carries_rounded_parent_balance(diagonal):
    """Rounded-up batches transfer only the exact remaining parent measure."""
    initial = np.array([9.0 if diagonal else 5.0, 0.1, 0.9, 4.0])
    # Distinct unit species make each parent's inventory observable.
    state = (
        np.eye(4),
        initial.copy(),
        np.zeros(4, dtype=int),
        np.arange(4),
        np.arange(4),
    )
    balances = {}
    for right, amount in [(1, 0.1), (1, 0.9), (0 if diagonal else 1, 4.0)]:
        state = _collide_cohorts_with_delta(
            *state, 0, right, amount, False, balances=balances
        )[:5]
    mass, count, _, subgroup, origin = state
    remaining = Fraction(initial[0]) - Fraction(0.1) - Fraction(0.9)
    daughter = remaining / 2 if diagonal else remaining
    assert daughter < 4 and count[-1] == 4
    assert balances[(-1, subgroup[-1])] == daughter
    if not diagonal:
        assert Fraction(count[0]) == 4 - daughter
    exact = [
        balances.get((i, g), Fraction(n))
        for i, g, n in zip(origin, subgroup, count, strict=True)
    ]
    for species, expected in enumerate(initial):
        assert sum(
            n * int(m) for n, m in zip(exact, mass[:, species], strict=True)
        ) == Fraction(expected)


def test_batch_checkpoint_identity():
    """Only the approximate process needs a new CPU configuration key."""
    from particula.execution.cpu_configuration import cpu_process_identity

    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    exact = cpu_process_identity(process)
    del process.statistical_max_batch_size
    assert process.statistical_max_batch_size == 1
    assert cpu_process_identity(process) == exact
    process.execute(_two_modes([6, 3]), 0.01)
    process.statistical_max_batch_size = 4
    assert cpu_process_identity(process) != exact
