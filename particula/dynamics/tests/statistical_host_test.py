"""Statistical host intervals, checked against direct weighted-node calls."""

import pickle
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from particula.aerosol import Aerosol
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.dynamics.forced_parcel import (
    IntervalControls,
    IntervalFailure,
    ParcelBatch,
    advance_host_interval,
)
from particula.dynamics.statistical_host import (
    StatisticalHostIntervalTrial,
    advance_statistical_host_interval,
)
from particula.dynamics.tests.forced_interval_test import (
    _LATENT,
    _PROCESS,
    _STEP,
    _native,
    _pressure,
)
from particula.dynamics.tests.host_interval_test import _weighted
from particula.particles import (
    StatisticalParticleData,
    StatisticalParticleTransport,
)


def _opening(*, compressed=False):
    """Two active cells and one empty cell with non-positional IDs."""
    batch, forcing = _weighted()
    source = batch.state.particles
    if compressed:
        source.masses[0, 2] = source.masses[0, 0] * 1.01
        source.masses[1, 2] = source.masses[1, 0] * 0.99
        source.population[batch.occupied] = 0.375
    fitted = StatisticalParticleData.from_resolved(
        source,
        species=("salt",),
        water_index=0,
        registry=(71,),
        capacity=1 if compressed else 3,
        buffer_capacity=2,
        attempts=0,
    )
    fitted.box_ids = (9, 1, 5)
    for i, box in enumerate(fitted.boxes):
        box.clock = 4.0 + i
        box.rng[:] = [1024 + i, 17 - i]
        box.row_ids += 32
        if len(box.role) > 1:
            box.role[-1] = 3
    state = Aerosol(
        particles=fitted,
        gas=batch.state.gas,
        environment=batch.state.environment,
    )
    return state, forcing


def _advance(state, forcing, **kwargs):
    return advance_statistical_host_interval(
        state,
        forcing,
        epoch=forcing.epoch,
        time_s=forcing.time_s[0],
        process=_PROCESS,
        controls=IntervalControls(
            end_s=forcing.time_s[-1], max_step_s=_STEP, **kwargs
        ),
    )


def _reference(state, forcing, method):
    """Run the underlying public call directly on the same positive nodes."""
    layout, nodes = StatisticalCondensationLayout.from_particles(
        state.particles, water_index=0
    )
    opening = ParcelBatch(
        state=Aerosol(
            particles=nodes, gas=state.gas, environment=state.environment
        ),
        epoch=forcing.epoch,
        time_s=forcing.time_s[0],
        cell_id=forcing.cell_id,
        occupied=nodes.population > 0,
        class_id=np.arange(nodes.population.size, dtype=np.int64).reshape(
            nodes.population.shape
        ),
    )
    direct = advance_host_interval(
        opening,
        forcing,
        process=_PROCESS,
        controls=IntervalControls(
            end_s=forcing.time_s[-1], max_step_s=_STEP, method=method
        ),
    )
    return direct, layout.restore(
        direct.particles, direct.end_s - direct.start_s, allow_retirement=False
    )


def _check_identity(old, new, elapsed):
    """Check physical labels, row ownership, unused slots and local clocks."""
    assert old.box_ids == new.box_ids and old.species == new.species
    assert (old.capacity, old.buffer_capacity) == (
        new.capacity,
        new.buffer_capacity,
    )
    assert not np.shares_memory(old.volume, new.volume)
    np.testing.assert_array_equal(old.volume, new.volume)
    np.testing.assert_array_equal(old.population, new.population)
    np.testing.assert_allclose(
        old.species_mass_inventory,
        new.species_mass_inventory,
        rtol=2e-15,
        atol=0,
    )
    for a, b in zip(old.boxes, new.boxes, strict=True):
        assert b.clock == a.clock + elapsed
        for field in ("role", "row_ids", "weight", "rng"):
            x, y = getattr(a, field), getattr(b, field)
            np.testing.assert_array_equal(x, y)
            assert not np.shares_memory(x, y)
        for field in (
            "rho",
            "registry",
            "row",
            "count",
            "charge",
            "exchange_origin",
        ):
            np.testing.assert_array_equal(
                a.packet.get(field), b.packet.get(field)
            )
        for key in a.packet.keys() & b.packet.keys():
            assert not np.shares_memory(a.packet[key], b.packet[key])


def _accept(trial, forcing):
    """Carry the accepted particles and both transfers to a shorter interval."""
    q = forcing.q[-1] + trial.vapor_kg / forcing.dry_mass
    t = forcing.temperature[-1] + trial.heat_net_J / (
        forcing.dry_mass * _PROCESS.cp
    )
    state = _native(trial.particles, t, q, forcing.density[0])
    temp = np.stack([t, t + 0.01, t])
    vapor = np.stack([q, q * 1.001, q])
    return state, replace(
        forcing,
        epoch=forcing.epoch + 1,
        time_s=trial.end_s + _STEP * np.array([0.0, 2.0, 5.0]),
        temperature=temp,
        q=vapor,
        pressure=_pressure(temp, vapor, forcing.density),
    )


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
@pytest.mark.parametrize("compressed", [False, True])
def test_two_accepted_intervals(method, compressed):
    """Feed back both air totals and carry the accepted native population."""
    state, forcing = _opening(compressed=compressed)
    for _ in range(2):
        before = pickle.dumps((state, forcing))
        direct, expected = _reference(state, forcing, method)
        with patch(
            "particula.dynamics.statistical_host.advance_host_interval",
            wraps=advance_host_interval,
        ) as solver:
            trial = _advance(state, forcing, method=method)
            solver.assert_called_once()
        assert isinstance(trial, StatisticalHostIntervalTrial)
        assert not hasattr(trial, "event_state")
        assert (trial.start_s, trial.end_s) == (
            forcing.time_s[0],
            forcing.time_s[-1],
        )
        assert not np.shares_memory(trial.cell_id, forcing.cell_id)
        np.testing.assert_array_equal(trial.cell_id, [9, 1, 5])
        np.testing.assert_array_equal(trial.vapor_kg, direct.vapor_kg)
        np.testing.assert_array_equal(trial.heat_net_J, direct.heat_net_J)
        np.testing.assert_array_equal(np.sign(trial.vapor_kg), [1, -1, 0])
        _check_identity(
            state.particles, trial.particles, trial.end_s - trial.start_s
        )
        for actual, reference in zip(
            trial.particles.boxes, expected.boxes, strict=True
        ):
            assert actual.packet.keys() == reference.packet.keys()
            for key, value in actual.packet.items():
                np.testing.assert_array_equal(value, reference.packet[key])
        gain = (
            trial.particles.water_mass_inventory
            - state.particles.water_mass_inventory
        )
        np.testing.assert_allclose(-gain, trial.vapor_kg, rtol=2e-13, atol=0)
        np.testing.assert_allclose(
            _LATENT * gain, trial.heat_net_J, rtol=2e-13, atol=0
        )
        assert pickle.dumps((state, forcing)) == before
        state, forcing = _accept(trial, forcing)


@pytest.mark.parametrize("empty", [False, True])
def test_discard_and_idle_boxes(empty):
    """No exchange retains the original decoder, including all-empty batches."""
    state, forcing = _opening()
    if empty:
        state.particles = replace(
            state.particles, boxes=(state.particles.boxes[-1],) * 3
        )
    before = pickle.dumps((state, forcing))
    trial = _advance(state, forcing, phase_exchange=empty)
    _check_identity(state.particles, trial.particles, trial.end_s)
    np.testing.assert_array_equal(trial.vapor_kg, 0)
    np.testing.assert_array_equal(trial.heat_net_J, 0)
    trial.particles.volume[:] = 0
    trial.particles.boxes[0].rng[:] = 0
    trial.cell_id[:] = 0
    assert pickle.dumps((state, forcing)) == before


def _exchange(particles, donor, fraction):
    session = StatisticalParticleTransport.from_populations(
        particles, particles, boxes=(0, 1)
    )
    session.exchange(donor=donor, fraction=fraction)
    return replace(
        particles,
        boxes=(
            session.to_statistical_particles(0).boxes[0],
            session.to_statistical_particles(1).boxes[0],
            particles.boxes[2],
        ),
    )


def test_closed_transport_and_rejoin():
    """Reuniting one parent preserves both local water histories."""
    state, forcing = _opening()
    particles = state.particles
    empty = particles.boxes[2]
    particles = replace(
        particles,
        boxes=(
            particles.boxes[0],
            replace(empty, rng=np.array([84, 5], dtype=np.uint64)),
            empty,
        ),
    )
    state.particles = _exchange(particles, 0, 0.25)
    # Supply subsaturation and supersaturation to the two fractions.
    forcing.q[:, 1] = 0.016
    forcing.pressure[:] = _pressure(
        forcing.temperature, forcing.q, forcing.density
    )
    state = _native(
        state.particles,
        forcing.temperature[0],
        forcing.q[0],
        forcing.density[0],
    )
    trial = _advance(state, forcing)
    np.testing.assert_array_equal(np.sign(trial.vapor_kg), [1, -1, 0])
    _check_identity(state.particles, trial.particles, trial.end_s)
    state, forcing = _accept(trial, forcing)
    joined = _exchange(state.particles, 1, 1.0)
    np.testing.assert_array_equal(joined.population.sum(1), [2.0, 0, 0])
    np.testing.assert_array_equal(joined.boxes[1].rng, [84, 5])
    np.testing.assert_allclose(
        joined.water_mass_inventory.sum(),
        particles.water_mass_inventory.sum() - trial.vapor_kg.sum(),
        rtol=2e-15,
        atol=0,
    )
    packet = joined.boxes[0].packet
    np.testing.assert_array_equal(
        np.sort(packet["exchange_origin"]),
        np.sort(state.particles.boxes[0].packet["exchange_origin"]),
    )
    for group, origin in enumerate(packet["exchange_origin"]):
        count = particles.boxes[0].weight[origin]
        edges = packet["edge_group"] == group
        live = packet["node_count"][edges] > 0
        water = packet["node_mass"][edges, :, -1][live]
        initial = particles.boxes[0].packet["water"][origin]
        assert water.min() < initial < water.max()
        np.testing.assert_array_equal(
            np.sort(packet["node_count"][edges][live]),
            [count / 4, 3 * count / 4],
        )

    # Advance the reunited flanks again, with the receiver now empty.
    state.particles = joined
    again = _advance(state, forcing)
    _check_identity(joined, again.particles, again.end_s - again.start_s)
    np.testing.assert_array_equal(np.sign(again.vapor_kg), [1, 0, 0])
    direct, expected = _reference(state, forcing, "fixed_relaxed")
    np.testing.assert_array_equal(again.vapor_kg, direct.vapor_kg)
    np.testing.assert_array_equal(
        again.particles.boxes[0].packet["node_mass"],
        expected.boxes[0].packet["node_mass"],
    )


@pytest.mark.parametrize(
    "fault",
    [
        "species",
        "water",
        "charge",
        "density",
        "order",
        "clock",
        "masked",
        "count",
        "late",
    ],
)
def test_reject_without_mutation(fault):
    """Reject unsupported bindings and failures even after accepted steps."""
    state, forcing = _opening(compressed=fault == "count")
    particles = state.particles
    options = {}
    error = ValueError
    if fault == "species":
        particles.species = ("salt", "dust")
    elif fault == "water":
        particles.species = ("Water",)
    elif fault == "charge":
        particles.boxes[0].packet["charge"][0] = 1
    elif fault == "density":
        for box in particles.boxes:
            box.packet["rho"][:] = 1700
    elif fault == "order":
        forcing.cell_id[:] = [1, 9, 5]
    elif fault == "clock":
        particles.boxes[-1].clock = 1e18
    elif fault == "masked":
        particles.boxes[0].weight = np.ma.array(
            [0.25, 1.75], mask=[True, False]
        )
    elif fault == "count":
        packet = particles.boxes[0].packet
        packet["count"] = np.array([2**53 + 1], dtype=np.int64)
    else:
        error = IntervalFailure
        options["max_trials"] = 2
    before = pickle.dumps((state, forcing))
    with pytest.raises(error):
        _advance(state, forcing, **options)
    assert pickle.dumps((state, forcing)) == before


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("core", "dry core"),
        ("storage", "water inventory"),
    ],
)
def test_unsupported_shape(fault, reason):
    """Valid native shapes can lack cores or lose water in the row cache."""
    from particula.particles._statistical.condensation_shape import (
        _populate_shape_caches,
    )

    state, forcing = _opening()
    layout, _ = StatisticalCondensationLayout.from_particles(state.particles)
    box = state.particles.boxes[0]
    box.packet = layout.packets[0]
    if fault == "core":
        box.packet["node_mass"][0, 1, 0] = 0
    else:
        # The physical node still has count 0.25. The per-unit inventory
        # rounds on the subnormal grid before multiplication by row weight.
        tiny = np.finfo(float).tiny
        box.packet["node_count"][0, 1] = tiny
        box.weight[0] = 0.25 / tiny
    _populate_shape_caches(box.packet)
    state.particles.validate_representation()
    before = pickle.dumps((state, forcing))
    with pytest.raises(ValueError, match=reason):
        _advance(state, forcing)
    assert pickle.dumps((state, forcing)) == before


def test_underweight_flank():
    """A normal fitted weight may be too small for a physical endpoint."""
    state, forcing = _opening(compressed=True)
    state.particles.boxes[0].weight[:] = np.finfo(float).tiny
    state.particles.validate_representation()
    with pytest.raises(ValueError, match="endpoint physical counts"):
        _advance(state, forcing, phase_exchange=False)


def test_count_overflow():
    """Two finite rows can exceed the range for a physical cell count."""
    state, forcing = _opening()
    state.particles.boxes[0].weight[:] = 1e308
    state.particles.validate_representation()
    with pytest.raises(ValueError, match="cell count"):
        _advance(state, forcing, phase_exchange=False)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("lane", [0, 1])
def test_adjacent_endpoint_masses_survive_idle_growth(dtype, lane):
    """Even a one-bit difference distinguishes two physical endpoints."""
    from particula.particles._statistical.condensation_shape import (
        _populate_shape_caches,
    )

    state, forcing = _opening()
    layout, _ = StatisticalCondensationLayout.from_particles(state.particles)
    box = state.particles.boxes[0]
    box.packet = packet = layout.packets[0]
    packet["edge_group"] = packet["edge_group"].astype(dtype)
    mass = packet["node_mass"]
    mass[0, 0] = mass[0, 1]
    mass[0, 0, lane] = np.nextafter(mass[0, 0, lane], np.inf)
    packet["node_count"][0] = 0.5
    _populate_shape_caches(packet)
    state.particles.validate_representation()
    before = pickle.dumps((state, forcing))
    trial = _advance(state, forcing, phase_exchange=False)
    saved = trial.particles.boxes[0]
    np.testing.assert_array_equal(saved.allocation, box.allocation)
    assert saved.packet.keys() == packet.keys()
    for key, value in packet.items():
        np.testing.assert_array_equal(saved.packet[key], value, strict=True)
    assert pickle.dumps((state, forcing)) == before


def test_scalar_count():
    """Reject malformed count metadata at the public input boundary."""
    state, forcing = _opening()
    state.particles.boxes[0].packet["count"] = np.array(3)
    with pytest.raises(ValueError, match="count"):
        _advance(state, forcing)


def test_lost_endpoint_bit(monkeypatch):
    """Aggregate rounding must never hide an incorrect live water mass."""
    from particula.particles._statistical.condensation_shape import (
        _populate_shape_caches,
    )

    state, forcing = _opening()
    before = pickle.dumps((state, forcing))
    restore = StatisticalCondensationLayout.restore

    def lose_water(layout, *args, **kwargs):
        result = restore(layout, *args, **kwargs)
        packet = result.boxes[0].packet
        mass = packet["node_mass"]
        mass[0, 1, 1] = np.nextafter(mass[0, 1, 1], 0.0)
        _populate_shape_caches(packet)
        result.validate_representation()
        return result

    monkeypatch.setattr(StatisticalCondensationLayout, "restore", lose_water)
    with pytest.raises(ValueError, match="endpoint masses"):
        _advance(state, forcing)
    assert pickle.dumps((state, forcing)) == before


@pytest.mark.parametrize("shape", [False, True])
def test_scalar_total(shape):
    """Reject scalar row metadata for both compact and evolved storage."""
    state, forcing = _opening()
    box = state.particles.boxes[0]
    if shape:
        layout, _ = StatisticalCondensationLayout.from_particles(
            state.particles
        )
        box.packet = layout.packets[0]
    box.packet["total"] = np.array(box.packet["total"][0])
    with pytest.raises(ValueError, match="total"):
        _advance(state, forcing)


def _scaled_rows(unit, liquid=3.2e-16, dry=5e-17):
    """Keep physical masses and counts fixed while scaling stored counts."""
    from particula.particles._statistical.condensation_shape import (
        _populate_shape_caches,
    )

    state, forcing = _opening()
    particles = state.particles
    layout, _ = StatisticalCondensationLayout.from_particles(particles)
    box = particles.boxes[0]
    box.packet = layout.packets[0]
    box.packet["node_count"][:, 1] = unit
    box.weight[:] = 0.25 / unit
    box.packet["node_mass"][:, 1] = [dry, liquid]
    _populate_shape_caches(box.packet)
    particles.validate_representation()
    forcing.q[:, 0] = 0.015550999427618985
    forcing.pressure[:] = _pressure(
        forcing.temperature, forcing.q, forcing.density
    )
    return _native(
        particles, forcing.temperature[0], forcing.q[0], forcing.density[0]
    ), forcing


@pytest.mark.parametrize("liquid, material", [(3.2e-16, "water"), (0.0, "dry")])
def test_cached_inventory_loss(liquid, material):
    """A shared error at both boundaries can cancel in the net transfer."""
    state, forcing = _scaled_rows(np.finfo(float).tiny, liquid)
    assert state.particles.species_mass_inventory[0, 0] == 0
    if liquid:
        assert state.particles.water_mass_inventory[0] != 0.5 * liquid
    before = pickle.dumps((state, forcing))
    with patch(
        "particula.dynamics.statistical_host.advance_host_interval",
        wraps=advance_host_interval,
    ) as solver:
        with pytest.raises(ValueError, match=f"{material} inventory"):
            _advance(state, forcing)
        solver.assert_not_called()
    assert pickle.dumps((state, forcing)) == before


def test_restored_inventory_loss():
    """The opening dry product fits exactly but newly acquired water vanishes."""
    info = np.finfo(float)
    state, forcing = _scaled_rows(info.tiny, liquid=0.0, dry=info.eps)
    assert state.particles.species_mass_inventory[0, 0] == 0.5 * info.eps
    before = pickle.dumps((state, forcing))
    direct, restored = _reference(state, forcing, "fixed_relaxed")
    assert direct.vapor_kg[0] < 0 and restored.water_mass_inventory[0] == 0
    with pytest.raises(
        ValueError, match="water inventory disagrees with nodes"
    ):
        _advance(state, forcing)
    assert pickle.dumps((state, forcing)) == before


def test_representable_row_scaling():
    """Reciprocal scaling leaves solver nodes and both transfers unchanged."""
    reference = _advance(*_scaled_rows(1.0))
    state, forcing = _scaled_rows(1e-286)
    before = pickle.dumps((state, forcing))
    trial = _advance(state, forcing)
    np.testing.assert_array_equal(trial.vapor_kg, reference.vapor_kg)
    np.testing.assert_array_equal(trial.heat_net_J, reference.heat_net_J)
    np.testing.assert_array_equal(
        trial.particles.boxes[0].packet["node_mass"],
        reference.particles.boxes[0].packet["node_mass"],
    )
    np.testing.assert_allclose(
        trial.particles.species_mass_inventory[0, 0],
        2.5e-17,
        rtol=2e-15,
        atol=0,
    )
    np.testing.assert_allclose(
        trial.particles.water_mass_inventory[0],
        1.6e-16 - trial.vapor_kg[0],
        rtol=2e-15,
        atol=0,
    )
    assert pickle.dumps((state, forcing)) == before


def test_small_relative_dry_loss():
    """A nonzero packet mass can still be inaccurate after weighting."""
    state, forcing = _scaled_rows(1e-300, liquid=0.0)
    error = state.particles.species_mass_inventory[0, 0] / 2.5e-17 - 1
    assert 1e-8 < abs(error) < 1e-7
    with pytest.raises(ValueError, match="dry inventory"):
        _advance(state, forcing, phase_exchange=False)


def test_subnormal_node_inventory():
    """Four rounded products can hide a full spacing of dry mass."""
    from particula.particles._statistical.condensation_shape import (
        _populate_shape_caches,
    )

    state, forcing = _scaled_rows(1.0)
    box = state.particles.boxes[0]
    box.weight[0] = 1.0
    packet = box.packet
    for key in ("edge_group", "node_mass", "node_count", "draws", "resolution"):
        packet[key] = packet[key][[0, 0, 1]]
    packet["node_count"][:2] = 2.0**-1010
    packet["node_mass"][:2, :, 1] = 2.0**-48
    dry = packet["node_mass"][:2, :, 0]
    dry[:] = np.array([[10, 11], [13, 14]]) * 2.0**-68
    _populate_shape_caches(packet)
    state.particles.validate_representation()
    quantum = np.finfo(float).smallest_subnormal
    assert dry.sum() * 2.0**-1010 == 3 * quantum
    assert box.get_row_inventory()[0, 0] == 4 * quantum
    before = pickle.dumps((state, forcing))
    with pytest.raises(ValueError, match="outside numerical range"):
        _advance(state, forcing, phase_exchange=False)
    assert pickle.dumps((state, forcing)) == before

    # Exact subnormal products are still valid.
    dry[:] = np.array([[1, 2], [3, 4]]) * 2.0**-64
    _populate_shape_caches(packet)
    trial = _advance(state, forcing, phase_exchange=False)
    assert trial.particles.boxes[0].get_row_inventory()[0, 0] == 10 * quantum
