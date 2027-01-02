"""Growth and single-collection proposals after host transport."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from particula import _cpu_batch
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet_brownian as brownian,
)
from particula.dynamics.forced_parcel import (
    IntervalControls,
    IntervalFailure,
    advance_host_interval,
)
from particula.dynamics.super_droplet_interval import (
    advance_super_droplet_interval,
)
from particula.dynamics.tests.forced_interval_test import (
    _LATENT,
    _PROCESS,
    _STEP,
    _chamber,
    _native,
    _pressure,
    _snapshot,
)


def _case():
    batch, forcing = _chamber()
    p = batch.state.particles
    p.distribution_type = "particle_resolved"
    p.population[:2] = [[5, 0, 2], [3, 0, 3]]
    p.masses[:] = 0
    # Liquid first, then dry core. Active IDs descend across the gap.
    p.masses[:2, 0] = [2e-21, 6e-21]
    p.masses[:2, 2] = [4e-21, 4e-20]
    p.volume[:] = [1e-16, 2e-16, 4e-16]
    batch.class_id[1, 2] = 0
    forcing = replace(
        forcing, volume=p.volume.copy(), dry_mass=forcing.density[0] * p.volume
    )
    # Insertion order differs from native cell order [9, 1, 5].
    streams = {
        1: np.random.default_rng(25),
        5: np.random.default_rng(3),
        9: np.random.default_rng(72),
    }
    return batch, forcing, streams


def _advance(batch, forcing, streams, **options):
    return advance_super_droplet_interval(
        batch,
        forcing,
        process=_PROCESS,
        rng_by_cell=streams,
        controls=IntervalControls(
            end_s=forcing.time_s[-1], max_step_s=_STEP, **options
        ),
    )


def _states(streams):
    return {k: rng.bit_generator.state for k, rng in streams.items()}


def _endpoint(trial, forcing):
    temperature = forcing.temperature[-1] + trial.heat_net_J / (
        forcing.dry_mass * _PROCESS.cp
    )
    q = forcing.q[-1] + trial.vapor_kg / forcing.dry_mass
    return temperature, q


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_native_split(method):
    """Compare with a full growth solve and independent calls on grown boxes."""
    batch, forcing, streams = _case()
    before = _snapshot(batch, forcing), _states(streams)
    controls = IntervalControls(forcing.time_s[-1], _STEP, method=method)
    growth = advance_host_interval(
        batch, forcing, process=_PROCESS, controls=controls
    )
    temp, q = _endpoint(growth, forcing)
    pressure = _pressure(temp, q, forcing.density[-1])
    propose = brownian._propose_brownian
    with patch.object(brownian, "_propose_brownian", wraps=propose) as calls:
        trial = _advance(batch, forcing, streams, method=method)
    assert len(calls.call_args_list) == 3
    assert trial.start_s == batch.time_s and trial.end_s == controls.end_s
    np.testing.assert_array_equal(trial.cell_id, [9, 1, 5])
    np.testing.assert_array_equal(trial.vapor_kg, growth.vapor_kg)
    np.testing.assert_array_equal(trial.heat_net_J, growth.heat_net_J)
    assert np.all(trial.vapor_kg[:2] < 0)
    assert trial.vapor_kg[2] == trial.heat_net_J[2] == 0
    p = trial.particles
    np.testing.assert_array_equal(
        p.population, [[3, 0, 2], [1, 0, 2], [0, 0, 0]]
    )
    np.testing.assert_array_equal(trial.class_id, batch.class_id)
    np.testing.assert_array_equal(trial.occupied, p.population > 0)
    reference = deepcopy(streams)
    for i, cell in enumerate(batch.cell_id):
        # A seeded match alone could agree even with stale air.
        kw = calls.call_args_list[i].kwargs
        assert kw["temperature"] == temp[i]
        np.testing.assert_allclose(kw["pressure"], pressure[i], rtol=5e-16)
        assert kw["h"] == controls.end_s - batch.time_s
        box = _cpu_batch.box_view(batch.state, i).particles.copy()
        box.masses[0] = growth.particles.masses[i]
        direct = propose(
            box,
            temperature=temp[i],
            pressure=pressure[i],
            h=controls.end_s - batch.time_s,
            rng=reference[cell],
            certificate="grouped",
            ceiling=1.0,
        )
        for name in ("population", "masses", "charge"):
            np.testing.assert_array_equal(
                getattr(p, name)[i], getattr(direct.particle, name)[0]
            )
        assert (
            streams[cell].bit_generator
            is not trial.rng_by_cell[cell].bit_generator
        )
    assert _states(trial.rng_by_cell) == _states(reference)
    assert _states(reference)[5] == before[1][5]
    assert _states(reference)[9] != before[1][9]

    # Independent represented inventories per cell, including the split.
    original = batch.state.particles

    def inventory(data):
        return (data.population[..., None] * data.masses).sum(axis=1)

    old, new = inventory(original), inventory(p)
    np.testing.assert_allclose(
        new, inventory(growth.particles), rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(new[:, 1], old[:, 1], rtol=2e-15, atol=0)
    gain = new[:, 0] - old[:, 0]
    np.testing.assert_allclose(gain, -trial.vapor_kg, rtol=2e-15, atol=0)
    np.testing.assert_allclose(
        _LATENT * gain, trial.heat_net_J, rtol=2e-15, atol=0
    )
    np.testing.assert_array_equal(p.charge, 0)
    for name in ("cell_id", "class_id", "occupied"):
        assert not np.shares_memory(getattr(batch, name), getattr(trial, name))
    for name in ("population", "masses", "charge", "volume", "density"):
        assert not np.shares_memory(getattr(original, name), getattr(p, name))
    assert (_snapshot(batch, forcing), _states(streams)) == before


def _resume(batch, forcing, trial, order):
    """Adopt both transfers, then present the same cells in a new row order."""
    p = trial.particles.copy()
    for name in ("masses", "population", "charge", "volume"):
        values = getattr(p, name)
        values[:] = values[order]
    t, q = _endpoint(trial, forcing)
    temp = np.tile(t[order], (3, 1))
    vapor = np.tile(q[order], (3, 1))
    density = forcing.density[:, order]
    batch = replace(
        batch,
        state=_native(p, temp[0], vapor[0], density[0]),
        epoch=batch.epoch + 1,
        time_s=trial.end_s,
        cell_id=trial.cell_id[order],
        class_id=trial.class_id[order],
        occupied=trial.occupied[order],
    )
    forcing = replace(
        forcing,
        epoch=batch.epoch,
        time_s=forcing.time_s + trial.end_s,
        cell_id=batch.cell_id,
        volume=p.volume,
        dry_mass=forcing.dry_mass[order],
        temperature=temp,
        q=vapor,
        density=density,
        pressure=_pressure(temp, vapor, density),
    )
    return batch, forcing, trial.rng_by_cell


def test_evaporation_and_condensation():
    """Opposite air transfers survive collection and remain cell-local."""
    batch, forcing, streams = _case()
    particles = batch.state.particles
    particles.masses[0, [0, 2], 0] = 5e-20
    trial = _advance(batch, forcing, streams, method="rk23")
    np.testing.assert_array_equal(np.sign(trial.vapor_kg), [1, -1, 0])
    np.testing.assert_allclose(
        trial.heat_net_J, -_LATENT * trial.vapor_kg, rtol=2e-15, atol=0
    )
    np.testing.assert_allclose(
        trial.particles.species_mass_inventory[:, 0] + trial.vapor_kg,
        particles.species_mass_inventory[:, 0],
        rtol=2e-15,
        atol=0,
    )


def test_adopt_after_veto():
    """Retry the same draw, free a slot, then carry the surviving identities."""
    batch, forcing, streams = _case()
    batch.state.particles.population[1] = [1, 0, 1]
    vetoed = _advance(batch, forcing, streams)
    first = _advance(batch, forcing, streams)
    np.testing.assert_array_equal(
        vetoed.particles.masses, first.particles.masses
    )
    assert _states(vetoed.rng_by_cell) == _states(first.rng_by_cell)
    np.testing.assert_array_equal(first.occupied[1], [False, False, True])
    np.testing.assert_array_equal(first.class_id[1], [0, 0, 0])
    np.testing.assert_array_equal(first.particles.masses[~first.occupied], 0)
    saved = _states(first.rng_by_cell)
    ordered = _advance(*_resume(batch, forcing, first, [0, 1, 2]))
    order = [1, 2, 0]
    other = _advance(*_resume(batch, forcing, first, order))
    assert first.end_s == other.start_s < other.end_s
    for name in ("cell_id", "class_id", "occupied", "vapor_kg", "heat_net_J"):
        np.testing.assert_array_equal(
            getattr(ordered, name)[order], getattr(other, name)
        )
    for name in ("masses", "population", "charge"):
        np.testing.assert_array_equal(
            getattr(ordered.particles, name)[order],
            getattr(other.particles, name),
        )
    assert _states(first.rng_by_cell) == saved
    assert _states(ordered.rng_by_cell) == _states(other.rng_by_cell)
    for key in (1, 5):
        assert _states(other.rng_by_cell)[key] == saved[key]
    expected = deepcopy(first.rng_by_cell[9])
    expected.permutation([0, 2])
    expected.random(1)
    assert _states(other.rng_by_cell)[9] == expected.bit_generator.state


@pytest.mark.parametrize(
    ("volume", "message"),
    [
        (1e-21, "exceeds ceiling"),
        (10.0, "ticket spacing"),
        (2e-16, "wet radius"),
    ],
)
def test_late_rejection(volume, message):
    """A later box rejects even after a successful first collection."""
    batch, forcing, streams = _case()
    p = batch.state.particles
    p.volume[1] = forcing.volume[1] = forcing.dry_mass[1] = volume
    if message == "wet radius":
        # Each parent fits, but their combined volume exceeds the limit.
        p.masses[1, [0, 2], 0] = 4 * np.pi / 3 * 1000 * (25e-6) ** 3
    before = _snapshot(batch, forcing), _states(streams)
    with pytest.raises(ValueError, match=message):
        _advance(batch, forcing, streams, phase_exchange=False)
    assert (_snapshot(batch, forcing), _states(streams)) == before


def test_custom_generator_rejected():
    """A subclass can defeat stream isolation by returning itself on copy."""

    class SharedGenerator(np.random.Generator):
        def __deepcopy__(self, memo):
            return self

    batch, forcing, streams = _case()
    streams[9] = SharedGenerator(np.random.PCG64(72))
    before = _states(streams)
    with pytest.raises(TypeError, match="built-in NumPy generator"):
        _advance(batch, forcing, streams)
    assert _states(streams) == before


@pytest.mark.parametrize(
    "fault",
    ["charged", "fraction", "count", "discrete", "missing", "shared", "growth"],
)
def test_rejection(fault):
    """Keep both native input and generators on every rejection path."""
    batch, forcing, streams = _case()
    p = batch.state.particles
    if fault == "charged":
        p.charge[1, 0] = 1
    elif fault == "fraction":
        p.population[0, 0] = 1.5
    elif fault == "count":
        p.population[0, 0] = 2**53
    elif fault == "discrete":
        p.distribution_type = "discrete"
    elif fault == "missing":
        del streams[5]
    elif fault == "shared":
        streams[1] = np.random.Generator(streams[9].bit_generator)
    before = _snapshot(batch, forcing), _states(streams)
    with pytest.raises(IntervalFailure if fault == "growth" else ValueError):
        _advance(
            batch, forcing, streams, max_trials=1 if fault == "growth" else 100
        )
    assert (_snapshot(batch, forcing), _states(streams)) == before
