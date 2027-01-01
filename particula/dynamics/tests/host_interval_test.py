"""Independent CPU growth proposals for transported particle populations."""

from dataclasses import fields, replace

import numpy as np
import pytest
from particula.dynamics.forced_parcel import (
    HostIntervalTrial,
    IntervalControls,
    IntervalFailure,
    advance_forced_interval,
    advance_host_interval,
)
from particula.dynamics.tests.forced_interval_test import (
    _LATENT,
    _PROCESS,
    _STEP,
    _advance,
    _chamber,
    _crossing_case,
    _native,
    _one_class,
    _pressure,
    _snapshot,
)
from particula.particles import ParticleData


def _host(batch, forcing, method="fixed_relaxed", **options):
    return advance_host_interval(
        batch,
        forcing,
        process=_PROCESS,
        controls=IntervalControls(
            end_s=forcing.time_s[-1], max_step_s=_STEP, method=method, **options
        ),
    )


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_discrete_agreement(method):
    """Keep every changing knot, including the internal humidity peak."""
    batch, forcing = _chamber()
    before = _snapshot(batch, forcing)
    options = {"output_s": (2.5 * _STEP,)}
    reference = _advance(batch, forcing, method, **options)
    result = _host(batch, forcing, method, **options)
    assert isinstance(result, HostIntervalTrial)
    assert {f.name for f in fields(result)} == {
        "cell_id",
        "start_s",
        "end_s",
        "particles",
        "vapor_kg",
        "heat_net_J",
    }
    assert result.start_s == batch.time_s
    assert result.end_s == forcing.time_s[-1]
    np.testing.assert_array_equal(result.cell_id, [9, 1, 5])
    assert not np.shares_memory(result.cell_id, batch.cell_id)
    assert result.particles.distribution_type == "discrete"
    np.testing.assert_array_equal(
        result.particles.masses, reference.particles.masses
    )
    np.testing.assert_array_equal(result.vapor_kg, reference.vapor_kg)
    np.testing.assert_array_equal(result.heat_net_J, reference.heat_net_J)
    last = reference.steps[-1]
    assert len(reference.steps) > 2
    assert (
        result.heat_net_J[0] != _LATENT * (last.gross_kg - last.release_kg)[0]
    )
    assert _snapshot(batch, forcing) == before


def _weighted(kind="particle_resolved", scale=1.0):
    """Shrink each sample and its counts together, keeping air intensive."""
    batch, forcing = _chamber()
    base = batch.state.particles
    counts = scale * np.array([[0.25, 0, 1.75], [2.5, 0, 0.125], [0, 0, 0]])
    masses = base.masses.copy()
    masses[~batch.occupied] = 0
    # Two wet classes evaporate in the first box. Two bare cores grow
    # in the second. Keep unequal dry sizes, slot gaps and reversed IDs.
    masses[0, 0, 0] = 5e-15
    masses[1, 2, 0] = 0
    particles = ParticleData(
        masses=masses,
        population=counts,
        charge=base.charge.copy(),
        volume=base.volume * scale / 2**28,
        density=base.density.copy(),
        distribution_type=kind,
    )
    forcing = replace(
        forcing,
        volume=particles.volume.copy(),
        dry_mass=forcing.dry_mass * scale / 2**28,
    )
    for values in (forcing.temperature, forcing.q, forcing.pressure):
        values[:] = values[0]
    state = _native(
        particles, forcing.temperature[0], forcing.q[0], forcing.density[0]
    )
    return replace(batch, state=state), forcing


@pytest.mark.parametrize("kind", ["discrete", "particle_resolved"])
@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_fractional_feedback(kind, method):
    """An equivalent integer sample gives the same per-member growth."""
    batch, forcing = _weighted(kind)
    before = _snapshot(batch, forcing)
    original = batch.state.particles
    scale = 2**28
    reference = _advance(*_weighted("discrete", scale), method)
    result = _host(batch, forcing, method)
    p = result.particles
    assert p.distribution_type == original.distribution_type == kind
    assert p.masses.shape == (3, 3, 2)
    for name in ("masses", "population", "volume", "charge", "density"):
        a, b = getattr(p, name), getattr(original, name)
        assert not np.shares_memory(a, b)
        if name != "masses":
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(p.masses[..., 1], original.masses[..., 1])
    np.testing.assert_array_equal(p.masses[~batch.occupied], 0)
    np.testing.assert_array_equal(p.masses, reference.particles.masses)
    np.testing.assert_array_equal(result.vapor_kg * scale, reference.vapor_kg)
    gain = np.sum(
        original.population * (p.masses[..., 0] - original.masses[..., 0]),
        axis=1,
    )
    np.testing.assert_array_equal(np.sign(gain), [-1, 1, 0])
    np.testing.assert_allclose(result.vapor_kg, -gain, rtol=2e-15, atol=0)
    np.testing.assert_allclose(
        result.heat_net_J, _LATENT * gain, rtol=2e-15, atol=0
    )
    assert _snapshot(batch, forcing) == before


def test_changed_opening():
    """Transport can repopulate cells and change the carrier between calls."""
    batch, forcing = _weighted()
    first = _host(batch, forcing)
    particles = first.particles.copy()
    particles.population[2, 1] = 0.375
    particles.masses[2, 1] = [0, 2e-16]
    particles.population[0, 0] = 0
    particles.masses[0, 0] = 0
    density = forcing.density * 1.125
    temp = forcing.temperature + 0.5
    q = forcing.q * 0.9
    batch = replace(
        batch,
        epoch=batch.epoch + 1,
        time_s=first.end_s,
        state=_native(particles, temp[0], q[0], density[0]),
        occupied=particles.population > 0,
    )
    forcing = replace(
        forcing,
        epoch=batch.epoch,
        time_s=forcing.time_s + first.end_s,
        density=density,
        dry_mass=density[0] * particles.volume,
        temperature=temp,
        q=q,
        pressure=_pressure(temp, q, density),
    )
    before = _snapshot(batch, forcing)
    result = _host(batch, forcing)
    assert result.start_s == first.end_s
    assert first.vapor_kg[2] == 0 and result.vapor_kg[2] < 0
    np.testing.assert_array_equal(result.particles.masses[0, 0], 0)
    np.testing.assert_array_equal(
        result.particles.population, particles.population
    )
    assert _snapshot(batch, forcing) == before


def test_independent_crossings():
    """Tied crossings matter only when tracking activation continuously."""
    batch, forcing = _crossing_case("fixed_relaxed")
    p = batch.state.particles
    p.masses[0, 1] = p.masses[0, 2]
    p.population[0, 1] = p.population[0, 2]
    batch.occupied[0, 1] = True
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="simultaneous activation"):
        _advance(batch, forcing, "fixed_relaxed")
    result = _host(batch, forcing)
    np.testing.assert_array_equal(
        result.particles.masses[0, 1], result.particles.masses[0, 2]
    )
    assert _snapshot(batch, forcing) == before


def test_history_rejected():
    """Reject even a structurally valid history instead of dropping it."""
    batch, forcing = _chamber()
    events = _advance(batch, forcing, "fixed_relaxed").event_state
    for history in (events, ()):
        with pytest.raises(ValueError, match="event_state=None"):
            _host(replace(batch, event_state=history), forcing)


@pytest.mark.parametrize("kind", ["discrete", "particle_resolved"])
@pytest.mark.parametrize("device", ["cpu", "warp:cpu"])
def test_tracking_stays_strict(kind, device):
    """An absent history on the original call still starts tracking."""
    if device == "warp:cpu":
        pytest.importorskip("warp")
    batch, forcing = _weighted(kind, 1 if kind == "discrete" else 8)
    with pytest.raises(ValueError, match="integer|discrete"):
        advance_forced_interval(
            batch,
            forcing,
            process=_PROCESS,
            device=device,
            controls=IntervalControls(
                end_s=forcing.time_s[-1], max_step_s=_STEP
            ),
        )


@pytest.mark.parametrize(
    "fault",
    ["pdf", "charged", "padding", "core", "density", "pressure", "method"],
)
def test_bad_host_inputs(fault):
    """Check native storage, history and method before stepping."""
    batch, forcing = _weighted()
    p = batch.state.particles
    method = "fixed_relaxed"
    if fault == "pdf":
        p.distribution_type = "continuous_pdf"
        p.radius_grid = np.array([1e-7, 2e-7, 3e-7])
    elif fault == "charged":
        p.charge[0, 0] = 1
    elif fault == "padding":
        p.masses[0, 1, 1] = 1e-18
    elif fault == "core":
        p.masses[0, 0, 1] = 0
    elif fault == "density":
        forcing.density[1, 0] *= 1.01
    elif fault == "pressure":
        forcing.pressure[-1, 0] *= 1.01
    else:
        method = "euler"
    before = _snapshot(batch, forcing)
    with pytest.raises(ValueError):
        _host(batch, forcing, method)
    assert _snapshot(batch, forcing) == before


def test_late_failure():
    """Do not publish an earlier accepted step on trial exhaustion."""
    batch, forcing = _weighted()
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="max_trials") as failure:
        _host(batch, forcing, max_trials=2)
    assert len(failure.value.attempts) == 2
    assert all(a.accepted for a in failure.value.attempts)
    assert _snapshot(batch, forcing) == before


def test_radius_limit():
    """Reject both a large input and growth across the warm law's limit."""
    for wet in (31e-6, 29.99999e-6):
        batch, forcing = _one_class([0.0, _STEP], 290.0, 0.02, 0.2e-6, wet, 0.5)
        before = _snapshot(batch, forcing)
        if wet > 30e-6:
            with pytest.raises(
                ValueError, match="unsupported dry core or liquid"
            ):
                _host(batch, forcing)
        else:
            with pytest.raises(IntervalFailure, match="wet radius"):
                _host(batch, forcing)
        assert _snapshot(batch, forcing) == before


def test_weighted_donor_limit():
    """Even with a neighboring wet cell, gross uptake needs local vapor."""
    batch, forcing = _weighted()
    batch.state.particles.population[1, 0] = 1e14 + 0.25
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="gross demand exceeds"):
        _host(batch, forcing)
    assert _snapshot(batch, forcing) == before


def test_unrepresentable_gain():
    """Do not give the host a zero ledger for unresolved weighted changes."""
    batch, forcing = _weighted()
    batch.state.particles.population[batch.occupied] = 1e-320
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="unrepresentable weighted"):
        _host(batch, forcing)
    assert _snapshot(batch, forcing) == before


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_temperature_limit(method):
    """Include the failed domain check when retries cannot stop warming."""
    batch, forcing = _one_class(
        [0.0, _STEP], 308.15, 0.05, 0.2e-6, 0.2e-6, 2e8 + 0.25
    )
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="temperature after exchange"):
        _host(batch, forcing, method, max_trials=3)
    assert _snapshot(batch, forcing) == before
