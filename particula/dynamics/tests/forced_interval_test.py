"""Small CPU chamber integrations with explicit dry-air and particle budgets."""

import math
import pickle
from dataclasses import replace

import numpy as np
import pytest
from particula.aerosol import Aerosol
from particula.dynamics import parcel
from particula.dynamics.forced_parcel import (
    IntervalControls,
    IntervalFailure,
    IntervalForcing,
    ParcelBatch,
    WaterParcel,
    _duration,
    advance_forced_interval,
    to_cuda_batch,
)
from particula.gas.environment_data import EnvironmentData
from particula.gas.gas_data import GasData
from particula.particles.particle_data import ParticleData
from particula.util.constants import GAS_CONSTANT

_LATENT = 2.5e6
_STEP = 2.0**-15
_CLOCKS = np.array([0.0, 6 * _STEP, 11 * _STEP])
_PROCESS = WaterParcel(
    kappa=0.48,
    dry_density=1450.0,
    dry_lane=1,
    liquid_lane=0,
    gas_names=("tracer", "water"),
    vapor_lane=1,
    rd=287.0,
    rv=461.505,
    cp=1004.5,
)


def _saturation(temperature):
    return 611.2 * np.exp(
        _LATENT * 0.01801528 / GAS_CONSTANT * (1 / 273.15 - 1 / temperature)
    )


def _pressure(temperature, q, density):
    return temperature * (density * _PROCESS.rd + density * q * _PROCESS.rv)


def _native(particles, temperature, q, density):
    vapor = density * q
    rh = vapor * _PROCESS.rv * temperature / _saturation(temperature)
    return Aerosol(
        particles=particles,
        gas=GasData(
            name=list(_PROCESS.gas_names),
            molar_mass=np.array([0.028, 0.01801528]),
            concentration=np.column_stack(([0.01, 0.02, 0.03], vapor)),
            partitioning=np.array([False, True]),
        ),
        environment=EnvironmentData(
            temperature.copy(),
            _pressure(temperature, q, density),
            np.column_stack(([0.8, 0.7, 0.6], rh)),
        ),
    )


def _chamber(volume=(0.25, 1.0, 4.0)):
    # The occupied rows each have one bare core, a gap and a wet class
    # (in descending class ID order). Padding also carries nonzero masses.
    counts = np.array([[4e8, 0, 6e8], [8e8, 0, 3e8], [0, 0, 0]])
    masses = np.empty((3, 3, 2))
    masses[:, :, 1] = (
        4
        * np.pi
        / 3
        * _PROCESS.dry_density
        * np.array([0.4e-6, 0.3e-6, 0.2e-6]) ** 3
    )
    masses[:, :, 0] = [0, 2e-15, 4 * np.pi / 3 * 1000 * (1.4e-6**3 - 0.2e-6**3)]
    particles = ParticleData(
        masses=masses,
        population=counts,
        charge=np.zeros_like(counts),
        density=np.array([1000.0, _PROCESS.dry_density]),
        volume=np.array(volume),
        distribution_type="discrete",
    )
    dry_mass = np.array([0.25, 1.0, 1.0])
    temperature = np.array(
        [[292.0, 289.0, 288.0], [291.0, 288.0, 287.0], [292.5, 290.0, 288.0]]
    )
    density = np.tile(dry_mass / volume, (3, 1))
    rh = np.array([[0.82, 0.87, 1.1], [1.08, 1.06, 1.09], [0.91, 0.92, 1.1]])
    q = rh * _saturation(temperature) / (density * _PROCESS.rv * temperature)
    batch = ParcelBatch(
        state=_native(particles, temperature[0], q[0], density[0]),
        epoch=7,
        time_s=0.0,
        cell_id=np.array([9, 1, 5]),
        occupied=counts > 0,
        class_id=np.array([[40, 0, 11], [40, 0, 11], [0, 0, 0]]),
    )
    forcing = IntervalForcing(
        epoch=batch.epoch,
        cell_id=batch.cell_id.copy(),
        volume=np.array(volume),
        dry_mass=dry_mass,
        time_s=_CLOCKS.copy(),
        temperature=temperature,
        q=q,
        density=density,
        pressure=_pressure(temperature, q, density),
    )
    return batch, forcing


def _advance(batch, forcing, method, **settings):
    controls = IntervalControls(
        end_s=forcing.time_s[-1], max_step_s=_STEP, method=method, **settings
    )
    return advance_forced_interval(
        batch, forcing, process=_PROCESS, controls=controls, device="cpu"
    )


def _by_id(values):
    # Slot 2 precedes slot 0 in both occupied cells. The empty cell has no IDs.
    return values[:2, [2, 0]].ravel()


def _check_air(trial, forcing, counts):
    for sample in trial.samples:
        segment = int(sample.time_s > forcing.time_s[1])
        start, end = forcing.time_s[segment : segment + 2]
        fraction = (sample.time_s - start) / (end - start)

        def blank(values, index=segment, weight=fraction):
            return (1 - weight) * values[index] + weight * values[index + 1]

        liquid = counts * (sample.water_kg - trial.samples[0].water_kg)
        gain = (
            np.array([sum(liquid[:2]), sum(liquid[2:]), 0]) / forcing.dry_mass
        )
        q = blank(forcing.q) - gain
        temp = blank(forcing.temperature) + _LATENT * gain / _PROCESS.cp
        pressure = _pressure(temp, q, forcing.density[0])
        rh = forcing.density[0] * _PROCESS.rv * q * temp / _saturation(temp)
        np.testing.assert_allclose(sample.q, q, rtol=3e-15, atol=0)
        np.testing.assert_allclose(sample.temperature, temp, rtol=3e-15, atol=0)
        np.testing.assert_allclose(
            sample.pressure, pressure, rtol=4e-15, atol=0
        )
        np.testing.assert_allclose(sample.rh, rh, rtol=5e-14, atol=0)


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
@pytest.mark.parametrize("shift", range(3))
def test_extensive_transfers(method, shift):
    """Cross raw counts and unequal masses with every physical volume."""
    batch, forcing = _chamber(np.roll([0.25, 1.0, 4.0], shift))
    before = batch.state.particles
    counts = _by_id(before.population)
    trial = _advance(batch, forcing, method)
    initial = trial.attempts[0].evaluations[0]
    expected_rates = (
        np.bincount(
            trial.class_box, weights=initial.water_rate * counts, minlength=3
        )
        / forcing.dry_mass
    )
    np.testing.assert_allclose(
        initial.liquid_mixing_rate, expected_rates, rtol=2e-15, atol=0
    )
    assert sum(a.accepted for a in trial.attempts) == len(trial.steps)
    assert len(trial.samples) == len(trial.steps) + 1
    if method == "rk23":
        assert any(not a.accepted for a in trial.attempts)
    else:
        assert len(trial.steps) == 11

    water = np.stack([sample.water_kg for sample in trial.samples])
    np.testing.assert_array_equal(water[0], _by_id(before.masses[..., 0]))
    np.testing.assert_array_equal(
        water[-1], _by_id(trial.particles.masses[..., 0])
    )
    delta = np.diff(water, axis=0) * counts
    np.testing.assert_array_equal(delta, [s.delta_kg for s in trial.steps])
    np.testing.assert_array_equal(np.sign(delta[0]), [-1, 1, -1, 1])
    # The wet classes reverse. Reduction over net per-class gains loses heat.
    assert (delta[:, [0, 2]] > 0).any(axis=0).all()
    for i in range(2):
        changes = delta[:, 2 * i : 2 * i + 2].ravel()
        heat = changes * _LATENT
        pos = math.fsum(heat[heat > 0])
        neg = math.fsum(heat[heat < 0])
        assert trial.heat_pos_J[i] == pytest.approx(pos, rel=2e-15, abs=0)
        assert trial.heat_neg_J[i] == pytest.approx(neg, rel=2e-15, abs=0)
        assert trial.heat_net_J[i] == -_LATENT * trial.vapor_kg[i]
        assert abs(trial.heat_net_J[i] - (pos + neg)) <= (
            4 * np.finfo(float).eps * (pos - neg)
        )
        assert trial.vapor_kg[i] == pytest.approx(
            -math.fsum(changes), rel=2e-15, abs=0
        )
    for totals in (
        trial.vapor_kg,
        trial.heat_pos_J,
        trial.heat_neg_J,
        trial.heat_net_J,
    ):
        assert totals[2] == 0
    np.testing.assert_array_equal(
        trial.particles.masses[~batch.occupied], before.masses[~batch.occupied]
    )
    np.testing.assert_array_equal(
        trial.particles.masses[..., 1], before.masses[..., 1]
    )
    for field in ("population", "charge", "volume", "density"):
        np.testing.assert_array_equal(
            getattr(trial.particles, field), getattr(before, field)
        )
    _check_air(trial, forcing, counts)


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_phase_off_follows_each_segment(method, monkeypatch):
    """With growth disabled, sample the prescribed pulse and conserve exactly."""
    batch, forcing = _chamber()
    monkeypatch.setattr(
        parcel, "_water_growth", lambda *a, **kw: pytest.fail("phase-off rate")
    )
    requested = (2.5 * _STEP, 8.5 * _STEP)
    trial = _advance(
        batch, forcing, method, phase_exchange=False, output_s=requested
    )
    clocks = {sample.time_s for sample in trial.samples}
    assert clocks.issuperset((*requested, *_CLOCKS))
    np.testing.assert_array_equal(
        trial.particles.masses, batch.state.particles.masses
    )
    for totals in (
        trial.vapor_kg,
        trial.heat_pos_J,
        trial.heat_neg_J,
        trial.heat_net_J,
    ):
        np.testing.assert_array_equal(totals, np.zeros(3))
    for sample in trial.samples:
        np.testing.assert_array_equal(
            sample.water_kg, _by_id(batch.state.particles.masses[..., 0])
        )
    _check_air(trial, forcing, _by_id(batch.state.particles.population))


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_native_drive_controls_growth(method, monkeypatch):
    """Nulling the native rate must remove the response in both steppers."""
    batch, forcing = _chamber()
    original = parcel._water_growth
    calls = []

    def zero_drive(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result.dr2)
        return replace(result, dr2=np.zeros_like(result.dr2))

    monkeypatch.setattr(parcel, "_water_growth", zero_drive)
    trial = _advance(batch, forcing, method)
    assert calls
    rates = np.concatenate(calls)
    assert rates.size % batch.occupied.sum() == 0
    assert np.any(rates != 0)
    np.testing.assert_array_equal(
        trial.particles.masses, batch.state.particles.masses
    )
    np.testing.assert_array_equal(trial.vapor_kg, np.zeros(3))


def test_first_fixed_bare_core_increment():
    """Check the relaxed r² increment at zero liquid, where activity is zero."""
    batch, forcing = _chamber()
    trial = _advance(batch, forcing, "fixed_relaxed")
    dry = 0.4e-6
    temperature = forcing.temperature[0, :2]
    pressure = forcing.pressure[0, :2]
    water_rv = GAS_CONSTANT / 0.01801528
    diffusion = 2.11e-5 * (temperature / 273.15) ** 1.94 * 101325 / pressure
    conductivity = 1e-3 * (4.39 + 0.071 * temperature)
    resistance = 1000 * (
        water_rv * temperature / (diffusion * _saturation(temperature))
        + _LATENT
        * (_LATENT / (water_rv * temperature) - 1)
        / (temperature * conductivity)
    )
    # At r = d, dE/dr simplifies to Kelvin(d) times 3/(κ d).
    kelvin = np.exp(2 * 0.072 / (water_rv * temperature * 1000 * dry))
    slope = 3 * kelvin / (_PROCESS.kappa * dry)
    dr2 = (
        2 * np.array([0.82, 0.87]) * _STEP / (resistance + slope * _STEP / dry)
    )
    water = (
        4 * np.pi / 3 * 1000 * dry**3 * np.expm1(1.5 * np.log1p(dr2 / dry**2))
    )
    np.testing.assert_allclose(
        trial.samples[1].water_kg[[1, 3]], water, rtol=4e-14, atol=0
    )


def _segment(forcing, index, epoch, heat=0.0, vapor=0.0):
    span = slice(index, index + 2)
    temp = forcing.temperature[span] + heat / (forcing.dry_mass * _PROCESS.cp)
    q = forcing.q[span] + vapor / forcing.dry_mass
    density = forcing.density[span].copy()
    return replace(
        forcing,
        epoch=epoch,
        time_s=forcing.time_s[span].copy(),
        temperature=temp,
        q=q,
        density=density,
        pressure=_pressure(temp, q, density),
    )


def _snapshot(batch, forcing):
    state = batch.state
    arrays = (
        batch.cell_id,
        batch.occupied,
        batch.class_id,
        state.gas.concentration,
        state.gas.molar_mass,
        state.gas.partitioning,
        state.environment.temperature,
        state.environment.pressure,
        state.environment.saturation_ratio,
        state.particles.masses,
        state.particles.population,
        state.particles.charge,
        state.particles.density,
        state.particles.volume,
        forcing.time_s,
        forcing.temperature,
        forcing.density,
        forcing.q,
        forcing.pressure,
        forcing.volume,
        forcing.dry_mass,
        forcing.cell_id,
    )
    return (
        batch.epoch,
        batch.time_s,
        repr(batch.event_state),
        forcing.epoch,
        tuple((x.shape, x.dtype, x.tobytes()) for x in arrays),
    )


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_chamber_round_trip(method):
    """Apply J and kg once, continue from the trial, and recover both ledgers."""
    batch, forcing = _chamber()
    snapshot = _snapshot(batch, forcing)
    uninterrupted = _advance(batch, forcing, method)
    first = _advance(batch, _segment(forcing, 0, batch.epoch), method)
    second_blank = _segment(
        forcing, 1, batch.epoch + 1, first.heat_net_J, first.vapor_kg
    )
    continued = replace(
        batch,
        epoch=second_blank.epoch,
        time_s=second_blank.time_s[0],
        state=_native(
            first.particles,
            second_blank.temperature[0],
            second_blank.q[0],
            second_blank.density[0],
        ),
        event_state=first.event_state,
    )
    old = _snapshot(continued, second_blank)
    second = _advance(continued, second_blank, method)
    assert _snapshot(continued, second_blank) == old
    assert _snapshot(batch, forcing) == snapshot
    for name in ("masses", "population", "charge", "density", "volume"):
        assert not np.shares_memory(
            getattr(first.particles, name), getattr(batch.state.particles, name)
        )
    np.testing.assert_allclose(
        second.particles.masses,
        uninterrupted.particles.masses,
        rtol=5e-13,
        atol=0,
    )
    samples = (*first.samples, *second.samples[1:])
    np.testing.assert_allclose(
        [s.time_s for s in samples],
        [s.time_s for s in uninterrupted.samples],
        rtol=1e-10,
        atol=0,
    )
    for field in ("temperature", "pressure", "q", "rh"):
        np.testing.assert_allclose(
            getattr(second.samples[0], field),
            getattr(first.samples[-1], field),
            rtol=5e-14,
            atol=0,
        )
        np.testing.assert_allclose(
            getattr(second.samples[-1], field),
            getattr(uninterrupted.samples[-1], field),
            rtol=5e-14,
            atol=0,
        )
    for name in ("vapor_kg", "heat_net_J", "heat_pos_J", "heat_neg_J"):
        np.testing.assert_allclose(
            getattr(first, name) + getattr(second, name),
            getattr(uninterrupted, name),
            rtol=2e-12,
            atol=0,
        )

    # Exhaust attempts immediately before the final successful step.
    assert len(second.steps) >= 2
    with pytest.raises(IntervalFailure):
        _advance(
            continued, second_blank, method, max_trials=len(second.attempts) - 1
        )
    assert _snapshot(continued, second_blank) == old
    assert _snapshot(batch, forcing) == snapshot


def test_publishable_boundary():
    """Continuation accepts the exact temperature reconstructed from signed heat."""
    batch, forcing = _chamber()
    batch.state.particles.population *= 33000
    first = _advance(batch, _segment(forcing, 0, batch.epoch), "fixed_relaxed")
    blank = _segment(
        forcing, 1, batch.epoch + 1, first.heat_net_J, first.vapor_kg
    )
    np.testing.assert_array_equal(
        first.samples[-1].temperature, blank.temperature[0]
    )
    np.testing.assert_array_equal(first.samples[-1].q, blank.q[0])
    resumed = replace(
        batch,
        epoch=blank.epoch,
        time_s=blank.time_s[0],
        state=_native(
            first.particles, blank.temperature[0], blank.q[0], blank.density[0]
        ),
        event_state=first.event_state,
    )
    _advance(resumed, blank, "fixed_relaxed")


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
@pytest.mark.parametrize("per_segment", [100, 500])
def test_decimal_steps_land_on_knots(method, per_segment):
    """Accumulated roundoff must not generate an unresolvable extra trial."""
    batch, forcing = _chamber()
    batch.state.particles.population[:, 0] = 0
    batch.occupied[:, 0] = False
    forcing = replace(forcing, time_s=np.array([0.0, 0.01, 0.02]))
    trial = advance_forced_interval(
        batch,
        forcing,
        process=_PROCESS,
        device="cpu",
        controls=IntervalControls(
            end_s=0.02, max_step_s=0.01 / per_segment, method=method
        ),
    )
    assert len(trial.steps) == 2 * per_segment
    assert trial.steps[per_segment - 1].end_s == 0.01
    assert trial.steps[-1].end_s == 0.02


@pytest.mark.parametrize(
    ("origin", "target", "steps"),
    [(0.0, 60.0, 50_000), (-60.0, 0.0, 50_000), (-60.0, 60.0, 61_024)],
)
def test_rounded_step_size(origin, target, steps):
    """Rounded steps can miss the last knot, including across zero."""
    size = (target - origin) / steps
    controls = IntervalControls(end_s=target, max_step_s=size, method="rk23")
    time, carry = origin, 0.0
    for _ in range(steps):
        _, time, carry = _duration(
            time, target, size, controls, True, carry, origin
        )
    assert time == target


def test_bad_upload():
    """Invalid native inputs fail before loading Warp or allocating memory."""
    batch, _ = _chamber()
    with pytest.raises(ValueError, match="native"):
        to_cuda_batch(replace(batch, state=None))


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_unresolved_clock(method):
    """A rounded advance must never integrate only part of the elapsed time."""
    batch, forcing = _chamber()
    t = float(2**37)
    forcing = replace(forcing, time_s=forcing.time_s + t)
    controls = IntervalControls(
        end_s=forcing.time_s[-1], max_step_s=0.75 * _STEP, method=method
    )
    with pytest.raises(IntervalFailure, match="clock"):
        advance_forced_interval(
            replace(batch, time_s=t),
            forcing,
            process=_PROCESS,
            controls=controls,
            device="cpu",
        )


def test_constant_carrier():
    """Rounding residuals in the gas balance are not carrier sources."""
    batch, forcing = _chamber()
    forcing.q[:] = forcing.q[0]
    forcing.pressure[:] = _pressure(
        forcing.temperature, forcing.q, forcing.density
    )
    trial = _advance(batch, forcing, "fixed_relaxed")
    for step in trial.steps:
        np.testing.assert_array_equal(step.background_change_kg, np.zeros(3))


def _crossing_case(method):
    """Place a wet class between its warm and cold activation barriers."""
    batch, forcing = _chamber()
    # A carried wet class straddles the barrier as temperature changes.
    blank = _advance(batch, forcing, method, phase_exchange=False)
    r = np.mean(
        [
            row[0].critical_radius[0]
            for row in blank.activation
            if row[0].time_s in forcing.time_s[:2]
        ]
    )
    p = batch.state.particles
    p.masses[0, 2, 0] = 4 * math.pi / 3 * 1000 * (r**3 - (0.2e-6) ** 3)
    return batch, forcing


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_tied_crossings_are_atomic(method):
    """Distinct class IDs cannot resolve coincident crossing clocks."""
    batch, forcing = _crossing_case(method)
    particles = batch.state.particles
    particles.masses[0, 1] = particles.masses[0, 2]
    particles.population[0, 1] = particles.population[0, 2]
    batch.occupied[0, 1] = True
    batch.class_id[0, 1] = 12
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="simultaneous activation"):
        _advance(batch, forcing, method)
    assert _snapshot(batch, forcing) == before


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_activation_across_knot(method):
    """A cooling and warming cycle crosses in opposite directions by ID."""
    batch, forcing = _crossing_case(method)
    trial = _advance(batch, forcing, method)
    # Start below the *warm* barrier and activate on cooling.
    events = [e for e in trial.events if (e.cell_id, e.class_id) == (9, 11)]
    assert [(e.direction, e.ordinal) for e in events] == [
        ("up", 1),
        ("down", 2),
    ]
    assert (
        0
        < events[0].time_s
        < forcing.time_s[1]
        < events[1].time_s
        < trial.end_s
    )
    assert (
        events[0].count_per_kg
        == batch.state.particles.population[0, 2] / forcing.dry_mass[0]
    )
    first = _advance(batch, _segment(forcing, 0, batch.epoch), method)
    next_blank = _segment(
        forcing, 1, batch.epoch + 1, first.heat_net_J, first.vapor_kg
    )
    resumed = replace(
        batch,
        epoch=next_blank.epoch,
        time_s=first.end_s,
        state=_native(
            first.particles,
            next_blank.temperature[0],
            next_blank.q[0],
            next_blank.density[0],
        ),
        event_state=first.event_state,
    )
    second = _advance(resumed, next_blank, method)
    assert [e.ordinal for e in first.events + second.events] == [1, 2]
    assert second.events[0].time_s == pytest.approx(
        events[1].time_s, abs=1e-14, rel=0
    )


def test_rounded_vapor_depletion(monkeypatch):
    """A positive mass remainder can vanish in the carrier mixing ratio."""
    from particula.dynamics import _parcel_exchange

    batch, forcing = _chamber()
    mass, q = 1.2934676995076249, 0.00031962533796482467
    particles = batch.state.particles
    particles.population[0, 0] = 2**48
    forcing.dry_mass[0] = mass
    forcing.density[:, 0] = mass / forcing.volume[0]
    forcing.q[:, 0] = q
    forcing.pressure[:] = _pressure(
        forcing.temperature, forcing.q, forcing.density
    )
    batch = replace(
        batch,
        state=_native(
            particles, forcing.temperature[0], forcing.q[0], forcing.density[0]
        ),
    )
    demand = math.nextafter(mass * q, 0.0)
    assert demand < mass * q and demand / mass == q

    def deplete(evaluation, classes, process, h):
        water = evaluation.state.water_kg.copy()
        water[1] = demand / classes.counts[1]
        return water

    monkeypatch.setattr(_parcel_exchange, "_relaxed", deplete)
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="unresolved donor"):
        _advance(batch, forcing, "fixed_relaxed")
    assert _snapshot(batch, forcing) == before
    demand = math.nextafter(demand, 0.0)
    assert demand / mass < q
    trial = _advance(batch, forcing, "fixed_relaxed")
    assert trial.samples[-1].q[0] > 0


def test_reject_evaporation_credit(monkeypatch):
    """A net release cannot fund same-step uptake beyond starting vapor."""
    from particula.dynamics import _parcel_exchange

    batch, forcing = _chamber()
    batch.state.particles.population[0, [0, 2]] = 2e12
    before = _snapshot(batch, forcing)

    def overdraw(evaluation, classes, process, h):
        water = evaluation.state.water_kg.copy()
        supply = forcing.dry_mass[0] * forcing.q[0, 0]
        water[:2] += np.array([-1.2, 1.1]) * supply / classes.counts[:2]
        assert (water >= 0).all()
        return water

    monkeypatch.setattr(_parcel_exchange, "_relaxed", overdraw)
    with pytest.raises(IntervalFailure, match="gross demand") as failure:
        _advance(batch, forcing, "fixed_relaxed")
    assert not failure.value.attempts[0].accepted
    assert _snapshot(batch, forcing) == before


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_empty_batch(method, monkeypatch):
    """Empty supersaturated boxes preserve padding and never evaluate rates."""
    batch, forcing = _chamber()
    batch.state.particles.population[:] = 0
    batch.occupied[:] = False
    monkeypatch.setattr(
        parcel, "_water_growth", lambda *a, **k: pytest.fail("empty rate")
    )
    trial = _advance(batch, forcing, method)
    assert not trial.events and not trial.class_id.size
    assert not any(step.evaluations for step in trial.attempts)
    np.testing.assert_array_equal(trial.vapor_kg, np.zeros(3))
    np.testing.assert_array_equal(trial.heat_net_J, np.zeros(3))
    np.testing.assert_array_equal(
        trial.particles.masses, batch.state.particles.masses
    )
    np.testing.assert_array_equal(trial.samples[-1].q, forcing.q[-1])


@pytest.mark.parametrize(
    "device", ["warp", "warp:cuda", "cuda:0", np.array(["cpu"])]
)
def test_device_rejection(device):
    """An unsupported or malformed device must never select a CPU fallback."""
    batch, forcing = _chamber()
    controls = IntervalControls(end_s=forcing.time_s[-1], max_step_s=_STEP)
    with pytest.raises(ValueError, match="device"):
        advance_forced_interval(
            batch, forcing, process=_PROCESS, controls=controls, device=device
        )


@pytest.mark.parametrize("capacity", [4, 12])
def test_capacity_rejection(capacity):
    """Preserve failed traces before and after the first recorded attempt."""
    batch, forcing = _chamber()
    original = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="max_records") as error:
        _advance(batch, forcing, "rk23", max_records=capacity)
    restored = pickle.loads(pickle.dumps(error.value))  # noqa: S301
    assert str(restored) == str(error.value)
    assert restored.epoch == batch.epoch
    assert bool(restored.attempts) == (capacity == 12)
    for saved, actual in zip(
        restored.attempts, error.value.attempts, strict=True
    ):
        assert saved.evaluations
        for copy, original_stage in zip(
            saved.evaluations, actual.evaluations, strict=True
        ):
            np.testing.assert_array_equal(copy.state.q, original_stage.state.q)
            np.testing.assert_array_equal(
                copy.growth.dr2, original_stage.growth.dr2
            )
    assert _snapshot(batch, forcing) == original


def test_zero_starting_vapor():
    """RK stages cannot borrow from a rising blank at a dry step start."""
    batch, forcing = _chamber()
    particles = batch.state.particles
    particles.population[0, 2] = 0
    batch.occupied[0, 2] = False
    forcing.q[0, 0] = 0
    forcing.pressure[:] = _pressure(
        forcing.temperature, forcing.q, forcing.density
    )
    batch = replace(
        batch,
        state=_native(
            particles, forcing.temperature[0], forcing.q[0], forcing.density[0]
        ),
    )
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure, match="max_trials") as exc:
        _advance(batch, forcing, "rk23", max_trials=3)
    assert len(exc.value.attempts) == 3
    for attempt in exc.value.attempts:
        assert not attempt.accepted
        assert attempt.reason == "gross demand exceeds starting vapor"
    assert _snapshot(batch, forcing) == before


def test_domain_retry_has_no_ledger_effect(monkeypatch):
    """An excessive RK23 stage must restart from the original accepted air."""
    batch, forcing = _chamber()
    original = parcel._water_growth
    calls = 0

    def one_large_demand(*args, **kwargs):
        nonlocal calls
        calls += 1
        growth = original(*args, **kwargs)
        if calls == 1:
            return replace(growth, dr2=np.ones_like(growth.dr2))
        return growth

    monkeypatch.setattr(parcel, "_water_growth", one_large_demand)
    trial = _advance(batch, forcing, "rk23")
    failed, retry = trial.attempts[:2]
    assert not failed.accepted and "gross demand" in failed.reason
    assert retry.start_s == failed.start_s == batch.time_s
    assert retry.end_s < failed.end_s
    first = failed.evaluations[0].state
    repeated = retry.evaluations[0].state
    for key in ("temperature", "q", "water_kg"):
        np.testing.assert_array_equal(
            getattr(first, key), getattr(repeated, key)
        )
    np.testing.assert_array_equal(
        trial.class_gain_kg,
        _by_id(batch.state.particles.population)
        * (trial.samples[-1].water_kg - first.water_kg),
    )
    for j in range(4):
        heat = [_LATENT * step.delta_kg[j] for step in trial.steps]
        assert trial.class_heat_pos_J[j] == math.fsum(x for x in heat if x > 0)
        assert trial.class_heat_neg_J[j] == math.fsum(x for x in heat if x < 0)


def test_unresolved_liquid_depletion(monkeypatch):
    """Do not silently clip a wet class to its bare core."""
    from particula.dynamics import _parcel_exchange

    batch, forcing = _chamber()
    old = _snapshot(batch, forcing)
    monkeypatch.setattr(
        _parcel_exchange,
        "_relaxed",
        lambda evaluation, *args: np.zeros_like(evaluation.state.water_kg),
    )
    with pytest.raises(IntervalFailure, match="donor depletion"):
        _advance(batch, forcing, "fixed_relaxed")
    assert _snapshot(batch, forcing) == old


def _one_class(times, temperature, q, dry, wet, count):
    """Set one active class in a cubic meter, alongside two empty cells."""
    batch, forcing = _chamber((1.0, 1.0, 4.0))
    particles = batch.state.particles
    particles.population[:] = 0
    particles.population[0, 0] = count
    batch.occupied[:] = particles.population > 0
    particles.masses[0, 0, 1] = 4 * np.pi / 3 * _PROCESS.dry_density * dry**3
    particles.masses[0, 0, 0] = 4 * np.pi / 3 * 1000 * (wet**3 - dry**3)
    forcing.dry_mass[0] = 1.0
    n = len(times)
    forcing = replace(
        forcing,
        time_s=np.array(times),
        temperature=forcing.temperature[:n],
        q=forcing.q[:n],
        density=forcing.density[:n],
        pressure=forcing.pressure[:n],
    )
    forcing.density[:, 0] = 1.0
    forcing.temperature[:, 0] = temperature
    forcing.q[:, 0] = q
    forcing.pressure[:] = _pressure(
        forcing.temperature, forcing.q, forcing.density
    )
    return replace(
        batch,
        state=_native(
            particles, forcing.temperature[0], forcing.q[0], forcing.density[0]
        ),
    ), forcing


@pytest.mark.parametrize(
    ("method", "end", "extra"),
    [
        ("fixed_relaxed", 0.065433125, ()),
        ("fixed_relaxed", 0.06538, (0.06538 - 1e-8,)),
        ("rk23", 0.0640625, ()),
    ],
)
def test_near_cancelling_exchange(method, end, extra, monkeypatch):
    """Both gross transfers contribute to roundoff even at a dry endpoint."""
    from particula.dynamics import forced_parcel as api

    publish = api._published

    def check_publication(step, state, vapor, heat, gross_heat):
        # Preserve the net sign but introduce a deficit well above roundoff.
        bad = vapor - 1e-9 * gross_heat / _LATENT
        with pytest.raises(ValueError, match="inconsistent integrated"):
            publish(step, state, bad, heat, gross_heat)
        return publish(step, state, vapor, heat, gross_heat)

    monkeypatch.setattr(api, "_published", check_publication)
    batch, forcing = _one_class(
        [0.0, 0.02, end],
        [288, 282, 298],
        [0.014, 0.020, 0.0],
        0.2e-6,
        2e-6,
        5e8,
    )
    trial = advance_forced_interval(
        batch,
        forcing,
        process=replace(_PROCESS, kappa=0.5),
        device="cpu",
        controls=IntervalControls(
            end_s=end, max_step_s=0.0005, method=method, output_s=extra
        ),
    )
    uptake = math.fsum(s.gross_kg[0] for s in trial.steps)
    release = math.fsum(s.release_kg[0] for s in trial.steps)
    vapor = trial.samples[-1].q[0] * forcing.dry_mass[0]
    assert 0 < vapor < 0.01 * min(uptake, release)
    assert vapor == trial.vapor_kg[0]
    assert abs(vapor - (release - uptake)) <= np.finfo(float).eps * (
        release + uptake
    )
    assert trial.heat_pos_J[0] > 0 > trial.heat_neg_J[0]


def _water_cycle(device, end, final_q):
    """Condense twice, then evaporate almost the entire gain in one step."""
    batch, forcing = _one_class(
        [0.0, 0.02, end],
        288.0,
        [0.022, 0.004, final_q],
        0.2e-6,
        2e-6,
        500000007,
    )
    if device == "cuda:0":
        batch = to_cuda_batch(batch, device=device)
    trial = advance_forced_interval(
        batch,
        forcing,
        process=_PROCESS,
        device=device,
        controls=IntervalControls(
            end_s=end, max_step_s=0.1, output_s=(0.01,), method="fixed_relaxed"
        ),
    )
    if device == "cuda:0":
        trial = trial.readback()
    assert len(trial.steps) == 3
    assert trial.heat_pos_J[0] > 27 and trial.heat_neg_J[0] < -27
    # Use the represented endpoints of this backend. The growth law can
    # round the last particle mass differently on different devices.
    gain = 500000007 * (
        trial.particles.masses[0, 0, 0] - trial.samples[0].water_kg[0]
    )
    assert trial.class_gain_kg[0] == gain
    assert trial.vapor_kg[0] == -gain
    assert trial.heat_net_J[0] == _LATENT * gain
    assert trial.samples[-1].q[0] == final_q - gain
    return trial


def test_dry_closed_cycle(monkeypatch):
    """An exact return to the initial inventory cannot consume dry air."""
    from particula.dynamics import _parcel_exchange

    # Replay the represented water states of a native fixed-step cycle
    # without depending on the platform's transcendental rounding.
    wet = iter(
        map(float.fromhex, ("0x1.f2ae02b630648p-45", "0x1.f6dff57e66f51p-45"))
    )

    def cycle(evaluation, classes, process, h):
        return np.array([next(wet, classes.initial[0])])

    monkeypatch.setattr(_parcel_exchange, "_relaxed", cycle)
    trial = _water_cycle("cpu", 0.030567645183844132, 0.0)
    assert trial.vapor_kg[0] == trial.heat_net_J[0] == 0
    assert math.fsum(s.delta_kg[0] for s in trial.steps) != 0


def test_cycle_net_transfer():
    """Publish the remaining liquid gain even below a gross heat spacing."""
    _water_cycle("cpu", 0.03056764518384413, 1e-16)


def _edge_trial(batch, forcing, device, process=_PROCESS, **options):
    if device == "cuda:0":
        batch = to_cuda_batch(batch)
    result = advance_forced_interval(
        batch,
        forcing,
        device=device,
        process=process,
        controls=IntervalControls(end_s=forcing.time_s[-1], **options),
    )
    return result.readback() if device == "cuda:0" else result


def _opposing_gains(device, method):
    # At the dry knot, the two cumulative mass changes nearly cancel.
    count = 373788335 if method == "fixed_relaxed" else 247163465
    batch, forcing = _one_class(
        [0.0, 0.005, 0.00501], 292.0, [0.012, 0.0, 0.0], 0.4e-6, 0.4e-6, 5e11
    )
    particles = batch.state.particles
    particles.population[0, 2] = count
    particles.masses[0, 2, 0] = 4 * np.pi / 3 * 1000 * (2e-6**3 - 0.2e-6**3)
    batch.occupied[0, 2] = True
    clock = 0.005 + 1e-8
    trial = _edge_trial(
        batch,
        forcing,
        device,
        method=method,
        max_step_s=1e-4,
        output_s=(clock,),
    )
    samples = {s.time_s: s for s in trial.samples}
    counts = np.array([count, 5e11])
    for time in (0.005, clock):
        sample = samples[time]
        gains = counts * (sample.water_kg - trial.samples[0].water_kg)
        assert gains[0] < -1e-6 and gains[1] > 1e-6
        assert 0 < sample.q[0] < 1e-9
        assert sample.q[0] == -math.fsum(gains)


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_opposing_gains(method, monkeypatch):
    """Resolve roundoff at a dry knot but still reject a vapor imbalance."""
    from particula.dynamics import forced_parcel as api

    accepted = api._accepted
    checked = []

    def verify(step, end, **options):
        if step.start.time_s == 0.005:
            bad = end.q.copy()
            bad[0] += 1e-15  # well above rounding on the two class gains
            with pytest.raises(ValueError, match="step vapor budget"):
                accepted(step, replace(end, q=bad))
            checked.append(end.time_s)
        return accepted(step, end, **options)

    monkeypatch.setattr(api, "_accepted", verify)
    _opposing_gains("cpu", method)
    assert checked == [0.005 + 1e-8]


def _overflowing_slope(device):
    # Numerical stress case. Finite Kelvin factor, infinite restoring slope.
    batch, forcing = _one_class(
        [0.0, 1e-6], 274.0, [0.005, 0.005], 1.608e-12, 1.608e-12, 1e6
    )
    with pytest.raises(IntervalFailure, match="overflow|nonfinite"):
        _edge_trial(
            batch,
            forcing,
            device,
            replace(_PROCESS, kappa=20.0),
            max_step_s=1e-6,
        )

    # A negative overflow must fail before the restoring branch clips
    # the slope to zero. A tiny step keeps the unclipped trial positive.
    h = 1e-315
    batch, forcing = _one_class(
        [0.0, h], 274.0, [0.005, 0.005], 1.65e-12, 1.6539564975337292e-12, 1e6
    )
    with pytest.raises(IntervalFailure, match="overflow|nonfinite"):
        _edge_trial(
            batch,
            forcing,
            device,
            replace(_PROCESS, kappa=0.1),
            max_step_s=h,
            min_step_s=h,
        )


def test_overflowing_slope():
    """An infinite restoring rate cannot authorize a zero increment."""
    _overflowing_slope("cpu")


def _overflowing_rate(device):
    # A finite single-particle rate at the first midpoint overflows
    # when weighted by the population. The shorter retry is resolvable.
    h = 3.0327844763428824e-9
    batch, forcing = _one_class(
        [0.0, h], 275.0, [0.0005, 0.04], 1.595e-12, 1e-9, 1e22
    )
    batch.state.particles.volume[0] = 100
    forcing.volume[0] = forcing.dry_mass[0] = 100
    trial = _edge_trial(
        batch,
        forcing,
        device,
        replace(_PROCESS, kappa=20.0),
        method="rk23",
        max_step_s=h,
    )
    first = trial.attempts[0]
    assert not first.accepted and len(first.evaluations) == 1
    assert trial.attempts[1].end_s == h / 2
    assert trial.steps[-1].end_s == h


def test_overflowing_rate():
    """Discard the overflowing midpoint before recording its evaluation."""
    _overflowing_rate("cpu")


def test_cumulative_depletion(monkeypatch):
    """Rounded cumulative gain can consume the final spacing of vapor."""
    from particula.dynamics import _parcel_exchange

    q = 0.005
    batch, forcing = _one_class(
        [0.0, 0.001, 0.002], 280.0, [q, q, q], 0.4e-6, 0.4e-6, 1e12
    )
    first = (q - 2 * math.ulp(q)) / 1e12
    last = first + 1.6 * math.ulp(q) / 1e12
    assert (last - first) * 1e12 < q - first * 1e12
    assert last * 1e12 == q

    def uptake(evaluation, classes, process, h):
        return np.array([first if evaluation.state.time_s == 0 else last])

    monkeypatch.setattr(_parcel_exchange, "_relaxed", uptake)
    with pytest.raises(IntervalFailure, match="unresolved donor"):
        _edge_trial(batch, forcing, "cpu", max_step_s=0.001)
    last = math.nextafter(last, 0.0)
    trial = _edge_trial(batch, forcing, "cpu", max_step_s=0.001)
    assert trial.samples[-1].q[0] > 0


@pytest.mark.parametrize("origin", [0.0, 1000.0])
def test_rk23_short_remainder(origin):
    """Avoid creating an unresolvable step just before a required clock."""
    target = origin + 0.01
    step = 0.0033333333
    controls = IntervalControls(end_s=target, max_step_s=step, method="rk23")
    time, carry = origin, 0.0
    for _ in range(4):
        h, time, carry = _duration(
            time, target, step, controls, True, carry, origin
        )
        assert 0 < h <= step * (1 + 1e-9)
    assert time == target


def test_rk23_nearby_output():
    """A requested sample close to an internal step still gets its own time."""
    batch, forcing = _chamber()
    direct = _advance(batch, forcing, "rk23")
    near = direct.steps[7].end_s + 1e-13
    trial = _advance(batch, forcing, "rk23", output_s=(near,))
    assert near in {s.time_s for s in trial.samples}
    assert trial.end_s == forcing.time_s[-1]


@pytest.mark.parametrize(
    ("span", "ceiling", "options"),
    [
        (
            1_100_000_001 * math.ulp(1000.0),
            1_099_999_998 * math.ulp(1000.0),
            {},
        ),
        (0.01, 0.00999, {"min_step_s": 0.006, "rtol": 0.001}),
        (
            1_450_000_002 * math.ulp(1000.0),
            1_450_000_000.51 * math.ulp(1000.0),
            {},
        ),
        (
            1_100_000_004 * math.ulp(1000.0),
            1_100_000_001 * math.ulp(1000.0),
            {},
        ),
    ],
)
def test_rk23_constrained_split(span, ceiling, options):
    """Honor the step floor and both sets of stage clocks near a knot."""
    start = 1000.0
    end = start + span
    batch, forcing = _one_class(
        [start, end], 292.0, [0.02, 0.02], 0.4e-6, 2e-6, 1e6
    )
    trial = _edge_trial(
        replace(batch, time_s=start),
        forcing,
        "cpu",
        method="rk23",
        max_step_s=ceiling,
        **options,
    )
    first, last = trial.steps
    assert first.end_s == last.start_s and last.end_s == end
    assert first.end_s - start >= trial.controls.min_step_s
    for step in trial.steps:
        h = step.end_s - step.start_s
        assert 0 < h <= ceiling
        for offset in (h / 2, 3 * h / 4):
            stage = step.start_s + offset
            assert step.start_s < stage < step.end_s
            assert math.isclose(stage - step.start_s, offset, rel_tol=1e-9)


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_snap_before_rounding_planned_clock(method):
    """Absolute clock rounding must not add an unnecessary fourth step."""
    start = 1000.0
    unit = math.ulp(start)
    k = 1_600_000_000
    end = start + (3 * k + 3) * unit
    batch, forcing = _one_class(
        [start, end], 292.0, [0.02, 0.02], 0.4e-6, 2e-6, 1e6
    )
    trial = _edge_trial(
        replace(batch, time_s=start),
        forcing,
        "cpu",
        method=method,
        max_step_s=(k + 0.45) * unit,
        max_trials=3,
        rtol=0.001,
    )
    assert [s.end_s for s in trial.steps] == [
        start + k * unit,
        start + (2 * k + 1) * unit,
        end,
    ]


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_shorter_step_after_rounding(method):
    """A smaller proposal can resolve even when compensated time cannot."""
    start = 1000.0
    unit = math.ulp(start)
    controls = IntervalControls(end_s=1001.0, max_step_s=0.01, method=method)
    h, end, carry = _duration(
        start,
        1001.0,
        (500_000_000 + 0.1) * unit,
        controls,
        True,
        0.45 * unit,
        start,
    )
    assert end == start + 500_000_000 * unit
    assert h == end - start and abs(carry) <= unit / 2


@pytest.mark.parametrize("origin", [1000.0, -1.0 - 10**9 * math.ulp(-1.0)])
def test_terminal_clock_ignores_carry(origin):
    """Negative carry must not shift a terminal step off a required time."""
    unit = math.ulp(origin)
    step = (1_000_000_000 - 0.5) * unit
    mid = origin + 1_000_000_000 * unit
    target = mid + 1001 * math.ulp(math.nextafter(mid, math.inf))
    controls = IntervalControls(end_s=target, max_step_s=step)
    _, time, carry = _duration(
        origin, target, step, controls, True, 0.0, origin
    )
    assert time == mid and carry < 0
    _, end, _ = _duration(time, target, step, controls, True, carry, origin)
    assert end == target


def test_carry_overreaches_endpoint():
    """A rounded sum at the target can still exceed the duration limit."""
    unit = math.ulp(1000.0)
    start = 1000.0 + unit
    n = 500_000_000
    end = start + (2 * n + 1) * unit
    batch, forcing = _one_class(
        [start, end], 292.0, [0.02, 0.02], 0.4e-6, 2e-6, 1e6
    )
    trial = _edge_trial(
        replace(batch, time_s=start),
        forcing,
        "cpu",
        max_step_s=(n + 0.25) * unit,
        max_trials=3,
    )
    assert [step.end_s for step in trial.steps] == [
        start + n * unit,
        start + 2 * n * unit,
        end,
    ]


@pytest.mark.parametrize(
    ("offset", "span", "ceiling", "floor"),
    [
        (96, 300, 264, 112),  # Only a split near the floor resolves.
        (132, 380, 273, 110),  # Four neighboring spacings are insufficient.
        (
            112,
            260,
            164,
            64,
        ),  # The original first step fails, the last resolves.
    ],
)
def test_rk23_split_at_spacing_change(offset, span, ceiling, floor):
    """Resolve both sets of stages when the clock spacing doubles."""
    unit = math.ulp(math.nextafter(1024.0, 0.0))
    start = 1024.0 - offset * unit
    end = start + span * unit
    batch, forcing = _one_class(
        [start, end], 292.0, [0.02, 0.02], 0.4e-6, 2e-6, 1e6
    )
    trial = _edge_trial(
        replace(batch, time_s=start),
        forcing,
        "cpu",
        method="rk23",
        max_step_s=ceiling * unit,
        min_step_s=floor * unit,
        max_trials=2,
    )
    first, last = trial.steps
    assert first.end_s == last.start_s and last.end_s == end
    assert floor * unit <= first.end_s - start <= ceiling * unit
    assert 0 < end - last.start_s <= ceiling * unit
    for step in trial.steps:
        h = step.end_s - step.start_s
        for stage_offset in (h / 2, 3 * h / 4):
            assert step.start_s + stage_offset - step.start_s == stage_offset


@pytest.mark.parametrize(
    ("boundary", "before", "after", "cap"),
    [
        (1024.0, 355_107_886, 744_790_924, 1_050_164_689.2294996),
        (-1024.0, 943_400_498, 368_885_180, 929_904_499.60016),
    ],
)
def test_rk23_interior_split(boundary, before, after, cap):
    """The only feasible splits can be far from the step limits and center."""
    unit = math.ulp(512.0)
    start = boundary - before * unit
    end = boundary + after * unit
    batch, forcing = _one_class(
        [start, end], 292.0, [0.02, 0.02], 0.4e-6, 2e-6, 1e6
    )
    trial = _edge_trial(
        replace(batch, time_s=start),
        forcing,
        "cpu",
        method="rk23",
        max_step_s=cap * unit,
        max_trials=2,
    )
    first, last = trial.steps
    assert first.end_s == last.start_s and last.end_s == end
    for step in trial.steps:
        h = step.end_s - step.start_s
        assert 0 < h <= cap * unit
        for offset in (h / 2, 3 * h / 4):
            assert math.isclose(
                step.start_s + offset - step.start_s, offset, rel_tol=1e-9
            )


@pytest.mark.parametrize("carry", [0.0, -0.2, 0.3])
def test_rk23_terminal_split(carry):
    """A near snap must resolve or fail before stepping regardless of carry."""
    unit = math.ulp(512.0)
    start = 1024.0 - 500_000_000 * unit
    end = 1024.0 + 1_100_000_002 * unit
    cap = end - start - 1.2 * unit
    controls = IntervalControls(end_s=end, max_step_s=cap, method="rk23")
    h, mid, remainder = _duration(
        start, end, cap, controls, True, carry * unit, start
    )
    assert 0 < h <= cap and mid < end
    _, final, _ = _duration(mid, end, cap, controls, True, remainder, start)
    assert final == end

    # An odd number of spacings here admits no legal partition.
    start = 1000.0
    end = start + 800_000_001 * unit
    cap = 800_000_000.3 * unit
    controls = replace(controls, end_s=end, max_step_s=cap)
    with pytest.raises(ValueError, match="unresolved RK23 stage clock"):
        _duration(start, end, cap, controls, True, carry * unit, start)


def test_rk23_split_after_carry_discard():
    """The local sum can round to the target beyond the duration budget."""
    unit = math.ulp(1000.0)
    start = 1000.0
    target = start + 820_000_000 * unit
    cap = 429_999_999.58 * unit
    controls = IntervalControls(end_s=target, max_step_s=cap, method="rk23")
    _, time, carry = _duration(start, target, cap, controls, True, 0, start)
    assert time == start + 430_000_000 * unit and carry < 0
    proposed = 389_999_999.6 * unit
    assert time + proposed == target
    h, mid, carry = _duration(
        time, target, proposed, controls, True, carry, start
    )
    assert 0 < h <= proposed and mid < target
    _, final, _ = _duration(mid, target, proposed, controls, True, carry, start)
    assert final == target


@pytest.mark.parametrize(
    "boundary,before,after,cap",
    [
        (1024.0, 80_000_002, 300_000_002, 380_000_004),
        (-1024.0, 742_018_016, 572_406_034, 1_128_449_325),
    ],
)
def test_rk23_split_within_controller_growth(boundary, before, after, cap):
    """Prefer a split that lets the controller reach the target in two steps."""
    unit = math.ulp(512.0)
    start = boundary - before * unit
    end = boundary + after * unit
    batch, forcing = _one_class(
        [start, end], 292.0, [0.02, 0.02], 0.4e-6, 2e-6, 1e6
    )
    trial = _edge_trial(
        replace(batch, time_s=start),
        forcing,
        "cpu",
        method="rk23",
        max_step_s=cap * unit,
        max_trials=2,
    )
    first, last = trial.steps
    assert first.end_s == last.start_s and last.end_s == end
    assert 0 < end - last.start_s <= 5 * (first.end_s - start)
    assert all(attempt.accepted for attempt in trial.attempts)


@pytest.mark.parametrize(
    ("before", "after", "cap"),
    [
        (135_724_502, 1_181_182_342, 1_136_209_866),
        (67_412_862, 749_744_518, 745_766_162),
    ],
)
def test_rk23_split_fallback_prefix(before, after, cap):
    """A longer first step can leave room for two more resolved steps."""
    unit = math.ulp(512.0)
    start = 1024.0 - before * unit
    end = 1024.0 + after * unit
    batch, forcing = _one_class(
        [start, end], 292.0, [0.02, 0.02], 0.4e-6, 2e-6, 1e6
    )
    trial = _edge_trial(
        replace(batch, time_s=start),
        forcing,
        "cpu",
        method="rk23",
        max_step_s=cap * unit,
        max_trials=3,
    )
    first, second, last = trial.steps
    assert end - first.end_s > 5 * (first.end_s - start)
    assert first.end_s == second.start_s and second.end_s == last.start_s
    assert last.end_s == end
    assert all(attempt.accepted for attempt in trial.attempts)
