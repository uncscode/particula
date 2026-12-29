"""Compare complete forced intervals on CUDA with the native CPU chamber."""

from dataclasses import replace

import numpy as np
import pytest
from particula.dynamics import forced_parcel as forced
from particula.dynamics.tests.forced_interval_test import (
    _PROCESS,
    _STEP,
    _advance,
    _by_id,
    _chamber,
    _check_air,
    _native,
    _opposing_gains,
    _overflowing_rate,
    _overflowing_slope,
    _pressure,
    _segment,
    _snapshot,
    _water_cycle,
)
from particula.dynamics.tests.forced_parcel_warp_test import (
    _check_defect,
    _compare,
    _ledger,
)

wp = pytest.importorskip("warp")
pytestmark = [pytest.mark.warp, pytest.mark.cuda, pytest.mark.gpu_parity]

_DEVICE = "cuda:0"
_PARTICLE = "masses population charge density volume"
_TOTALS = (
    "vapor_kg heat_pos_J heat_neg_J heat_net_J "
    "class_gain_kg class_heat_pos_J class_heat_neg_J"
)
_STATE = "time_s temperature q pressure rh water_kg wet_radius"
_OUTPUTS = (2.5 * _STEP, 8.5 * _STEP)


@pytest.fixture(scope="module", autouse=True)
def _require_cuda():
    if not wp.is_cuda_available():
        pytest.skip("Forced parcel CUDA parity requires cuda:0")


@pytest.fixture(params=["fixed_relaxed", "rk23"])
def method(request):
    """Exercise both forced steppers on the same native fixtures."""
    return request.param


def _mirror_snapshot(batch):
    fields = (
        (batch.particles, _PARTICLE),
        (batch.gas, "molar_mass concentration vapor_pressure partitioning"),
        (batch.environment, "temperature pressure saturation_ratio"),
    )
    return tuple(
        getattr(mirror, name).numpy().tobytes()
        for mirror, names in fields
        for name in names.split()
    )


def _cuda(batch, forcing, method, *, max_trials=64, **options):
    before = _snapshot(batch, forcing)
    borrowed = forced.to_cuda_batch(batch, device=_DEVICE)
    saved = _mirror_snapshot(borrowed)
    controls = forced.IntervalControls(
        end_s=forcing.time_s[-1],
        max_step_s=_STEP,
        method=method,
        max_trials=max_trials,
        max_records=512,
        **options,
    )
    try:
        proposal = forced.advance_forced_interval(
            borrowed,
            forcing,
            process=_PROCESS,
            controls=controls,
            device=_DEVICE,
        )
        assert proposal.particles.masses.ptr != borrowed.particles.masses.ptr
        trial = proposal.readback()
        assert trial.device == _DEVICE and trial.status == "success"
        assert trial.process == _PROCESS and trial.controls == controls
        return trial
    finally:
        assert _mirror_snapshot(borrowed) == saved
        assert _snapshot(batch, forcing) == before


def _check_changes(record, start, end, trial, forcing):
    # Subtraction of nearby inventories loses relative precision. Reconstruct
    # transfers from this route's actual endpoints, including rejected stages.
    counts = _by_id(trial.particles.population)
    delta = counts * (end.water_kg - start.water_kg)
    np.testing.assert_array_equal(record.delta_kg, delta)
    for sign, total in ((1, record.gross_kg), (-1, record.release_kg)):
        weights = np.maximum(sign * delta, 0)
        expected = np.bincount(trial.class_box, weights, minlength=3)
        np.testing.assert_array_equal(total, expected)
    mass = forcing.dry_mass
    assert np.all(record.gross_kg <= mass * start.q)
    # Compare small vapor changes on the scale of the operands in kg,
    # including interpolation and summation. A relative residual is singular.
    blank = np.array(
        [
            np.interp(end.time_s, forcing.time_s, q)
            - np.interp(start.time_s, forcing.time_s, q)
            for q in forcing.q.T
        ]
    )
    scale = mass * (start.q + end.q) + record.gross_kg + record.release_kg
    initial = trial.samples[0].water_kg
    for state in (start, end):
        scale += np.bincount(
            trial.class_box,
            counts * np.abs(state.water_kg - initial),
            minlength=3,
        )
    tolerance = 64 * np.finfo(float).eps * scale
    assert np.all(abs(record.background_change_kg - mass * blank) <= tolerance)
    if isinstance(record, forced.AcceptedStep):
        np.testing.assert_array_equal(record.start_vapor_kg, mass * start.q)
        assert np.all(abs(record.residual_kg) <= tolerance)
    else:
        np.testing.assert_array_equal(record.remaining_kg, mass * end.q)


def _check_activation(rows, reference, state_tol):
    # Require exact identities, multiplicities and cumulative counts for
    # every box, including the supersaturated box with no classes.
    for row, expected in zip(rows, reference, strict=True):
        for a, b in zip(row, expected, strict=True):
            assert (
                replace(
                    a,
                    time_s=b.time_s,
                    wet_radius=b.wet_radius,
                    critical_radius=b.critical_radius,
                    critical_supersaturation=b.critical_supersaturation,
                )
                == b
            )
            _compare(
                [a],
                [b],
                "time_s wet_radius critical_radius critical_supersaturation",
                state_tol,
            )


def _check_trajectory(trial, reference, forcing):
    # Warp CPU state and rate budgets. The RK23 controller amplifies defect
    # cancellation into clock shifts, especially near a growth reversal.
    adaptive = trial.controls.method == "rk23"
    state_tol = 1e-10 if adaptive else 5e-14
    rate_tol = 1e-8 if adaptive else 5e-12
    _check_activation(trial.activation, reference.activation, state_tol)
    _compare(trial.samples, reference.samples, _STATE, state_tol)
    _compare(trial.attempts, reference.attempts, "start_s end_s", state_tol)
    _compare(trial.steps, reference.steps, "start_s end_s", state_tol)
    for i, (step, ref) in enumerate(
        zip(trial.steps, reference.steps, strict=True)
    ):
        assert step.segment == ref.segment
        _check_changes(
            step, trial.samples[i], trial.samples[i + 1], trial, forcing
        )

    for a, b in zip(trial.attempts, reference.attempts, strict=True):
        assert (a.accepted, a.reason) == (b.accepted, b.reason)
        assert (
            len(a.evaluations) == len(b.evaluations) == (4 if adaptive else 1)
        )
        if adaptive:
            rounding = _check_defect(a, trial, forcing) + _check_defect(
                b, reference, forcing
            )
            assert abs(a.error - b.error) <= max(rate_tol * b.error, rounding)
        else:
            assert a.error == b.error == 0
        for e in a.evaluations:
            _check_changes(e, a.evaluations[0].state, e.state, trial, forcing)

    actual = [e for a in trial.attempts for e in a.evaluations]
    expected = [e for a in reference.attempts for e in a.evaluations]
    _compare(
        [e.state for e in actual],
        [e.state for e in expected],
        _STATE,
        state_tol,
    )
    _compare(
        [e.growth for e in actual],
        [e.growth for e in expected],
        "diffusion conductivity resistance activity kelvin equilibrium dr2",
        rate_tol,
    )
    _compare(
        actual, expected, "saturation water_rate liquid_mixing_rate", rate_tol
    )


@pytest.mark.parametrize("shift", range(3))
def test_cuda_trajectory(method, shift):
    """Check every attempt and the signed ledger for rotated cell volumes."""
    batch, forcing = _chamber(np.roll([0.25, 1.0, 4.0], shift))
    temp = forcing.temperature[:2].mean(axis=0)
    q = forcing.q[:2].mean(axis=0)
    density = forcing.density[0]
    stage = forced.StageCheck(
        18, 3 * _STEP, 0, temp, q, density, _pressure(temp, q, density)
    )
    stages = (stage, replace(stage, stage_id=21))
    forcing = replace(forcing, stages=stages)
    manifest = tuple((s.stage_id, s.time_s, s.segment) for s in stages)
    options = dict(output_s=_OUTPUTS, stage_manifest=manifest)
    expected = _advance(batch, forcing, method, **options)
    trial = _cuda(batch, forcing, method, **options)
    assert trial.forcing_id == expected.forcing_id
    assert (trial.epoch, trial.start_s, trial.end_s) == (
        batch.epoch,
        batch.time_s,
        forcing.time_s[-1],
    )
    for a, b in zip(trial.stages, stages, strict=True):
        assert (a.stage_id, a.time_s, a.segment) == (
            b.stage_id,
            b.time_s,
            b.segment,
        )
        _compare([a], [b], "temperature q density pressure", 0)
    assert {s.time_s for s in trial.samples}.issuperset(
        (*_OUTPUTS, *forcing.time_s)
    )
    assert any(not a.accepted for a in trial.attempts) == (method == "rk23")
    _compare([trial], [expected], "cell_id class_id class_box slot", 0)
    _check_trajectory(trial, expected, forcing)
    _ledger(trial, batch, forcing)
    _compare([trial], [expected], _TOTALS, 1e-10)
    _compare([trial.particles], [expected.particles], "masses", 1e-12)
    initial = batch.state.particles
    _compare(
        [trial.particles], [initial], "population charge density volume", 0
    )
    np.testing.assert_array_equal(
        trial.particles.masses[..., 1], initial.masses[..., 1]
    )
    np.testing.assert_array_equal(
        trial.particles.masses[~batch.occupied], initial.masses[~batch.occupied]
    )
    np.testing.assert_array_equal(
        _by_id(trial.particles.masses[..., 0]), trial.samples[-1].water_kg
    )


@pytest.mark.parametrize("empty", [True, False])
def test_cuda_zero_exchange(method, empty):
    """An empty batch or disabled phase process follows the prescribed air."""
    batch, forcing = _chamber()
    if empty:
        batch.occupied[:] = False
        batch.state.particles.population[:] = 0
    trial = _cuda(
        batch, forcing, method, phase_exchange=empty, output_s=_OUTPUTS
    )
    assert not any(a.evaluations for a in trial.attempts)
    assert {s.time_s for s in trial.samples}.issuperset(
        (*_OUTPUTS, *forcing.time_s)
    )
    _compare([trial.particles], [batch.state.particles], _PARTICLE, 0)
    counts = batch.state.particles.population[trial.class_box, trial.slot]
    assert counts.size == (0 if empty else 4)
    for name in _TOTALS.split():
        n = counts.size if name.startswith("class_") else 3
        np.testing.assert_array_equal(getattr(trial, name), np.zeros(n))
    _check_air(trial, forcing, counts)


def test_cuda_activation_continuation(method):
    """Track crossings in two cells and preserve a resumed batch on late failure."""
    batch, forcing = _chamber()
    wet = np.array([3.281e-6, 3.265e-6])
    batch.state.particles.masses[:2, 2, 0] = (
        4 * np.pi / 3 * 1000 * (wet**3 - (0.2e-6) ** 3)
    )
    expected = _advance(batch, forcing, method)
    first = _cuda(batch, _segment(forcing, 0, batch.epoch), method)
    blank = _segment(
        forcing, 1, batch.epoch + 1, first.heat_net_J, first.vapor_kg
    )
    resumed = replace(
        batch,
        epoch=blank.epoch,
        time_s=first.end_s,
        state=_native(
            first.particles, blank.temperature[0], blank.q[0], blank.density[0]
        ),
        event_state=first.event_state,
    )
    second = _cuda(resumed, blank, method)
    _check_activation(
        first.activation + second.activation[1:],
        expected.activation,
        1e-10 if method == "rk23" else 5e-14,
    )
    assert len(first.events) == len(second.events) == 2
    for a, b in zip(first.events + second.events, expected.events, strict=True):
        assert replace(a, time_s=b.time_s) == b
        assert a.time_s == pytest.approx(b.time_s, abs=1e-14, rel=0)
    _compare([second.particles], [expected.particles], "masses", 1e-12)
    for name in _TOTALS.split():
        net = getattr(first, name) + getattr(second, name)
        np.testing.assert_allclose(
            net, getattr(expected, name), rtol=1e-10, atol=0
        )
    limit = len(second.attempts) - 1
    with pytest.raises(forced.IntervalFailure, match="max_trials") as error:
        _cuda(resumed, blank, method, max_trials=limit)
    assert error.value.epoch == resumed.epoch
    assert len(error.value.attempts) == limit > 0


def test_cuda_carried_film(method):
    """A sub-resolution liquid film retains activity even at the dry radius."""
    batch, forcing = _chamber()
    film = 1e-35
    batch.state.particles.masses[0, 0, 0] = film
    trial = _cuda(batch, forcing, method)
    probe = trial.attempts[0].evaluations[0]
    assert probe.state.water_kg[1] == film
    assert probe.state.wet_radius[1] == trial.event_state[0].dry[1]
    dry_volume = batch.state.particles.masses[0, 0, 1] / _PROCESS.dry_density
    activity = film / (film + _PROCESS.kappa * 1000 * dry_volume)
    assert probe.growth.activity[1] == pytest.approx(activity, rel=1e-14, abs=0)
    assert probe.growth.equilibrium[1] > 0
    assert probe.growth.activity[3] == 0


def test_cuda_shared_donor(method):
    """One crowded cell must reject the entire batch before publishing."""
    batch, forcing = _chamber()
    batch.state.particles.population[0, 0] = 2**52
    with pytest.raises(forced.IntervalFailure) as error:
        _cuda(batch, forcing, method, max_trials=1)
    (attempt,) = error.value.attempts
    assert not attempt.accepted
    assert attempt.reason == "gross demand exceeds starting vapor"


def test_cuda_cycle_net_transfer():
    """Reconstruct net exchange from this route's actual inventories."""
    _water_cycle("cuda:0", 0.03056764518384413, 1e-16)


@pytest.mark.parametrize("stepper", ["fixed_relaxed", "rk23"])
def test_cuda_opposing_gains(stepper):
    """Resolve cumulative feedback even when little vapor remains."""
    _opposing_gains("cuda:0", stepper)


def test_cuda_overflowing_slope():
    """Hold a nonfinite restoring slope before accepting the proposal."""
    _overflowing_slope("cuda:0")


def test_cuda_overflowing_rate():
    """Reject invalid aggregate rates before storing the stage."""
    _overflowing_rate("cuda:0")
