"""Warp CPU parity for the complete forced parcel interval."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from particula.dynamics import _parcel_exchange, parcel
from particula.dynamics.forced_parcel import (
    IntervalControls,
    IntervalFailure,
    advance_forced_interval,
)
from particula.dynamics.tests.forced_interval_test import (
    _LATENT,
    _PROCESS,
    _STEP,
    _by_id,
    _chamber,
    _check_air,
    _native,
    _opposing_gains,
    _overflowing_rate,
    _overflowing_slope,
    _segment,
    _snapshot,
    _water_cycle,
)

wp = pytest.importorskip("warp")
pytestmark = [pytest.mark.warp, pytest.mark.gpu_parity]


def _run(batch, forcing, method, device="warp:cpu", **kwargs):
    return advance_forced_interval(
        batch,
        forcing,
        process=_PROCESS,
        controls=IntervalControls(
            end_s=forcing.time_s[-1], max_step_s=_STEP, method=method, **kwargs
        ),
        device=device,
    )


def _compare(rows, reference, names, rtol):
    for name in names.split():
        values = np.stack([getattr(row, name) for row in rows])
        expected = np.stack([getattr(row, name) for row in reference])
        assert np.isfinite(values).all(), name
        np.testing.assert_allclose(
            values, expected, rtol=rtol, atol=0, strict=True, err_msg=name
        )


def _check_defect(attempt, trial, forcing):
    """Rebuild the signed RK23 defect with exact weights and recorded rates."""
    first, *_, last = attempt.evaluations
    controls = trial.controls
    dt = Fraction(attempt.end_s - attempt.start_s)
    weights = (-5, 6, 8, -9)
    rates = [e.water_rate for e in attempt.evaluations]
    terms = [
        [
            dt * w * Fraction(rate) / 72
            for w, rate in zip(weights, row, strict=True)
        ]
        for row in zip(*rates, strict=True)
    ]
    delta = np.array([float(sum(row)) for row in terms])
    magnitude = np.array([float(sum(map(abs, row))) for row in terms])

    def norm(values):
        counts = _by_id(trial.particles.population)
        dq = (
            np.bincount(
                trial.class_box,
                counts * values,
                minlength=len(forcing.dry_mass),
            )
            / forcing.dry_mass
        )
        errors = []
        for field, diff, atol in (
            ("water_kg", values, controls.atol_water),
            ("q", dq, controls.atol_q),
            (
                "temperature",
                dq * _LATENT / _PROCESS.cp,
                controls.atol_temperature,
            ),
        ):
            scale = atol + controls.rtol * np.maximum(
                abs(getattr(first.state, field)),
                abs(getattr(last.state, field)),
            )
            errors.append(np.max(abs(diff) / scale))
        return max(errors)

    exact = norm(delta)
    # Per term at most two multiplies/divisions, three additions and
    # scaling by dt. Allow for conversion and normalized reductions too.
    rounding = 12 * np.finfo(float).eps * norm(magnitude)
    assert abs(attempt.error - exact) <= rounding
    assert bool(exact <= 1) == attempt.accepted
    return rounding


def _trajectory(actual, expected, forcing):
    # RK23 defect cancellation perturbs the proposed clocks. Near a growth
    # reversal the relative sensitivity of rates and increments is larger.
    adaptive = actual.controls.method == "rk23"
    state_tol = 1e-10 if adaptive else 5e-14
    rate_tol = 1e-8 if adaptive else 5e-12
    for a, b in zip(actual.attempts, expected.attempts, strict=True):
        assert (a.accepted, a.reason) == (b.accepted, b.reason)
        assert len(a.evaluations) == len(b.evaluations)
    _compare(actual.attempts, expected.attempts, "start_s end_s", state_tol)
    # A short final substep can cancel almost all four terms. Check the
    # signed reconstruction on each route even when its norm is tiny.
    for a, b in zip(actual.attempts, expected.attempts, strict=True):
        rounding = 0.0
        if adaptive:
            rounding = _check_defect(a, actual, forcing) + _check_defect(
                b, expected, forcing
            )
        assert abs(a.error - b.error) <= max(rate_tol * b.error, rounding)
    _compare(
        actual.steps, expected.steps, "delta_kg gross_kg release_kg", rate_tol
    )
    states = "time_s temperature q pressure rh water_kg wet_radius"
    _compare(actual.samples, expected.samples, states, state_tol)

    def probes(trial):
        return [e for a in trial.attempts for e in a.evaluations]

    left, right = probes(actual), probes(expected)
    _compare(
        [e.state for e in left], [e.state for e in right], states, state_tol
    )
    _compare(
        [e.growth for e in left],
        [e.growth for e in right],
        "diffusion conductivity resistance activity kelvin equilibrium dr2",
        rate_tol,
    )
    _compare(left, right, "saturation water_rate liquid_mixing_rate", rate_tol)


def _ledger(trial, batch, forcing):
    counts = _by_id(batch.state.particles.population)
    _check_air(trial, forcing, counts)
    water = np.stack([s.water_kg for s in trial.samples])
    delta = np.diff(water, axis=0) * counts
    np.testing.assert_array_equal(delta, [s.delta_kg for s in trial.steps])
    np.testing.assert_array_equal(np.sign(delta[0]), [-1, 1, -1, 1])

    def totals(changes):
        return np.bincount(trial.class_box, changes.sum(axis=0), minlength=3)

    heat = _LATENT * delta
    for measured, expected in (
        (trial.vapor_kg, -totals(delta)),
        (trial.heat_pos_J, totals(np.maximum(heat, 0))),
        (trial.heat_neg_J, totals(np.minimum(heat, 0))),
        (trial.heat_net_J, totals(heat)),
    ):
        np.testing.assert_allclose(measured, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
@pytest.mark.parametrize("shift", range(3))
def test_warp_trajectory(method, shift, monkeypatch):
    """Launch actual CPU kernels for all probes, including rejected trials."""
    from particula.execution._condensation_ode_kernels import stage
    from particula.gpu.kernels.forced_parcel import defect, growth

    batch, forcing = _chamber(np.roll([0.25, 1.0, 4.0], shift))
    before = _snapshot(batch, forcing)
    clocks = (2.5 * _STEP, 8.5 * _STEP)
    expected = _run(batch, forcing, method, "cpu", output_s=clocks)
    launch = wp.launch
    kernels = []

    def record(kernel, *args, **kwargs):
        assert wp.get_device(kwargs["device"]).is_cpu
        kernels.append(kernel)
        return launch(kernel, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("NumPy growth or relaxation selected on Warp CPU")

    monkeypatch.setattr(wp, "launch", record)
    monkeypatch.setattr(parcel, "_water_growth", forbidden)
    monkeypatch.setattr(_parcel_exchange, "_relaxed", forbidden)
    trial = _run(batch, forcing, method, output_s=clocks)
    assert trial.device == "warp:cpu" and expected.device == "cpu"
    assert trial.forcing_id == expected.forcing_id
    assert _snapshot(batch, forcing) == before
    assert kernels.count(growth) == sum(
        len(a.evaluations) for a in trial.attempts
    )
    if method == "rk23":
        assert stage in kernels and kernels.count(defect) == len(trial.attempts)
        assert any(not a.accepted for a in trial.attempts)
    assert {s.time_s for s in trial.samples}.issuperset(
        (*clocks, *forcing.time_s)
    )
    for name in ("cell_id", "class_id", "class_box", "slot"):
        np.testing.assert_array_equal(
            getattr(trial, name), getattr(expected, name)
        )
    _trajectory(trial, expected, forcing)
    _ledger(trial, batch, forcing)
    _compare(
        [trial],
        [expected],
        "vapor_kg heat_pos_J heat_neg_J heat_net_J "
        "class_gain_kg class_heat_pos_J class_heat_neg_J",
        1e-10,
    )
    _compare([trial.particles], [expected.particles], "masses", 1e-12)
    before_masses = batch.state.particles.masses
    assert not np.shares_memory(trial.particles.masses, before_masses)
    np.testing.assert_array_equal(
        trial.particles.masses[..., 1], before_masses[..., 1]
    )
    np.testing.assert_array_equal(
        trial.particles.masses[~batch.occupied], before_masses[~batch.occupied]
    )


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_warp_event_continuation(method):
    """Track the same class ID in two cells across a rebased knot."""
    batch, forcing = _chamber()
    # Wet radii just below each initial critical radius, above it on cooling.
    wet = np.array([3.281e-6, 3.265e-6])
    batch.state.particles.masses[:2, 2, 0] = (
        4 * np.pi / 3 * 1000 * (wet**3 - (0.2e-6) ** 3)
    )
    expected = _run(batch, forcing, method, "cpu")
    first = _run(batch, _segment(forcing, 0, batch.epoch), method)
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
    before = _snapshot(resumed, blank)
    second = _run(resumed, blank, method)
    assert len(first.events) == len(second.events) == 2
    for a, b in zip(first.events + second.events, expected.events, strict=True):
        assert replace(a, time_s=b.time_s) == b
        assert a.time_s == pytest.approx(b.time_s, abs=1e-14, rel=0)
    _compare([second.particles], [expected.particles], "masses", 1e-12)
    with pytest.raises(IntervalFailure, match="max_trials"):
        _run(resumed, blank, method, max_trials=len(second.attempts) - 1)
    assert _snapshot(resumed, blank) == before


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
@pytest.mark.parametrize("empty", [False, True])
def test_warp_zero_exchange(method, empty):
    """An empty batch or disabled process follows the blank exactly."""
    batch, forcing = _chamber()
    if empty:
        batch.occupied[:] = False
        batch.state.particles.population[:] = 0
    trial = _run(batch, forcing, method, phase_exchange=empty)
    assert trial.device == "warp:cpu"
    assert not any(a.evaluations for a in trial.attempts)
    np.testing.assert_array_equal(
        trial.particles.masses, batch.state.particles.masses
    )
    for name in ("vapor_kg", "heat_pos_J", "heat_neg_J", "heat_net_J"):
        np.testing.assert_array_equal(getattr(trial, name), np.zeros(3))
    counts = batch.state.particles.population[trial.class_box, trial.slot]
    _check_air(trial, forcing, counts)


def test_warp_cycle_net_transfer():
    """Reconstruct net exchange from this route's actual inventories."""
    _water_cycle("warp:cpu", 0.03056764518384413, 1e-16)


@pytest.mark.parametrize("stepper", ["fixed_relaxed", "rk23"])
def test_warp_opposing_gains(stepper):
    """Resolve cumulative feedback even when little vapor remains."""
    _opposing_gains("warp:cpu", stepper)


def test_warp_overflowing_slope():
    """Hold a nonfinite restoring slope before accepting the proposal."""
    _overflowing_slope("warp:cpu")


def test_warp_overflowing_rate():
    """Reject invalid aggregate rates before storing the stage."""
    _overflowing_rate("warp:cpu")
