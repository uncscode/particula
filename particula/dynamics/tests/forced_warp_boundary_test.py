"""Check Warp CPU views, units and failure boundaries of the parcel call."""

from dataclasses import replace

import numpy as np
import pytest
from particula.aerosol import Aerosol
from particula.dynamics.forced_parcel import (
    IntervalControls,
    IntervalFailure,
    advance_forced_interval,
)
from particula.dynamics.tests.forced_interval_test import (
    _PROCESS,
    _STEP,
    _chamber,
    _snapshot,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp


def _run(batch, forcing, method="fixed_relaxed", **kwargs):
    return advance_forced_interval(
        batch,
        forcing,
        process=_PROCESS,
        device="warp:cpu",
        controls=IntervalControls(
            end_s=forcing.time_s[-1], max_step_s=_STEP, method=method, **kwargs
        ),
    )


def test_explicit_native_transfers():
    """Preserve discrete inventory and ordered gas names through CPU mirrors."""
    from particula import gpu

    batch, forcing = _chamber((4.0, 0.25, 1.0))
    state = batch.state
    particles = gpu.to_warp_particle_data(state.particles, device="cpu")
    gas = gpu.to_warp_gas_data(state.gas, device="cpu")
    air = gpu.to_warp_environment_data(state.environment, device="cpu")
    restored = Aerosol(
        particles=gpu.from_warp_particle_data(particles, sync=False),
        gas=gpu.from_warp_gas_data(gas, name=list(state.gas.name), sync=False),
        environment=gpu.from_warp_environment_data(air, sync=False),
    )
    recovered = replace(batch, state=restored)
    saved = _snapshot(batch, forcing)
    assert _snapshot(recovered, forcing) == saved
    direct = _run(batch, forcing)
    trial = _run(recovered, forcing)
    assert _snapshot(recovered, forcing) == saved
    np.testing.assert_array_equal(trial.vapor_kg, direct.vapor_kg)
    np.testing.assert_array_equal(trial.heat_net_J, direct.heat_net_J)
    np.testing.assert_array_equal(
        trial.particles.masses, direct.particles.masses
    )


def test_exact_view():
    """The Warp CPU bridge must share the packed storage, never a cast."""
    from particula.dynamics._parcel_warp import _view

    host = np.arange(5, dtype=np.float64)
    view = _view(host)
    assert view.device.is_cpu and view.ptr == host.ctypes.data
    for invalid in (host[::2], host.astype(np.float32), host[:, None]):
        with pytest.raises(ValueError, match="vector"):
            _view(invalid)


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_abort_after_writes(method, monkeypatch):
    """A failure after the final kernel writes cannot leak even one box."""
    batch, forcing = _chamber()
    before = _snapshot(batch, forcing)
    success = _run(batch, forcing, method)
    last = sum(a.kernel_launches for a in success.attempts)
    per_trial = 1 if method == "fixed_relaxed" else 8
    assert last == per_trial * len(success.attempts) > per_trial
    launch = wp.launch
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        launch(*args, **kwargs)
        if calls == last:
            kwargs["outputs"][-1].numpy()[:] = 0
            raise RuntimeError("injected device failure")

    monkeypatch.setattr(wp, "launch", interrupted)
    with pytest.raises(IntervalFailure, match="injected device failure") as exc:
        _run(batch, forcing, method)
    assert calls == last
    assert exc.value.epoch == batch.epoch
    assert exc.value.attempts[-1].accepted is False
    assert exc.value.attempts[-1].end_s == forcing.time_s[-1]
    assert _snapshot(batch, forcing) == before


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_carried_film(method):
    """The volume ratio remains positive when wet and dry radii coincide."""
    batch, forcing = _chamber()
    film = 1e-35
    batch.state.particles.masses[0, 0, 0] = film
    trial = _run(batch, forcing, method)
    probe = trial.attempts[0].evaluations[0]
    dry = (
        3
        * batch.state.particles.masses[0, 0, 1]
        / (4 * np.pi * _PROCESS.dry_density)
    ) ** (1 / 3)
    assert probe.state.wet_radius[1] == trial.event_state[0].dry[1]
    expected = film / (film + _PROCESS.kappa * 4 * np.pi / 3 * 1000 * dry**3)
    assert probe.growth.activity[1] == pytest.approx(expected, rel=1e-14, abs=0)
    assert probe.growth.equilibrium[1] > 0
    assert probe.growth.activity[3] == 0


def test_preflight_before_launch(monkeypatch):
    """Never dispatch when carrier metadata is stale."""
    batch, forcing = _chamber()
    monkeypatch.setattr(wp, "launch", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(ValueError, match="epoch"):
        _run(batch, replace(forcing, epoch=0))


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_warp_shared_donor(method):
    """Gross demand from a crowded dry class exceeds initial vapor."""
    batch, forcing = _chamber()
    batch.state.particles.population[0, 0] = 2**52
    before = _snapshot(batch, forcing)
    with pytest.raises(IntervalFailure) as exc:
        _run(batch, forcing, method, max_trials=1)
    (attempt,) = exc.value.attempts
    assert not attempt.accepted
    assert attempt.reason == "gross demand exceeds starting vapor"
    assert _snapshot(batch, forcing) == before


@pytest.mark.parametrize("device", ["cpu", "warp:cpu"])
def test_invalid_heat_capacity(device):
    """A positive cp may still underflow when scaled by the cell mass."""
    batch, forcing = _chamber()
    controls = IntervalControls(end_s=forcing.time_s[-1], max_step_s=_STEP)
    with pytest.raises(ValueError, match="capacity"):
        advance_forced_interval(
            batch,
            forcing,
            process=replace(_PROCESS, cp=np.nextafter(0.0, 1.0)),
            controls=controls,
            device=device,
        )


@pytest.mark.parametrize("method,slots", [("fixed_relaxed", 1), ("rk23", 5)])
def test_reserve_before_dispatch(method, slots, monkeypatch):
    """A full trace must stop before even a partial attempt can be recorded."""
    batch, forcing = _chamber()
    monkeypatch.setattr(
        wp, "launch", lambda *a, **kw: pytest.fail("unexpected launch")
    )
    with pytest.raises(IntervalFailure, match="max_records") as exc:
        _run(batch, forcing, method, max_records=slots)
    assert not exc.value.attempts


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_kernel_owns_the_increment(method, monkeypatch):
    """Zeroing only the consumed kernel output must remove the whole response."""
    from particula.gpu.kernels.forced_parcel import growth

    batch, forcing = _chamber()
    launch = wp.launch

    def suppress(kernel, *args, **kwargs):
        launch(kernel, *args, **kwargs)
        if kernel is growth:
            # Leave the drive and other recorded physical factors intact.
            if method == "fixed_relaxed":
                kwargs["outputs"][-1].numpy()[:] = kwargs["inputs"][0].numpy()
            else:
                kwargs["outputs"][-2].numpy()[:] = 0.0

    monkeypatch.setattr(wp, "launch", suppress)
    trial = _run(batch, forcing, method)
    assert np.any(trial.attempts[0].evaluations[0].growth.dr2 != 0)
    np.testing.assert_array_equal(
        trial.particles.masses, batch.state.particles.masses
    )
    for field in ("vapor_kg", "heat_pos_J", "heat_neg_J", "heat_net_J"):
        np.testing.assert_array_equal(getattr(trial, field), np.zeros(3))
