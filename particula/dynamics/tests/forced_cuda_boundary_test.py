"""CUDA stream, copy, ownership, and atomicity checks for forced parcels."""

from dataclasses import replace

import numpy as np
import pytest
from particula.dynamics import forced_parcel as api
from particula.dynamics.tests.forced_interval_test import (
    _PROCESS,
    _STEP,
    _chamber,
)
from particula.dynamics.tests.forced_parcel_cuda_test import _mirror_snapshot

wp = pytest.importorskip("warp")
pytestmark = [pytest.mark.warp, pytest.mark.cuda, pytest.mark.gpu_parity]


@pytest.fixture(scope="module", autouse=True)
def _device():
    if not wp.is_cuda_available():
        pytest.skip("Requires a CUDA device")


def _call(batch, forcing, method="fixed_relaxed", **options):
    return api.advance_forced_interval(
        batch,
        forcing,
        device="cuda:0",
        process=_PROCESS,
        controls=api.IntervalControls(
            end_s=forcing.time_s[-1], max_step_s=_STEP, method=method, **options
        ),
    )


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_cuda_stream(method, monkeypatch):
    """Match CUDA timings to launches and require bound-stream completion."""
    batch, forcing = _chamber()
    stream = wp.Stream("cuda:0")
    with wp.ScopedStream(stream):
        source = api.to_cuda_batch(batch)
    actual = wp.launch
    calls = []
    symbols = []

    def counted(kernel, **kwargs):
        assert kwargs["device"] == "cuda:0" and kwargs["stream"] is stream
        assert not kwargs["record_tape"]
        calls.append((kernel.key, kwargs["dim"]))
        result = actual(kernel, **kwargs)
        symbols.append(kernel.get_mangled_name())
        return result

    monkeypatch.setattr(wp, "launch", counted)
    wp.timing_begin(wp.TIMING_KERNEL)
    try:
        result = _call(source, forcing, method)
    finally:
        timings = wp.timing_end()
    assert timings and all(x.device == wp.get_device("cuda:0") for x in timings)
    assert [x.name for x in timings] == [
        "forward kernel " + name for name in symbols
    ]
    operations = result.operations
    assert [
        (o.name, o.threads) for o in operations if o.action == "launch"
    ] == calls
    assert operations[-1].action == "barrier"
    assert {o.name for o in operations if o.action == "D2H"} == {
        "binding",
        "status",
    }
    assert (
        sum(o.nbytes for o in operations if o.action in {"H2D", "D2D"})
        < result.allocated_bytes
        <= 256 << 20
    )
    assert all(
        getattr(result, k).device.is_cuda
        for k in (
            "class_gain_kg",
            "vapor_kg",
            "heat_pos_J",
            "heat_neg_J",
            "heat_net_J",
        )
    )
    names = [key for key, _ in calls]
    assert names.count("pack") == names.count("finish") == 1
    trial = result.readback()
    assert any(
        o.action == "D2H" and o.name == "masses" for o in result.operations
    )
    assert names.count("accumulate") == len(trial.steps)
    assert names.count("growth") == sum(
        len(a.evaluations) for a in trial.attempts
    )
    assert (
        names.count("defect")
        == names.count("error_norm")
        == (len(trial.attempts) if method == "rk23" else 0)
    )


def test_stale_cuda_inputs(monkeypatch):
    """Reject metadata before a launch, and reject wrong or stale allocations."""
    batch, forcing = _chamber()
    b = api.to_cuda_batch(batch)
    with monkeypatch.context() as patch:
        patch.setattr(wp, "launch", lambda *a, **k: pytest.fail("stale launch"))
        with pytest.raises(ValueError, match="epoch"):
            _call(b, replace(forcing, epoch=0))
    with pytest.raises(ValueError, match="device"):
        api.to_cuda_batch(batch, device="cpu")
    with pytest.raises(ValueError, match="device"):
        _call(batch, forcing)
    b.gas.partitioning.zero_()
    with pytest.raises(ValueError, match="stale"):
        _call(b, forcing)
    b = api.to_cuda_batch(batch)
    b.environment.pressure.zero_()
    with pytest.raises(ValueError, match="stale"):
        _call(b, forcing)
    b.particles.volume = wp.clone(b.particles.volume, device="cpu")
    with pytest.raises(ValueError, match="binding"):
        _call(b, forcing)


def test_cuda_limits():
    """Reject insufficient copy, trace or scratch budgets without mutation."""
    batch, forcing = _chamber()
    with pytest.raises(ValueError, match="max_device_bytes"):
        api.to_cuda_batch(batch, max_device_bytes=1)
    b = api.to_cuda_batch(batch, max_device_bytes=4096)
    # The mirrors fit exactly, but the validation flag needs four more bytes.
    mirrors = sum(op.nbytes for op in b.operations)
    exact = api.to_cuda_batch(batch, max_device_bytes=mirrors)
    with pytest.raises(api.IntervalFailure, match="max_device_bytes"):
        _call(exact, forcing)
    before = _mirror_snapshot(b)
    with pytest.raises(api.IntervalFailure, match="max_device_bytes"):
        _call(b, forcing)
    assert before == _mirror_snapshot(b)
    with pytest.raises(api.IntervalFailure, match="max_records"):
        _call(api.to_cuda_batch(batch), forcing, max_records=4)


@pytest.mark.parametrize(
    "damage", ["finish", "masses", "ledger", "check_binding", "error_norm"]
)
def test_cuda_fault(damage, monkeypatch):
    """Reject corruption, a skipped estimate or a fault after device writes."""
    batch, forcing = _chamber()
    b = api.to_cuda_batch(batch)
    before = _mirror_snapshot(b)
    launch = wp.launch

    def fault(kernel, **kwargs):
        if kernel.key == damage == "error_norm":
            return
        launch(kernel, **kwargs)
        if kernel.key == damage:
            wp.synchronize_stream(kwargs["stream"])
            raise RuntimeError("injected fault")

    monkeypatch.setattr(wp, "launch", fault)
    reason = {
        "masses": "particle",
        "ledger": "ledger",
        "error_norm": "status",
    }.get(damage, "injected fault")
    with pytest.raises(api.IntervalFailure, match=reason):
        result = _call(b, forcing, "rk23")
        if damage == "masses":
            result.particles.masses.zero_()
        else:
            result.heat_pos_J.zero_()
        result.readback()
    assert _mirror_snapshot(b) == before


def test_detached_readback():
    """A consumer of the first host result cannot modify another readback."""
    batch, forcing = _chamber()
    result = _call(api.to_cuda_batch(batch), forcing)
    first = result.readback()
    first.samples[0].temperature[0] = 0
    first.class_id[0] = -1
    second = result.readback()
    assert second.samples[0].temperature[0] == forcing.temperature[0, 0]
    assert second.class_id[0] == 11


@pytest.mark.parametrize("method", ["fixed_relaxed", "rk23"])
def test_cuda_growth_is_consumed(method, monkeypatch):
    """Replace only the CUDA growth result and observe the whole response."""
    from particula.gpu.kernels.forced_parcel import growth

    batch, forcing = _chamber()
    b = api.to_cuda_batch(batch)
    launch = wp.launch

    def suppress(kernel, **kwargs):
        launch(kernel, **kwargs)
        if kernel is growth:
            args = kwargs["inputs"]
            if method == "fixed_relaxed":
                wp.copy(args[-1], args[0], stream=kwargs["stream"])
            else:
                args[-2].zero_()

    monkeypatch.setattr(wp, "launch", suppress)
    trial = _call(b, forcing, method).readback()
    assert np.any(trial.attempts[0].evaluations[0].growth.dr2 != 0)
    np.testing.assert_array_equal(
        trial.particles.masses, batch.state.particles.masses
    )
    for key in ("vapor_kg", "heat_pos_J", "heat_neg_J", "heat_net_J"):
        np.testing.assert_array_equal(getattr(trial, key), np.zeros(3))


def test_cuda_rounded_depletion():
    """Check the actual CUDA donor decision on adjacent binary64 masses."""
    from particula.gpu.kernels import _forced_air

    mass, q = 1.2934676995076249, 0.00031962533796482467
    demand = np.nextafter(mass * q, 0.0)
    assert demand / mass == q

    def vector(value):
        return wp.array([value], dtype=wp.float64, device="cuda:0")

    def status(start, end, count, mass, blank, available):
        outputs = [vector(np.nan) for _ in range(9)]
        wp.launch(
            _forced_air.air,
            dim=1,
            inputs=[
                wp.array([0, 1], dtype=wp.int32, device="cuda:0"),
                vector(count),
                vector(1e-20),
                vector(0),
                vector(start),
                vector(end),
                vector(mass),
                vector(1),
                vector(292),
                vector(blank),
                vector(available),
                _PROCESS.rd,
                _PROCESS.rv,
                _PROCESS.cp,
            ],
            outputs=outputs,
            device="cuda:0",
        )
        return outputs[-1].numpy()[0]

    for required, expected in ((demand, -2), (np.nextafter(demand, 0.0), 0)):
        assert status(0, required / 2**48, 2**48, mass, q, q) == expected

    q = 0.005
    # Both proposals exhaust the final blank and exceed the radius limit.
    # Only exhaustion of the step-start donor precedes radius validation.
    assert status(0, q, 1, 1, q, q) == -2
    assert status(0, q, 1, 1, q, 2 * q) == -4
    count = 1e12
    first = (q - 2 * np.spacing(q)) / count
    last = first + 1.6 * np.spacing(q) / count
    available = q - first * count
    assert (last - first) * count < available and last * count == q
    assert status(first, last, count, 1, q, available) == -2
    assert status(first, np.nextafter(last, 0.0), count, 1, q, available) == 0


def test_retry_nonfinite_growth():
    """A rejected RK stage must not poison a successful CUDA readback."""
    from particula.dynamics.tests.forced_interval_test import _one_class

    # Stress the numerical boundary, not a physical droplet. The first
    # midpoint approaches the core closely enough to overflow exp(K/r).
    h = 3.1512295416095186e-9
    batch, forcing = _one_class(
        [0.0, h], 274.0, [0.0005, 0.04], 1.595e-12, 1e-9, 1e6
    )
    for device in ("cpu", "warp:cpu", "cuda:0"):
        source = api.to_cuda_batch(batch) if device == "cuda:0" else batch
        result = api.advance_forced_interval(
            source,
            forcing,
            process=replace(_PROCESS, kappa=20.0),
            device=device,
            controls=api.IntervalControls(end_s=h, max_step_s=h, method="rk23"),
        )
        trial = result.readback() if device == "cuda:0" else result
        assert isinstance(trial, api.IntervalTrial)
        first = trial.attempts[0]
        assert not first.accepted and len(first.evaluations) == 1
        assert trial.steps[0].end_s == h / 2
        assert trial.steps[-1].end_s == h
        assert np.isfinite(trial.particles.masses).all()
