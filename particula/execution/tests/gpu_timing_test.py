"""Timing objectives, complete deadlines and scientific admission checks."""

from types import SimpleNamespace

import pytest

from particula.execution import gpu_timing

wp = pytest.importorskip("warp")


def test_minimum_ranks_and_warmup_is_excluded(monkeypatch):
    """A single faster complete trial wins even with a slower median."""
    clock = 0
    pending = 0
    checks = []
    target = SimpleNamespace(is_cuda=True)
    monkeypatch.setattr(wp, "get_device", lambda _: target)
    monkeypatch.setattr(gpu_timing, "perf_counter_ns", lambda: clock)

    def synchronize(device):
        nonlocal clock, pending
        assert device is target
        clock += pending
        pending = 0

    monkeypatch.setattr(wp, "synchronize_device", synchronize)

    def callback(delays):
        def enqueue():
            nonlocal pending
            pending = next(delays)
            return pending

        return enqueue

    def validate(value):
        nonlocal clock
        assert pending == 0
        checks.append(value)
        clock += 10**9

    fast, steady = gpu_timing.time_gpu_configurations(
        {
            "steady": callback(iter([1, 4, 4, 4])),
            "spiky": callback(iter([1, 2, 8, 8])),
        },
        validate=validate,
        repetitions=3,
    )
    assert len(checks) == 8
    assert fast.configuration == "spiky"
    assert fast.samples_s == pytest.approx([2e-9, 8e-9, 8e-9], abs=1e-16)
    assert fast.median_s == pytest.approx(8e-9, abs=1e-16)
    assert fast.mean_s == pytest.approx(6e-9, abs=1e-16)
    assert steady.minimum_s == pytest.approx(4e-9, abs=1e-16)


def test_bad_output_aborts_ranking(monkeypatch):
    """Reject numerically wrong configurations even on a warm-up trial."""
    monkeypatch.setattr(
        wp, "get_device", lambda _: SimpleNamespace(is_cuda=True)
    )
    monkeypatch.setattr(wp, "synchronize_device", lambda _: None)

    def reject(_):
        raise ArithmeticError("parity")

    with pytest.raises(ArithmeticError, match="parity"):
        gpu_timing.time_gpu_configurations(
            {"wrong": lambda: None}, validate=reject
        )


def test_requires_native_cuda_and_repetitions():
    """CPU emulation cannot become a GPU timing sample."""
    with pytest.raises(ValueError, match="CUDA"):
        gpu_timing.time_gpu_configurations(
            {"case": lambda: 1}, validate=lambda _: None, device="cpu"
        )
    with pytest.raises(ValueError, match="positive integer"):
        gpu_timing.time_gpu_configurations(
            {}, validate=lambda _: None, repetitions=0
        )
