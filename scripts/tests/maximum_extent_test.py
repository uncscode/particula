"""Regression checks for memory admission and bounded scaling reports."""

import subprocess

from scripts.gpu_studies import maximum_extent as extent


def point(size, occupied):
    """One measured footprint on a 10,000-byte board with other users."""
    return dict(
        particles=size,
        device_delta_bytes=occupied - 1000,
        memory=dict(
            total_bytes=10000,
            baseline_used_bytes=1000,
            observed_used_bytes=occupied,
        ),
    )


def test_prediction_uses_live_headroom_and_full_boxes():
    """Project incremental bytes while preserving whole independent boxes."""
    rows = [point(64, 2000), point(128, 4200)]
    config = dict(fraction=0.9)
    size, stop = extent.next_size(rows, config, quantum=32, multiple=8)
    assert not stop
    assert size > 128 and size % 32 == 0
    # Last whole box that fits the budget, including extrapolation headroom.
    assert size == 256


def test_stop_near_target():
    """The tolerance prevents another allocation near the target fraction."""
    size, stop = extent.next_size([point(128, 8900)], dict(fraction=0.9), 32, 8)
    assert size == 0 and "target" in stop


def test_timeout_cannot_reuse_a_previous_timing(tmp_path, monkeypatch):
    """An interrupted candidate has a stop reason and no timing samples."""

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    (tmp_path / "result.json").write_text('{"complete": {}}')
    monkeypatch.setattr(subprocess, "run", timeout)
    stopped = extent.execute({}, 0.1, tmp_path)
    assert stopped["stop"] == "wall-time limit" and "complete" not in stopped


def test_cpu_repeats_only_completed_gpu_shapes(tmp_path, monkeypatch):
    """The host series cannot grow beyond available GPU comparison points."""
    from time import monotonic
    from types import SimpleNamespace

    settings = SimpleNamespace(
        layout="boxes",
        slots_per_box=128,
        fraction=0.9,
        device="cuda:0",
        repetitions=3,
        point_seconds=5,
        cpu_max_particles=None,
    )

    def complete(config, timeout, folder):
        return dict(
            particles=config["boxes"] * config["slots"],
            memory={},
            rss_before_bytes=1,
            rss_peak_bytes=2,
            complete=dict(minimum_s=0.01),
        )

    monkeypatch.setattr(extent, "execute", complete)
    measured = extent.track(
        settings,
        "coagulation",
        "warp_cpu",
        monotonic() + 10,
        tmp_path,
        [128, 1024],
    )
    assert [p["boxes"] for p in measured["points"]] == [1, 8]
    assert measured["stop"] == "all completed GPU sizes matched"


def test_quadratic_single_box_growth_is_time_bounded():
    """Clip the next pair search before a single long kernel is launched."""
    from types import SimpleNamespace

    settings = SimpleNamespace(growth=8, repetitions=3, layout="slots")
    last = {**point(128, 4200), "advance": {"median_s": 2}}
    workload = dict(backend="cuda", workload="coupled", fraction=0.9)
    size, stop = extent.candidate(settings, workload, [last], 1, [], 16)
    assert 128 < size < 170 and not stop
    _, stop = extent.candidate(settings, workload, [last], 1, [], 2)
    assert "time" in stop


def test_measured_overshoot_stops_after_warmup(monkeypatch):
    """A warm-up beyond the target must not schedule three timed repeats."""
    import pytest
    from scripts.gpu_studies import extent_worker as worker

    calls = []

    def trial(*args):
        calls.append(1)
        return 0.1, 0.01, {}

    monkeypatch.setattr(worker, "trial", trial)
    with pytest.raises(worker.VramTargetExceededError):
        worker.repeated_trials(
            dict(repetitions=3, fraction=0.9),
            None,
            lambda: None,
            dict(observed_used_bytes=91, total_bytes=100),
        )
    assert len(calls) == 1
