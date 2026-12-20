"""Literal and synthetic regression checks only. Never draw study streams."""

import copy
import os
from time import perf_counter

import numpy as np
import precision
import pytest
from numpy.testing import assert_allclose

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import cuda_path  # noqa: E402
import precision_gpu as gpu  # noqa: E402
import validate_cuda as screen  # noqa: E402

WET = [(2.6, 0.174), (0.4, 0.8), (0.15, 0.3)]


@pytest.fixture(scope="module")
def cuda():
    """Require an actual CUDA runtime for the development reductions."""
    if not wp.is_cuda_available():
        if os.environ.get("G5_REQUIRE_CUDA") == "1":
            pytest.fail("Missing cuda:0")
        pytest.skip("CUDA unavailable")
    return gpu.DEVICE


@pytest.mark.cuda
def test_bootstrap(cuda):
    """Check signed order, bit packing, both scales and paired draws."""
    x = np.arange(-16, 16, dtype=float)
    sample = np.column_stack((x, -(x**3) * 1e-24))
    mean, sd, peak = gpu.stats(sample)
    assert_allclose(mean, sample.mean(0))
    assert_allclose(sd, sample.std(0, ddof=1))
    assert_allclose(peak, abs(sample).max(0))
    indices = np.array(
        [[0] * 32, [31] * 32, list(range(32)), [23, 7, 3, 31] * 8]
    )
    packed = indices.reshape(-1, 4, 8) << (5 * np.arange(8))
    words = packed.sum(axis=2, dtype=np.uint64)
    expected = np.sort(sample[indices].mean(axis=1), axis=0)
    assert_allclose(gpu.bootstrap(sample, words), expected, atol=1e-38)
    ordered = gpu.bootstrap(sample, np.tile(words, (5000, 1)))
    assert_allclose(ordered, np.repeat(expected, 5000, axis=0), atol=1e-38)
    margin = np.array([0.01, 1e-26])
    limits = gpu.envelope(mean, sd, margin, ordered)
    assert_allclose(limits["low"], expected[0] - margin)
    assert_allclose(limits["high"], expected[-1] + margin)


@pytest.mark.cuda
def test_journal(tmp_path, monkeypatch, cuda):
    """Round trip literal flights, then plant independent decision faults."""
    monkeypatch.setattr(screen, "_guard", lambda start: {})
    with (tmp_path / "test.jsonl").open("x") as log:
        (path,), rows = screen._dispatch(
            log, "base", (1,), [WET], False, perf_counter()
        )
        screen._oracle(log, "base", path, WET, False)
        _, controls = screen._dispatch(
            log, "base", (0,), [screen.CONTROL], True, perf_counter()
        )
        base = controls + rows * 32
        quarter, margin = screen._check_level(log, "base", base, base, None)
        assert (margin == 0).all()
        for key in ("uptake", "release", "sink", "gain"):
            biased = copy.deepcopy(base)
            biased[1]["metrics"][key] += 1e-23
            with pytest.raises(ArithmeticError, match="quarter"):
                screen._check_level(log, "growth", base, biased, quarter)
    # Leave the winner and total unchanged but move the winning boundary.
    flights = path.flights.copy()
    leg = flights[0]
    target = (leg["ticket"][1] + 1e-12) * leg["event_rate"]
    rates = leg["rates"]
    rates[1] = (rates[0] + rates[1]) - target
    rates[0] = target
    initial = cuda_path._initial([1], False, None, None)[0]
    cuda_path._audit(initial, flights, [0.24], WET, (16384, 65536, 96), "wet")
    with pytest.raises(ArithmeticError, match="CDF"):
        precision.margins(flights, 1e-8)
    for sign in (-1, 1):
        flights = path.flights.copy()
        leg = flights[0]
        edge = leg["rates"][0] / leg["event_rate"]
        leg["ticket"][1] = edge + sign * 1e-12
        with pytest.raises(ArithmeticError, match="CDF"):
            precision.margins(flights, 1e-8)
    flights = path.flights.copy()
    flights[0]["hazard"] = flights[0]["ticket"][0] * (1 + 1e-13)
    with pytest.raises(ArithmeticError, match="tie edge"):
        precision.margins(flights, 1e-8)
    flights = path.flights.copy()
    # Just outside the reported allowance, inside the first clock budget.
    leg = flights[0]
    leg["hazard"] = leg["ticket"][0] + leg["stop"][2] + 1e-10
    with pytest.raises(ArithmeticError, match="origin"):
        precision.margins(flights, 1e-8)
    flights = path.flights.copy()
    flights[1]["end_rate"] = 1e15
    with pytest.raises(ArithmeticError, match="origin"):
        precision.margins(flights, 1e-8)


@pytest.mark.cuda
def test_altered_tie(cuda):
    """A rootless branch may still overlap the tie edge."""
    tickets = [(0.125, 0.5), (0.125, 0.5), (0.25, 0.5)]
    (path,) = cuda_path.paths(
        [1], [0.125], [tickets], device=cuda, kernel="constant", law="zero"
    )
    flights = path.flights.copy()
    z = flights[0]["ticket"][0]
    flights[0]["hazard"] = np.nextafter(z - 1e-13 * z, z)
    initial = cuda_path._initial([1], False, None, None)[0]
    cuda_path._audit(
        initial,
        flights,
        [0.125],
        tickets,
        (16384, 65536, 96),
        "zero",
        "constant",
    )
    with pytest.raises(ArithmeticError, match="tie edge"):
        precision.margins(flights, 1e-8)


def test_decisions():
    """Include the first divergent race, without comparing later indices."""
    base = dict(
        path_id=4,
        frames=[dict(pair=[0, 1], time_s=t) for t in (0.1, 0.12, 0.2)],
        bins=[3],
    )
    for edit in (dict(pair=[0, 2]), dict(time_s=0.12 + 1e-14)):
        other = copy.deepcopy(base)
        other["frames"][1].update(edit)
        result = precision.compare(base, other)
        assert len(result["common"]) == 2
        with pytest.raises(ArithmeticError):
            precision.check_comparison(result)
    for edit in (dict(bins=[2]), dict(frames=base["frames"][:-1])):
        with pytest.raises(ArithmeticError):
            precision.check_comparison(
                precision.compare(base, dict(base, **edit))
            )
    precision.check_effects(np.array([0.1, -2]), np.array([0.4, -1]))
    for low in ([0.099, 1], [0.1, 0], [0.1, -1]):
        with pytest.raises(ArithmeticError):
            precision.check_effects(np.array(low), np.array([0.4, 2]))
