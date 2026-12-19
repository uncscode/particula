"""Analytic first arrivals and deterministic pair tickets."""

from functools import partial
from math import exp, expm1, inf, log1p, nan
from types import SimpleNamespace

import pytest
from event_clock import Stop, advance

clock = partial(
    advance,
    members=2,
    volume_m3=1.0,
    start_s=0.0,
    end_s=3.0,
    threshold=2.0,
    uniform=0.5,
)


def test_constant_rate():
    """Three distinct pairs each contribute 2/4 per second."""
    stop = clock(lambda t, i, j: 2.0, members=3, volume_m3=4.0)
    assert stop.time_s == pytest.approx(4 / 3, abs=1e-12)
    assert stop.pair == (0, 2)
    assert stop.remaining == 0


def test_late_fast_event():
    """Root accuracy for a 200 µs wait must not depend on the time origin."""
    stop = clock(lambda t, i, j: 1e4, start_s=1000.0, end_s=1001.0)
    assert stop == Stop(1000.0002, 0.0, (0, 1))


def test_unrepresentable_stop():
    """The same wait at a still larger origin cannot advance the clock."""
    with pytest.raises(RuntimeError, match="stop time"):
        clock(lambda t, i, j: 1e4, start_s=1e13, end_s=1e13 + 1)


def test_absolute_time_choice():
    """An elapsed-time solver must still pass absolute time to the kernel."""

    def kernel(t, i, j):
        assert 1000.0 <= t <= 1001.0
        return {(0, 1): 1001 - t, (0, 2): 0, (1, 2): t - 1000}[i, j]

    stop = clock(
        kernel, members=3, start_s=1000.0, end_s=1001.0, threshold=0.75
    )
    assert stop == Stop(1000.75, 0.0, (1, 2))


def test_linear_rate():
    """H(t) = t + t² reaches 2 at 1 s. Freezing at t=0 would give 2 s."""
    stop = clock(lambda t, i, j: 1 + 2 * t)
    assert stop.time_s == pytest.approx(1.0, abs=1e-12)
    assert stop.pair == (0, 1)


def test_linear_endpoint():
    """The accepted step and dense output may round H(0.5) differently."""
    stop = clock(lambda t, i, j: 1 + t, end_s=0.5, threshold=0.625)
    assert stop == Stop(0.5, 0.0, (0, 1))


@pytest.mark.parametrize(
    "rate, threshold", [(lambda t: 6 * t**5, 1.0), (exp, expm1(1.0))]
)
def test_curved_endpoint(rate, threshold):
    """H(1) is exactly the threshold. A slightly larger draw must wait."""

    def kernel(t, i, j):
        return rate(t)

    exact = clock(kernel, end_s=1.0, threshold=threshold)
    assert exact == Stop(1.0, 0.0, (0, 1))
    later = clock(kernel, end_s=1.0, threshold=threshold + 1e-12)
    assert later.pair is None
    assert later.remaining == pytest.approx(1e-12, abs=5e-14)
    resumed = clock(kernel, start_s=later.time_s, threshold=later.remaining)
    # Over this wait the quadratic correction is below one ulp of 1 s.
    expected = 1.0 + later.remaining / rate(1.0)
    assert resumed.time_s == pytest.approx(expected, abs=1e-15)
    assert resumed.pair == (0, 1)
    assert resumed.remaining == 0


def test_short_wait_with_changing_rate():
    """Invert the integral of exp(t/1000) after an hour."""
    stop = clock(
        lambda t, i, j: exp(t / 1000),
        start_s=3600.0,
        end_s=3601.0,
        threshold=1e-6,
    )
    wait = 1000 * log1p(1e-6 / (1000 * exp(3.6)))
    assert stop == Stop(3600.0 + wait, 0.0, (0, 1))


def test_observations():
    """An idle interval preserves the residual and the absolute time."""
    first = clock(lambda t, i, j: 1.0, end_s=0.5)
    assert first.pair is None
    assert first.remaining == pytest.approx(1.5, abs=1e-12)
    idle = clock(
        lambda t, i, j: 0.0,
        start_s=first.time_s,
        end_s=2.0,
        threshold=first.remaining,
    )
    assert idle == Stop(2.0, first.remaining)
    event = clock(
        lambda t, i, j: 2 * t, start_s=idle.time_s, threshold=idle.remaining
    )
    assert event.time_s == pytest.approx(5.5**0.5, abs=1e-12)
    assert event.pair == (0, 1)


def test_closed_endpoint():
    """Consume a boundary event once, keeping a later threshold unspent."""

    def unit_rate(t, i, j):
        return 1.0

    before = clock(unit_rate, end_s=2.0 - 1e-9)
    assert before.pair is None
    assert before.remaining == pytest.approx(1e-9, abs=1e-15)
    assert clock(unit_rate, end_s=2.0) == Stop(2.0, 0.0, (0, 1))
    assert clock(unit_rate, start_s=2.0, end_s=2.0) == Stop(2.0, 2.0)
    after = clock(unit_rate, start_s=2.0)
    assert after.pair is None
    assert after.remaining == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("ticket, pair", [(0.25, (0, 1)), (0.75, (1, 2))])
def test_instantaneous_choice(ticket, pair):
    """At 0.5 s the first and last pairs tie. At 0 and 1 s only one wins."""

    def kernel(t, i, j):
        return {(0, 1): 1 - t, (0, 2): 0, (1, 2): t}[i, j]

    stop = clock(kernel, members=3, end_s=1.0, threshold=0.5, uniform=ticket)
    assert stop.time_s == pytest.approx(0.5, abs=1e-12)
    assert stop.pair == pair


def test_zero_rate_at_event():
    """H(1) = 0.5, but no channel has positive rate there."""
    with pytest.raises(RuntimeError, match="zero total rate"):
        clock(lambda t, i, j: 1 - t, end_s=1.0, threshold=0.5)


def test_no_pairs():
    """One individual cannot collide with itself."""
    assert clock(lambda t, i, j: 1.0, members=1) == Stop(3.0, 2.0)


@pytest.mark.parametrize("value", [-1.0, inf, nan])
def test_invalid_pair_rate(value):
    """A positive first pair cannot mask a bad rate on a later channel."""
    with pytest.raises(ValueError, match="pair rate"):
        clock(lambda t, i, j: 2.0 if i == 0 else value, members=3)


@pytest.mark.parametrize(
    "options",
    [
        {"threshold": 0.0},
        {"threshold": nan},
        {"volume_m3": inf},
        {"uniform": 1.0},
        {"start_s": 4.0},
    ],
)
def test_invalid_clock(options):
    """Reject invalid inputs even with no eligible pair."""
    with pytest.raises(ValueError):
        clock(lambda t, i, j: 0, members=1, **options)


def test_lost_pair_rate():
    """A small positive pair must not silently disappear from the CDF."""
    with pytest.raises(ValueError, match="pair rate"):
        clock(lambda t, i, j: 1.0 if i == 0 else 1e-20, members=3)


def test_inaccurate_crossing(monkeypatch):
    """A solver success flag cannot excuse a large hazard residual."""
    bad_root = SimpleNamespace(
        success=True, status=1, t=[0.0, 1.0], y=[[0.0, 1.0]]
    )
    monkeypatch.setattr("event_clock.solve_ivp", lambda *a, **kw: bad_root)
    with pytest.raises(RuntimeError, match="Unresolved hazard"):
        clock(lambda t, i, j: 1.0)


def test_failed_integration(monkeypatch):
    """A solver failure must never become an observation."""
    failure = SimpleNamespace(success=False, message="step failed")
    monkeypatch.setattr("event_clock.solve_ivp", lambda *a, **kw: failure)
    with pytest.raises(RuntimeError, match="step failed"):
        clock(lambda t, i, j: 1.0)
