"""Analytic clocks, separate CPU flights and fault controls for cuda_clock."""

import os
from decimal import Decimal, localcontext
from itertools import combinations
from math import expm1, hypot, pi
from pathlib import Path

import coupled
import numpy as np
import pytest
from event_clock import advance
from growth import Chamber, wet_flux
from numpy.testing import assert_allclose, assert_array_equal

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import cuda_clock as clock  # noqa: E402
from cuda_growth import grow  # noqa: E402

V = 4e-16
TAGS = ((1, 0), (1, 0), (0, 1), (0, 1))
CORES = 4 * pi * 1e-24 / 3 * np.array([1400, 1800]) * TAGS
FILM = np.full(4, 1e-21)
GAS = np.array([1e-6, 4e-7])
TICKETS = [(2.6, 0.174), (4.7, 0.175), (10.0, 0.5)]
PAIRS = list(combinations(range(4), 2))


@pytest.fixture(
    scope="module",
    params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)],
)
def device(request):
    """Exercise explicit Warp CPU and CUDA without fallback."""
    target = request.param
    if target == "cuda:0" and not wp.is_cuda_available():
        if os.environ.get("G5_REQUIRE_CUDA") == "1":
            pytest.fail("Required cuda:0 unavailable")
        pytest.skip("CUDA unavailable")
    print(target, wp.get_device(target).name)
    return target


def _run(device, tickets, end=1.0, *, kernel="constant", law="zero", **kwargs):
    batch = [np.repeat([x], len(tickets), axis=0) for x in (CORES, FILM, GAS)]
    return clock.flight(
        *batch, end, tickets, kernel=kernel, law=law, device=device, **kwargs
    )


def test_boundary_and_carry(device):
    """Equality consumes the event and the exact CDF boundary moves right."""
    later = 1 + 1e-12
    stop = _run(
        device, [(1, 0), (1, 0.5), (later, 0.8), (1, np.nextafter(1.0, 0.0))]
    )
    assert stop.pair == ((0, 2), (1, 3), None, (1, 3))
    assert_array_equal(stop.time_s, 1.0)
    assert stop.carry[:2] == (None, None)
    pending = stop.carry[2]
    remaining, u = pending.remaining, pending.uniform
    assert_allclose(remaining, later - 1, rtol=2e-13, atol=2e-15)
    assert u == 0.8
    idle = _run(device, [pending], 2.0, start_s=1.0, kernel="zero")
    assert idle.carry == (pending,)
    resumed = _run(device, idle.carry, 3.0, start_s=2.0)
    assert resumed.pair == ((1, 3),)
    assert_allclose(resumed.time_s - 2.0, remaining, rtol=2e-13, atol=2e-15)
    assert_array_equal(resumed.growth.state[0], np.r_[FILM, GAS, 0, 0])


def test_linear_and_shares(device):
    """Check H=t+t², absolute-time restart and instantaneous changing shares."""
    result = _run(device, [(2, 0.3)], 2.0, kernel="linear")
    expected = advance(
        lambda t, i, j: (1 + 2 * t) * V if (i, j) == (0, 1) else 0,
        members=4,
        volume_m3=V,
        start_s=0,
        end_s=2,
        threshold=2,
        uniform=0.3,
    )
    assert_allclose(result.time_s, [1.0], rtol=2e-13, atol=2e-15)
    assert_allclose(result.time_s, expected.time_s, rtol=2e-13, atol=2e-15)
    assert result.pair == (expected.pair,)
    first = _run(device, [(2, 0.3)], 0.5, kernel="linear")
    assert_allclose(first.carry[0].remaining, 1.25, rtol=2e-13, atol=2e-15)
    second = _run(device, first.carry, start_s=0.5, kernel="linear")
    assert second.time_s[0] == 1 and second.pair == result.pair
    # At t=.75 the first pair's share is .25, versus .625 integrated.
    shares = _run(device, [(0.75, 0.3), (0.75, 0.2)], kernel="shares")
    assert shares.pair == ((2, 3), (0, 1))
    assert_allclose(shares.time_s, 0.75, rtol=2e-13, atol=2e-15)


def test_refine_clock(device):
    """A curved manufactured rate isolates the independent clock tolerance."""
    errors, trials = [], []
    for tol in (1e-8, 1e-9):
        result = _run(
            device, [(expm1(0.8), 0.1)], kernel="curved", clock_rtol=tol
        )
        assert result.pair == ((0, 1),)
        errors.append(abs(result.time_s[0] - 0.8))
        trials.append(result.clock_trials[0])
    print("exp(t) errors and trials", errors, trials)
    assert errors[1] < errors[0] <= 2e-8
    assert trials[1] > trials[0]


def test_dry(device, monkeypatch):
    """Each pair contributes the same dry rate, including all six channels."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "sd-g2"))
    import finite_box

    ticket = [(1.0, (k + 0.5) / 6) for k in range(6)]
    result = clock.flight(
        np.tile(CORES[0], (6, 4, 1)),
        np.full((6, 4), -0.0),
        np.tile([GAS[0], 0.0], (6, 1)),
        0.24,
        ticket,
        device=device,
    )
    assert result.pair == tuple(PAIRS)
    assert_allclose(
        result.time_s, V / (6 * finite_box.kernel(1, 1)), rtol=2e-12, atol=0
    )
    assert_array_equal(result.growth.state[:, :4], 0)
    assert_array_equal(result.growth.state[:, 5:], 0)


def test_accepted_growth(device):
    """Gross release after a stop cannot leak into an early event."""
    result = _run(device, [(0.25, 0.5), (2, 0.5)], law="reversal")
    assert result.pair == ((1, 3), None)
    assert_allclose(result.time_s, [0.25, 1], rtol=2e-13, atol=2e-15)
    assert_allclose(
        result.growth.state[:, 6:] / 1e-22,
        [[0.1875, 0.125], [0.25, 0.75]],
        rtol=0,
        atol=2e-7,
    )
    for i, t in enumerate(result.time_s):
        only = grow([CORES], [FILM], [GAS], t, law="reversal", device=device)
        assert_array_equal(only.state[0], result.growth.state[i])
        assert_array_equal(only.rounding_kg[0], result.growth.rounding_kg[i])


def _cdf(film, *, stale=False):
    terms = []
    for core, mass, old in zip(CORES, film, FILM, strict=True):
        r, d, g, v = coupled._transport(np.r_[core, mass])
        if stale:
            v = coupled._transport(np.r_[core, old])[-1]
        terms.append((r, d, g, v))
    rates = []
    for i, j in PAIRS:
        r, d, g, v = terms[i]
        s, e, h, u = terms[j]
        continuum = 4 * pi * (d + e) * (r + s + hypot(g, h))
        ballistic = pi * (r + s) ** 2 * hypot(v, u)
        rates.append(1 / (1 / continuum + 1 / ballistic))
    cumulative = np.cumsum(rates)
    return cumulative / cumulative[-1]


@pytest.fixture(scope="module")
def oracle():
    """Use the independent SciPy race without performing any jumps."""
    box = Chamber(CORES, V, 1)
    start = coupled.Frame(0.0, TAGS, FILM, GAS, 0.0, 0.0)
    cases = [
        coupled._flight(
            box, start, 0.24, ticket, wet_flux, coupled.brownian, 1e-11, 1e-13
        )
        for ticket in TICKETS
    ]
    full = TICKETS[-1][0] - cases[-1][-1][0]
    for (threshold, u), (_, y, _, pair, _) in zip(TICKETS, cases, strict=True):
        assert abs(threshold - full) > 0.1
        if pair:
            cdf = _cdf(y[:4])
            assert np.min(abs(cdf - u)) > 1e-4
            assert PAIRS[np.searchsorted(cdf, u, side="right")] == pair
    assert _cdf(FILM)[0] < 0.174 < _cdf(cases[0][1][:4])[0]
    film = cases[1][1][:4]
    assert _cdf(film)[0] < 0.175 < _cdf(film, stale=True)[0]
    return cases


def _metrics(y):
    gain = (y[:4] - FILM).sum()
    loss = V * (GAS[1] - y[5])
    return np.r_[y[:4], V * y[5], gain, loss, y[6:]]


def _split(device):
    first = _run(device, TICKETS[1:], 0.12, law="wet", kernel="brownian")
    assert first.pair == (None, None)
    y = first.growth.state
    second = clock.flight(
        [CORES] * 2,
        y[:, :4],
        y[:, 4:6],
        0.24,
        first.carry,
        start_s=0.12,
        device=device,
    )
    second.growth.state[:, 6:] += y[:, 6:]
    return second


def test_wet(device, oracle):
    """Separate tolerance changes must preserve robust first-flight decisions."""
    schedules = [(1e-8, 1e-8), (1e-9, 1e-8), (1e-8, 1e-9)]
    runs = [
        _run(
            device,
            TICKETS,
            0.24,
            law="wet",
            kernel="brownian",
            growth_rtol=gr,
            clock_rtol=cr,
        )
        for gr, cr in schedules
    ]
    split = _split(device)
    for i, (time, y, _, pair, carry) in enumerate(oracle):
        scale = y[6:].sum()
        measured, clock_values = [], []
        for run in runs + ([split] if i else []):
            k = i - 1 if run is split else i
            assert run.pair[k] == pair
            if pair:
                assert run.carry[k] is None
                clock_values.append(run.time_s[k])
            else:
                assert run.time_s[k] == time
                assert run.carry[k].uniform == carry[1]
                clock_values.append(run.carry[k].remaining)
            state = run.growth.state[k]
            assert state[4] == GAS[0]
            measured.append(_metrics(state))
            assert_allclose(
                measured[-1], _metrics(y), rtol=0, atol=2e-6 * scale
            )
        expected = time if pair else carry[0]
        assert_allclose(clock_values, expected, rtol=2e-7, atol=0)
        assert np.ptp(clock_values) <= 2e-7 * expected
        assert np.max(np.ptp(measured, axis=0)) <= 2e-6 * scale
        print(
            "wet",
            TICKETS[i],
            pair,
            clock_values,
            "max error / gross",
            np.max(abs(measured - _metrics(y)), axis=1) / scale,
        )
        only = grow([CORES], [FILM], [GAS], runs[0].time_s[i], device=device)
        assert_array_equal(runs[0].growth.state[i], only.state[0])
    print("work", runs[0])


def test_batch(device):
    """Exercise the final lane and reject cross-box state or ticket reuse."""
    n = 33
    cores = np.repeat([CORES], n, axis=0)
    cores[1::2] = CORES[::-1]
    film = np.repeat([FILM], n, axis=0)
    gas = GAS * np.linspace(0.8, 1.2, n)[:, None]
    tickets = np.array([(0.005 * (k + 1), k / n) for k in range(n)])
    batch = (cores, film, gas, tickets)
    originals = [x.copy() for x in batch]
    result = clock.flight(cores, film, gas, 0.01, tickets, device=device)
    for i in (0, 1, 31, 32):
        single = clock.flight(
            cores[[i]], film[[i]], gas[[i]], 0.01, tickets[[i]], device=device
        )
        assert result.pair[i] == single.pair[0]
        assert result.time_s[i] == single.time_s[0]
        assert_array_equal(result.growth.state[i], single.growth.state[0])
    assert len(np.unique(result.time_s)) == n
    for x, original in zip(batch, originals, strict=True):
        assert_array_equal(x, original)


def test_rounded_endpoint(device):
    """The trajectory must integrate the full rounded remainder once."""
    stop = _run(device, [(3e-6, 0.8)], 3e-6, max_attempts=2)
    assert stop.pair == ((1, 3),)
    assert stop.time_s[0] == 3e-6
    assert stop.provisional_attempts[0] == stop.growth.accepted[0] == 2


def test_failures(device):
    """One refused box or unresolved clock must invalidate the batch."""
    tickets = [(2.0, 0.5), (0.245, 0.5)]
    for options, reason in [
        ({"max_attempts": 1}, "step limit"),
        ({"max_clock": 1}, "clock limit"),
        ({"max_root": 1}, "Box 1: unresolved crossing"),
        ({"law": "lost_debit"}, "budget"),
        ({"kernel": "shares", "end": 2.0}, "invalid rate"),
        ({"kernel": "curved", "start_s": 900.0, "end": 901.0}, "invalid rate"),
    ]:
        with pytest.raises(ArithmeticError, match=reason):
            _run(device, tickets, **options)
    with pytest.raises(ArithmeticError, match="invalid rate or hazard"):
        _run(device, [(1e30, 0.1)])
    with pytest.raises(ArithmeticError, match="selection"):
        _run(device, [(0.5, 0.5)], kernel="falling")
    with pytest.raises(ArithmeticError, match="progress"):
        _run(device, [(1e-14, 0.1)], end=1001.0, start_s=1000.0)
    with pytest.raises(ArithmeticError, match="budget"):
        _run(device, [(1e-21, 0.5)], end=2e-21, law="sink")
    # The second film goes negative after the early event in box 1.
    film = np.array([FILM, FILM])
    film[1, 1] = 1e-23
    with pytest.raises(ArithmeticError, match="Box 1: invalid trial"):
        clock.flight(
            [CORES] * 2,
            film,
            [GAS] * 2,
            1.0,
            [(0.01, 0.5)] * 2,
            law="reversal",
            kernel="constant",
            device=device,
        )


@wp.kernel(enable_backward=False)
def _probe(rates: wp.array(dtype=clock._Rates), result: wp.array(dtype=int)):
    p = wp.tid()
    result[p] = clock._select(rates[p], wp.float64(0), wp.float64(0))


def test_bad_channel(device):
    """A valid first channel cannot hide any invalid or lost later rate."""
    data = np.zeros((4, 6))
    data[:, 0] = 1
    data[:, 5] = [-1, np.nan, np.inf, 1e-20]
    rates = wp.array(data, dtype=clock._Rates, device=device)
    output = wp.zeros(4, dtype=int, device=device)
    wp.launch(_probe, 4, [rates], [output], device=device)
    wp.synchronize_device(device)
    assert_array_equal(output.numpy(), -1)


@pytest.mark.parametrize("stage", ["_record", "_race", "_finish", "_choose"])
@pytest.mark.parametrize("truncate", [True, False])
def test_missing_stage(device, monkeypatch, stage, truncate):
    """A silent no-op or partial launch leaves a distinct failure marker."""
    launch = wp.launch

    def faulty(kernel, dim, *args, **kwargs):
        if kernel is getattr(clock, stage):
            if not truncate:
                return None
            dim = 1
        return launch(kernel, dim, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", faulty)
    with pytest.raises(ArithmeticError, match=f"Box {int(truncate)}: missing"):
        _run(device, [(0.25, 0.1), (0.25, 0.2)])


def test_inputs(monkeypatch):
    """Reject invalid controls, tickets and unsupported chambers prelaunch."""
    monkeypatch.setattr(wp, "launch", lambda *a, **kw: pytest.fail("launched"))
    for ticket in [
        (0, 0),
        (-1, 0),
        (np.inf, 0.5),
        (np.nan, 0),
        (1, 1),
        (1, -0.1),
        (1, np.nan),
        (True, 0.5),
        (1, np.bool_(False)),
        (1,),
    ]:
        with pytest.raises(ValueError):
            _run("cpu", [ticket])
    for options in [
        {"clock_rtol": 0},
        {"growth_rtol": np.inf},
        {"max_root": True},
        {"max_clock": 65537},
        {"max_attempts": 0},
        {"end": 0},
        {"start_s": np.nan},
        {"kernel": "unknown"},
    ]:
        with pytest.raises(ValueError):
            _run("cpu", [(1.0, 0.5)], **options)
    with pytest.raises(ValueError):
        _run("cpu", [(1.0, 0.5)] * 34)
    with pytest.raises(ValueError):
        clock.flight([CORES[:3]], [FILM[:3]], [GAS], 1.0, [(1, 0.1)])


@pytest.mark.parametrize(
    "threshold",
    [
        0.52428700000000006,
        1e-21,
        1e-20,
        5e-7 * (1 + 1e-14),
        0.001535 * (1 + 1e-15),
    ],
)
def test_short_root(device, threshold):
    """A unit hazard leaves a representable arrival even near a panel split."""
    result = _run(device, [(threshold, 0.8)])
    assert result.pair == ((1, 3),)
    assert result.carry == (None,)
    assert_allclose(result.time_s[0], threshold, rtol=2e-13, atol=0)


def test_observation_tie_window(device):
    """A unit hazard straddles the tie window on both sides."""
    targets = [1 - 2e-13, 1 - 5e-14, 1 + 5e-14, 1 + 2e-13]
    result = _run(device, [(t, 0.8) for t in targets])
    assert result.pair == ((1, 3), (1, 3), (1, 3), None)
    assert_allclose(result.time_s, [targets[0], 1, 1, 1], rtol=0, atol=2e-15)
    assert result.carry[:3] == (None,) * 3
    assert result.carry[3].uniform == 0.8
    assert_allclose(
        result.carry[3].remaining, targets[3] - 1, rtol=0, atol=2e-15
    )


@pytest.mark.parametrize("cr", [1e-8, 1e-9])
def test_curved_observation(device, cr):
    """The exact arrival belongs to this flight. A later draw must wait."""
    h = expm1(1.0)
    later = h + 1e-12
    result = _run(
        device, [(h, 0.2), (later, 0.2)], kernel="curved", clock_rtol=cr
    )
    assert result.pair == ((0, 1), None)
    assert_array_equal(result.time_s, [1.0, 1.0])
    assert result.carry[0] is None
    assert result.carry[1].uniform == 0.2
    assert_allclose(result.carry[1].remaining, later - h, rtol=0, atol=5e-14)
    print("observation", cr, result.carry[1], result.clock_trials)


@pytest.mark.parametrize("gr,cr", [(1e-8, 1e-8), (1e-9, 1e-8), (1e-8, 1e-9)])
@pytest.mark.parametrize("threshold", [7.246178856, 7.246178854])
def test_wet_observation_ambiguity(device, gr, cr, threshold):
    """Reject an unresolved wet crossing before consuming a supplied ticket."""
    ticket = (threshold, 0.2)
    with pytest.raises(ArithmeticError, match="unresolved crossing"):
        _run(
            device,
            [ticket],
            0.24,
            kernel="brownian",
            law="wet",
            growth_rtol=gr,
            clock_rtol=cr,
        )


def test_linear_panel_edge(device):
    """The true offset rounds back to a positive internal edge."""
    z = 0.79916385836900006
    stop = _run(device, [(z, 0.5)], end=2.0, kernel="linear")
    expected = 2 * z / (1 + np.sqrt(1 + 4 * z))
    assert stop.pair == ((0, 1),)
    t = stop.time_s[0]
    assert abs(t - expected) <= 2e-15
    assert abs(t + t * t - z) <= 1e-13 * z


@pytest.fixture(scope="module")
def edge_oracle():
    """Solve two boundary-sensitive tickets independently of the GPU mesh."""
    box = Chamber(CORES, V, 1)
    start = coupled.Frame(0.0, TAGS, FILM, GAS, 0.0, 0.0)
    tickets = [(2.9801168785702723, 0.5), (1.133352217367917e-05, 0.5)]
    expected = [
        coupled._flight(
            box, start, 0.24, ticket, wet_flux, coupled.brownian, 1e-11, 1e-13
        )
        for ticket in tickets
    ]
    return tickets, expected


def test_wet_panel_edges(device, edge_oracle):
    """Check real first arrivals near an accepted step and a half step."""
    tickets, expected = edge_oracle
    result = _run(device, tickets, 0.24, kernel="brownian", law="wet")
    assert result.pair == tuple(row[3] for row in expected) == ((0, 3), (0, 3))
    times = [row[0] for row in expected]
    assert_allclose(result.time_s, times, rtol=2e-7, atol=0)
    print("panel edges", times, result.time_s.tolist(), result.root_iterations)


def test_refined_boundary(device):
    """Check the earlier side, a carry restart and shared work exhaustion."""
    h = expm1(1.0)
    stop = _run(device, [(h - 1e-12, 0.2), (h + 1e-12, 0.2)], kernel="curved")
    assert stop.pair == ((0, 1), None)
    assert_allclose(stop.time_s[0], np.log1p(h - 1e-12), atol=5e-14, rtol=0)
    resumed = _run(
        device, [stop.carry[1]], end=1.1, start_s=1.0, kernel="curved"
    )
    assert resumed.pair == ((0, 1),)
    assert_allclose(resumed.time_s[0], np.log1p(h + 1e-12), atol=5e-14, rtol=0)
    with pytest.raises(ArithmeticError, match="clock limit"):
        _run(
            device,
            [(h + 1e-12, 0.2)],
            kernel="curved",
            max_clock=int(stop.clock_trials[1]) - 1,
        )
    print(
        "curved boundary", stop.time_s.tolist(), stop.carry, stop.clock_trials
    )


def test_tiny_variable_wait(device):
    """A seed rounded by one ulp still needs a bounded bracket."""
    targets = [1e-21, 1e-30, 1.9e-59, 1e-60, 1e-100, 1e-150]
    stop = _run(device, [(z, 0.3) for z in targets], kernel="linear")
    assert stop.pair == ((0, 1),) * len(targets)
    assert_allclose(stop.time_s, targets, rtol=2e-13, atol=0)
    # Use a non-unit speed as well, without advancing wet reservoirs.
    wet = _run(device, [(z, 0.5) for z in targets], kernel="brownian")
    masses = np.column_stack((CORES, FILM))
    total = sum(coupled.brownian(0, masses[i], masses[j]) for i, j in PAIRS) / V
    assert_allclose(wet.time_s, np.array(targets) / total, rtol=2e-13, atol=0)


def test_uncertainty_guards(device):
    """Neither an ambiguous endpoint nor a loose solve can spend a ticket."""
    # An uncertainty interval overlapping either tie edge is indeterminate.
    for z in (1 - 1e-13, 1 + 1e-13):
        with pytest.raises(ArithmeticError, match="unresolved crossing"):
            _run(device, [(z, 0.2)])
    # At loose tolerance the two Simpson estimates cannot certify equality.
    with pytest.raises(ArithmeticError, match="unresolved crossing"):
        _run(device, [(expm1(1.0), 0.2)], kernel="curved", clock_rtol=1e-3)
    # A short final panel cannot hide bias accumulated before it.
    end = 0.524287 + 1e-12
    result = _run(device, [(expm1(end) + 1e-12, 0.2)], end=end, kernel="curved")
    assert result.pair == (None,)
    assert_allclose(result.carry[0].remaining, 1e-12, rtol=0, atol=5e-14)
    assert result.carry[0].uniform == 0.2


def test_falling_rate(device):
    """Resolve a low positive selection rate and a nearby non-event."""
    early, late = 0.5 - 1e-9, 0.5 + 1e-9
    result = _run(device, [(early, 0.3), (late, 0.4)], kernel="falling")
    assert result.pair == ((0, 1), None)
    t = result.time_s[0]
    assert 0 < 1 - t < 1e-4
    assert abs(t - t * t / 2 - early) <= 1e-13 * early
    assert_allclose(result.carry[1].remaining, late - 0.5, rtol=0, atol=2e-15)


@pytest.mark.parametrize(
    "cr,extra,end", [(1e-8, 1e-7, 1.000000036), (1e-9, 1e-8, 1.0000000036)]
)
def test_curved_split(device, cr, extra, end):
    """A coarse residual cannot turn the next observation into an event."""
    z = expm1(1.0) + extra
    first = _run(device, [(z, 0.2)], kernel="curved", clock_rtol=cr)
    split = _run(
        device, first.carry, end, start_s=1.0, kernel="curved", clock_rtol=cr
    )
    direct = _run(device, [(z, 0.2)], end, kernel="curved", clock_rtol=cr)
    assert split.pair == direct.pair == (None,)
    for stop in (split, direct):
        carry = stop.carry[0]
        assert carry.uniform == 0.2
        assert abs(carry.remaining - (z - expm1(end))) < 5e-14
    print("split", cr, split.carry, direct.carry)


@pytest.mark.parametrize(
    "z,split,end",
    [
        (3.6242897688442595, 0.12, 0.12000003309188516),
        (7.246178856, 0.23999, 0.24),
        (7.246178854, 0.23999, 0.24),
    ],
)
def test_wet_split_ambiguity(device, z, split, end):
    """A small final interval inherits the earlier wet uncertainty."""
    first = _run(device, [(z, 0.4)], split, kernel="brownian", law="wet")
    y = first.growth.state
    with pytest.raises(ArithmeticError, match="unresolved crossing"):
        clock.flight(
            [CORES],
            y[:, :4],
            y[:, 4:6],
            end,
            first.carry,
            start_s=split,
            device=device,
        )


@pytest.mark.parametrize("gr,cr", [(1e-8, 1e-8), (1e-9, 1e-8), (1e-8, 1e-9)])
def test_wet_cdf_ambiguity(device, gr, cr):
    """The first two CDF bins exchange this ticket under refinement."""
    with pytest.raises(ArithmeticError, match="unresolved selection"):
        _run(
            device,
            [(2.6, 0.17418794677160773)],
            0.24,
            law="wet",
            kernel="brownian",
            growth_rtol=gr,
            clock_rtol=cr,
        )


def test_adjacent_shares(device):
    """An absolute-time sum can hide the bit deciding the CDF boundary."""
    z = [0.25, np.nextafter(0.25, 0), np.nextafter(0.25, 1)]
    result = _run(device, [(t, 0.25) for t in z], start_s=0.5, kernel="shares")
    assert_array_equal(result.time_s, 0.75)
    assert result.pair == ((2, 3), (0, 1), (2, 3))
    start = np.nextafter(1.0, 0.0)
    stop = _run(
        device, [(0.75 * (1 - start), 0.0)], start_s=start, kernel="shares"
    )
    assert stop.time_s[0] == 1.0
    assert stop.pair == ((0, 1),)


def test_falling_time(device):
    """Small hazard error alone cannot establish low-rate timing accuracy."""
    z = 0.5 - np.array([1e-8, 1e-9, 1e-10, 1e-12, 1e-13])
    result = _run(device, [(t, 0.3) for t in z], kernel="falling")
    expected = 1 - np.sqrt(1 - 2 * z)
    print("falling time errors", result.time_s - expected)
    assert_allclose(result.time_s, expected, rtol=2e-13, atol=2e-15)


@pytest.mark.parametrize("tail", [1e-12, 1e-14, 1e-15])
def test_post_crossing_tail(device, tail):
    """A sub-ulp positive tail cannot veto a clear interior arrival."""
    start = 1 - (0.524287 + tail)
    stop = _run(device, [(0.05, 0.5)], start_s=start, kernel="falling")
    assert stop.pair == ((0, 1),)
    assert_allclose(
        stop.time_s, 1 - np.sqrt((1 - start) ** 2 - 0.1), rtol=2e-13, atol=2e-15
    )


@pytest.mark.parametrize("end", [0.24, 1.0])
def test_growth_mesh_tie(device, end):
    """A unit clock must retain its tie window on a long RK23 mesh."""
    for diff in (0.95e-13, -1.05e-13):
        with pytest.raises(ArithmeticError, match="unresolved crossing"):
            _run(
                device,
                [(end * (1 + diff), 0.5)],
                end,
                law="wet",
                growth_rtol=1e-9,
            )
    z = end * (1 + np.array([0.5e-13, -2e-13, 2e-13]))
    stop = _run(device, [(t, 0.5) for t in z], end, law="wet", growth_rtol=1e-9)
    assert stop.pair == ((1, 3), (1, 3), None)
    assert_array_equal(stop.time_s[[0, 2]], end)
    assert stop.time_s[1] < end
    assert abs(stop.time_s[1] - z[1]) <= 2e-15
    assert abs(stop.carry[2].remaining - (z[2] - end)) <= 2e-15


def test_wet_boundary_oracles():
    """Independently locate the two wet witnesses under tight SciPy solves."""
    box = Chamber(CORES, V, 1)
    initial = coupled.Frame(0.0, TAGS, FILM, GAS, 0.0, 0.0)

    def solve(end, ticket):
        return coupled._flight(
            box, initial, end, ticket, wet_flux, coupled.brownian, 1e-12, 1e-13
        )

    *_, pair, carry = solve(0.12000003309188516, (3.6242897688442595, 0.4))
    assert pair is None and 0 < carry[0] < 2e-9
    u = 0.17418794677160773
    time, y, _, pair, _ = solve(0.24, (2.6, u))
    delta = u - _cdf(y[:4])[0]
    assert pair == (0, 2) and 0 < delta < 1e-10
    print("SciPy wet boundary", carry, time, pair, delta)


def test_carry_handoff(device):
    """Keep per-box uncertainty across reordering, idle time and fresh tickets."""
    first = _run(device, [(1.75, 0.7), (2.5, 0.2)], 0.5)
    idle = _run(device, first.carry[::-1], 1.0, start_s=0.5, kernel="zero")
    assert idle.carry == first.carry[::-1]
    next_stop = _run(device, [*idle.carry, (0.25, 0.1)], 1.5, start_s=1.0)
    assert next_stop.pair == (None, None, (0, 2))
    for old, new in zip(idle.carry, next_stop.carry[:2], strict=True):
        assert new.uniform == old.uniform
        assert new.remaining == old.remaining - 0.5
        assert new.uncertainty > old.uncertainty > 0
    finish = _run(device, next_stop.carry[:2], 3.5, start_s=1.5)
    assert finish.pair == ((0, 2), (1, 3))
    assert_allclose(finish.time_s, [3.0, 2.25], atol=2e-15, rtol=0)
    # A fresh pair is exact. The same center with an inherited interval
    # spanning either side of this observation cannot resolve the decision.
    for z in (0.5 - 1e-7, 0.5 + 1e-7):
        direct = _run(device, [(z, 0.5)], 0.5)
        assert (direct.pair[0] is None) == (z > 0.5)
        uncertain = clock.Carry(z, 0.5, 2e-7, 0.0)
        with pytest.raises(ArithmeticError, match="Box 1: unresolved crossing"):
            _run(device, [(0.3, 0.2), uncertain], 0.5)


def test_idle_growth_uncertainty(device):
    """Even a zero-rate interval can change the wet state for a later clock."""
    first = _run(device, [(1.5, 0.5)], 0.03, kernel="zero", law="wet")
    y = first.growth.state
    pending = first.carry[0]
    assert pending.remaining == 1.5 and pending.uniform == 0.5
    assert pending.uncertainty == 0 and pending.growth_allowance == 8e-8
    second = clock.flight(
        [CORES],
        y[:, :4],
        y[:, 4:6],
        0.04,
        first.carry,
        start_s=0.03,
        law="wet",
        device=device,
    )
    later = second.carry[0]
    assert later.growth_allowance == 2 * pending.growth_allowance
    assert later.uncertainty >= later.growth_allowance * (1.5 - later.remaining)
    idle = _run(device, second.carry, 0.05, start_s=0.04, kernel="zero")
    assert idle.carry == second.carry


def test_reject_invalid_carry():
    """A malformed carry must never be downgraded to an exact fresh draw."""
    for error, growth in [
        (-1.0, 0.0),
        (1.0, 0.0),
        (np.nan, 0.0),
        (0.0, np.inf),
        (0.0, -1.0),
    ]:
        with pytest.raises(ValueError):
            _run("cpu", [clock.Carry(1.0, 0.2, error, growth)])
    with pytest.raises(ValueError):
        _run("cpu", [(1.0, 0.2, 0.1, 0.1)])
    with pytest.raises(ValueError):
        _run("cpu", [None])


def test_zero_share_at_observation(device):
    """Use the exact observation endpoint even when duration rounded down."""
    result = _run(device, [(0.7, 0.0)], start_s=0.3, kernel="shares")
    assert result.pair == ((2, 3),)


@pytest.fixture(scope="module")
def restart_oracle():
    """Locate early wet arrivals independently of either observation mesh."""
    box = Chamber(CORES, V, 1)
    initial = coupled.Frame(0.0, TAGS, FILM, GAS, 0.0, 0.0)
    thresholds = [3.624314] + [
        3.6242887688225398 + extra for extra in (2.5e-5, 2.073e-4, 6.626e-3)
    ]
    tickets = [(z, 0.2) for z in thresholds]
    expected = [
        coupled._flight(
            box, initial, 0.24, ticket, wet_flux, coupled.brownian, 1e-11, 1e-13
        )
        for ticket in tickets
    ]
    return (
        tickets,
        [row[0] for row in expected],
        tuple(row[3] for row in expected),
    )


def test_restart_tail(device, restart_oracle):
    """A long speculative tail cannot erase an early wet crossing."""
    tickets, times, pairs = restart_oracle
    fresh = _run(device, tickets, 0.24, kernel="brownian", law="wet")
    first = _run(device, tickets, 0.12, kernel="brownian", law="wet")
    assert first.pair == (None,) * 4
    y = first.growth.state

    def resume(rows, end):
        return clock.flight(
            [CORES] * len(rows),
            y[rows, :4],
            y[rows, 4:6],
            end,
            [first.carry[i] for i in rows],
            start_s=0.12,
            device=device,
        )

    short = [
        resume([i], end)
        for i, end in enumerate((0.120001, 0.120001, 0.120008, 0.12025))
    ]
    long = resume(list(range(4)), 0.24)
    assert fresh.pair == long.pair == pairs == ((0, 2),) * 4
    assert tuple(r.pair[0] for r in short) == pairs
    short_times = [r.time_s[0] for r in short]
    for actual in (short_times, fresh.time_s, long.time_s):
        assert_allclose(actual, times, rtol=2e-7, atol=0)
    assert_allclose(short_times, long.time_s, rtol=2e-13, atol=2e-15)
    print(
        "early wet",
        times,
        fresh.time_s.tolist(),
        short_times,
        long.time_s.tolist(),
    )


def _falling_arrival(start, threshold):
    with localcontext() as context:
        context.prec = 80
        squared = (1 - Decimal(start)) ** 2 - 2 * Decimal(threshold)
        return float(1 - squared.sqrt())


@pytest.mark.parametrize(
    ("start", "end", "threshold", "law"),
    [
        (0.0, 1.0, 8e-7, "zero"),
        (0.3, 1.0, 0.244999999999, "zero"),
        (0.0, 0.99999999, 0.499999999999, "zero"),
        (0.5 + 2**-28, 1.0, 0.125 - 2**-29 - 2**-40, "zero"),
        (0.3, 0.99999999, 0.14914062377550003, "zero"),
        (0.1, 1.0, 0.3344198708155, "zero"),
        (0.0, 1.0, 0.4989981061407019, "wet"),
        (0.999, 1.0, 1e-8, "zero"),
        (0.999, 1.0, 4.95e-7, "zero"),
        (0.4757129999990001, 1.0, 0.13743842918402424, "zero"),
        (0.47571299, 1.0, 0.13743843442637005, "zero"),
        (0.475712, 1.0, 0.137438953471, "zero"),
        (0.47561300000000006, 1.0, 0.13749086288349996, "zero"),
    ],
)
def test_shifted_falling(device, start, end, threshold, law):
    """Use exact binary inputs even when a trapezoid product rounds down."""
    expected = _falling_arrival(start, threshold)
    stop = _run(
        device,
        [(threshold, 0.3)],
        end,
        start_s=start,
        kernel="falling",
        law=law,
    )
    assert stop.pair == ((0, 1),)
    print("shifted falling", start, end, expected, stop.time_s[0] - expected)
    assert_allclose(stop.time_s, expected, rtol=2e-13, atol=2e-15)


@pytest.mark.parametrize(
    ("start", "threshold"),
    [
        (0.47571158579000006, 0.13743917063641825),
        (0.4757127000000001, 0.13743858647059995),
        (0.47571130000000006, 0.13743932047239998),
    ],
)
def test_falling_edge(device, start, threshold):
    """Adjacent binary64 tickets straddle a rounded interior prefix."""
    values = [np.nextafter(threshold, 0), threshold, np.nextafter(threshold, 1)]
    expected = [_falling_arrival(start, float(z)) for z in values]
    result = _run(
        device, [(z, 0.3) for z in values], start_s=start, kernel="falling"
    )
    assert result.pair == ((0, 1),) * 3
    assert np.all(np.diff(result.time_s) > 0)
    assert_allclose(result.time_s, expected, rtol=2e-13, atol=2e-15)
    print("falling edge", start, result.time_s.tolist(), result.root_iterations)


def test_falling_edge_zero_rate(device):
    """A tiny final tail can still tie at the zero-rate observation."""
    with pytest.raises(ArithmeticError, match="selection"):
        _run(
            device,
            [(0.13743848161319994, 0.3)],
            start_s=0.4757129000000001,
            kernel="falling",
        )


def test_split_falling(device):
    """A small inherited area error can dominate low-rate arrival time."""
    first = _run(
        device, [(0.5 - 1e-12, 0.3), (0.4, 0.3)], 0.3, kernel="falling"
    )
    with pytest.raises(ArithmeticError, match="unresolved crossing"):
        _run(device, first.carry[:1], start_s=0.3, kernel="falling")
    stop = _run(device, first.carry[1:], start_s=0.3, kernel="falling")
    assert_allclose(stop.time_s, 1 - np.sqrt(0.2), rtol=2e-13, atol=2e-15)


def test_observation_shares(device):
    """An exact observation uses the supplied time and a strict comparison."""
    for end, pair in [
        (np.nextafter(0.25, 0), (0, 1)),
        (0.25, (2, 3)),
        (np.nextafter(0.25, 1), (2, 3)),
    ]:
        stop = _run(device, [(end, 0.75)], end, kernel="shares")
        assert stop.pair == (pair,)
        assert stop.root_iterations[0] == 0


@pytest.mark.parametrize("end", [0.55, 0.65])
def test_split_observation_shares(device, end):
    """Inherited ambiguity applies equally to observation and interior."""
    first = _run(device, [(0.55, 0.45 - 1e-15)], 0.45, kernel="shares")
    with pytest.raises(ArithmeticError, match="unresolved selection"):
        _run(device, first.carry, end, start_s=0.45, kernel="shares")


def test_split_falling_observation(device):
    """A tie at a small positive rate can still have uncertain timing."""
    first = _run(device, [(0.5, 0.3)], 0.3, kernel="falling")
    with pytest.raises(ArithmeticError, match="unresolved crossing"):
        _run(device, first.carry, 0.99999999, start_s=0.3, kernel="falling")


@pytest.mark.parametrize(
    "threshold", [4.4999499999252315e-12, 6.749924999887847e-12]
)
def test_late_falling_observation(device, threshold):
    """Resolve tiny exposure without losing bits to the absolute clock."""
    start, end = 0.999997, 0.99999999
    with localcontext() as context:
        context.prec = 90
        a, b = Decimal(start), Decimal(end)
        residual = Decimal(threshold) - (b - a) * (1 - (a + b) / 2)
        tie = Decimal(threshold) * Decimal("1e-13")
        result = _run(
            device, [(threshold, 0.3)], end, start_s=start, kernel="falling"
        )
        assert result.time_s[0] == end
        assert result.root_iterations[0] == 0
        if abs(residual) <= tie:
            assert result.pair == ((0, 1),)
            assert result.carry == (None,)
        else:
            assert residual > tie
            assert result.pair == (None,)
            carry = result.carry[0]
            assert carry.uniform == 0.3
            error = abs(Decimal(float(carry.remaining)) - residual)
            assert error <= Decimal(float(carry.uncertainty))
        print("late falling", residual, result.pair, result.carry)


@wp.kernel(enable_backward=False)
def _delay_first_panel(
    history: wp.array2d(dtype=clock._Segment), lost: wp.float64
):
    segment = history[0, 0]
    segment.t += lost / segment.h
    history[0, 0] = segment


@pytest.mark.parametrize("threshold", [0.375, 0.5])
def test_falling_scan_veto(device, monkeypatch, threshold):
    """A perturbed adaptive exposure must veto a tie or a carry."""
    # Moving the first panel later by dt reduces its integral by h * dt.
    # The error exceeds 64 eps but stays inside the observation tie window.
    launch = wp.launch

    def corrupt(kernel, dim, inputs, outputs, **kwargs):
        launch(kernel, dim, inputs, outputs, **kwargs)
        if kernel is clock._record:
            lost = 128 * np.finfo(float).eps * 0.375
            launch(_delay_first_panel, 1, [outputs[0], lost], device=device)

    monkeypatch.setattr(wp, "launch", corrupt)
    with pytest.raises(ArithmeticError, match="unresolved crossing"):
        _run(device, [(threshold, 0.3)], 0.5, kernel="falling")
