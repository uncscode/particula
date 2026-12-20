"""Deterministic chamber checks. See cuda_path.md for the fixed gates."""

import os
from fractions import Fraction
from math import fsum, ulp
from pathlib import Path

import coupled
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pilot import FILM, GAS, TAGS, UNIT, VOLUME

if os.environ.get("G5_REQUIRE_CUDA") == "1":
    import warp as wp
else:
    wp = pytest.importorskip("warp")

import cuda_path as path  # noqa: E402

WET = ((2.6, 0.174), (0.4, 0.8), (0.15, 0.3))
STREAMS = (WET, ((10, 0.174), *WET[1:]), ((0.3, 0.174), *WET[1:]))
TIES = ((0.125, 0.5), (0.125, 0.5), (0.25, 0.5))
GRID = (0.03, 0.06, 0.12, 0.24)


@pytest.fixture(
    scope="module",
    params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)],
)
def device(request):
    """Require the selected runtime and never substitute a device."""
    target = request.param
    if target == "cuda:0" and not wp.is_cuda_available():
        if os.environ.get("G5_REQUIRE_CUDA") == "1":
            pytest.fail("Required cuda:0 unavailable")
        pytest.skip("CUDA unavailable")
    print(target, wp.get_device(target).name)
    return target


def _quantities(frame):
    film = frame.film_kg
    vapor = frame.gas_kg_m3[1]
    assert frame.gas_kg_m3[0] == GAS[0]
    return np.array(
        [
            *film,
            VOLUME * vapor,
            fsum([*film, *(-x for x in FILM)]),
            VOLUME * (GAS[1] - vapor),
            frame.uptake_kg,
            frame.release_kg,
        ]
    )


def _bins(frame):
    mass = np.column_stack((frame.tags * UNIT, frame.film_kg))
    volume = (mass / [1400, 1800, 1200]).sum(axis=1)
    radius = np.cbrt(volume * 3 / (4 * np.pi))
    return np.searchsorted([12e-9, 15e-9, 16e-9], radius)


@pytest.fixture(scope="module", params=[(0.24,), GRID])
def oracle(request):
    """Use tight, independent RK23/RK45 paths only for these fixed tickets."""
    times = request.param
    return times, [
        coupled.simulate(
            TAGS,
            UNIT,
            FILM,
            GAS,
            volume_m3=VOLUME,
            vapor_lane=1,
            times=times,
            draws=row,
            growth_rtol=1e-11,
            clock_rtol=1e-13,
        )
        for row in STREAMS
    ]


def test_wet(device, oracle):
    """Match common prefixes, jumps, bins, exchange and final growth."""
    times, expected = oracle
    paths = path.paths(range(3), times, STREAMS, device=device)
    for actual, frames in zip(paths, expected, strict=True):
        for k, (a, b) in enumerate(zip(actual.frames, frames, strict=True)):
            key = (actual.path_id, k, a.time_s, b.time_s)
            assert a.pair == b.pair and a.tags == b.tags, key
            assert_allclose(a.time_s, b.time_s, rtol=2e-7, atol=0)
            assert_array_equal(_bins(a), _bins(b))
            error = abs(_quantities(a) - _quantities(b)) / (
                b.uptake_kg + b.release_kg
            )
            print("frame", key, a.pair, "max mass error / gross", max(error))
            assert max(error) <= 2e-6, (key, error)
    last, end = paths[0].frames[-2:]
    assert last.pair == (0, 1) and last.tags == end.tags == ((2, 2),)
    assert end.uptake_kg > last.uptake_kg and end.film_kg[0] > last.film_kg[0]
    assert end.gas_kg_m3[1] < last.gas_kg_m3[1]
    assert not paths[0].flights[-1]["clock_work"].any()
    waiting = paths[1].flights
    assert (waiting["ticket"][:, 1] == 0.174).all()
    assert (np.diff(waiting["stop"][:, 1]) < 0).all()
    assert (np.diff(waiting["stop"][:, 2:], axis=0) > 0).all()
    assert_array_equal(waiting["ticket"][1:, 2:], waiting["stop"][:-1, 2:])


def test_zero_kernel(device):
    """Standalone growth and an idle race must give identical reservoirs."""
    (result,) = path.paths([0], [0.24], [WET], kernel="zero", device=device)
    expected = path.growth.grow(
        [TAGS * UNIT], [FILM], [GAS], 0.24, device=device
    )
    (frame,) = result.frames
    assert_array_equal(
        [*frame.film_kg, *frame.gas_kg_m3, frame.uptake_kg, frame.release_kg],
        expected.state[0],
    )
    assert_array_equal(result.flights[0]["stop"][1:3], [2.6, 0])


def test_dry(device, monkeypatch):
    """Check all active pair totals and absolute waits against dry transport."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "sd-g2"))
    from finite_box import kernel

    (result,) = path.paths([0], [0.24], [WET], dry=True, device=device)
    rates = [6 * kernel(1, 1), 2 * kernel(2, 1) + kernel(1, 1), kernel(2, 2)]
    assert [f.pair for f in result.frames] == [(0, 2), (1, 2), (0, 1), None]
    waits = np.diff([0, *(f.time_s for f in result.frames[:-1])])
    assert_allclose(
        waits, VOLUME * np.array(WET)[:, 0] / rates, rtol=2e-12, atol=0
    )
    assert_array_equal(
        result.flights["box"]["rounding"][:, 0],
        np.cumsum(result.flights["allowance"][:, 0]),
    )
    for frame in result.frames:
        assert_array_equal(frame.gas_kg_m3, [1e-6, 0])
        assert (
            not frame.film_kg.any() and frame.uptake_kg == frame.release_kg == 0
        )


def test_ties(device):
    """At each tie record the merger and then its identical observation."""
    times = [0.03125, 0.0625, 0.125, 0.25, 0.5, 0.75]
    (result,) = path.paths(
        [0], times, [TIES], kernel="constant", law="zero", device=device
    )
    first = result.flights[:2]
    assert_allclose(
        first["stop"][:, 1], [0.09375, 0.0625], rtol=2e-13, atol=2e-15
    )
    assert first[1]["ticket"][2] == first[0]["stop"][2] > 0
    assert [f.time_s for f in result.frames if f.pair is None] == times
    for k, pair in enumerate([(1, 3), (1, 2), (0, 1)]):
        event, observed = result.frames[2 + 2 * k : 4 + 2 * k]
        assert event.pair == pair and observed.pair is None
        assert observed.time_s == event.time_s == times[2 + k]
        assert observed.tags == event.tags
        assert_array_equal(observed.film_kg, event.film_kg)
        assert_array_equal(observed.gas_kg_m3, GAS)
        assert observed.uptake_kg == observed.release_kg == 0
    assert result.frames[-1].tags == ((2, 2),)
    assert (
        result.flights[-1]["box"]["rounding"][0]
        == sum(0.5 * ulp(f.film_kg[f.pair[0]]) for f in result.frames if f.pair)
        + result.flights["allowance"][:, 0].sum()
    )


def test_lanes(device):
    """Reorder the partial warp and compare every lane with its own call."""

    def run(ids):
        return path.paths(
            ids,
            [0.24],
            [STREAMS[i % 3] for i in ids],
            gas_kg_m3=[[GAS[0] + i * 1e-9, GAS[1] + i * 1e-10] for i in ids],
            device=device,
        )

    forward = run(range(33))
    reverse = run(range(32, -1, -1))
    for i, entry in enumerate(forward):
        (solo,) = run([i])
        assert entry.path_id == solo.path_id == reverse[32 - i].path_id == i
        assert_array_equal(entry.flights, solo.flights)
        assert_array_equal(entry.flights, reverse[32 - i].flights)


@wp.kernel(enable_backward=False)
def _jump_only(boxes: wp.array(dtype=path._Box), results: wp.array(dtype=int)):
    p = wp.tid()
    box, status = path._merge(boxes[p], 1, p)
    boxes[p] = box
    results[p] = status


def test_jump_alone(device):
    """A standalone jump debits once and never touches gas, U or E."""
    film = np.array([1, 3, 7, 11]) * 1e-21
    rows = path._initial(range(5), False, [film] * 5, None)
    rows["gross"] = [4e-22, 3e-22]
    boxes = wp.array(rows, dtype=path._Box, device=device)
    results = wp.zeros(5, dtype=int, device=device)
    wp.launch(_jump_only, 5, [boxes, results], device=device)
    wp.synchronize_device(device)
    assert_array_equal(results.numpy(), [10, 10, 1, 1, 10])
    updated = boxes.numpy()
    assert_array_equal(updated["gross"], rows["gross"])
    assert_array_equal(updated["inert"], rows["inert"])
    assert_array_equal(updated["y"][:, 4], GAS[1])
    for j in (2, 3):
        assert_array_equal(
            updated[j]["y"][:4], [film[0], film[1] + film[j], film[5 - j], 0]
        )
        assert updated[j]["jumps"] == 1
        assert_array_equal(updated[j]["a"], [1, 1, 0, 0])
        assert_array_equal(updated[j]["b"], [0, 1, 1, 0])


@pytest.mark.parametrize("stage", ["_propose", "_locate", "_accept", "_commit"])
@pytest.mark.parametrize("truncate", [False, True])
def test_missing_stage(device, monkeypatch, stage, truncate):
    """Late missing work fails even for a lane already at its last clock."""
    launch = wp.launch

    def skip(kernel, dim, inputs, **kwargs):
        if kernel is getattr(path, stage) and inputs[0] == 3:
            if not truncate:
                return None
            dim -= 1
        return launch(kernel, dim, inputs, **kwargs)

    monkeypatch.setattr(wp, "launch", skip)
    with pytest.raises(
        ArithmeticError, match=f"Path {int(truncate)}: missing launch"
    ):
        path.paths([0, 1], [0.24], STREAMS[:2], device=device)
    if truncate:
        with pytest.raises(ArithmeticError, match="Path 0: missing launch"):
            path.paths([1, 0], [0.24], STREAMS[1::-1], device=device)


@pytest.mark.parametrize(
    "ticket,times,reason",
    [
        ((3.6242897688442595, 0.4), (0.12, 0.12000003309188516), "crossing"),
        ((2.6, 0.17418794677160773), (0.24,), "selection"),
    ],
)
def test_refusal(device, ticket, times, reason):
    """Preserve a failed lane alongside its successful neighbor."""
    with pytest.raises(
        ArithmeticError, match=f"Path 1: unresolved {reason}"
    ) as caught:
        path.paths(
            [0, 1], times, [STREAMS[1], (ticket, *WET[1:])], device=device
        )
    records = caught.value.records
    assert (records[0]["stage"] == 4).all()
    assert records[1, len(times) - 1]["clock_work"][0] > 0


def test_work_limits(device):
    """Each work cap is a veto even if the root would be early."""
    for key, reason in [
        ("max_attempts", "step limit"),
        ("max_clock", "clock limit"),
        ("max_root", "unresolved crossing"),
    ]:
        with pytest.raises(ArithmeticError, match=reason):
            path.paths([0], [0.24], [WET], device=device, **{key: 1})


def test_invalid_tail(device, monkeypatch):
    """Inject an inadmissible provisional film after an early crossing."""
    monkeypatch.setitem(path.growth._LAWS, "wet", path.growth._LAWS["reversal"])
    with pytest.raises(ArithmeticError, match="invalid trial"):
        path.paths(
            [0],
            [1.0],
            [TIES],
            film_kg=[[1e-21, 1e-23, 1e-21, 1e-21]],
            kernel="constant",
            device=device,
        )


def test_corrupt_journal(device):
    """Reject broken transfer, core, merge, ticket and observation records."""
    (result,) = path.paths([0], [0.24], [WET], device=device)
    initial = path._initial([0], False, None, None)[0]
    for field, value in [
        ("inert", 0),
        ("jumps", 0),
        ("a", [0, 2, 0, 0]),
        ("observed", 1),
        ("gross", [0, 0]),
        ("y", np.zeros(7)),
        ("rounding", [0, 0]),
    ]:
        corrupted = result.flights.copy()
        corrupted[0]["box"][field] = value
        with pytest.raises(
            ArithmeticError, match="merge or transfer|observation"
        ):
            path._audit(
                initial, corrupted, [0.24], WET, (16384, 65536, 96), "wet"
            )
    for field, index, value in [("ticket", 1, 0.9), ("accepted", 4, GAS[1])]:
        corrupted = result.flights.copy()
        corrupted[0][field][index] = value
        with pytest.raises(ArithmeticError, match="ticket|budget"):
            path._audit(
                initial, corrupted, [0.24], WET, (16384, 65536, 96), "wet"
            )


def test_preflight(monkeypatch):
    """Malformed IDs, grids and streams fail before any launch."""
    monkeypatch.setattr(wp, "launch", lambda *a, **kw: pytest.fail("launched"))
    for ids, times, streams in [
        ([0, 0], GRID, STREAMS[:2]),
        (range(34), GRID, [WET] * 34),
        ([0], [0.12, 0.12], [WET]),
        ([0], [np.nan], [WET]),
        ([0], GRID, [WET[:2]]),
        ([0], GRID, [[*WET[:2], (1, 1)]]),
        ([0], GRID, [[(0, 0.5), *WET[1:]]]),
    ]:
        with pytest.raises(ValueError):
            path.paths(ids, times, streams)


_EDGES = (
    ((7.243, 0.5), 0.001650402142330698, 0.24),
    ((2.6, 0.174), 0.0015368750465682979, 0.08616909993404617),
)


def _edge_draws(first, second):
    return (first, (second, 0.5), (10.0, 0.5))


@pytest.fixture(scope="module")
def edge_oracle():
    """Resolve both edges and their neighbors with the independent solver."""
    cases = {}
    for first, second, horizon in _EDGES:
        for shift in (0, 1e-5, -1e-5):
            draws = _edge_draws(first, second + shift)
            frames = coupled.simulate(
                TAGS,
                UNIT,
                FILM,
                GAS,
                volume_m3=VOLUME,
                vapor_lane=1,
                times=[horizon],
                draws=draws,
                growth_rtol=1e-11,
                clock_rtol=1e-13,
            )
            events = [f for f in frames if f.pair]
            print(
                "tight CPU",
                draws,
                horizon,
                [(f.time_s, f.pair) for f in events],
            )
            assert len(events) == 1 + (shift < 0)
            cases[draws] = events
    return cases


@pytest.mark.parametrize("first,second,horizon", _EDGES)
def test_origin_edge(device, edge_oracle, first, second, horizon):
    """An uncertain start cannot silently turn a carry into a second event."""
    draws = _edge_draws(first, second)
    for times, gr, cr in [
        ([horizon], 1e-8, 1e-8),
        ([horizon], 1e-9, 1e-8),
        ([horizon], 1e-8, 1e-9),
        ([horizon / 2, horizon], 1e-8, 1e-8),
        ([horizon - 5e-5, horizon], 1e-8, 1e-8),
    ]:
        with pytest.raises(
            ArithmeticError, match="Path 0: unresolved crossing"
        ) as exc:
            path.paths(
                [0],
                times,
                [draws],
                device=device,
                growth_rtol=gr,
                clock_rtol=cr,
            )
        rows = exc.value.records[0]
        jumps = rows[(rows["stage"] == 4) & (rows["pair"][:, 0] >= 0)]
        assert len(jumps) == 1
        (expected,) = edge_oracle[draws]
        assert tuple(jumps[0]["pair"]) == expected.pair
        assert_allclose(
            jumps[0]["box"]["time"], expected.time_s, rtol=2e-7, atol=0
        )
        rejected = rows[len(times)]
        print(
            "edge refusal",
            device,
            times,
            gr,
            cr,
            rejected["hazard"],
            jumps[0]["box"]["origin_s"],
        )
        assert rejected["status"] == 7
    for shift in (1e-5, -1e-5):
        nearby = _edge_draws(first, second + shift)
        (result,) = path.paths([0], [horizon], [nearby], device=device)
        events = [f for f in result.frames if f.pair]
        for a, b in zip(events, edge_oracle[nearby], strict=True):
            assert a.pair == b.pair
            assert_allclose(a.time_s, b.time_s, rtol=2e-7, atol=0)


def test_origin_continuity(device):
    """Keep the start error once across observations and out of fresh CDFs."""
    first, second, end = _EDGES[0]
    draws = _edge_draws(first, second + 1e-5)
    (result,) = path.paths([0], [end, 0.241], [draws], device=device)
    rows = result.flights
    assert [f.pair for f in result.frames] == [(0, 3), None, (0, 2), None]
    origin = rows["box"]["origin_s"]
    assert 0 < origin[0] == origin[1] < origin[2] == origin[3]
    assert rows[2]["ticket"][2] == rows[1]["stop"][2] > 0
    for index, field, value in [(0, "event_rate", 0), (1, "end_rate", 1e12)]:
        corrupt = rows.copy()
        corrupt[index][field] = value
        with pytest.raises(
            ArithmeticError, match="invalid event rate|unresolved origin"
        ):
            path._audit(
                path._initial([0], False, None, None)[0],
                corrupt,
                [end, 0.241],
                draws,
                (16384, 65536, 96),
                "wet",
            )
    corrupt = rows.copy()
    corrupt[1]["box"]["origin_s"] = 0
    with pytest.raises(ArithmeticError, match="lost origin uncertainty"):
        path._audit(
            path._initial([0], False, None, None)[0],
            corrupt,
            [end, 0.241],
            draws,
            (16384, 65536, 96),
            "wet",
        )
    tiny = (WET[0], (1e-9, 0.5), WET[2])
    (result,) = path.paths([0], [0.24], [tiny], device=device)
    assert [f.pair for f in result.frames] == [(0, 1), (0, 2), (0, 1), None]
    assert (np.diff(result.flights["box"]["origin_s"][:3]) > 0).all()


@pytest.mark.parametrize(
    "kernel,law,dry",
    [
        ("brownian", "wet", False),
        ("brownian", "wet", True),
        ("brownian", "zero", False),
        ("constant", "zero", False),
        ("zero", "wet", False),
    ],
)
def test_final_debit(device, kernel, law, dry):
    """Audit even the last carry with no later ticket to cross-check."""
    draws = STREAMS[1]
    (result,) = path.paths(
        [1], [0.24], [draws], device=device, kernel=kernel, law=law, dry=dry
    )
    rows = result.flights
    assert len(rows) == 1
    moving = law == "wet" and not dry
    assert (rows[0]["stop"][3] > 0) == moving
    if kernel == "zero":
        assert_array_equal(rows[0]["stop"][1:3], [10, 0])
        cases = [(1, 9, "idle debit")]
    else:
        cases = [
            (1, 10, "lost hazard debit"),
            (2, 0, "lost hazard uncertainty"),
        ]
    if moving:
        cases.append((3, 0, "lost growth allowance"))
    for index, value, reason in cases:
        corrupt = rows.copy()
        corrupt[0]["stop"][index] = value
        with pytest.raises(ArithmeticError, match=reason):
            path._audit(
                path._initial([1], dry, None, None)[0],
                corrupt,
                [0.24],
                draws,
                (16384, 65536, 96),
                law,
                kernel,
            )


@pytest.mark.parametrize(
    "second,third,horizon,split",
    [
        (10000.5, 1.75, 10002, False),
        (10001.5, 1.25, 10003, False),
        (10000, 2, 10002, False),
        (10002, 1, 10003, False),
        *((10000.5, x, 10002, False) for x in (0.75, 1.5, 2.25)),
        *((10000.5, x, 10002, True) for x in (1.25, 1.5, 1.75, 2.25)),
    ],
)
def test_absolute_time(device, second, third, horizon, split):
    """Recover exact quarter-spacing count decisions and signed residuals."""
    t = 0.125
    u = ulp(t)
    draws = ((t, 0.5), (second * u, 0.5), (third * u, 0.5))
    times = [t + horizon * u]
    if split:
        times.insert(0, t + 10001 * u)
    (result,) = path.paths(
        [0], times, [draws], device=device, kernel="constant", law="zero"
    )
    arrivals = [sum(Fraction(z) for z, _ in draws[:i]) for i in range(1, 4)]
    jumps = [row["box"] for row in result.flights if row["pair"][0] >= 0]
    expected = [a for a in arrivals if a <= times[-1]]
    for box, exact in zip(jumps, expected, strict=True):
        assert Fraction(box["time"]) + Fraction(box["time_low"]) == exact
    observed = [f for f in result.frames if f.pair is None]
    for frame, end in zip(observed, times, strict=True):
        assert frame.time_s == end
        assert 4 - len(frame.tags) == sum(a <= end for a in arrivals)
    print(device, "absolute time", second, third, times, len(jumps))
    if second == 10000.5:
        corrupt = result.flights.copy()
        corrupt[1]["box"]["time_low"] = 0
        with pytest.raises(ArithmeticError, match="absolute time residual"):
            _replay(corrupt, times, draws, kernel="constant", law="zero")


def test_rounded_no_progress(device):
    """A jump rounding back to an observation still fails."""
    t = 0.125
    u = ulp(t)
    draws = ((t, 0.5), (10000.5 * u, 0.5), (0.75 * u, 0.5))
    with pytest.raises(ArithmeticError, match="no time progress"):
        path.paths(
            [0],
            [t + 10001 * u, t + 10002 * u],
            [draws],
            device=device,
            kernel="constant",
            law="zero",
        )


def _replay(
    rows, times, draws, *, dry=False, gas=None, kernel="brownian", law="wet"
):
    initial = path._initial([0], dry, None, gas)[0]
    return path._audit(
        initial, rows, times, draws, (16384, 65536, 96), law, kernel
    )


def test_channel_replay(device):
    """An identical dry product cannot authenticate the winning pair."""
    (result,) = path.paths([0], [0.24], [WET], dry=True, device=device)
    rows = result.flights
    assert tuple(rows[0]["pair"]) == (0, 2)
    assert_array_equal(rows[0]["rates"], rows[0]["rates"][0])
    corrupt = rows.copy()
    corrupt[0]["pair"] = (0, 1)
    with pytest.raises(ArithmeticError, match="wrong winning pair"):
        _replay(corrupt, [0.24], WET, dry=True)
    for leg, channel, value, reason in [
        (0, 1, 0, "missing Brownian rate"),
        (0, 1, 1, "invalid event rate"),
        (1, 2, 1, "invalid pair rates"),
    ]:
        corrupt = rows.copy()
        corrupt[leg]["rates"][channel] = value
        with pytest.raises(ArithmeticError, match=reason):
            _replay(corrupt, [0.24], WET, dry=True)


def test_tie_work(device):
    """Reject both false rootless overshoot and roots at exact equality."""
    times = [0.03125, 0.0625, 0.125]
    (result,) = path.paths(
        [0], times, [TIES], device=device, kernel="constant", law="zero"
    )
    rows = result.flights
    assert rows[2]["clock_work"][1] == 0
    assert rows[2]["hazard"] == rows[2]["ticket"][0]
    corrupt = rows.copy()
    corrupt[2]["hazard"] += 0.05
    corrupt[2]["stop"][2] += 64 * np.finfo(float).eps * 0.05
    with pytest.raises(ArithmeticError, match="rootless crossing outside tie"):
        _replay(corrupt, times, TIES, kernel="constant", law="zero")
    corrupt = rows.copy()
    corrupt[2]["clock_work"][1] = 1
    with pytest.raises(ArithmeticError, match="root without overshoot"):
        _replay(corrupt, times, TIES, kernel="constant", law="zero")


def test_subspacing_exchange(device):
    """Positive accepted U and E witness motion even at unchanged films."""
    gas = [[1e-6, 1.0893942369601153e-7]]
    (result,) = path.paths(
        [0], [1e-17], [WET], gas_kg_m3=gas, kernel="zero", device=device
    )
    rows = result.flights
    assert_array_equal(rows[0]["accepted"][:4], FILM)
    assert (rows[0]["accepted"][5:] > 0).all()
    assert rows[0]["stop"][3] == 8e-8
    corrupt = rows.copy()
    corrupt[0]["stop"][3] = 0
    with pytest.raises(ArithmeticError, match="lost growth allowance"):
        _replay(corrupt, [1e-17], WET, gas=gas, kernel="zero")


def test_survivor_clock(device):
    """The single-member leg retains its origin without another race."""
    (result,) = path.paths([0], [0.24], [WET], device=device)
    assert result.flights[-2]["box"]["jumps"] == 3
    for field in ["origin_s", "hazard", "event_rate", "end_rate", "rates"]:
        corrupt = result.flights.copy()
        target = corrupt[-1]["box"] if field == "origin_s" else corrupt[-1]
        target[field] = 1e-3
        with pytest.raises(ArithmeticError, match="invalid survivor clock"):
            _replay(corrupt, [0.24], WET)
