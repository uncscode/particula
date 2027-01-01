"""Analytical controls for time-dependent grid and parcel forcing."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from particula.coupling.flow_factory import FlowFactory
from particula.coupling.flow_replay import GridReplay
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun
from particula.coupling.prescribed import Sounding
from particula.coupling.sounding_sequence import SoundingSequence
from particula.dynamics.parcel import ParcelInitialState
from particula.dynamics.parcel_replay import ParcelTrace, replay


def profile(z=(0, 1), u=1, v=0, q=0.006):
    """Build one SI column with linear temperature and pressure gradients."""
    levels = np.asarray(z, dtype=float)
    ones = np.ones_like(levels)
    return Sounding(
        levels,
        290 - levels / 100,
        1e5 - 12 * levels,
        q * ones,
        u * ones,
        v * ones,
    )


def changing(times, profiles):
    """Build a changing wind from a documented synthetic atmosphere."""
    seq = SoundingSequence(times, profiles, "experiment start", "test datum")
    return FlowFactory().get_strategy("sounding_sequence", {"sequence": seq})


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Exercise actual native device calculations when available."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("NVIDIA CUDA unavailable")
    return request.param


def test_vertical_then_time_interpolation(device):
    """Preserve bends in both profiles and restrict to the shared domain."""
    a = profile((0, 2, 4), u=(1, 5, 1))
    b = profile((1, 3, 5), u=(6, 2, 8), v=2, q=0.009)
    flow = changing((0, 4), (a, b))
    z = np.array([1, 2, 2.5, 3, 4])
    xyz = np.column_stack((0 * z, 0 * z, z))
    for t in (0, 1, 4):
        fraction = t / 4
        u = (1 - fraction) * np.interp(
            z, a.height, a.east
        ) + fraction * np.interp(z, b.height, b.east)
        sampled = flow.sample(xyz, t, device=device)
        np.testing.assert_allclose(sampled[:, 0], u)
        np.testing.assert_allclose(sampled[:, 1], 2 * fraction)
        np.testing.assert_allclose(sampled[:, 5], 0.006 + 0.003 * fraction)
    for x, t in (([0, 0, 0], 0), ([0, 0, 5], 4), ([0, 0, 2], 5)):
        with pytest.raises(ValueError):
            flow.sample([x], t, device=device)


def test_reversal_transport_and_restart(tmp_path, device):
    """Two opposing triangular transfers use the donor at the actual time."""
    grid = FlowGrid(
        (3, 1, 1),
        ((0, 3), (0, 1), (0, 1)),
        ("periodic", "periodic", *("closed",) * 4),
    )
    flow = changing((0, 2, 3), (profile(), profile(u=-1), profile(u=-1)))
    record = GridReplay.record(
        grid, flow, (0, 3), device=device, provenance=flow.sequence.provenance
    )
    np.testing.assert_array_equal(record.times, [0, 1, 2, 3])
    np.testing.assert_allclose(
        [f.transfer[1, 1] for f in record.frames], [0.5, -0.5, -1]
    )
    path = tmp_path / "forcing.npz"
    record.save(path)

    def run():
        return GridRun(
            GridReplay.load(path),
            InventoryLayout(("tracer",)),
            [[1.0], [0.0], [0.0]],
            device=device,
        )

    direct = run()
    expected = ([0.5, 0.5, 0.0], [0.5, 0.25, 0.25])
    for i, row in enumerate(expected):
        direct.advance()
        np.testing.assert_allclose(direct.snapshot()["state"][:, 0], row)
        path_ck = tmp_path / f"state-{i}.npz"
        direct.checkpoint(path_ck)
        resumed = run()
        resumed.restore(path_ck)
        for _ in record.frames[resumed.index :]:
            resumed.advance()
        if i == 0:
            final = resumed.snapshot()["state"]
        else:
            np.testing.assert_array_equal(resumed.snapshot()["state"], final)
    direct.advance()
    np.testing.assert_array_equal(direct.snapshot()["state"], final)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    ("origin", "duration", "terrain"),
    [
        (0.0, 2.0**-22, False),
        (2.0**30, 2.0**-20, False),
        (np.longdouble(2**30), 2.0**-22, False),
        (np.longdouble(2**30), 2.0**-22, True),
    ],
)
def test_reversal_gross_exchange(device, sign, origin, duration, terrain):
    """Count both donors even when a quarter step is one clock tick."""
    turn = origin + duration / 4
    end = origin + duration
    if turn == origin:
        pytest.skip("longdouble cannot resolve the quarter step")
    flow = changing(
        (origin, end),
        (profile((0, 2), u=-10 * sign), profile((0, 2), u=30 * sign)),
    )
    bed = ()
    if terrain:
        flow = FlowFactory().get_strategy(
            "dune", dict(sounding=flow.sequence, height=1, width=1, lid=2)
        )
        bed = (1.0, np.exp(-0.5))
    grid = FlowGrid(
        (1, 1, 2),
        ((0, 1), (0, 1), (0, 2)),
        ("open", "open", "closed", "closed", "deposit", "open"),
        bed,
    )
    # Two unit faces per side. Terrain compression cancels the speedup.
    # Integrate the triangles separately so signed cancellation cannot pass.
    expected = [2 * 10 * 0.25 / 2, 2 * 30 * 0.75 / 2][::sign]
    for times in ([origin, turn, end], [origin, end]):
        record = GridReplay.record(
            grid, flow, times, device=device, provenance="linear wind"
        )
        np.testing.assert_array_equal(record.times, [origin, turn, end])
        out = sum(
            np.maximum(frame.transfer[:, :2], 0).sum(axis=0)
            for frame in record.frames
        )
        np.testing.assert_allclose(out / duration, expected, rtol=1e-14, atol=0)


def test_reversals_advance_across_knots():
    """Visit the earlier north reversal, the east reversal and the next knot."""
    start = np.longdouble(2**30)
    dt = 2.0**-22
    if start + dt / 4 == start:
        pytest.skip("longdouble cannot resolve the quarter step")
    a = profile(u=3, v=-1)
    b = profile(u=-1, v=3)
    flow = changing((start, start + dt, start + 2 * dt), (a, b, a))
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        (*("open",) * 4, "closed", "closed"),
    )
    record = GridReplay.record(
        grid, flow, [start, start + 2 * dt], provenance="two turns"
    )
    np.testing.assert_array_equal(
        (record.times - start) / dt, [0, 0.25, 0.75, 1, 1.25, 1.75, 2]
    )


@pytest.mark.parametrize("ticks", [1, 2, 3, 5])
@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
def test_subnormal_frame_duration(ticks, clock, device):
    """Each donor spans a triangle even for an odd number of clock ticks."""
    turn = clock(ticks * np.nextafter(0.0, 1.0))
    start, end = clock(0), 2 * turn
    width = 2.0**100
    grid = FlowGrid(
        (1, 1, 1),
        ((0, width), (0, width), (0, 1)),
        (*("open",) * 4, "closed", "closed"),
    )
    flow = changing((start, end), (profile(u=-1, v=1), profile(u=1, v=-1)))
    # Multiply the face area by the elapsed time before halving so that
    # the exact volume remains a normal float64 number.
    expected = (width * turn / 2) * np.array([1, -1, -1, 1])
    for times in ([start, end], [start, turn, end]):
        run = GridReplay.record(
            grid, flow, times, provenance="short frame", device=device
        )
        np.testing.assert_array_equal(run.times, [start, turn, end])
        np.testing.assert_array_equal(
            [frame.transfer[0, :4] for frame in run.frames],
            [expected, -expected],
        )


@pytest.mark.parametrize("ticks", [1, 2, 3, 5])
def test_subnormal_parcel_duration(ticks):
    """A symmetric reversal returns the parcel to its starting position."""
    turn = ticks * np.nextafter(0.0, 1.0)
    speed = 2.0**1000
    flow = changing(
        (0, 2 * turn),
        (profile(u=-speed, v=speed), profile(u=speed, v=-speed)),
    )
    aerosol = ParcelInitialState(
        np.array([7e-8]), np.array([1e7]), 0.5, 1e5, 290, 0.006
    )
    track, _ = flow.parcel_trace(
        "parcel", [0, 0, 0.5], [0, turn, 2 * turn], aerosol, provenance="ticks"
    )
    distance = speed * turn / 2
    np.testing.assert_array_equal(
        track.xyz[:, :2], [[0, 0], [-distance, distance], [0, 0]]
    )


@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize("near_end", [True, False])
@pytest.mark.parametrize("sign", [1, -1])
def test_one_tick_reversal(clock, near_end, sign):
    """Resolve the weak donor one tick from either knot, even at unit time."""
    tick = clock(1) - np.nextafter(clock(1), clock(0))
    if near_end:
        start, end = clock(0), clock(1)
        winds = (-sign, sign * tick)
    else:
        start, end = clock(-1), clock(0)
        winds = (sign * tick, -sign)
    turn = np.nextafter(end, start) if near_end else np.nextafter(start, end)
    flow = changing((start, end), tuple(profile(u=u) for u in winds))
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        ("open", "open", *("closed",) * 4),
    )
    # Triangular areas for a unit face and unit duration. The weak wind
    # lasts tick / (1 + tick) seconds before rounding to the clock.
    expected = np.array([1, tick**2])[::sign] / (2 * (1 + tick))
    for times in ([start, end], [start, turn, end]):
        record = GridReplay.record(grid, flow, times, provenance="weak wind")
        np.testing.assert_array_equal(record.times, [start, turn, end])
        out = sum(np.maximum(f.transfer[0, :2], 0) for f in record.frames)
        np.testing.assert_allclose(out, expected, rtol=1e-14, atol=0)

    # Doubling the weak wind moves the reversal outside the last (or
    # first) tick. Integrate the resulting trapezoid on just that tick.
    winds = (-sign, 2 * sign * tick)
    if not near_end:
        winds = winds[::-1]
    flow = changing((start, end), tuple(profile(u=u) for u in winds))
    first, last = (turn, end) if near_end else (start, turn)
    frame = flow.interval(grid, first, last)
    np.testing.assert_allclose(
        frame.transfer[0, 1], sign * tick**2 * (1.5 - tick), rtol=1e-14, atol=0
    )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize(
    ("clock", "odd", "width"),
    [(np.float64, False, 3), (np.float64, True, 2), (np.longdouble, False, 1)],
)
def test_half_tick_reversal(clock, odd, width, mirror, sign):
    """Round either side of the half-tick threshold, including even ties."""
    spacing = np.spacing(2.0**30)
    a = clock(2**30 + odd * spacing)
    b = a + width * spacing
    tick = np.nextafter(a, b) - a
    if b - a == tick:
        pytest.skip("longdouble has no additional clock precision")
    # With weak speed 1, the exact crossing lies half a tick from a
    # when 1 + strong = 2 * duration / tick. Knots and winds are float64.
    tie = float(2 * (b - a) / tick - 1)
    if tie + 1 == tie:
        pytest.skip("float64 wind cannot express this clock's half-tick tie")
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        ("open", "open", *("closed",) * 4),
    )
    start, end = (-b, -a) if mirror else (a, b)
    cases = [
        (1.0, np.nextafter(tie, 0), True),
        (1.0, tie, odd),
        (1.0, np.nextafter(tie, np.inf), False),
    ]
    if odd:
        # The exact offset is below half a tick. An intermediate tie
        # would round away from the odd knot and admit an invalid frame.
        weak = float.fromhex("0x1.ffffffffffff9p-1")
        strong = float.fromhex("0x1.7fffffffffffbp+1")
        cases.append((weak, strong, False))
    if clock is np.longdouble and np.finfo(clock).nmant == 63:
        # On x87 these binary winds place the root just inside the interval,
        # 1/36893488147435872254 ticks beyond the half-tick threshold.
        weak = float.fromhex("0x1.00000000007ffp+0")
        strong = float.fromhex("0x1.ffe0000000ffdp+11")
        cases.append((weak, strong, True))
    for weak, strong, resolved in cases:
        winds = (-sign * weak, sign * strong)
        if mirror:
            winds = winds[::-1]
        flow = changing((start, end), tuple(profile(u=u) for u in winds))
        if not resolved:
            with pytest.raises(ValueError, match="reversal"):
                flow.interval(grid, start, end)
        else:
            record = GridReplay.record(
                grid, flow, [start, end], provenance="half tick"
            )
            turn = -(a + tick) if mirror else a + tick
            np.testing.assert_array_equal(record.times, [start, turn, end])


def test_reversal_at_clock_spacing_change():
    """One tick below the upper knot can be two ticks above the lower."""
    a, b = 1 - 2.0**-52, 1 + 2.0**-52
    flow = changing((a, b), (profile(u=-1), profile(u=1)))
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        ("open", "open", *("closed",) * 4),
    )
    assert flow.interval(grid, a, b).end == 1


@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize("ticks", [1, 3])
@pytest.mark.parametrize("sign", [1, -1])
def test_short_frames_either_side_of_reversal(clock, ticks, sign):
    """A linear ramp transfers half its slope times the squared duration."""
    grid = FlowGrid(
        (1, 1, 2),
        ((0, 1), (0, 1), (0, 2)),
        (*("open",) * 4, "closed", "closed"),
    )
    turn = clock(0.25)
    # The lower layer reverses. The upper layer remains still along x.
    flow = changing(
        (0, 1),
        (
            profile((0, 2), u=(-1.5 * sign, 0.5 * sign), v=(1, 5)),
            profile((0, 2), u=(4.5 * sign, -1.5 * sign), v=(1, 5), q=0.01),
        ),
    )
    for side in (-1, 1):
        step = np.nextafter(turn, clock(side)) - turn
        start, end = sorted((turn, turn + ticks * step))
        frame = flow.interval(grid, start, end)
        volume = side * sign * 2 * (end - start) ** 2
        np.testing.assert_allclose(
            frame.transfer[0, :2], [-volume, volume], rtol=1e-14, atol=0
        )
        np.testing.assert_array_equal(frame.transfer[1, :2], [0, 0])
        np.testing.assert_array_equal(
            frame.transfer[:, 2:4] / (end - start), [[-2, 2], [-4, 4]]
        )
        np.testing.assert_allclose(
            frame.air[:, 3:],
            [[289.995, 99994, 0.007], [289.985, 99982, 0.007]],
            rtol=1e-14,
            atol=0,
        )


@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize("knots", [(-18, 7), (-29, 15), (-12, 7)])
@pytest.mark.parametrize("sign", [1, -1])
def test_reversal_across_time_origin(clock, knots, sign):
    """For u(t) = ±t, a narrow window contains two equal triangles."""
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        ("open", "open", *("closed",) * 4),
    )
    flow = changing(knots, tuple(profile(u=sign * t) for t in knots))
    h = clock(2.0**-62 if knots == (-12, 7) else 2.0**-51)
    record = GridReplay.record(grid, flow, [-h, h], provenance="linear wind")
    np.testing.assert_array_equal(record.times, [-h, 0, h])
    np.testing.assert_array_equal(
        [f.transfer[0, :2] for f in record.frames],
        np.array([[1, -1], [-1, 1]]) * sign * h**2 / 2,
    )


def test_near_origin_reversals_remain_distinct():
    """Keep two small, nonzero reversal times on opposite sides of zero."""
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        (*("open",) * 4, "closed", "closed"),
    )
    shift = 2.0**-44
    knots = (-18, 7)
    flow = changing(
        knots, tuple(profile(u=t + shift, v=t - shift) for t in knots)
    )
    record = GridReplay.record(
        grid, flow, [-2 * shift, 2 * shift], provenance="two turns"
    )
    np.testing.assert_array_equal(
        record.times, [-2 * shift, -shift, shift, 2 * shift]
    )
    np.testing.assert_array_equal(
        record.frames[1].transfer[0, :4], np.array([-2, 2, 2, -2]) * shift**2
    )


@pytest.mark.parametrize(
    ("clock", "knots", "turn"),
    [(np.float64, (-45, 0), -13), (np.longdouble, (-45, -4), -15)],
)
@pytest.mark.parametrize("sign", [1, -1])
def test_interior_reversal_between_adjacent_requests(
    clock, knots, turn, sign, device
):
    """Keep both donor triangles when the exact turn is the only inner tick."""
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        ("open", "open", *("closed",) * 4),
    )
    flow = changing(knots, tuple(profile(u=sign * (t - turn)) for t in knots))
    t = clock(turn)
    full = GridReplay.record(
        grid,
        flow,
        [clock(k) for k in knots],
        provenance="unit slope",
        device=device,
    )
    np.testing.assert_array_equal(full.times, [knots[0], t, knots[1]])
    start, end = (np.nextafter(t, clock(knot)) for knot in knots)
    for times in ([start, end], [start, t, end]):
        run = GridReplay.record(
            grid, flow, times, provenance="unit slope", device=device
        )
        np.testing.assert_array_equal(run.times, [start, t, end])
        np.testing.assert_array_equal(
            [f.transfer[0, :2] for f in run.frames],
            np.array([[1, -1], [-1, 1]]) * sign * (end - t) ** 2 / 2,
        )


@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
@pytest.mark.parametrize("sign", [1, -1])
def test_layer_wind_zero_at_knot(clock, sign, device):
    """Keep both triangles when vertical interpolation gives zero at a knot."""
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        (*("open",) * 4, "closed", "closed"),
    )
    knots = (-1, 0, 1)
    profiles = []
    for t in knots:
        wind = sign * np.array([t - 1, t + 1])
        profiles.append(profile(u=wind, v=-wind))
    flow = changing(knots, profiles)
    dt = clock(1) - np.nextafter(clock(1), clock(0))
    run = GridReplay.record(
        grid, flow, [-dt, dt], provenance="knot turn", device=device
    )
    np.testing.assert_array_equal(run.times, [-dt, 0, dt])
    positive = np.array([-1, 1, 1, -1]) * sign * dt**2 / 2
    np.testing.assert_array_equal(
        [f.transfer[0, :4] for f in run.frames], [-positive, positive]
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_reversal_with_overflowing_knot_span(sign, device):
    """Skip a past turn and integrate both 50 m³ triangles at zero."""
    grid = FlowGrid(
        (1, 1, 2),
        ((0, 1), (0, 1), (0, 2)),
        ("open", "open", *("closed",) * 4),
    )
    z = (0, 0.5, 1.5, 2)
    flow = changing(
        (-1e308, 1e308),
        (profile(z, -sign), profile(z, sign * np.array([3, 3, 1, 1]))),
    )
    # The second layer has speed |t| / 1e308. Its donor volume on
    # either side is 1e155 * 1e-153 / 2 for a unit-area face.
    for times in ([-1e155, 1e155], [-1e155, 0, 1e155]):
        run = GridReplay.record(
            grid, flow, times, provenance="wide knots", device=device
        )
        np.testing.assert_array_equal(run.times, [-1e155, 0, 1e155])
        np.testing.assert_allclose(
            [f.transfer[1, :2] for f in run.frames],
            sign * np.array([[50, -50], [-50, 50]]),
            rtol=1e-15,
            atol=0,
        )


@pytest.mark.parametrize("unequal", [False, True])
@pytest.mark.parametrize("clock", [np.float64, np.longdouble])
def test_sparse_proportional_winds(clock, unequal, device):
    """Every layer turns at 900 s, including between sparse measurements."""
    n = 4096 if unequal else 256
    grid = FlowGrid(
        (1, 1, n),
        ((0, 1), (0, 1), (0, n)),
        (*("open",) * 4, "closed", "closed"),
    )
    flow = changing(
        (0, 3600),
        (
            profile((0, 5001), u=(-1, -2), v=(1, 2)),
            profile((0, 1667, 3334, 5001), u=(3, 4, 5, 6), v=(-3, -4, -5, -6))
            if unequal
            else profile((0, 5001), u=(3, 6), v=(-3, -6)),
        ),
    )
    turn = clock(900)
    h = np.spacing(turn)
    slope = (1 + (np.arange(n) + 0.5) / 5001) / 900
    for start, end in ((clock(0), clock(3600)), (turn - h, turn + h)):
        if unequal and start > 0:
            # Reusing the aligned column must retain the original segment,
            # including the unrounded wind of -4/3 at 1667 m.
            flow = replace(
                flow, sequence=replace(flow.sequence, provenance="renamed")
            )
        run = GridReplay.record(
            grid, flow, [start, end], provenance="shear", device=device
        )
        np.testing.assert_array_equal(run.times, [start, turn, end])
        for frame, dt in zip(
            run.frames, (start - turn, end - turn), strict=True
        ):
            east = slope * dt * abs(dt) / 2
            np.testing.assert_allclose(
                frame.transfer[:, :4],
                np.column_stack((-east, east, east, -east)),
                rtol=2e-15,
                atol=0,
            )


def test_sparse_turns_separated_by_calm_height():
    """Distinct proportional segments meet at a stationary layer."""
    grid = FlowGrid(
        (1, 1, 5),
        ((0, 1), (0, 1), (0, 5)),
        ("open", "open", *("closed",) * 4),
    )
    z = (0, 2.5, 5)
    tick = np.spacing(0.5)
    flow = changing(
        (0, 1),
        (
            profile(z, u=(-1, 0, -1 - 2 * tick)),
            profile(z, u=(1, 0, 1 - 2 * tick)),
        ),
    )
    run = GridReplay.record(grid, flow, [0, 1], provenance="calm center")
    np.testing.assert_array_equal(run.times, [0, 0.5, 0.5 + tick, 1])
    np.testing.assert_allclose(
        run.frames[1].transfer[:, 1],
        np.array([0.8, 0.4, 0, -0.4, -0.8]) * tick**2,
        rtol=1e-15,
        atol=0,
    )


def test_unrepresentable_frame_wind():
    """Reject loss of a nonzero donor when the mean speed rounds to zero."""
    grid = FlowGrid(
        (1, 1, 1), ((0, 1),) * 3, ("open", "open", *("closed",) * 4)
    )
    flow = changing((-1e308, 1e308), (profile(u=-1e-180), profile(u=1e-180)))
    # The unit face would transfer 5e-179 m³ each way, but the first
    # frame's mean speed of -5e-334 m/s does not fit in a Sounding.
    with pytest.raises(ValueError, match="mean wind"):
        GridReplay.record(grid, flow, [-1e155, 1e155], provenance="tiny wind")


def test_point_sampling_across_overflowing_span(device):
    """Use finite time weights for point queries as well as grid frames."""
    flow = changing(
        (-1e308, 1e308),
        tuple(
            Sounding([0, 1], [t, t], [1e5] * 2, [0.005] * 2, [u, u], [0, 0])
            for t, u in ((280, -1), (300, 1))
        ),
    )
    for time, u in ((-5e307, -0.5), (0, 0), (5e307, 0.5)):
        air = flow.sample([[0, 0, 0.5]], time, device=device)
        np.testing.assert_array_equal(air[0, [0, 3]], [u, 290 + 10 * u])


def test_subnormal_mean_at_interpolated_height(device):
    """A rounded vertical slope must not erase a representable face wind."""
    a, h, u = 2.0**1023, 2.0**511, 2.0**-550
    flow = changing(
        (-a, a),
        (profile((0, 8192), u=(0, -u)), profile((0, 8192), u=(0, u))),
    )
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 1), (4095.5, 4096.5)),
        ("open", "open", *("closed",) * 4),
    )
    run = GridReplay.record(
        grid, flow, [-h, h], device=device, provenance="slope"
    )
    np.testing.assert_array_equal(run.times, [-h, 0, h])
    # At half height the mean is U H / (4 A) = 2**-1064 m/s.
    np.testing.assert_array_equal(
        [f.transfer[0, :2] for f in run.frames],
        np.array([[1, -1], [-1, 1]]) * 2.0**-553,
    )
    # The same underflow can occur in the source slopes during the
    # reversal search, even over an ordinary two-second interval.
    speed = 2.0**-1064
    tiny = changing(
        (-1, 1),
        (profile((0, 8192), u=(0, -speed)), profile((0, 8192), u=(0, speed))),
    )
    run = GridReplay.record(
        grid, tiny, [-1, 1], device=device, provenance="tiny source"
    )
    np.testing.assert_array_equal(run.times, [-1, 0, 1])
    np.testing.assert_array_equal(
        [f.transfer[0, :2] for f in run.frames],
        np.array([[1, -1], [-1, 1]]) * (speed / 4),
    )
    # At 0.5 m the mean would round to zero even with an exact slope.
    low = FlowGrid((1, 1, 1), ((0, 1),) * 3, grid.boundaries)
    with pytest.raises(ValueError, match="mean wind"):
        flow.interval(low, -h, h, device=device)


@pytest.mark.parametrize("span", [1e307, 1e308])
def test_wide_point_wind_cancellation(span):
    """Recover u(t) = t when the interpolation weight rounds to one half."""
    flow = changing((-span, span), (profile(u=-span), profile(u=span)))
    for t in (-1.0, 1.0):
        assert flow.sample([[0, 0, 0.5]], t)[0, 0] == t


@pytest.mark.parametrize("insert_height", [False, True])
def test_vertical_cancellation_survives_alignment(insert_height, device):
    """An extra measurement height must not change the sign of a donor."""
    end = 2.0**56
    weak = 2.0**-54
    first = profile((0, 2), u=(-1, np.nextafter(1.0, 0.0)))
    last = profile((0, 1, 2) if insert_height else (0, 2), u=weak)
    flow = changing((0, end), (first, last))
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 1), (0.5, 1.5)),
        ("open", "open", *("closed",) * 4),
    )
    seq = flow.sequence
    for variant in (
        seq,
        replace(seq, provenance="renamed"),
        SoundingSequence(seq.times, seq.profiles, "start", "rebuilt"),
    ):
        provider = replace(flow, sequence=variant)
        for t, expected in ((0, -weak), (end / 4, -weak / 2), (end / 2, 0)):
            sample = provider.sample([[0, 0, 1]], t, device=device)
            assert sample[0, 0] == expected
        for before, after in ((end / 2, end / 2), (4.0, 8.0)):
            turn = end / 2
            run = GridReplay.record(
                grid,
                provider,
                [turn - before, turn + after],
                provenance="weak wind",
                device=device,
            )
            np.testing.assert_array_equal(
                run.times, [turn - before, turn, turn + after]
            )
            # The center wind has slope 2 * weak / end.
            np.testing.assert_array_equal(
                [f.transfer[0, 0] for f in run.frames],
                [weak * before**2 / end, -weak * after**2 / end],
            )
    edited = replace(seq.profiles[0], east=np.ones_like(seq.profiles[0].east))
    updated = replace(seq, profiles=(edited, last))
    assert updated.at(0).east[0] == 1
    run = GridReplay.record(
        grid, replace(flow, sequence=updated), [0, end], provenance="edit"
    )
    np.testing.assert_array_equal(run.times, [0, end])


def test_underflowing_height_weight(device):
    """The vertical weight can vanish even when the layer wind is normal."""
    height, h, t = 2.0**900, 2.0**-200, 2.0**400
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 1), (0, 2 * h)),
        ("open", "open", *("closed",) * 4),
    )
    profiles = tuple(
        Sounding([0, height], [290] * 2, [1e5] * 2, [0.005] * 2, [0, u], [0, 0])
        for u in (-height, height)
    )
    flow = changing((-t, t), profiles)
    for times in ([-t, t], [-t, 0, t]):
        run = GridReplay.record(
            grid, flow, times, device=device, provenance="scale"
        )
        np.testing.assert_array_equal(run.times, [-t, 0, t])
        # A triangle has width t, peak speed h and face area 2h.
        np.testing.assert_array_equal(
            [f.transfer[0, 0] for f in run.frames], [1, -1]
        )


@pytest.mark.parametrize("edit", ["temperature", "north"])
def test_unrelated_column_edit_preserves_east_reversal(edit):
    """The wind at 1 m is exactly -1/3 before time interpolation."""
    if np.finfo(np.longdouble).nmant == np.finfo(float).nmant:
        pytest.skip("The one-second offset needs an extended clock.")
    end = 2.0**56
    flow = changing(
        (0, end),
        (profile((0, 3), u=(-1, 1)), profile((0, 1, 3), u=1 / 3)),
    )
    a, b = flow.sequence.profiles
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 1), (0.5, 1.5)),
        ("open", "open", *("closed",) * 4),
    )
    start = np.longdouble(end) / 2
    edited = replace(a, **{edit: getattr(a, edit) + 1})
    for first in (a, edited):
        provider = changing((0, end), (first, b))
        replay = GridReplay.record(
            grid, provider, [start, start + 4], provenance="thirds"
        )
        # float(1/3) = (1 - 2**-54) / 3. The offset rounds to 1 s
        # on the extended x86 clock, with finer resolution on binary128.
        offset = 1 / (1 - np.longdouble(2) ** -55)
        np.testing.assert_array_equal(
            replay.times, [start, start + offset, start + 4]
        )
        np.testing.assert_allclose(
            [frame.transfer[0, 0] for frame in replay.frames],
            np.array([1, -9]) / (3 * end),
            rtol=2e-15,
            atol=0,
        )
    moved = replace(edited, height=np.array([0, 2, 3]))
    updated = changing((0, end), (moved, b))
    assert updated.sample([[0, 0, 1]], 0)[0, 0] == -2 / 3


def test_flat_grid_keeps_reversal_height(device):
    """A flat grid preserves small heights across the zero datum."""
    top = np.nextafter(1.0, np.inf)
    h = 2.0**-53
    z = (-1, 0, h, top)
    end = 2.0**54
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 1), (-1, top)),
        ("open", "open", *("closed",) * 4),
    )
    flow = changing((0, end), (profile(z, u=(0, 0, -h, -h)), profile(z, u=h)))
    replay = GridReplay.record(
        grid, flow, [0, end], provenance="flat datum", device=device
    )
    np.testing.assert_array_equal(replay.times, [0, end / 2, end])
    np.testing.assert_array_equal(
        [frame.transfer[0, 0] for frame in replay.frames], [1, -1]
    )
    assert grid.centers[0, 2] == h


def test_only_requested_winds_need_representable_means(device):
    """An unrepresentable mean at 2 m does not affect the lower layer."""
    q = np.finfo(float).tiny
    z = (0, 1, 2)
    flow = changing(
        (0, 1),
        (
            profile(z, u=(1, 1, q)),
            profile(z, u=(1, 1, -np.nextafter(q, np.inf))),
        ),
    )
    grid = FlowGrid(
        (1, 1, 1), ((0, 1),) * 3, ("open", "open", *("closed",) * 4)
    )
    run = GridReplay.record(
        grid, flow, [0, 1], provenance="lower layer", device=device
    )
    np.testing.assert_array_equal(run.frames[0].transfer[0, :2], [-1, 1])
    assert flow.sample([[0, 0, 0.5]], 0.5, device=device)[0, 0] == 1
    with pytest.raises(ValueError, match="mean wind"):
        flow.sample([[0, 0, 2]], 0.5, device=device)
    with pytest.raises(ValueError, match="mean wind"):
        flow.sequence.at(0.5)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    ("end", "opposite", "turn"),
    [
        (2.0**1022, 2.0**-1022, 2.0**1021),
        (2.0**1000, 2.0**-900, 2.0**878),
        (1.0, 2.0**60, 0.0),
    ],
    ids=["symmetric", "interior", "unresolved"],
)
def test_underflow_in_vertical_product(axis, end, opposite, turn):
    """Normal wind and height weights can multiply to a rounded zero."""
    bounds = [(0, 1), (0, 1), (0, 2.0**-52)]
    bounds[1 - axis] = (0, 2.0**107)
    sides = ["closed"] * 6
    sides[2 * axis : 2 * axis + 2] = ["open", "open"]
    grid = FlowGrid((1, 1, 1), tuple(bounds), tuple(sides))
    # At 2**-53 m the initial speed is exactly 2**-1075 m/s. For
    # symmetric winds the face area of 2**55 m² gives 1 m³ per donor.
    field = ("u", "v")[axis]
    flow = changing(
        (0, end),
        (
            profile(**{field: (0, -(2.0**-1022))}),
            profile(**{field: (0, opposite)}),
        ),
    )
    # The common height weight cancels from the wind ratio. The unequal
    # turns round to 2**878 s and to the initial knot, respectively.
    error = "mean wind" if turn else "clock cannot resolve"
    requests = [[0, end]]
    if turn:
        requests.append([0, turn, end])
    for times in requests:
        with pytest.raises(ValueError, match=error):
            GridReplay.record(grid, flow, times, provenance="tiny product")


def _vanishing_layer(insert_height):
    """Return opposing quarter-subnormal winds at 0.5 m."""
    q = 2.0**-1074
    end = 2.0**1022
    heights = (0, 0.5, 4) if insert_height else (0, 4)
    return changing(
        (0, end, 2 * end),
        (
            profile((0, 4), u=(0, -2 * q)),
            profile((0, 4), u=(0, 2 * q)),
            profile(heights, u=0),
        ),
    )


def test_underflow_at_inserted_height(device):
    """A foreign knot must not turn an unrepresentable donor into calm."""
    flow = _vanishing_layer(True)
    end = flow.sequence.times[1]
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 2.0**56), (0, 1)),
        ("open", "open", *("closed",) * 4),
    )
    # Each half spans 2**1021 s with mean speed 2**-1077 m/s.
    # The west face would exchange 1 m³ each way, but the means do not fit.
    for times in ([0, end], [0, end / 2, end]):
        with pytest.raises(ValueError, match="mean wind"):
            GridReplay.record(
                grid, flow, times, device=device, provenance="tiny layer"
            )
    for time in (0, end / 4, end):
        with pytest.raises(ValueError, match="mean wind"):
            flow.sequence.at(time)
        with pytest.raises(ValueError, match="mean wind"):
            flow.sample([[0, 0, 0.5]], time, device=device)
        assert flow.sample([[0, 0, 0]], time, device=device)[0, 0] == 0
    np.testing.assert_array_equal(flow.sequence.at(end / 2).east, 0)
    assert flow.sample([[0, 0, 0.5]], end / 2, device=device)[0, 0] == 0
    # At 3 m the first half's mean rounds to one subnormal unit.
    high = replace(grid, bounds=(*grid.bounds[:2], (2.5, 3.5)))
    run = GridReplay.record(
        high, flow, [0, end], device=device, provenance="upper layer"
    )
    np.testing.assert_array_equal(run.times, [0, end / 2, end])
    np.testing.assert_array_equal(
        [frame.air[0, 0] for frame in run.frames], [-(2.0**-1074), 2.0**-1074]
    )


@pytest.mark.parametrize("insert_height", [False, True])
def test_underflow_at_parcel_streamline(insert_height):
    """Reject a lost segment mean, allowing a truly zero displacement."""
    flow = _vanishing_layer(insert_height)
    end = flow.sequence.times[1]
    aerosol = ParcelInitialState(
        np.array([7e-8]), np.array([1e7]), 0.5, 1e5, 290, 0.006
    )
    position = [0, 0, 0.5]
    with pytest.raises(ValueError, match="mean wind"):
        flow.parcel_trace(
            "parcel", position, [0, end / 2, end], aerosol, provenance="tiny"
        )
    track, _ = flow.parcel_trace(
        "parcel", position, [0, end], aerosol, provenance="balanced"
    )
    np.testing.assert_array_equal(track.xyz[:, 0], 0)


def test_parcel_motion_at_vertical_cancellation():
    """Integrate the two opposite triangles at the streamline height."""
    end = 2.0**56
    flow = changing(
        (0, end),
        (
            profile((0, 2), u=(-1, np.nextafter(1.0, 0.0))),
            profile((0, 2), u=2.0**-54),
        ),
    )
    aerosol = ParcelInitialState(
        np.array([7e-8]), np.array([1e7]), 0.5, 1e5, 290, 0.006
    )
    track, _ = flow.parcel_trace(
        "parcel", [0, 0, 1], [0, end / 2, end], aerosol, provenance="weak"
    )
    np.testing.assert_array_equal(track.xyz[:, 0], [0, -1, 0])
    # The adjacent float64 ticks span 4 and 8 seconds. Their midpoints
    # cannot be represented on that clock.
    turn = end / 2
    track, _ = flow.parcel_trace(
        "parcel",
        [0, 0, 1],
        [turn - 4, turn, turn + 8],
        aerosol,
        provenance="ticks",
    )
    np.testing.assert_array_equal(
        track.xyz[:, 0], np.array([0, -1, 3]) * 2.0**-106
    )


def test_parcel_thermodynamics_ignore_unused_winds():
    """A tiny upper-level wind has no effect on a stationary parcel."""
    flow = changing(
        (0, 2), (profile(u=0), profile(u=(0, np.nextafter(0.0, 1.0)), q=0.01))
    )
    aerosol = ParcelInitialState(
        np.array([7e-8]), np.array([1e7]), 0.5, 1e5, 290, 0.006
    )
    track, trace = flow.parcel_trace(
        "parcel", [0, 0, 0], [0, 0.5, 2], aerosol, provenance="calm"
    )
    np.testing.assert_array_equal(track.xyz, 0)
    np.testing.assert_allclose(trace.vapor, [0.006, 0.007, 0.010])


def test_scalar_array_time_at_reversal():
    """A zero-dimensional clock retains the precision of its scalar."""
    sequence = changing((0, 2), (profile(u=-1), profile(u=1))).sequence
    for clock in (np.float64, np.longdouble):
        for time in (clock(1), np.nextafter(clock(1), clock(2))):
            np.testing.assert_array_equal(
                sequence.at(np.array(time)).east, time - 1
            )


@pytest.mark.parametrize("side", [-1, 1])
def test_reversal_at_sounding_coverage_tolerance(side, device):
    """Use the same clamped height as the point sampler at either edge."""
    edge = 1 if side < 0 else 2
    center = edge + side * np.spacing(float(edge))
    half = 2.0**-36
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1), (0, 1), (center - half, center + half)),
        ("open", "open", *("closed",) * 4),
    )
    flow = changing((0, 2), (profile((1, 2), u=-1), profile((1, 2), u=1)))
    run = GridReplay.record(
        grid, flow, [0, 2], device=device, provenance="edge"
    )
    np.testing.assert_array_equal(run.times, [0, 1, 2])
    np.testing.assert_array_equal(
        [frame.transfer[0, 0] for frame in run.frames], [half, -half]
    )


def test_distinct_turns_with_equal_rounded_wind_ratios():
    """Two ratios round alike in float64 but their turn times differ."""
    grid = FlowGrid(
        (1, 1, 2),
        ((0, 1), (0, 1), (0, 2)),
        ("open", "open", *("closed",) * 4),
    )
    z = (0, 0.5, 1.5, 2)
    n = 2**52
    speeds = np.array([n, n, n - 1, n - 1])
    flow = changing(
        (-1, 1), (profile(z, -speeds / n), profile(z, (speeds - 1) / n))
    )
    run = GridReplay.record(grid, flow, [-1, 1], provenance="near tie")
    # For winds -k/n and (k-1)/n, the turn is at 1/(2k-1) seconds.
    np.testing.assert_array_equal(
        run.times, [-1, 1 / (2 * n - 1), 1 / (2 * n - 3), 1]
    )


@pytest.mark.parametrize("stationary_layer", [False, True])
def test_adjacent_layer_reversals(device, stationary_layer):
    """Two exact successive turns leave a one-tick frame with both donors."""
    count = 3 if stationary_layer else 2
    grid = FlowGrid(
        (1, 1, count),
        ((0, 1), (0, 1), (0, count)),
        ("open", "open", *("closed",) * 4),
    )
    if stationary_layer:
        heights = (0, 2, 2.5, 3)
        lower = (-1.5, 0.5)
        expected = [[-1, 1], [0, 0], [1, -1]]
    else:
        heights = (0, 0.5, 1.5, 2)
        lower = (-1, -1)
        expected = [[-1, 1], [1, -1]]
    tick = np.spacing(0.5)
    flow = changing(
        (0, 1),
        (
            profile(heights, u=(*lower, -1 - 2 * tick, -1 - 2 * tick)),
            profile(
                heights, u=(-lower[0], -lower[1], 1 - 2 * tick, 1 - 2 * tick)
            ),
        ),
    )
    record = GridReplay.record(
        grid, flow, [0, 1], provenance="adjacent turns", device=device
    )
    np.testing.assert_array_equal(record.times, [0, 0.5, 0.5 + tick, 1])
    np.testing.assert_allclose(
        record.frames[1].transfer[:, :2],
        np.array(expected) * tick**2,
        rtol=1e-14,
        atol=0,
    )


@pytest.mark.parametrize("winds", [(-1, 3), (3, -1)])
def test_unresolved_reversal(winds):
    """Reject a reversal rounded onto either sounding knot."""
    start = 2.0**30
    end = np.nextafter(start, np.inf)
    flow = changing((start, end), tuple(profile(u=u) for u in winds))
    grid = FlowGrid(
        (1, 1, 1),
        ((0, 1),) * 3,
        ("open", "open", *("closed",) * 4),
    )
    with pytest.raises(ValueError, match="reversal"):
        flow.interval(grid, start, end)

    # A partial request that excludes the unresolved crossing still works.
    near_start = winds[0] == -1
    speeds = (-1e-20, 1) if near_start else (1, -1e-20)
    flow = changing((1, 2), tuple(profile(u=u) for u in speeds))
    first, last = (1.5, 2) if near_start else (1, 1.5)
    assert flow.interval(grid, first, last).end == last


def test_parcel_replay_and_steady_dune(tmp_path, device):
    """Recover the integrated rotating wind and sampled wet-growth forcing."""
    flow = changing(
        (0, 2, 4), (profile(u=2), profile(u=0, v=2, q=0.01), profile(u=-2))
    )
    aerosol = ParcelInitialState(
        np.array([7e-8]), np.array([1e7]), 0.5, 1e5, 290, 0.006
    )
    track, trace = flow.parcel_trace(
        "parcel", [0, 0, 0.5], [0, 1, 3, 4], aerosol, provenance="rotating wind"
    )
    np.testing.assert_allclose(
        track.xyz[:, :2], [[0, 0], [1.5, 0.5], [2, 2], [1.5, 3.5], [0, 4]]
    )
    np.testing.assert_allclose(trace.vapor, [0.006, 0.008, 0.010, 0.008, 0.006])
    trace.save(tmp_path / "parcel.csv")
    loaded = ParcelTrace.load(tmp_path / "parcel.csv")
    direct = replay(trace, max_step=0.01, device=device)
    cpu = replay(trace, max_step=0.01, device="cpu")
    np.testing.assert_allclose(direct.wet_radius, cpu.wet_radius, rtol=1e-10)
    np.testing.assert_allclose(
        direct.water_restored, cpu.water_restored, rtol=1e-10, atol=1e-14
    )
    assert np.max(direct.wet_radius) > 1.1 * direct.wet_radius[0, 0]
    for i in (1, 3):
        before = replay(loaded, max_step=0.01, stop_index=i, device=device)
        resumed = replay(
            loaded, max_step=0.01, checkpoint=before.checkpoint, device=device
        )
        np.testing.assert_allclose(
            resumed.wet_radius[-1], direct.wet_radius[-1], rtol=1e-13
        )
    seq = changing((0, 4), (profile((0, 10)),) * 2).sequence

    def dune(p):
        return FlowFactory().get_strategy(
            "dune", dict(sounding=p, height=2, width=4, lid=10)
        )

    base, changing_dune = dune(seq.profiles[0]), dune(seq)
    args = ("parcel", [-2, 0, 4], [0, 1, 4], aerosol)
    baseline, _ = base.parcel_trace(*args, provenance="steady")
    tracked, _ = changing_dune.parcel_trace(*args, provenance="sequence")
    np.testing.assert_allclose(tracked.xyz, baseline.xyz, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(
        base.sample(tracked.xyz, 1, device=device),
        changing_dune.sample(tracked.xyz, 1, device=device),
    )


def test_invalid_sounding_sequences():
    """Fail before a step on invalid times, coverage or provenance."""
    p = profile()
    for times in ((1, 1), (1, 0), (0, np.nan)):
        with pytest.raises(ValueError):
            changing(times, (p, p))
    with pytest.raises(ValueError):
        changing((0, 1), (p, profile((2, 3))))
    with pytest.raises(ValueError):
        SoundingSequence((0, 1), (p, p), "", "source")


def test_csv_order_and_column_units(tmp_path):
    """Read a long-form table only when both times and heights are ordered."""
    table = tmp_path / "sounding.csv"
    header = (
        "time_s,height_m,temperature_K,pressure_Pa,vapor_kg_per_kg_dry_air,"
        "east_m_s,north_m_s"
    )

    def load(h, times):
        rows = [f"{t},{z},290,100000,.006,1,2" for t, z in times]
        table.write_text("\n".join([h, *rows]) + "\n")
        return SoundingSequence.from_csv(
            table, time_origin="release", provenance="test profile"
        )

    rows = [(0, 0), (0, 2), (1, 0), (1, 2)]
    assert load(header, rows).times == (0, 1)
    for h, values in (
        (header.replace("pressure_Pa", "pressure_hPa"), rows),
        (header, rows[2:] + rows[:2]),
        (header, [rows[1], rows[0], *rows[2:]]),
    ):
        with pytest.raises(ValueError):
            load(h, values)


def test_nonsteady_dune_air_and_uniform_grid(device):
    """Changing streamline winds maintain cell divergence and uniform tracer."""
    seq = changing(
        (0, 2, 4),
        (
            profile((0, 10), u=2),
            profile((0, 10), u=-1, q=0.007),
            profile((0, 10), u=1, q=0.008),
        ),
    ).sequence
    flow = FlowFactory().get_strategy(
        "dune", dict(sounding=seq, height=2, width=4, lid=10)
    )
    edges = np.linspace(-10, 10, 9)
    bed = tuple(2 * np.exp(-0.5 * (edges / 4) ** 2))
    grid = FlowGrid(
        (8, 1, 5),
        ((-10, 10), (0, 1), (0, 10)),
        ("open", "open", *("closed",) * 4),
        bed,
    )
    forcing = GridReplay.record(
        grid, flow, [0, 4], device=device, provenance=seq.provenance
    )
    np.testing.assert_allclose(forcing.times, [0, 4 / 3, 2, 3, 4])
    run = GridRun(
        forcing,
        InventoryLayout(("tracer",)),
        grid.volume[:, None],
        inlet=1.0,
        device=device,
    )
    for frame in forcing.frames:
        np.testing.assert_allclose(frame.transfer.sum(axis=1), 0, atol=1e-13)
        run.advance()
        np.testing.assert_allclose(run.snapshot()["state"][:, 0], grid.volume)


def test_changing_dune_with_emission_and_dispersion(tmp_path, device):
    """A gust, turbulent jumps and restart share one source and particle clock."""
    from particula.coupling.flows import DirectionalMixing
    from particula.coupling.particle_dispersion import ParticleDispersion
    from particula.coupling.surface_emission import (
        BedPatch,
        DustClass,
        SurfaceEmission,
    )

    sequence = changing(
        (0, 2, 4), (profile((0, 8)), profile((0, 8), u=-2), profile((0, 8)))
    ).sequence
    flow = FlowFactory().get_strategy(
        "dune", dict(sounding=sequence, height=1.5, width=3, lid=8)
    )
    x = np.linspace(-6, 6, 7)
    grid = FlowGrid(
        (6, 2, 4),
        ((-6, 6), (-2, 2), (0, 8)),
        ("open", "open", "periodic", "periodic", "deposit", "closed"),
        tuple(1.5 * np.exp(-0.5 * (x / 3) ** 2)),
    )
    history = GridReplay.record(
        grid,
        flow,
        [0, 4],
        DirectionalMixing((0.3, 0.2, 0.1)),
        device=device,
        provenance=sequence.provenance,
    )
    dust = DustClass("fine", 0.05, 1e-7, 4e-6, 2600.0, (1.0,), slip=0.05)
    patch = BedPatch(
        "crest", int(np.ravel_multi_index((3, 0, 0), grid.shape)), 1.0, (2e-5,)
    )
    surface = SurfaceEmission(
        history,
        flow,
        [patch],
        [dust],
        ("mineral",),
        drag_coefficient=0.01,
        reference_height=0.5,
        ejection_height=0.25,
        representation="resolved",
        device=device,
    )

    def fresh():
        return GridRun(
            history,
            InventoryLayout(("gas",)),
            np.zeros((len(grid.volume), 1)),
            surface=surface,
            dispersion=ParticleDispersion(seed=13, max_step=0.1),
            device=device,
        )

    a = fresh()
    a.advance()
    path = tmp_path / "gust.npz"
    a.checkpoint(path)
    b = fresh()
    b.restore(path)
    for _ in history.frames[a.index :]:
        a.advance()
        b.advance()
    for k, v in a.snapshot().items():
        np.testing.assert_array_equal(b.snapshot()[k], v)
    budget = b.budget()
    assert np.sum(surface.emitted) > 0
    kg = sum(budget[k][-1] for k in ("airborne", "deposited", "escaped"))
    np.testing.assert_allclose(
        budget["surface_bed_kg"][0, 0] + kg,
        patch.available[0],
        rtol=1e-13,
        atol=1e-18,
    )
