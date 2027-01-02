"""Event-order, migration, capacity and restart controls in physical metres."""

import math
import sys
from dataclasses import replace
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from particula.dynamics import parcel_motion
from particula.dynamics.parcel_cluster import ParcelCluster
from particula.dynamics.parcel_motion import (
    MotionState,
    Particle,
    advance_motion,
)
from particula.dynamics.tests.parcel_fixtures import (  # noqa: F401
    parcel_device_fixture,
    parcel_trace_fixture,
)
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_via_system_state,
)
from particula.util.constants import STANDARD_GRAVITY


def column(trace, shape=(1, 1, 2)):
    """Unit-width grid with one distinct ID per motion cell."""
    return ParcelCluster.regular(
        {
            str(i): replace(trace, parcel_id=str(i))
            for i in range(np.prod(shape))
        },
        shape=shape,
        widths=(1.0, 1.0, 1.0),
    )


def tracer(name, cell, position):
    """A dilute resolved tracer in the creeping-flow regime."""
    return Particle(
        name, cell, position, 1e-6, 1000.0, 3.0, (2e-15, 2.2e-15), -1.0
    )


def test_short_flight_starts_at_terminal_slip(trace, device):
    """Apply the full downward slip even in the first microsecond."""
    particle = tracer("A", "0", (0.5, 0.5, 0.001))
    result = advance_motion(
        column(trace),
        MotionState(0.0, (particle,)),
        duration=1e-6,
        air_velocity=(0.0, 0.0, 0.0),
        capacity=1,
        device=device,
    )
    # At 288.15 K and 101325 Pa, viscosity is 1.78930e-5 Pa s and
    # Cunningham correction is 1.08001. The response time is 13.4 µs.
    response_time = 2 * 1000 * (1e-6) ** 2 * 1.08001 / (9 * 1.78930e-5)
    expected_drop = STANDARD_GRAVITY * response_time * 1e-6
    drop = particle.position[2] - result.particles[0].position[2]
    assert drop == pytest.approx(expected_drop, rel=1e-5, abs=0)


def test_moving_frame_crossing_restart_and_capacity(trace, device, tmp_path):
    """Cross at relative speed and reject a full target transactionally."""
    cluster = column(trace, (3, 1, 1))
    initial = MotionState(0.0, (tracer("A", "0", (0.5, 0.5, 0.5)),))
    opts = dict(
        air_velocity=(2.0, 0.0, 0.0),
        mesh_velocity=(1.0, 0.0, 0.0),
        capacity=1,
        device=device,
    )
    at_face = advance_motion(cluster, initial, duration=0.5, **opts)
    assert at_face.particles[0].cell == "1"
    assert at_face.events[0].time == 0.5
    at_face.save(tmp_path / "motion.json")
    restored = MotionState.load(tmp_path / "motion.json")
    full = advance_motion(cluster, initial, duration=2.0, **opts)
    continued = advance_motion(cluster, restored, duration=1.5, **opts)
    np.testing.assert_array_equal([e.time for e in full.events], [0.5, 1.5])
    assert full.events == continued.events
    np.testing.assert_allclose(
        full.particles[0].position, continued.particles[0].position, atol=2e-15
    )
    assert full.particles[0].position[0] == 4.5
    assert [e.destination for e in full.events] == ["1", "2"]
    occupied = replace(
        initial,
        particles=(*initial.particles, tracer("B", "1", (1.5, 0.5, 0.5))),
    )
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(
            cluster,
            occupied,
            duration=0.75,
            **{
                **opts,
                "air_velocity": {
                    "0": (2.0, 0.0, 0.0),
                    "1": (1.0, 0.0, 0.0),
                    "2": (1.0, 0.0, 0.0),
                },
            },
        )
    assert occupied.particles[0].cell == "0" and not occupied.events
    with pytest.raises(ValueError, match="geometry"):
        advance_motion(
            cluster,
            restored,
            duration=0.5,
            **{**opts, "mesh_velocity": (0.0, 0.0, 0.0)},
        )
    with pytest.raises(ValueError, match="gradients"):
        advance_motion(cluster, initial, duration=0.5, gradient=True, **opts)


@pytest.mark.parametrize("mode", ["open", "deposit", "periodic", "retain"])
def test_boundary_ledgers(trace, device, mode):
    """Retain or account for every represented particle at the boundary."""
    cluster = column(trace, (2, 1, 1))
    p = tracer("A", "1", (1.5, 0.5, 0.5))
    out = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=0.75,
        air_velocity=(1.0, 0.0, 0.0),
        capacity=1,
        device=device,
        boundaries={("1", 0, 1): mode},
    )
    (event,) = out.events
    assert event.kind == mode and event.time == 0.5
    assert (event.record.count, event.record.masses, event.record.charge) == (
        p.count,
        p.masses,
        p.charge,
    )
    if mode in ("open", "deposit"):
        assert not out.particles and event.destination is None
    else:
        assert out.particles[0].position[0] == (
            0.25 if mode == "periodic" else 2.0
        )


@pytest.mark.parametrize(
    ("count", "offset"), [(128, -0.375), (128, 0.375), (127, 0.375)]
)
def test_open_exits_preserve_flight_time(
    trace, device, tmp_path, count, offset
):
    """Independent departures must not add or subtract travel at a large epoch."""
    epoch = float(2**30)
    tick = 2.0**-22
    cluster = ParcelCluster.custom(
        {"a": replace(trace, parcel_id="a")},
        centers={"a": (-1.0, 0.5, 0.5)},
        bounds={"a": ((-2.0, 0.0, 0.0), (0.0, 1.0, 1.0))},
    )
    opts = dict(
        air_velocity=(1.0, 0.0, 0.0),
        capacity=count + 1,
        boundaries={("a", 0, 1): "open"},
        device=device,
    )
    # At 1 m/s all horizontal distances and flight times are binary
    # fractions. Only the absolute event timestamps need rounding.
    distance = 1.5 + 32 * tick
    target = Particle(
        "target",
        "a",
        (-distance, 0.5, 0.5),
        5e-6,
        1000.0,
        5.0,
        (3e-15, 7e-15),
        -4.0,
    )
    # With 127 exits the last departure falls between clock ticks, so
    # the final displacement also needs the unrounded time remaining.
    gap = 2.0**-7 + offset * tick
    peers = tuple(
        replace(target, id=str(i), position=(-i * gap, 0.5, 0.5))
        for i in range(1, count + 1)
    )
    initial = MotionState(epoch, (target, *peers))
    end = advance_motion(cluster, initial, duration=1.5, **opts)
    assert end.time == epoch + 1.5
    (survivor,) = end.particles
    assert survivor.position[0] == -32 * tick
    assert survivor == replace(target, position=survivor.position)
    assert [(e.particle, e.time) for e in end.events] == [
        (p.id, epoch + i * gap) for i, p in enumerate(peers, 1)
    ]

    end.save(tmp_path / "motion.json")
    restored = MotionState.load(tmp_path / "motion.json")
    continued = advance_motion(cluster, restored, duration=64 * tick, **opts)
    reversed_start = MotionState(epoch, (*reversed(peers), target))
    full = advance_motion(
        cluster, reversed_start, duration=1.5 + 64 * tick, **opts
    )
    for result in (continued, full):
        assert not result.particles
        assert result.events[:-1] == end.events
        exit_event = result.events[-1]
        assert exit_event.particle == target.id
        assert exit_event.kind == "open" and exit_event.destination is None
        assert exit_event.time == epoch + distance
        assert exit_event.record.position[0] == 0.0
        assert exit_event.record == replace(
            target, position=exit_event.record.position
        )


def _unit_flight(trace, device, epoch, duration, mode="open", peers=()):
    """Move east at 1 m/s from the middle of a unit cell."""
    target = tracer("a", "0", (0.5, 0.5, 0.5))
    return advance_motion(
        column(trace, (1, 1, 1)),
        MotionState(epoch, (target, *peers)),
        duration=duration,
        air_velocity=(1.0, 0.0, 0.0),
        capacity=1 + len(peers),
        boundaries={("0", 0, 1): mode},
        device=device,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.longdouble])
@pytest.mark.parametrize(
    ("mode", "expected"), [("retain", 1.0), ("periodic", 0.0)]
)
def test_motion_at_numpy_endpoint(trace, device, dtype, mode, expected):
    """Recheck a retained or wrapped particle at the accepted endpoint."""
    end = _unit_flight(trace, device, 0.0, dtype(0.5), mode)
    assert end.time == 0.5
    assert end.particles[0].position[0] == expected
    assert [(e.kind, e.time) for e in end.events] == [(mode, 0.5)]


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_motion_duration_does_not_narrow_epoch(trace, device, dtype):
    """Keep a narrow duration from rounding the epoch backwards."""
    epoch = float(2**30 + 1)
    end = _unit_flight(trace, device, epoch, dtype(0.5))
    assert end.time == epoch + 0.5
    assert not end.particles
    assert end.events[0].time == end.time


@pytest.mark.parametrize(
    ("dtype", "epoch"), [(np.float16, 2049.0), (np.float32, float(2**30 + 1))]
)
def test_motion_array_duration_restart(trace, device, dtype, epoch):
    """A scalar array must reach the retaining wall and restart there."""
    end = _unit_flight(
        trace, device, epoch, np.array(0.5, dtype=dtype), "retain"
    )
    assert float(end.time) - epoch == 0.5
    assert end.particles[0].position[0] == 1.0
    assert end.retained == (("a", 0, 1),)
    continued = advance_motion(
        column(trace, (1, 1, 1)),
        end,
        duration=0.25,
        air_velocity=(1.0, 0.0, 0.0),
        capacity=1,
        boundaries={("0", 0, 1): "retain"},
        device=device,
    )
    assert continued.particles[0].position[0] == 1.0
    assert continued.events == end.events


@pytest.mark.parametrize("array", [False, True])
def test_motion_extended_endpoint(trace, device, array):
    """Travel a half tick only when the endpoint retains that interval."""
    epoch = float(2**30)
    half_tick = 2.0**-23
    rounded = _unit_flight(trace, device, epoch, half_tick)
    assert rounded.time == epoch
    assert rounded.particles[0].position[0] == 0.5

    duration = np.longdouble(half_tick)
    if epoch + duration == epoch:
        pytest.skip("longdouble has no extra precision on this platform")
    if array:
        duration = np.array(duration)
    peer = tracer("b", "0", (1.0 - half_tick / 2, 0.5, 0.5))
    for peers in ((), (peer,)):
        end = _unit_flight(trace, device, epoch, duration, peers=peers)
        assert end.time - epoch == duration
        assert [e.particle for e in end.events] == [p.id for p in peers]
        assert end.particles[0].position[0] == 0.5 + duration


def _slide_cluster(trace, rim=0.0, *, other=None):
    """Connect a to b at y=0, then b to c starting at the given height."""
    bounds = {
        "a": ((-1.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        "b": ((-1.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
        "c": ((0.0, rim, 0.0), (1.0, 1.0, 1.0)),
    }
    if other is not None:
        bounds["d"] = ((0.0, 2.0, 0.0), (other, 3.0, 1.0))
    return _motion_cluster(trace, bounds)


def _motion_cluster(trace, bounds):
    """Use the same reference air in each box."""
    return ParcelCluster.custom(
        {k: replace(trace, parcel_id=k) for k in bounds},
        centers={k: np.mean(box, axis=0) for k, box in bounds.items()},
        bounds=bounds,
    )


@pytest.mark.parametrize("stop", ["inside", "export", "beyond_float64"])
def test_motion_extended_slide(trace, device, stop):
    """Retain, transfer twice at the rim, then stop inside or leave."""
    particle = tracer("p", "a", (-0.25, -0.5, 0.5))
    wind = {"a": (1, 1, 0), "b": (1, 1, 0), "c": (1, 0, 0)}
    duration = np.longdouble(0.75) + 2.0**-54
    if stop == "export":
        duration = np.longdouble(2)
    elif stop == "beyond_float64":
        if np.finfo(np.longdouble).maxexp <= sys.float_info.max_exp:
            pytest.skip("longdouble has no extra range on this platform")
        duration = np.longdouble(sys.float_info.max) * 2
        # No competing face hit while sliding in b. Only the opening
        # sets the next time, even for a very distant checkpoint.
        slip = get_particle_settling_velocity_via_system_state(
            particle.radius, particle.density, 288.15, 101325.0
        )
        wind = {"a": (1, 1, slip), "b": (1, 0, slip), "c": (1, 0, slip)}
    end = advance_motion(
        _slide_cluster(trace),
        MotionState(0.0, (particle,)),
        duration=duration,
        air_velocity=wind,
        capacity=1,
        boundaries={("c", 0, 1): "open"},
        device=device,
    )
    expected = [
        (0.25, "a", "a", 0),
        (0.5, "a", "b", 1),
        (0.5, "b", "c", 0),
    ]
    if stop != "inside":
        expected.append((1.5, "c", None, 0))
        assert not end.particles
    else:
        assert end.particles[0].cell == "c"
        assert end.particles[0].position[0] == duration - 0.5
    assert [
        (e.time, e.source, e.destination, e.axis) for e in end.events
    ] == expected


@pytest.mark.parametrize("rim", [2.0**-25, 5 * 2.0**-25])
@pytest.mark.parametrize("offset", [-(2.0**-26), 0.0, 2.0**-26])
@pytest.mark.parametrize("occupied", [False, True])
def test_slide_extended_endpoint(trace, device, rim, offset, occupied):
    """Resolve a slide just before, on or after a sub-tick checkpoint."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    epoch = float(2**30)
    duration = np.longdouble(0.5 + rim + offset)
    particle = tracer("p", "a", (-0.25, -0.5, 0.5))
    # The receiver's occupant exits exactly when p reaches the opening.
    peer = tracer("q", "c", (0.5 - rim, 0.5, 0.5))
    end = advance_motion(
        _slide_cluster(trace, rim),
        MotionState(epoch, (particle, peer) if occupied else (particle,)),
        duration=duration,
        air_velocity={"a": (1, 1, 0), "b": (1, 1, 0), "c": (1, 0, 0)},
        capacity=1,
        boundaries={("c", 0, 1): "open"},
        device=device,
    )
    assert end.time - epoch == duration
    assert all(epoch <= event.time <= end.time for event in end.events)
    survivor = end.particles[0]
    assert survivor.id == "p"
    if occupied:
        assert [e.kind for e in end.events if e.particle == "q"] == (
            [] if offset < 0 else ["open"]
        )
    if offset < 0:
        assert survivor.cell == "b"
        assert survivor.position[:2] == (0.0, rim + offset)
    else:
        assert survivor.cell == "c"
        assert survivor.position[:2] == (offset, rim)


@pytest.mark.parametrize("epoch", [float(2**30), -float(2**30 + 2)])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [-0.125, 0.0, 0.125])
def test_extended_exit_with_unrelated_slide(trace, device, epoch, sign, offset):
    """A tracked slide cannot change another particle's endpoint admission."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    tick = 2.0**-22
    distance = 1.0 + sign * 0.375 * tick
    duration = np.longdouble(distance + offset * tick)
    cluster = _slide_cluster(trace, other=distance)
    slider = tracer("p", "a", (-0.25, -0.5, 0.5))
    target = tracer("q", "d", (0.0, 2.5, 0.5))
    for particles in ((target,), (target, slider)):
        end = advance_motion(
            cluster,
            MotionState(epoch, particles),
            duration=duration,
            air_velocity={
                "a": (1, 1, 0),
                "b": (1, 1, 0),
                "c": (1, 0, 0),
                "d": (1, 0, 0),
            },
            capacity=1,
            boundaries={("d", 0, 1): "open"},
            device=device,
        )
        live = [p for p in end.particles if p.id == "q"]
        exits = [e for e in end.events if e.particle == "q"]
        if offset < 0:
            assert not exits
            assert live[0].position[0] == duration < distance
        else:
            assert not live
            (exit_event,) = exits
            assert exit_event.kind == "open"
            assert epoch <= exit_event.time <= end.time
            assert exit_event.record.position[0] == distance


@pytest.mark.parametrize(
    ("peer_time", "offset", "transfer"),
    [
        (0.1, 0.0, False),
        (0.1, 2.0**-56, False),
        (0.1, -(2.0**-56), False),
        (0.3, -(2.0**-55), False),
        (0.4, 0.0, True),
    ],
)
def test_extended_flight_after_peer_exit(
    trace, device, peer_time, offset, transfer
):
    """An earlier exit cannot shift a later crossing or capacity release."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    bounds = {
        "a": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        "d": ((0.0, 2.0, 0.0), (peer_time, 3.0, 1.0)),
    }
    target = tracer("p", "a", (0.5, 0.5, 0.5))
    peer = tracer("r", "d", (0.0, 2.5, 0.5))
    particles = (target,)
    if transfer:
        bounds["b"] = ((1.0, 0.0, 0.0), (2.0, 1.0, 1.0))
        particles += (tracer("q", "b", (1.5, 0.5, 0.5)),)
    cluster = _motion_cluster(trace, bounds)
    duration = np.longdouble(0.5) + offset
    for group in (particles, (peer, *particles)):
        end = advance_motion(
            cluster,
            MotionState(0.0, group),
            duration=duration,
            air_velocity=(1.0, 0.0, 0.0),
            capacity=1,
            boundaries={
                ("b" if transfer else "a", 0, 1): "open",
                ("d", 0, 1): "open",
            },
            device=device,
        )
        expected = [("r", None, peer_time)] if peer in group else []
        if transfer:
            expected.extend([("p", "b", 0.5), ("q", None, 0.5)])
            assert [(p.id, p.cell) for p in end.particles] == [("p", "b")]
        elif offset >= 0:
            expected.append(("p", None, 0.5))
            assert not end.particles
        else:
            assert [(p.id, p.cell) for p in end.particles] == [("p", "a")]
        assert [
            (e.particle, e.destination, e.time) for e in end.events
        ] == expected


def test_extended_survivor_after_several_exits(trace, device):
    """Round the survivor once when it stops just short of the open face."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    target = tracer("p", "c", (0.5, 0.5, 0.5))
    peers = tuple(
        tracer(str(x), "d", (x, 2.5, 0.5)) for x in (0.04, 0.09, 0.18)
    )
    end = advance_motion(
        _slide_cluster(trace, other=0.5),
        MotionState(0.0, (target, *peers)),
        duration=np.longdouble(0.5) - 2.0**-56,
        air_velocity=(1.0, 0.0, 0.0),
        capacity=3,
        boundaries={("c", 0, 1): "open", ("d", 0, 1): "open"},
        device=device,
    )
    assert [e.particle for e in end.events] == [p.id for p in reversed(peers)]
    (survivor,) = end.particles
    assert survivor.id == target.id
    assert survivor.position[0] == 1.0


@pytest.mark.parametrize("capacity", [0, 1])
def test_extended_rim_after_peer_exits(trace, device, capacity):
    """Take the lower-ID patch at a shared rim despite earlier exits."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0.0, 0.0, 0.0), (1.0, 2.0, 1.0)),
            "b": ((1.0, 0.0, 0.0), (2.0, 1.0, 1.0)),
            "c": ((1.0, 1.0, 0.0), (2.0, 2.0, 1.0)),
            "d": ((0.0, 3.0, 0.0), (0.5, 4.0, 1.0)),
        },
    )
    target = tracer("p", "a", (0.5, 0.5, 0.5))
    peers = tuple(
        tracer(str(x), "d", (x, 3.5, 0.5)) for x in (0.04, 0.09, 0.18)
    )
    slip = get_particle_settling_velocity_via_system_state(
        target.radius, target.density, 288.15, 101325.0
    )
    wind = {k: (1, int(k == "a"), slip) for k in cluster.bounds}
    for group in ((target,), (target, *peers)):
        end = advance_motion(
            cluster,
            MotionState(0.0, group),
            duration=np.longdouble(0.5),
            air_velocity=wind,
            capacity={"a": 1, "b": 1, "c": capacity, "d": 3},
            boundaries={("d", 0, 1): "open"},
            device=device,
        )
        (survivor,) = end.particles
        assert survivor.cell == "b"
        impact = end.events[-1]
        assert (impact.particle, impact.destination, impact.time) == (
            "p",
            "b",
            0.5,
        )
        assert impact.record.position[:2] == (1.0, 1.0)


@pytest.mark.parametrize("peer_mode", ["open", "retain"])
@pytest.mark.parametrize("offset, destination", [(0, "c"), (1, "b"), (2, "b")])
def test_ordinary_rim_after_peer_contact(
    trace, device, peer_mode, offset, destination
):
    """An unrelated event cannot round an exact rim hit into another patch."""
    tick = math.ulp(1.0)
    arrival = 1.5 + tick
    earlier = 0.25 + tick / 2
    rim = 1.5 + 2 * tick
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-2.0, 0.0, 0.0), (0.0, 2.5, 1.0)),
            "b": ((0.0, rim, 0.0), (2.0, 2.5, 1.0)),
            "c": ((0.0, 0.0, 0.0), (2.0, rim, 1.0)),
            "d": ((-1.0, 3.0, 0.0), (0.0, 4.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-arrival, offset * tick, 0.5))
    q = tracer("q", "d", (-earlier, 3.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # Subtracting the earlier time rounds the remaining duration to
    # 1.25 s. Adding it back would put the middle case below the rim.
    y = arrival + offset * tick
    for group in ((p,), (p, q), (q, p)):
        end = advance_motion(
            cluster,
            MotionState(0.0, group),
            duration=2.0,
            air_velocity={
                k: (1.0, float(k == "a"), slip) for k in cluster.bounds
            },
            capacity=1,
            boundaries={("d", 0, 1): peer_mode},
            device=device,
        )
        assert [(e.particle, e.time) for e in end.events] == (
            ([("q", earlier)] if q in group else []) + [("p", arrival)]
        )
        hit = end.events[-1]
        assert hit.destination == destination
        assert hit.record == replace(p, position=(0.0, y, 0.5))
        assert end.particles[0] == replace(
            p, cell=destination, position=(2.0 - arrival, y, 0.5)
        )


@pytest.mark.parametrize("offset", [-1, 0, 15, 16, 17])
def test_ordinary_cutoff_after_peer_transfer(trace, device, offset):
    """An open or retained peer leaves the 16-spacing cutoff unchanged."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (4, 1, 1)),
            "b": ((4, 0, 0), (6, 1, 1)),
            "d": ((-1, 0, 2), (0, 1, 3)),
            "e": ((0, 0, 2), (1, 1, 3)),
        },
    )
    p = tracer("p", "a", (1, 0.5, 0.5))
    # After the transfer, another 2^-54 s elapses before the wall.
    # The sum lies between float64 clocks and needs its low part.
    r = tracer("r", "d", (-0.5 - 2.0**-52, 0.5, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1, 0, slip) for k in cluster.bounds}
    wind["e"] = (2.0**54, 0, slip)
    duration = 3.0 - offset * math.ulp(3.0)
    expected = [("b", min(3.0, duration))] if offset <= 16 else []
    for group, wall in (((p,), "open"), ((p, r), "open"), ((r, p), "retain")):
        end = advance_motion(
            cluster,
            MotionState(0.0, group),
            duration=duration,
            air_velocity=wind,
            capacity=1,
            boundaries={("e", 0, 1): wall},
            device=device,
        )
        assert [
            (e.destination, e.time) for e in end.events if e.particle == "p"
        ] == expected
        assert end.particles[0].cell == ("b" if expected else "a")


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("cross", [False, True])
def test_ordinary_displacement_after_peer_retain(trace, device, restart, cross):
    """A peer's flight start cannot change rounding on the selected device."""
    dt = 1 - 2.0**-27
    face = dt if cross else 1.0
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (face, 2, 1)),
            "b": ((face, 0, 0), (2, 1, 1)),
            "c": ((face, 1, 0), (2, 2, 1)),
            "d": ((0, 0, 2), (1, 1, 3)),
        },
    )
    p = tracer("p", "a", (0, math.nextafter(2.0**-53, 1.0), 0.5))
    r = tracer("r", "d", (0.5, 0.5, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1, 0, slip) for k in cluster.bounds}
    wind["a"] = (1, 1 + 2.0**-27, slip)

    def step(group, policy, full=None):
        boundaries = {("d", 0, 1): policy}
        state = MotionState(0.0, group)
        if restart:
            state = advance_motion(
                cluster,
                state,
                duration=np.longdouble(1 + 2.0**-32),
                air_velocity=(0, 0, slip),
                capacity=1,
                boundaries=boundaries,
                device=device,
            )
        result = advance_motion(
            cluster,
            state,
            duration=dt,
            air_velocity=wind,
            capacity={k: int(k != full) for k in cluster.bounds},
            boundaries=boundaries,
            device=device,
        )
        return result.particles[0], tuple(
            e for e in result.events if e.particle == "p"
        )

    # A fused multiply-add rounds y to 1. Separate operations give the
    # next float above 1. Both must agree with the device's solo flight.
    solo = step((p,), "retain")
    target, events = solo
    y = target.position[1]
    assert y in (1.0, math.nextafter(1.0, 2.0))
    if cross:
        assert target.cell == ("b" if y == 1.0 else "c")
        assert events[0].destination == target.cell
    else:
        assert target.cell == "a"
        assert not events
    for group in ((p, r), (r, p)):
        assert step(group, "open") == solo
        assert step(group, "retain") == solo
        if cross:
            other = "c" if target.cell == "b" else "b"
            assert step(group, "retain", other) == solo
            with pytest.raises(ValueError, match="capacity"):
                step(group, "retain", target.cell)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("duration", [0.3125, 0.4375])
@pytest.mark.parametrize("order", ["alone", "first", "last", "retain"])
def test_ordinary_flight_with_overflowing_distance(
    trace, device, sign, duration, order
):
    """A long displacement can cancel the start to a finite coordinate."""
    limit = sys.float_info.max
    wall = 0.75 * limit
    earlier = 0.15625 * limit
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-wall, 0.0, 0.0), (wall, 1.0, 1.0)),
            "d": ((-0.25 * limit, 2.0, 0.0), (0.0, 3.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-sign * wall, 0.5, 0.5))
    q = tracer("q", "d", (-earlier, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    group = {"alone": (p,), "first": (p, q), "last": (q, p), "retain": (p, q)}[
        order
    ]
    state = MotionState(0.0, group)
    end = advance_motion(
        cluster,
        state,
        duration=duration * limit,
        air_velocity={"a": (sign * 4.0, 0, slip), "d": (1, 0, slip)},
        capacity=1,
        boundaries={
            ("a", 0, sign): "open",
            ("d", 0, 1): "retain" if order == "retain" else "open",
        },
        device=device,
    )
    assert state == MotionState(0.0, group)
    assert end.time == duration * limit
    expected = [("q", earlier)] if q in group else []
    if duration < 0.375:
        # Subtract in seconds first so the test never forms 1.25 * limit.
        x = sign * 4 * (end.time - wall / 4)
        assert end.particles[0] == replace(p, position=(x, 0.5, 0.5))
    else:
        expected.append(("p", wall / 2))
        assert all(particle.id != "p" for particle in end.particles)
        assert end.events[-1].record == replace(
            p, position=(sign * wall, 0.5, 0.5)
        )
    assert [(e.particle, e.time) for e in end.events] == expected


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("transfer, offset", [(False, 0), (True, 0), (True, 4)])
@pytest.mark.parametrize("slide", [False, True])
def test_exit_at_outermost_face(trace, device, sign, transfer, offset, slide):
    """The rounded duration times speed can exceed the last finite wall."""
    limit = sys.float_info.max
    left, right = sorted(((offset - 4) * sign, offset * sign))
    low, high = sorted((offset * sign, sign * limit))
    cluster = _motion_cluster(
        trace,
        {
            "a": ((left, 0, 0), (right, 1, 1)),
            "b": ((low, 0, 0), (high, 1, 1)),
            "d": ((-1, 0, 2), (0, 0.45 * limit, 3)),
            "e": ((0, 0.38 * limit, 2), (2, 0.45 * limit, 3)),
        },
    )
    p = tracer(
        "p",
        "a" if transfer else "b",
        ((offset - 3) * sign if transfer else 0.0, 0.5, 0.5),
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    r = tracer("r", "d", (0.0, 0.0, 2.5))
    group = (p, r) if slide else (p,)
    retained = (("r", 0, 1),) if slide else ()
    wind = {k: (3 * sign, 0, slip) for k in ("a", "b")}
    wind.update(d=(1, 1, slip), e=(0, 0, slip))
    end = advance_motion(
        cluster,
        MotionState(0.0, group, retained=retained),
        duration=0.4 * limit,
        air_velocity=wind,
        capacity=1,
        boundaries={("b", 0, sign): "open"},
        device=device,
    )
    assert [q.cell for q in end.particles] == (["e"] if slide else [])
    events = [e for e in end.events if e.particle == "p"]
    assert [(e.kind, e.time) for e in events] == (
        ([("cross", 1.0)] if transfer else []) + [("open", limit / 3)]
    )
    assert events[-1].record == replace(
        p, cell="b", position=(sign * limit, 0.5, 0.5)
    )


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("clock", ["zero", "large", "upper", "lower"])
def test_tracked_corner_with_earlier_slide(trace, device, sign, clock):
    """Rounding both hits to the same time cannot overflow the open face."""
    limit = sys.float_info.max
    unit = math.ulp(limit)
    top = sign * (limit - 100 * unit)
    low, high = sorted((0.0, top))
    epoch, tick = {
        "zero": (0.0, 1.0),
        "large": (2.0**52, 1.0),
        "upper": (limit - 19 * unit, unit),
        "lower": (-limit, unit),
    }[clock]
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-4, low, 0), (0, high, 1)),
            "d": ((-1, 0, 2), (0, 15, 3)),
            "e": ((0, 1, 2), (2, 15, 3)),
        },
    )
    p = tracer("p", "a", (-3.25, sign * (limit - 1636 * unit), 0.5))
    r = tracer("r", "d", (0.0, 0.0, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # y reaches the open wall at 3 ticks. If x is retained first at
    # 3.25 ticks, extrapolating y to that instant overshoots by 128 units.
    for group in ((p,), (p, r)):
        retained = (("r", 0, 1),) if r in group else ()
        end = advance_motion(
            cluster,
            MotionState(epoch, group, retained=retained),
            duration=3 * tick,
            capacity=1,
            device=device,
            air_velocity={
                "a": (1 / tick, sign * 512 * (unit / tick), slip),
                "d": (1 / tick, 1 / tick, slip),
                "e": (0, 0, slip),
            },
            boundaries={("a", 1, sign): "open"},
        )
        events = [e for e in end.events if e.particle == "p"]
        assert [e.kind for e in events] == (
            ["open"] if not epoch else ["retain", "open"]
        )
        assert all(e.time == epoch + 3 * tick for e in events)
        assert events[-1].record == replace(
            p, position=(-0.25 if not epoch else 0.0, top, 0.5)
        )
        assert [q.cell for q in end.particles] == (["e"] if r in group else [])


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("mode", ["ordinary", "limit", "wide"])
def test_outermost_corner_with_later_slide(trace, device, sign, mode):
    """A later opening cannot change a finite retained and open corner."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    x0, x1 = sorted((-2 * sign * tick, sign * limit))
    y0, y1 = sorted((0.0, sign * limit))
    cluster = _motion_cluster(
        trace,
        {
            "a": ((x0, y0, 0), (x1, y1, 1)),
            "d": ((-1, 0, 2), (0, 0.45 * limit, 3)),
            "e": ((0, 0.38 * limit, 2), (2, 0.45 * limit, 3)),
        },
    )
    p = tracer("p", "a", (-sign * tick, 0.0, 0.5))
    r = tracer("r", "d", (0.0, 0.0, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    duration = {
        "ordinary": 0.4 * limit,
        "limit": 0.75 * limit,
        "wide": np.longdouble(0.4 * limit),
    }[mode]
    # x travels one spacing farther than y. Its later hit rounds to
    # the same time and is processed first by the axis-order rule.
    for group in ((p,), (p, r)):
        retained = (("r", 0, 1),) if r in group else ()
        end = advance_motion(
            cluster,
            MotionState(0.0, group, retained=retained),
            duration=duration,
            capacity=1,
            device=device,
            air_velocity={
                "a": (sign * 3, sign * 3, slip),
                "d": (1, 1, slip),
                "e": (0, 0, slip),
            },
            boundaries={("a", 1, sign): "open"},
        )
        events = [e for e in end.events if e.particle == "p"]
        assert [(e.kind, e.time) for e in events] == [
            ("retain", limit / 3),
            ("open", limit / 3),
        ]
        assert events[-1].record == replace(
            p, position=(sign * limit, sign * limit, 0.5)
        )
        assert [q.cell for q in end.particles] == (["e"] if r in group else [])


def test_extended_flight_with_overflowing_distance(trace, device):
    """A finite time can span a distance too large for the device."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    span = 2.0**1023
    cluster = _motion_cluster(
        trace, {"a": ((-span, 0.0, 0.0), (span, 1.0, 1.0))}
    )
    p = tracer("p", "a", (-span, 0.5, 0.5))
    q = tracer("q", "a", (0.0, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q)),
        duration=np.longdouble(span) * 1.25,
        air_velocity=(2.0, 0.0, slip),
        capacity=2,
        boundaries={("a", 0, 1): "open"},
        device=device,
    )
    assert not end.particles
    assert [(e.particle, e.time) for e in end.events] == [
        ("q", span / 2),
        ("p", span),
    ]


@pytest.mark.parametrize("at_endpoint", [False, True])
def test_extended_capacity_with_different_flight_origins(
    trace, device, at_endpoint
):
    """Two flights reach opposite sides of a full cell at the same time."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    time = 0.75 + 2.0**-53
    entry = 3.0 * 2.0**-56
    departure = 0.125 + 2.0**-54
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-1.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "b": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            "c": ((0.0, -1.0, 0.0), (1.0, 0.0, 1.0)),
            "d": ((0.0, 2.0, 0.0), (departure, 3.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-time, 0.5, 0.5))
    q = tracer("q", "c", (1.0 - time, -entry, 0.5))
    peer = tracer("r", "d", (0.0, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1, int(k == "c"), slip) for k in cluster.bounds}
    for group in ((p, q), (p, q, peer)):
        end = advance_motion(
            cluster,
            MotionState(0.0, group),
            duration=np.longdouble(time if at_endpoint else 1),
            air_velocity=wind,
            capacity=1,
            device=device,
            boundaries={("b", 0, 1): "open", ("d", 0, 1): "open"},
        )
        assert [
            (e.particle, e.destination, e.time)
            for e in end.events
            if e.particle != "r"
        ] == [("q", "b", entry), ("p", "b", time), ("q", None, time)]
        assert [(item.id, item.cell) for item in end.particles] == [("p", "b")]


@pytest.mark.parametrize("steps", [-2, 0, 1, 3, 127, 128, 129])
def test_extended_batch_after_peer_exit(trace, device, steps):
    """Group by the gap at arrival, independent of the last peer exit."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-1.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "b": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            "d": ((0.0, 2.0, 0.0), (0.625, 3.0, 1.0)),
        },
    )
    # At 1 m/s the gap is exactly steps * 2**-55 s. At a 1.125 s
    # endpoint the 16-spacing window ends at 128 of these steps.
    p = tracer("p", "a", (-0.75, 0.5, 0.5))
    q = tracer("q", "b", (0.25 - steps * 2.0**-55, 0.5, 0.5))
    peer = tracer("r", "d", (0.0, 2.5, 0.5))
    opts = dict(
        air_velocity=(1.0, 0.0, 0.0),
        capacity=1,
        device=device,
        boundaries={("b", 0, 1): "open", ("d", 0, 1): "open"},
    )
    for group in ((p, q), (p, q, peer), (peer, q, p)):
        state = MotionState(0.0, group)
        for finish in (0.75, 1.125):
            duration = np.longdouble(finish)
            # A late exit cannot supply a slot past the endpoint, even
            # within the grouping window.
            if steps > 128 or (finish == 0.75 and steps > 0):
                with pytest.raises(ValueError, match="destination capacity"):
                    advance_motion(cluster, state, duration=duration, **opts)
                assert state == MotionState(0.0, group)
                continue
            end = advance_motion(cluster, state, duration=duration, **opts)
            assert [
                (e.particle, e.destination, e.time)
                for e in end.events
                if e.particle != "r"
            ] == [("p", "b", 0.75), ("q", None, 0.75)]
            assert [(item.id, item.cell) for item in end.particles] == [
                ("p", "b")
            ]


def test_extended_batch_with_unrelated_slide(trace, device):
    """A slide must preserve a true tie between different flight origins."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    epoch = 2.0**-53
    face = 2.0**-54
    entry = 3.0 * 2.0**-56
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-1.0, 0.0, 0.0), (face, 1.0, 1.0)),
            "b": ((face, 0.0, 0.0), (1.0, 1.0, 1.0)),
            "c": ((face, -1.0, 0.0), (1.0, 0.0, 1.0)),
            "d": ((-1.0, 2.0, 0.0), (0.0, 3.0, 1.0)),
            "e": ((-1.0, 3.0, 0.0), (0.0, 4.0, 1.0)),
            "f": ((0.0, 3.0, 0.0), (1.0, 4.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-0.75, 0.5, 0.5))
    q = tracer("q", "c", (0.25 - face, -entry, 0.5))
    slider = tracer("r", "d", (-0.25, 2.5, 0.5))
    wind = {k: (1, int(k in ("c", "d", "e")), 0) for k in cluster.bounds}
    for group in ((p, q), (p, q, slider)):
        end = advance_motion(
            cluster,
            MotionState(epoch, group),
            duration=np.longdouble(1.125),
            air_velocity=wind,
            capacity=1,
            device=device,
            boundaries={("b", 0, 1): "open"},
        )
        time = epoch + 0.75 + face
        assert [
            (e.particle, e.destination, e.time)
            for e in end.events
            if e.particle != "r"
        ] == [("q", "b", epoch + entry), ("p", "b", time), ("q", None, time)]


def test_extended_flight_spans_float64_range(trace, device):
    """A finite absolute crossing need not fit in a float64 elapsed time."""
    if np.finfo(np.longdouble).maxexp <= sys.float_info.max_exp:
        pytest.skip("longdouble has no extra range on this platform")
    span = 2.0**1023
    cluster = _motion_cluster(
        trace, {"a": ((-span, 0.0, 0.0), (span, 1.0, 1.0))}
    )
    p = tracer("p", "a", (-span, 0.5, 0.5))
    q = tracer("q", "a", (0.0, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity=(1.0, 0.0, slip),
        capacity=2,
        boundaries={("a", 0, 1): "open"},
        device=device,
    )
    duration = np.longdouble(span) * 2.25
    for group in ((p,), (p, q)):
        end = advance_motion(
            cluster, MotionState(-span, group), duration=duration, **opts
        )
        assert not end.particles
        expected = [("q", 0.0)] if q in group else []
        assert [(e.particle, e.time) for e in end.events] == [
            *expected,
            ("p", span),
        ]
    # Starting at zero puts the crossing itself beyond float64.
    start = MotionState(0.0, (p,))
    with pytest.raises(ValueError, match="event time"):
        advance_motion(cluster, start, duration=duration, **opts)
    assert start == MotionState(0.0, (p,))


def test_extended_slide_spans_float64_range(trace, device):
    """Apply the same event time limit to a sliding wall opening."""
    if np.finfo(np.longdouble).maxexp <= sys.float_info.max_exp:
        pytest.skip("longdouble has no extra range on this platform")
    span = 2.0**1023
    cluster = _slide_cluster(trace, rim=0.5)
    p = tracer("p", "b", (0.0, 0.0, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0.0, 0.0, slip) for k in cluster.bounds}
    # Reaching the rim takes 2 * span seconds.
    wind["b"] = (1.0, 2.0**-1025, slip)
    opts = dict(
        duration=np.longdouble(span) * 2.25,
        air_velocity=wind,
        capacity=1,
        device=device,
    )
    end = advance_motion(cluster, MotionState(-span, (p,)), **opts)
    assert [(e.destination, e.time) for e in end.events] == [
        ("b", -span),
        ("c", span),
    ]
    start = MotionState(0.0, (p,))
    with pytest.raises(ValueError, match="event time"):
        advance_motion(cluster, start, **opts)
    assert start == MotionState(0.0, (p,))


def test_extended_batch_checks_each_event_time(trace, device):
    """A representable peer cannot hide a crossing beyond float64 time."""
    if np.finfo(np.longdouble).maxexp <= sys.float_info.max_exp:
        pytest.skip("longdouble has no extra range on this platform")
    limit = sys.float_info.max
    tick = math.ulp(limit)
    epoch = limit - tick
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-2.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "b": ((-2.0, 2.0, 0.0), (0.0, 3.0, 1.0)),
        },
    )
    target = tracer("p", "a", (-2.0, 0.5, 0.5))
    peer = tracer("q", "b", (-1.0, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        target.radius, target.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity=(1.0 / tick, 0.0, slip),
        capacity=1,
        boundaries={("a", 0, 1): "open", ("b", 0, 1): "open"},
        device=device,
    )
    duration = np.longdouble(tick) * 3
    valid = advance_motion(
        cluster, MotionState(epoch, (peer,)), duration=duration, **opts
    )
    assert not valid.particles
    assert [(e.particle, e.time) for e in valid.events] == [("q", limit)]
    for group in ((target,), (target, peer), (peer, target)):
        state = MotionState(epoch, group)
        with pytest.raises(ValueError, match="event time"):
            advance_motion(cluster, state, duration=duration, **opts)
        assert state == MotionState(epoch, group)
        # A shorter step excludes p before the timestamp check.
        end = advance_motion(
            cluster, state, duration=np.longdouble(tick), **opts
        )
        assert end.events == (valid.events if peer in group else ())
        assert end.particles == (replace(target, position=(-1.0, 0.5, 0.5)),)


@pytest.mark.parametrize("offset", [2, 15])
def test_float64_window_stops_at_clock_limit(trace, device, offset):
    """Keep an unreached crossing outside the batch near float64 max."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    epoch = limit - offset * tick
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-20.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "b": ((-1.0, 2.0, 0.0), (0.0, 3.0, 1.0)),
        },
    )
    target = tracer("p", "a", (-float(offset + 1), 0.5, 0.5))
    peer = tracer("q", "b", (-1.0, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        target.radius, target.density, 288.15, 101325.0
    )
    for group in ((target,), (target, peer), (peer, target)):
        end = advance_motion(
            cluster,
            MotionState(epoch, group),
            duration=tick,
            air_velocity=(1.0 / tick, 0.0, slip),
            capacity=1,
            device=device,
            boundaries={("a", 0, 1): "open", ("b", 0, 1): "open"},
        )
        assert end.time == epoch + tick
        assert end.particles == (
            replace(target, position=(-float(offset), 0.5, 0.5)),
        )
        expected = [("q", end.time)] if peer in group else []
        assert [(e.particle, e.time) for e in end.events] == expected


@pytest.mark.parametrize("distance", [0.1, 3.0, 3.25, 3.5])
def test_float64_arrival_at_clock_limit(trace, device, distance):
    """Accept both exact and rounded float64 flights ending at the limit."""
    limit = sys.float_info.max
    duration = 3 * math.ulp(limit)
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-4.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "d": ((-1.0, 2.0, 0.0), (0.0, 4.0, 1.0)),
            "e": ((0.0, 3.0, 0.0), (1.0, 4.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-distance, 0.5, 0.5))
    slider = tracer("r", "d", (0.0, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (min(distance, 3.0) / duration, 0.0, slip),
        "d": (1.0, 1.5 / duration, slip),
        "e": (0.0, 0.0, slip),
    }
    for group in ((p,), (p, slider)):
        retained = (("r", 0, 1),) if slider in group else ()
        end = advance_motion(
            cluster,
            MotionState(limit - duration, group, retained=retained),
            duration=duration,
            air_velocity=wind,
            capacity=1,
            boundaries={("a", 0, 1): "open"},
            device=device,
        )
        # A quarter spacing above the limit rounds back onto it. A half
        # spacing cannot be recorded, so this finite step ends inside.
        if distance == 3.5:
            assert all(event.particle != "p" for event in end.events)
            assert end.particles[0] == replace(p, position=(-0.5, 0.5, 0.5))
            continue
        assert end.events[-1].particle == "p"
        assert end.events[-1].time == limit
        assert end.events[-1].kind == "open"
        assert all(item.id != "p" for item in end.particles)


@pytest.mark.parametrize("rim", [3.125, 3.25, 3.375])
@pytest.mark.parametrize("capacity", [1, 2])
def test_clock_limit_slide_order(trace, device, rim, capacity):
    """Resolve entry before, at or after an exit with the same timestamp."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    cluster = _motion_cluster(
        trace,
        {
            "d": ((-1.0, 0.0, 0.0), (0.0, 5.0, 1.0)),
            "b": ((0.0, rim, 0.0), (3.25, 5.0, 1.0)),
        },
    )
    p = tracer("p", "d", (0.0, 0.0, 0.5))
    q = tracer("q", "b", (0.0, 4.0, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "d": (1 / tick, 1 / tick, slip),
            "b": (1 / tick, 0, slip),
        },
        capacity=capacity,
        boundaries={("b", 0, 1): "open"},
        device=device,
    )
    for finish in (limit - 32 * tick, limit):
        state = MotionState(finish - 3 * tick, (p, q), retained=(("p", 0, 1),))
        if capacity == 1 and rim < 3.25:
            with pytest.raises(ValueError, match="destination capacity"):
                advance_motion(cluster, state, duration=3 * tick, **opts)
            assert state.particles == (p, q)
            continue
        result = advance_motion(cluster, state, duration=3 * tick, **opts)
        order = ["q", "p"] if rim > 3.25 else ["p", "q"]
        assert [(e.particle, e.time) for e in result.events] == [
            (name, finish) for name in order
        ]
        assert result.particles == (
            replace(p, cell="b", position=(0, rim, 0.5)),
        )


@pytest.mark.parametrize("with_slide", [False, True])
@pytest.mark.parametrize(
    ("offset", "kind"), [(0, "cross"), (32, "cross"), (0, "retain")]
)
def test_clock_limit_patch_after_slide(trace, device, with_slide, offset, kind):
    """Keep the impact position through routing and checkpoint recovery."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    bounds = {
        "a": ((-3.25, 0.0, 0.0), (0.0, 5.0, 1.0)),
        "d": ((-1.0, 6.0, 0.0), (0.0, 8.0, 1.0)),
        "e": ((0.0, 7.0, 0.0), (1.0, 8.0, 1.0)),
    }
    if kind == "cross":
        # Keep the far wall outside the ordinary grouping window.
        bounds["b"] = ((0.0, 3.125, 0.0), (32.0, 5.0, 1.0))
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (-3.25, 0.0, 0.5))
    slider = tracer("r", "d", (0.0, 6.0, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        k: (1 / tick, int(k in ("a", "d")) / tick, slip) for k in cluster.bounds
    }
    end = advance_motion(
        cluster,
        MotionState(
            limit - (3 + offset) * tick,
            (p, slider) if with_slide else (p,),
            retained=(("r", 0, 1),) if with_slide else (),
        ),
        duration=3 * tick,
        air_velocity=wind,
        capacity=1,
        device=device,
        boundaries={("e", 0, 1): "open"},
    )
    impacts = [e for e in end.events if e.particle == "p"]
    dst = "b" if kind == "cross" else "a"
    assert [(e.kind, e.destination, e.record.position) for e in impacts] == [
        (kind, dst, (0.0, 3.25, 0.5))
    ]
    assert end.particles == (replace(p, cell=dst, position=(0, 3.25, 0.5)),)
    assert end.retained == ((("p", 0, 1),) if kind == "retain" else ())


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("neighbor", [False, True])
@pytest.mark.parametrize(
    "distance",
    [
        3.0,
        3.25,
        math.nextafter(3.5, 0.0),
        3.5,
        math.nextafter(3.5, 4.0),
        3.75,
        5.0,
    ],
)
def test_clock_limit_retention_and_restart(
    trace, device, negative, neighbor, distance
):
    """An unreached wall cannot create a slide behind a recorded impact."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    epoch = -limit if negative else limit - 35 * tick
    bounds = {
        "a": ((-5.0, 0.0, 0.0), (0.0, 20.0, 1.0)),
        "d": ((-1.0, 22.0, 0.0), (0.0, 24.0, 1.0)),
        "e": ((0.0, 23.0, 0.0), (1.0, 24.0, 1.0)),
    }
    if neighbor:
        bounds["b"] = ((0.0, 3.5, 0.0), (10.0, 4.5, 1.0))
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (-distance, 0.0, 0.5))
    slider = tracer("r", "d", (0.0, 22.0, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (1 / tick, 1 / tick, slip),
        "d": (1 / tick, 1 / tick, slip),
        "e": (0, 0, slip),
    }
    if neighbor:
        wind["b"] = (0, 0, slip)
    opts = dict(
        air_velocity=wind,
        capacity=1,
        device=device,
    )
    # At the midpoint the negative endpoint has an even low bit. Only
    # that clock admits an impact exactly half a spacing beyond the step.
    admitted = distance < 3.5 or (negative and distance == 3.5)
    for group in ((p,), (p, slider)):
        retained = (("r", 0, 1),) if slider in group else ()
        start = MotionState(epoch, group, retained=retained)
        end = advance_motion(cluster, start, duration=3 * tick, **opts)
        hits = [e for e in end.events if e.particle == "p"]
        if admitted:
            # A slide reaching the patch at 3.5 rounds onto the same
            # negative endpoint, even for a slightly earlier wall hit.
            enters = neighbor and negative
            point = (0.0, 3.5 if enters else distance, 0.5)
            assert hits[-1].record.position == point
            assert hits[-1].time == end.time
            assert hits[-1].kind == ("cross" if enters else "retain")
            assert end.particles[0] == replace(
                p, cell="b" if enters else "a", position=point
            )
            continue
        assert not hits and not end.retained
        assert end.particles[0] == replace(
            p, position=(3.0 - distance, 3.0, 0.5)
        )
        # Resume through the true impact. A hit at 5 m is past the patch,
        # so restarting at 3 m cannot carry the particle into b.
        resumed = advance_motion(cluster, end, duration=tick, **opts)
        if distance == 5.0:
            assert resumed.events == end.events
            assert resumed.particles[0] == replace(p, position=(-1.0, 4.0, 0.5))
            resumed = advance_motion(cluster, resumed, duration=tick, **opts)
        full = advance_motion(
            cluster, start, duration=math.ceil(distance) * tick, **opts
        )
        assert resumed == full
        enters = neighbor and distance <= 4.5
        assert resumed.events[-1].kind == ("cross" if enters else "retain")
        assert resumed.events[-1].record.position == (0.0, distance, 0.5)


@pytest.mark.parametrize(
    ("count", "span", "gap", "start", "spacing"),
    [
        (70, 1800, 1, None, 16.75),
        (90, 1800, 1, None, 16.75),
        (136, 3000, 40, None, 16.75),
        (70, 1800, 1, -1, 16.75),
        (90, 1800, 1, -1, 16.75),
        (70, 1800, 1, -0.375, 16.75),
        (90, 1800, 1, 0.375, 16.75),
        (70, 1800, 1, 0.375, 17.25),
        (90, 1800, 1, -0.375, 17.25),
        (90, 1800, 1, 0, 16.6),
    ],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_clock_limit_peer_displacements(
    trace, device, count, span, gap, start, spacing, sign
):
    """Independent exits cannot push a large coordinate past its face."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    # Individual segments round up or down at x. The true hit would
    # overflow the clock near its upper limit, or fall 20 ticks beyond
    # the checkpoint at the other epochs.
    epoch = limit - span * tick if start is None else start * limit
    distance = (span + (1 if start is None else 19)) * tick
    duration = (span - gap) * tick
    x = 0.75 * limit
    lo, hi = sorted((sign * (x - tick), sign * (x + distance)))
    # Form the center without summing two coordinates near float64 max.
    cluster = ParcelCluster.custom(
        {k: replace(trace, parcel_id=k) for k in ("a", "d")},
        centers={
            "a": (sign * (x + (distance - tick) / 2), 0.5, 0.5),
            "d": (-span * tick / 2, 2.5, 0.5),
        },
        bounds={
            "a": ((lo, 0.0, 0.0), (hi, 1.0, 1.0)),
            "d": ((-span * tick, 2.0, 0.0), (0.0, 3.0, 1.0)),
        },
    )
    p = tracer("p", "a", (sign * x, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    peers = tuple(
        tracer(str(i), "d", (-i * spacing * tick, 2.5, 0.5))
        for i in range(1, count + 1)
    )
    for group in ((p,), (p, *peers)):
        end = advance_motion(
            cluster,
            MotionState(epoch, group),
            duration=duration,
            air_velocity={"a": (sign, 0, slip), "d": (1, 0, slip)},
            capacity=count,
            device=device,
            boundaries={("a", 0, sign): "open", ("d", 0, 1): "open"},
        )
        assert end.time == epoch + duration
        assert end.particles == (
            replace(p, position=(sign * (x + duration), 0.5, 0.5)),
        )
        assert [e.particle for e in end.events] == [q.id for q in group[1:]]


@pytest.mark.parametrize("slide", [False, True])
def test_peer_exits_with_separate_wall_contact(trace, device, slide):
    """A retained or sliding peer must not reset the target's travel."""
    x = float(2**30)
    tick = math.ulp(x)
    cluster = _motion_cluster(
        trace,
        {
            "a": ((x - tick, 0, 0), (x + 1819 * tick, 1, 1)),
            "d": ((-2000 * tick, 2, 0), (0, 3, 1)),
            "r": ((-1, 4, 0), (0, 7, 1)),
            "s": ((0, 6, 0), (1, 7, 1)),
        },
    )
    p = tracer("p", "a", (x, 0.5, 0.5))
    r = tracer("r", "r", (0.0 if slide else -1.0, 4.0, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    peers = tuple(
        tracer(str(i), "d", (-i * 16.75 * tick, 2.5, 0.5)) for i in range(1, 91)
    )
    retained = (("r", 0, 1),) if slide else ()
    for group in ((p, r), (p, r, *peers)):
        end = advance_motion(
            cluster,
            MotionState(0.75 * x, group, retained=retained),
            duration=1799 * tick,
            air_velocity={
                "a": (1, 0, slip),
                "d": (1, 0, slip),
                "r": (1 / (32 * tick), 1 / (800 * tick) if slide else 0, slip),
                "s": (0, 0, slip),
            },
            capacity=90,
            device=device,
            boundaries={("a", 0, 1): "open", ("d", 0, 1): "open"},
        )
        target, contact = end.particles
        assert target == replace(p, position=(x + 1799 * tick, 0.5, 0.5))
        assert contact.cell == ("s" if slide else "r")
        assert [
            (e.particle, e.kind) for e in end.events if e.particle == "r"
        ] == [("r", "cross" if slide else "retain")]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("shift", [-4, 0, 2, 4])
def test_clock_range_patch_after_exits(trace, device, sign, shift):
    """Route an early impact from the same origin used for flight timing."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    y = 0.75 * limit
    face = 1799 * tick
    rim = y + 1800 * tick
    bounds = {
        "a": ((0.0, y - 10 * tick, 0.0), (face, y + 1840 * tick, 1.0)),
        "b": ((face, y + 1790 * tick, 0.0), (1900 * tick, rim, 1.0)),
        "c": ((face, rim, 0.0), (1900 * tick, y + 1825 * tick, 1.0)),
        "d": ((-2000 * tick, 2.0, 0.0), (0.0, 3.0, 1.0)),
    }
    cluster = ParcelCluster.custom(
        {k: replace(trace, parcel_id=k) for k in bounds},
        centers={
            k: np.asarray(lo) / 2 + np.asarray(hi) / 2
            for k, (lo, hi) in bounds.items()
        },
        bounds=bounds,
    )
    p = tracer("p", "a", (0.0, y, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    peers = tuple(
        tracer(str(i), "d", (-i * 16.75 * tick, 2.5, 0.5)) for i in range(1, 71)
    )
    # Enter the largest exponent range on a positive clock or leave it
    # on a negative clock. Shift the impact across the exponent boundary.
    epoch = sign * (limit / 2) - (1800 - shift) * tick
    for group in ((p,), (p, *peers)):
        end = advance_motion(
            cluster,
            MotionState(epoch, group),
            duration=1801 * tick,
            air_velocity={
                "a": (1, 1, slip),
                "b": (0, 0, slip),
                "c": (0, 0, slip),
                "d": (1, 0, slip),
            },
            capacity=70,
            boundaries={("d", 0, 1): "open"},
            device=device,
        )
        impact = (face, y + face, 0.5)
        assert end.particles == (replace(p, cell="b", position=impact),)
        event = end.events[-1]
        assert event.record.position == impact
        assert event.time == epoch + face
        assert event.destination == "b"


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("peer", [None, 8, 24, "slide"])
def test_clock_limit_batch_near_zero(trace, device, shared, peer):
    """The previous event cannot set the spacing for arrivals near zero."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    epoch = -0.75 * limit
    bounds = {
        "a": ((epoch, 0, 0), (0, 1, 1)),
        "d": ((epoch, epoch, 2), (0, 1, 3)),
        "e": ((0, 0, 2), (2, 1, 3)),
    }
    if shared:
        bounds["c"] = ((0, 0, 0), (2 * tick, 1, 1))
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (epoch + 4 * tick, 0.5, 0.5))
    q = replace(p, id="q", position=(epoch + tick, 0.5, 0.5))
    particles = (p, q)
    if peer == "slide":
        particles += (tracer("r", "d", (0, epoch + 24 * tick, 2.5)),)
    elif peer:
        particles += (tracer("r", "d", (epoch + peer * tick, -1, 2.5)),)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1, 0, slip) for k in bounds}
    if peer == "slide":
        wind.update(d=(1, 1, slip), e=(0, 0, slip))
    retained = (("r", 0, 1),) if peer == "slide" else ()
    end = advance_motion(
        cluster,
        MotionState(epoch, particles, retained=retained),
        duration=-epoch,
        air_velocity=wind,
        capacity={k: 2 if k == "a" else 1 for k in bounds},
        boundaries={(k, 0, 1): "open" for k in ("c" if shared else "a", "d")},
        device=device,
    )
    events = [
        (e.particle, e.kind, e.time) for e in end.events if e.particle != "r"
    ]
    if shared:
        assert events == [
            ("p", "cross", -4 * tick),
            ("p", "open", -2 * tick),
            ("q", "cross", -tick),
        ]
        assert end.particles[0] == replace(
            q, cell="c", position=(tick, 0.5, 0.5)
        )
    else:
        assert events == [("p", "open", -4 * tick), ("q", "open", -tick)]


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("gap", [15.75, 16.0, 16.25])
def test_clock_limit_batch_with_slide(trace, device, negative, shared, gap):
    """Compare unrounded arrivals before grouping with or without a slide."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    epoch = -limit if negative else limit - 35 * tick
    bounds = {
        "a": ((-22, 0, 0), (0, 1, 1)),
        "d": ((-1, 7, 0), (0, 40, 1)),
        "e": ((0, 37, 0), (2, 40, 1)),
    }
    if shared:
        bounds["c"] = ((0, 0, 0), (5, 1, 1))
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (-5.0, 0.5, 0.5))
    q = replace(p, id="q", position=(-5.0 - gap, 0.5, 0.5))
    r = tracer("r", "d", (0, 7, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1 / tick, 0, slip) for k in bounds}
    wind.update(d=(1 / tick, 1 / tick, slip), e=(0, 0, slip))
    opts = dict(
        duration=35 * tick,
        air_velocity=wind,
        device=device,
        capacity={k: 2 if k == "a" else 1 for k in bounds},
        boundaries={("c" if shared else "a", 0, 1): "open"},
    )
    for group in ((p, q), (p, q, r)):
        retained = (("r", 0, 1),) if r in group else ()
        state = MotionState(epoch, group, retained=retained)
        if shared and gap <= 16:
            with pytest.raises(ValueError, match="destination capacity"):
                advance_motion(cluster, state, **opts)
            assert state == MotionState(epoch, group, retained=retained)
            continue
        end = advance_motion(cluster, state, **opts)
        events = [
            (e.particle, e.kind, (e.time - epoch) / tick)
            for e in end.events
            if e.particle != "r"
        ]
        if shared:
            # q shares the next batch with p's departure, freeing the slot.
            assert events == [
                ("p", "cross", 5),
                ("p", "open", 10),
                ("q", "cross", 10),
                ("q", "open", 26),
            ]
        else:
            assert events == [
                ("p", "open", 5),
                ("q", "open", 5 if gap <= 16 else 21),
            ]


@pytest.mark.parametrize("offset", [0, 32])
def test_slide_splits_clock_limit_batch(trace, device, offset):
    """A slide rounding to the same time preserves exact capacity order."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    finish = limit - offset * tick
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-4.0, 0.0, 0.0), (0.0, 5.0, 1.0)),
            "b": ((0.0, 0.0, 0.0), (2.0, 5.0, 1.0)),
            "d": ((-1.0, 7.0, 0.0), (0.0, 12.0, 1.0)),
            "e": ((0.0, 10.25, 0.0), (2.0, 12.0, 1.0)),
        },
    )
    q = tracer("q", "a", (-3.125, 0.5, 0.5))
    s = tracer("s", "b", (1.0, 2.0, 0.5))
    p = tracer("p", "d", (0.0, 7.0, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "a": (1 / tick, 0, slip),
            "b": (0, 1 / tick, slip),
            "d": (1 / tick, 1 / tick, slip),
            "e": (0, 0, slip),
        },
        boundaries={("b", 1, 1): "open"},
        capacity=1,
        device=device,
    )
    # Without a slide, axis 0 is processed before axis 1 in this batch.
    state = MotionState(finish - 3 * tick, (q, s))
    with pytest.raises(ValueError, match="destination capacity"):
        advance_motion(cluster, state, duration=3 * tick, **opts)
    assert state == MotionState(finish - 3 * tick, (q, s))
    start = replace(state, particles=(q, s, p), retained=(("p", 0, 1),))
    end = advance_motion(cluster, start, duration=3 * tick, **opts)
    assert [(e.particle, e.time) for e in end.events] == [
        ("s", finish),
        ("q", finish),
        ("p", finish),
    ]
    if offset == 0 and np.finfo(np.longdouble).maxexp > sys.float_info.max_exp:
        # A wider step actually reaches the out-of-range transfer.
        with pytest.raises(ValueError, match="event time"):
            advance_motion(
                cluster, start, duration=np.longdouble(4 * tick), **opts
            )
        assert start.events == ()


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("distance", [1.5, 0.0625])
def test_clock_limit_wide_coordinate_restart(trace, device, negative, distance):
    """Continue an in-memory wider checkpoint inside a cell or across a face."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    limit = sys.float_info.max
    tick = math.ulp(limit)
    epoch = -limit + 32 * tick if negative else limit - 32 * tick
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-2.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "b": ((0.0, 0.0, 0.0), (2.0, 1.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-distance, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity=(1 / (32 * tick), 0, slip), capacity=1, device=device
    )
    start = MotionState(epoch, (p,))
    mid = advance_motion(cluster, start, duration=np.longdouble(tick), **opts)
    assert not mid.events
    assert mid.particles[0].position == (1 / 32 - distance, 0.5, 0.5)
    end = advance_motion(cluster, mid, duration=tick, **opts)
    full = advance_motion(cluster, start, duration=2 * tick, **opts)
    assert end == full
    assert end.particles[0].position == (1 / 16 - distance, 0.5, 0.5)
    assert end.particles[0].cell == ("b" if distance == 0.0625 else "a")


@pytest.mark.parametrize("case", ["endpoint", "capacity", "rim"])
@pytest.mark.parametrize("reverse", [False, True])
def test_wide_peer_preserves_ordinary_batch(trace, device, case, reverse):
    """Extra spatial precision in another cell cannot change ordinary hits."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 2, 1)),
            "b": ((1, 0, 0), (2, 1, 1)),
            "c": ((1, 1, 0), (2, 2, 1)),
            "d": ((0, 0, 2), (1, 1, 3)),
        },
    )
    p = tracer("p", "a", (0.5, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1, 0, slip) for k in cluster.bounds}
    wind["d"] = (0, 0, slip)
    duration = math.nextafter(0.5, 0.0)
    expected = [("p", "b", duration)]
    group = (p,)
    if case == "capacity":
        # The arrival and the departure share the ordinary timing window.
        x = math.nextafter(0.5, 1.0)
        group = (
            replace(p, position=(x, 0.5, 0.5)),
            tracer("r", "b", (1.5, 0.5, 0.5)),
        )
        expected = [("p", "b", 1 - x), ("r", None, 1 - x)]
    elif case == "rim":
        # The ordinary transverse displacement rounds onto the shared rim.
        group = (replace(p, position=(0.25, 1.0, 0.5)),)
        wind["a"] = (1, 2.0**-54, slip)
        duration = 0.75
        expected = [("p", "b", duration)]
    opts = dict(
        duration=duration,
        air_velocity=wind,
        device=device,
        boundaries={("b", 0, 1): "open"},
    )
    for y in (None, 0.5, np.longdouble(0.5) + 2.0**-55):
        rows = group if y is None else (*group, tracer("q", "d", (0.5, y, 2.5)))
        state = MotionState(0.0, rows[::-1] if reverse else rows)
        if case == "capacity":
            # A real shortfall must reject without consuming the retry.
            blocked = replace(
                state,
                particles=tuple(
                    replace(row, position=(1.25, 0.5, 0.5))
                    if row.id == "r"
                    else row
                    for row in state.particles
                ),
            )
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, blocked, capacity=1, **opts)
            assert not blocked.events
            retry = advance_motion(cluster, blocked, capacity=2, **opts)
            assert [e.particle for e in retry.events] == ["p"]
        end = advance_motion(cluster, state, capacity=1, **opts)
        assert [
            (e.particle, e.destination, e.time) for e in end.events
        ] == expected
        assert end.particles[0].cell == "b"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("slide", [False, True])
@pytest.mark.parametrize("mode", ["stored", "translated", "on_face"])
def test_wide_departure_must_reach_endpoint(trace, device, sign, slide, mode):
    """A grouped departure after the endpoint cannot free a capacity slot."""
    translated = mode == "translated"
    if translated and np.finfo(np.longdouble).nmant != 63:
        pytest.skip("the translated fixture uses 64-bit significand rounding")
    if mode == "stored" and np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    bounds = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "d": ((-1, 0, 2), (0, 1, 3)),
        "e": ((0, 0.25, 2), (1, 1, 3)),
    }
    if sign < 0:
        bounds = {
            k: ((-hi[0], *lo[1:]), (-lo[0], *hi[1:]))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    span = 2.0**-11 if translated else 1.0
    m = sign * (1 + 2.0**-31) if translated else 0.0
    gap = 2.0**-63
    x = np.longdouble(2) - gap if mode == "stored" else 2.0
    p = tracer("p", "a", (sign * (1 - span + 2.0**-50), 0.5, 0.5))
    r = tracer("r", "b", (sign * x, 0.5, 0.5))
    q = tracer("q", "d", (0, 0, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        mesh_velocity=(m, 0, 0),
        capacity=1,
        device=device,
        boundaries={("b", 0, sign): "open"},
    )
    state = MotionState(
        0.0,
        (q, r, p) if slide else (p, r),
        retained=(("q", 0, sign),) if slide else (),
    )
    wind = {k: (m, 0, slip) for k in bounds}
    wind["d"] = (m + sign, 0, slip)
    if translated:
        # The world position rounds while the mesh translates, leaving
        # the occupant one local spacing inside its open face on restart.
        state = advance_motion(
            cluster,
            state,
            duration=np.longdouble(1 + 2.0**-32),
            air_velocity=wind,
            **opts,
        )
        occupant = next(row for row in state.particles if row.id == "r")
        assert (
            sign * (occupant.position[0] - m * state.time)
            == np.longdouble(2) - gap
        )
    wind.update(
        a=(m + sign, 0, slip),
        b=(m + sign * gap / span, 0, slip),
        d=(m + sign, 1 / span, slip),
    )
    start = float(state.time)
    entry = start + span - 2.0**-50
    if translated:
        # Neither member of the exchange has arrived. An ordinary entry
        # cannot claim the occupant's slot before its corrected departure.
        for ticks, dtype in product(range(1, 18), (float, np.longdouble)):
            dt = span - 2.0**-50 - ticks * math.ulp(start)
            end = advance_motion(
                cluster,
                state,
                duration=dtype(dt),
                air_velocity=wind,
                **opts,
            )
            assert [(e.particle, e.destination) for e in end.events] == (
                [("q", "e")] if slide else []
            )
            assert {p.id: p.cell for p in end.particles if p.id != "q"} == {
                "p": "a",
                "r": "b",
            }
    for dt in (span - 2.0**-51, span):
        for dtype in (float, np.longdouble):
            if dt < span and mode != "on_face":
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster,
                        state,
                        duration=dtype(dt),
                        air_velocity=wind,
                        **opts,
                    )
                assert not state.events
                continue
            end = advance_motion(
                cluster, state, duration=dtype(dt), air_velocity=wind, **opts
            )
            events = [
                (e.particle, e.destination, e.time)
                for e in end.events
                if e.particle != "q"
            ]
            assert events == (
                [("r", None, start), ("p", "b", entry)]
                if mode == "on_face"
                else [("p", "b", entry), ("r", None, entry)]
            )
            assert [e.time for e in end.events if e.particle == "q"] == (
                [start + span / 4] if slide else []
            )


@pytest.mark.parametrize("sign", [-1, 1])
def test_late_ordinary_entry_after_wide_exit(trace, device, sign):
    """Defer an exchange past the endpoint, keeping other patches eligible."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    bounds = {
        "a": ((0, 0, 0), (2, 2, 1)),
        "b": ((2, 0, 0), (3, 1, 1)),
        "c": ((2, 1, 0), (3, 2, 1)),
    }
    if sign < 0:
        bounds = {
            k: ((-hi[0], *lo[1:]), (-lo[0], *hi[1:]))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    gap = 2.0**-62
    x = sign * (np.longdouble(3) - gap)
    r = tracer("r", "b", (x, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        r.radius, r.density, 288.15, 101325.0
    )
    wind = {k: (sign, 0, slip) for k in bounds}
    wind["b"] = (sign * gap / (1 + math.ulp(1.0)), 0, slip)
    for ticks in range(2, 17):
        # The corrected departure is earlier than either ordinary hit.
        start = sign * (1 - ticks * math.ulp(1.0))
        p = tracer("p", "a", (start, 0.5, 0.5))
        q = tracer("q", "a", (start, 1.5, 0.5))
        end = advance_motion(
            cluster,
            MotionState(0.0, (r, p, q)),
            duration=1.0,
            air_velocity=wind,
            boundaries={("b", 0, sign): "open"},
            capacity={"a": 2, "b": 1, "c": 1},
            device=device,
        )
        assert [(e.particle, e.destination, e.time) for e in end.events] == [
            ("q", "c", 1.0)
        ]
        assert [row.cell for row in end.particles] == ["a", "c", "b"]
        assert end.particles[0].position[0] == start + sign


def test_deferred_entry_keeps_source_slot(trace, device):
    """A late chain of transfers waits for a departure, never a retention."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    cluster = column(trace, (3, 1, 1))
    gap = 2.0**-62
    p = tracer("p", "0", (0.25, 0.5, 0.5))
    q = tracer("q", "1", (1.25, 0.5, 0.5))
    r = tracer("r", "2", (np.longdouble(3) - gap, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        r.radius, r.density, 288.15, 101325.0
    )
    state = MotionState(0.0, (p, q, r))
    opts = dict(
        duration=0.75 - math.ulp(1.0),
        air_velocity={
            "0": (1, 0, slip),
            "1": (1, 0, slip),
            "2": (gap / 0.75, 0, slip),
        },
        capacity=1,
        device=device,
    )
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, **opts)
    assert not state.events
    result = advance_motion(
        cluster, state, boundaries={("2", 0, 1): "open"}, **opts
    )
    assert not result.events
    assert [row.cell for row in result.particles] == ["0", "1", "2"]


def test_ordinary_cutoff_excludes_infinite_duration(trace, device):
    """A remote departure beyond the largest duration cannot defer entry."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    limit = sys.float_info.max
    tick = math.ulp(limit / 2)
    speed = 2.0**-1022
    face = limit * speed
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (face, 1, 1)),
            "b": ((face, 0, 0), (1e20, 1, 1)),
        },
    )
    p = tracer("p", "a", (0, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # The first flight lasts the maximum finite duration. Adding the
    # ordinary tolerance must not admit infinite durations into its batch.
    for x in (face + 2.0**-50, np.longdouble(face) + 2.0**-60):
        r = tracer("r", "b", (x, 0.5, 0.5))
        state = MotionState(-limit / 2 + 2 * tick, (p, r))
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(
                cluster,
                state,
                duration=limit - 2 * tick,
                air_velocity={
                    "a": (speed, 0, slip),
                    "b": (2.0**-1000, 0, slip),
                },
                capacity=1,
                device=device,
                boundaries={("b", 0, 1): "open"},
            )
        assert not state.events


@pytest.mark.parametrize("sign", [-1, 1])
def test_nearby_departure_across_full_clock_span(trace, device, sign):
    """A nearby absolute arrival may need more than float64 elapsed seconds."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    limit = sys.float_info.max
    speed = 2.0**-1022
    face = limit * speed
    bounds = {
        "a": ((-1, 0, 0), (face, 1, 1)),
        "b": ((face, 0, 0), (8, 1, 1)),
    }
    if sign < 0:
        bounds = {
            k: ((-hi[0], 0, 0), (-lo[0], 1, 1))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (-sign * 255 * 2.0**-60, 0.5, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(4) + 2.0**-60), 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # Entry and exit are about one and two spacings past the endpoint.
    # Elapsed time to the exit overflows, but their gap is finite.
    for duration in (limit, np.longdouble(limit)):
        end = advance_motion(
            cluster,
            MotionState(-limit / 2, (p, r)),
            duration=duration,
            air_velocity=(sign * speed, 0, slip),
            capacity=1,
            boundaries={("b", 0, sign): "open"},
            device=device,
        )
        assert end.time == limit / 2
        assert not end.events
        assert [row.cell for row in end.particles] == ["a", "b"]


@pytest.mark.parametrize(
    ("count", "start", "lead", "shorter"),
    [(1, 0.0, 16, 8), (2, 0.0, 16, 8), (2, 0.0, 12, 10), (1, -2.75, 24, 22)],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_grouped_launch_before_late_impact(
    trace, device, count, sign, start, lead, shorter
):
    """A grouped launch can precede the impact by more than one window."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    span = float(count + 1)
    end = start + span
    u = math.ulp(max(1.0, abs(end)))
    edges = [-2, *range(count), count - shorter * u]
    bounds = {
        str(i): ((edges[i], 0, 0), (edges[i + 1], 1, 1))
        for i in range(count + 1)
    }
    bounds["b"] = ((edges[-1], 0, 0), (3, 1, 1))
    peers = []
    for i in range(1, count + 2):
        cell = f"d{i}"
        bounds[cell] = ((-8, 2 * i, 0), (0, 2 * i + 1, 1))
        t = i - (lead * u if i == 2 and count == 2 else 0)
        peers.append(tracer(cell, cell, (-sign * t, 2 * i + 0.5, 0.5)))
    if sign < 0:
        bounds = {
            k: ((-hi[0], *lo[1:]), (-lo[0], *hi[1:]))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    gap = 2.0**-62
    p = tracer("p", "0", (-sign * (1 + lead * u), 0.5, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(3) - gap), 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (sign, 0, slip) for k in bounds}
    wind["b"] = (sign * gap / (span + 4 * u), 0, slip)
    opts = dict(
        air_velocity=wind,
        capacity=1,
        device=device,
        boundaries={(k, 0, sign): "open" for k in bounds},
    )
    # Each grouped transfer starts the next device flight early. From
    # a negative clock the window also halves after the first transfer.
    # The actual entry misses the endpoint by (lead - shorter) * u.
    for group in (peers, peers[:-1]):
        state = MotionState(start, (p, r, *group))
        for duration in (span, np.longdouble(span)):
            result = advance_motion(cluster, state, duration=duration, **opts)
            assert [row.cell for row in result.particles] == [str(count), "b"]
            assert [
                e.time for e in result.events if e.particle == peers[-1].id
            ] == ([end] if group == peers else [])
    # Moving the actual entry onto the endpoint requires a free slot.
    earlier = replace(p, position=(-sign * (1 + shorter * u), 0.5, 0.5))
    full = MotionState(start, (earlier, r, *peers))
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, full, duration=span, **opts)
    assert not full.events


@pytest.mark.parametrize("offset", [12, 20])
def test_periodic_validation_waits_for_axis(trace, device, offset):
    """The first exit halves the window before a later axis is reached."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-2, -2, 0), (0, -1, 1)),
            "b": ((1, 0, 0), (3, 1, 1)),
            "c": ((4, -1, 0), (5, 1, 1)),
        },
    )
    u = math.ulp(1.0)
    gap = 2.0**-62
    p = tracer("p", "a", (-0.75 + 8 * u, -1.5, 0.5))
    q = tracer("q", "c", (4.5, 0.25 - offset * u, 0.5))
    r = tracer("r", "b", (np.longdouble(3) - gap, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        duration=0.75,
        capacity=1,
        device=device,
        air_velocity={
            "a": (1, 0, slip),
            "b": (gap / (0.75 + 2 * u), 0, slip),
            "c": (0, 1, slip),
        },
        boundaries={
            ("a", 0, 1): "open",
            ("b", 0, 1): "open",
            ("c", 1, 1): "periodic",
        },
    )
    for rows in ((p, q), (p, q, r)):
        state = MotionState(-2.25, rows)
        wide = advance_motion(
            cluster, state, **{**opts, "duration": np.longdouble(0.75)}
        )
        assert [(e.particle, e.kind) for e in wide.events] == [("p", "open")]
        if offset == 12:
            with pytest.raises(ValueError, match="unpaired periodic face"):
                advance_motion(cluster, state, **opts)
            assert not state.events
        else:
            result = advance_motion(cluster, state, **opts)
            assert [(e.particle, e.kind) for e in result.events] == [
                ("p", "open")
            ]
            assert result.particles[0].cell == "c"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("case", ["before", "at", "after"])
def test_defer_by_impact_time(trace, device, sign, case):
    """Rounding the face distance before division can reverse admission."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    endpoint = 3.125 if case == "before" else 3.0
    face = 1.5 * endpoint
    bounds = {
        "a": ((-1, 0, 0), (face, 1, 1)),
        "b": ((face, 0, 0), (6, 1, 1)),
    }
    if sign < 0:
        bounds = {
            k: ((-hi[0], 0, 0), (-lo[0], 1, 1))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    u = math.ulp(1.0)
    # (4.5 + 6u) / (1.5 + 2u) is exactly 3, but the rounded distance
    # gives 3 + 2u. Conversely (4.5 + 2u) / 1.5 rounds up from 3,
    # while rounding the distance first gives exactly 3.
    # At 3.125 the particle travels 6.25u beyond the nominal face
    # distance, so a start 6.125u behind zero arrives strictly earlier.
    x, speed = {
        "before": (-6.125 * u, 1.5 + 2 * u),
        "at": (-6 * u, 1.5 + 2 * u),
        "after": (-2 * u, 1.5),
    }[case]
    gap = 2.0**-61
    p = tracer("p", "a", (sign * x, 0.5, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(6) - gap), 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "a": (sign * speed, 0, slip),
            "b": (sign * gap / (endpoint + math.ulp(endpoint)), 0, slip),
        },
        capacity=1,
        boundaries={("b", 0, sign): "open"},
        device=device,
    )
    state = MotionState(0.0, (p, r))
    for duration in (endpoint, np.longdouble(endpoint)):
        if case != "after":
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, duration=duration, **opts)
            assert not state.events
            end = advance_motion(
                cluster, MotionState(0.0, (p,)), duration=duration, **opts
            )
            assert [(e.destination, e.time) for e in end.events] == [
                ("b", endpoint)
            ]
        else:
            end = advance_motion(cluster, state, duration=duration, **opts)
            assert not end.events
            assert [row.cell for row in end.particles] == ["a", "b"]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("wall", ["open", "retain"])
def test_deferred_corner_preserves_axis_order(trace, device, sign, wall):
    """A late second face belongs to the cell reached on the first axis."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    bounds = {
        "a": ((0, 0, 0), (2, 2, 1)),
        "b": ((2, 0, 0), (3, 3, 1)),
    }
    if sign < 0:
        bounds = {
            k: ((-hi[0], -hi[1], 0), (-lo[0], -lo[1], 1))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    gap = 2.0**-62
    x = sign * (1 - 2.0**-51)
    p = tracer("p", "a", (x, x, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(3) - gap), sign * 0.5, 0.5))
    state = MotionState(0.0, (p, r))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "a": (sign, sign, slip),
            "b": (sign * gap / (1 + math.ulp(1.0)), 0, slip),
        },
        capacity=1,
        boundaries={("a", 1, sign): wall, ("b", 0, sign): "open"},
        device=device,
    )
    # Both faces lie just beyond the endpoint. In b the y wall is
    # farther away, so the old cell's y policy must never fire.
    tail = 2.0**-48
    full = advance_motion(cluster, state, duration=1 + tail, **opts)
    assert [(row.id, row.cell) for row in full.particles] == [("p", "b")]
    assert [(e.particle, e.axis, e.kind) for e in full.events] == [
        ("p", 0, "cross"),
        ("r", 0, "open"),
    ]
    for duration in (1.0, np.longdouble(1)):
        end = advance_motion(cluster, state, duration=duration, **opts)
        assert not end.events and not end.retained
        assert [row.cell for row in end.particles] == ["a", "b"]
        assert end.particles[0].position == (x + sign, x + sign, 0.5)
        resumed = advance_motion(cluster, end, duration=tail, **opts)
        assert [(row.id, row.cell) for row in resumed.particles] == [("p", "b")]
        assert [(e.particle, e.axis, e.kind) for e in resumed.events] == [
            (e.particle, e.axis, e.kind) for e in full.events
        ]
    # If y actually reaches its face, deferring the late x transfer
    # must not hide a real contact at the endpoint.
    on_time = replace(p, position=(x, float(sign), 0.5))
    end = advance_motion(
        cluster, MotionState(0.0, (on_time, r)), duration=1.0, **opts
    )
    assert [(e.particle, e.axis, e.kind) for e in end.events] == [
        ("p", 1, wall)
    ]


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
def test_deferred_slot_on_another_axis(trace, device, axis, sign, capacity):
    """The whole late c → a → b exchange waits in either axis order."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")

    def orient(x, y, z):
        if axis == 1:
            x, y = y, x
        return sign * x, sign * y, z

    bounds = {
        "a": ((0, 0, 0), (2, 2, 1)),
        "b": ((2, 0, 0), (3, 2, 1)),
        "c": ((0, -2, 0), (2, 0, 1)),
        "d": ((0, 0, 2), (2, 2, 3)),
    }
    for key, (lo, hi) in bounds.items():
        corners = [orient(*lo), orient(*hi)]
        bounds[key] = (
            tuple(np.min(corners, axis=0)),
            tuple(np.max(corners, axis=0)),
        )
    cluster = _motion_cluster(trace, bounds)
    gap = 2.0**-62
    dt = 1 + 2.0**-51
    p = tracer("p", "a", orient(2 - dt, 0.5, 0.5))
    r = tracer("r", "b", orient(np.longdouble(3) - gap, 0.5, 0.5))
    q = tracer("q", "c", orient(0.5, -dt, 0.5))
    t = tracer("t", "d", orient(0.5, 2 - dt, 2.5))
    state = MotionState(0.0, (p, q, r, t))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: orient(0, 1, slip) for k in cluster.bounds}
    wind["a"] = orient(1, 0, slip)
    wind["b"] = orient(gap / (1 + math.ulp(1.0)), 0, slip)
    opts = dict(
        duration=1.0,
        boundaries={("b", axis, sign): "open", ("d", 1 - axis, sign): "open"},
        device=device,
    )
    # A real arrival at the endpoint still needs a slot in a.
    on_time = {**wind, "c": orient(0, dt, slip)}
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, air_velocity=on_time, capacity=1, **opts)
    assert not state.events
    retry = advance_motion(
        cluster, state, air_velocity=on_time, capacity=2, **opts
    )
    assert [(e.particle, e.destination) for e in retry.events] == [
        ("q", "a"),
        ("t", None),
    ]
    end = advance_motion(
        cluster, state, air_velocity=wind, capacity=capacity, **opts
    )
    assert [(e.particle, e.axis, e.kind) for e in end.events] == [
        ("t", 1 - axis, "open")
    ]
    assert [row.cell for row in end.particles] == ["a", "c", "b"]


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "wall", ["open", "deposit", "retain", "periodic", "cross"]
)
def test_deferred_corner_in_later_window(trace, device, retry, sign, wall):
    """A new late axis cannot bypass a still-blocked first destination."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    end = 2.0 if retry else 1.0
    u = math.ulp(end)
    width = 1 - 10 * u if retry else 2.0
    top = 1 + (8 if retry else 12) * u
    bounds = {
        "a": ((0, -1, 0), (width, top, 1)),
        "b": ((width, -1, 0), (3, top, 1)),
        "c": ((0, -4, 0), (width, -1, 1)),
        "d": ((4, -8, 0), (6, -7, 1)),
    }
    if retry:
        bounds["start"] = ((-2, -1, 0), (0, top, 1))
    if wall == "cross":
        bounds["e"] = ((0, top, 0), (width, 3, 1))
    if sign < 0:
        bounds = {
            k: ((-hi[0], -hi[1], 0), (-lo[0], -lo[1], 1))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    gap = 2.0**-62
    # A grouped launch estimates x at 2 - 10u, so y at 2 + 8u first
    # appears on retry. Otherwise the peer exits at 1 - 8u and only
    # the next batch sees y at 1 + 12u. Both x impacts are late.
    x = -1 - 12 * u if retry else 1 - 4 * u
    p = tracer("p", "start" if retry else "a", (sign * x, 0, 0.5))
    q = tracer("q", "c", (sign * 0.5, -sign * (end + top), 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(3) - gap), 0, 0.5))
    s = tracer("s", "d", (sign * (5 if retry else 5 + 8 * u), -sign * 7.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (sign, 0, slip) for k in bounds}
    wind["a"] = (sign, sign, slip)
    wind["b"] = (sign * gap / (end + 2 * u), 0, slip)
    wind["c"] = (0, sign, slip)
    rules = {("b", 0, sign): "open", ("d", 0, sign): "open"}
    if wall != "cross":
        rules["a", 1, sign] = wall
    for duration in (end, np.longdouble(end)):
        result = advance_motion(
            cluster,
            MotionState(0.0, (p, q, r, s)),
            duration=duration,
            air_velocity=wind,
            boundaries=rules,
            capacity=1,
            device=device,
        )
        assert [(e.particle, e.kind) for e in result.events] == (
            [("p", "cross"), ("s", "open")] if retry else [("s", "open")]
        )
        assert not result.retained
        assert [row.cell for row in result.particles] == ["a", "c", "b"]


@pytest.mark.parametrize("start", [0.0, 2.0**50])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
def test_late_entry_after_source_opens(trace, device, start, sign, capacity):
    """Only a committed departure frees a slot in the deferred chain."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    bounds = {
        "a": ((0, 0, 0), (2, 1, 1)),
        "b": ((2, 0, 0), (3, 1, 1)),
        "c": ((0, -2, 0), (2, 0, 1)),
        "d": ((0, 0, 2), (2, 1, 3)),
    }
    if sign < 0:
        bounds = {
            k: ((-hi[0], -hi[1], lo[2]), (-lo[0], -lo[1], hi[2]))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    u = math.ulp(start + 1)
    gap = 2.0**-62
    p = tracer("p", "a", (sign * (1 - 2 * u), sign * 0.5, 0.5))
    q = tracer("q", "c", (sign * 0.5, -sign * (1 + u), 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(3) - gap), sign * 0.5, 0.5))
    t = tracer("t", "d", (sign, sign * 0.5, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (sign, 0, slip + 0.5),
        "b": (sign * gap / (1 + 3 * u), 0, slip),
        "c": (0, sign, slip),
        "d": (sign, 0, slip),
    }
    opts = dict(
        capacity=capacity,
        boundaries={
            ("a", 2, 1): "open",
            ("b", 0, sign): "open",
            ("d", 0, sign): "open",
        },
        device=device,
    )
    state = MotionState(start, (p, q, r, t))
    # The unrelated x exit cannot release q. An on-time y entry must
    # still find a slot before p's z exit, even at the same timestamp.
    stay = advance_motion(
        cluster,
        state,
        duration=1.0,
        air_velocity={**wind, "a": (sign, 0, slip)},
        **opts,
    )
    assert [e.particle for e in stay.events] == ["t"]
    assert [row.cell for row in stay.particles] == ["a", "c", "b"]
    on_time = {**wind, "c": (0, sign * (1 + u), slip)}
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(
            cluster,
            state,
            duration=1.0,
            air_velocity=on_time,
            **{**opts, "capacity": 1},
        )
    assert not state.events
    strict = advance_motion(
        cluster, state, duration=np.longdouble(1), air_velocity=wind, **opts
    )
    assert [row.cell for row in strict.particles] == ["c", "b"]
    control = advance_motion(
        cluster,
        MotionState(start, (q, r)),
        duration=1.0,
        air_velocity=wind,
        **opts,
    )
    result = advance_motion(
        cluster, state, duration=1.0, air_velocity=wind, **opts
    )
    assert [(e.particle, e.kind, e.time) for e in result.events] == [
        ("t", "open", start + 1),
        ("p", "open", start + 1),
        ("q", "cross", start + 1),
    ]
    assert result.events[-1:] == control.events
    assert result.particles == control.particles


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("direct", [False, True])
def test_released_entry_frees_its_own_slot(trace, device, capacity, direct):
    """An open exit can free a slot directly or through another transfer."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (2, 1, 1)),
            "b": ((2, 0, 0), (3, 1, 1)),
            "c": ((0, 0, -2), (2, 1, 0)),
            "d": ((0, 0, -4), (2, 1, -2)),
        },
    )
    u = math.ulp(1.0)
    gap = 2.0**-62
    p = tracer("p", "a", (1 - 2 * u, 0.5, 0.5))
    q = tracer("q", "c", (0.5, 0.5, -1 - u))
    r = tracer("r", "b", (np.longdouble(3) - gap, 0.5, 0.5))
    s = tracer("s", "d", (0.5, 0.75, -3.0))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "a": (1, 0 if direct else 0.5, slip),
            "b": (gap / (1 + 3 * u), 0, slip + (0.5 if direct else 0)),
            "c": (0, 0, 1 + slip),
            "d": (0, 0, 1 + slip),
        },
        boundaries={
            ("a", 1, 1): "open",
            ("b", 0, 1): "open",
            ("b", 2, 1): "open",
        },
        device=device,
    )
    if direct:
        # The wide resident itself takes a different exit at 1 s.
        state = MotionState(0.0, (p, r))
        strict = advance_motion(
            cluster, state, duration=np.longdouble(1), capacity=capacity, **opts
        )
        assert [row.cell for row in strict.particles] == ["a"]
        result = advance_motion(
            cluster, state, duration=1.0, capacity=capacity, **opts
        )
        assert [(e.particle, e.destination, e.time) for e in result.events] == [
            ("r", None, 1.0),
            ("p", "b", 1.0),
        ]
        assert [row.cell for row in result.particles] == ["b"]
        return
    state = MotionState(0.0, (p, q, r, s))
    # The wider clock excludes q. With just one slot, s cannot enter c.
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(
            cluster, state, duration=np.longdouble(1), capacity=1, **opts
        )
    assert not state.events
    strict = advance_motion(
        cluster, state, duration=np.longdouble(1), capacity=2, **opts
    )
    assert [row.cell for row in strict.particles] == ["c", "b", "c"]
    result = advance_motion(
        cluster, state, duration=1.0, capacity=capacity, **opts
    )
    assert [(e.particle, e.destination, e.time) for e in result.events] == [
        ("p", None, 1.0),
        ("q", "a", 1.0),
        ("s", "c", 1.0),
    ]
    assert [row.cell for row in result.particles] == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("case", "contact"),
    [
        ("unit", "retain"),
        ("negative", "retain"),
        ("early", "retain"),
        ("early", "periodic"),
        ("solo", "retain"),
        ("peer", "retain"),
        ("middle", "retain"),
    ],
)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
def test_contact_keeps_source_occupied(
    trace, device, case, contact, sign, capacity
):
    """A new flight in the same cell cannot free a source slot."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u = math.ulp(1.0)
    distance = 1.0
    if case == "unit":
        # At the 1 s retain the remaining x distance rounds from
        # 16 to 32 clock spacings, outside the ordinary window.
        start, x, gap = 0.0, 33 + 32 * u, 2.0**-58
        speed, y, entry, exit_time = 1 - 16 * u, 0.0, 1 + u, 1 + 3 * u
    elif case == "early":
        # The x impact is two spacings late. After a contact 14 spacings
        # before the endpoint its new estimate is 18 spacings late.
        start, x, gap = 0.0, 15 - 8 * u, 2.0**-55
        distance = 0.25
        speed, y, entry, exit_time = (
            0.25 * (1 - 2 * u),
            14 * u,
            1 + u,
            1 + 3 * u,
        )
    elif case == "negative":
        # The window halves after the retain. The same resident still
        # blocks the x transfer even though its exit is now out of range.
        start, x, gap = -2.5, 0.0, 2.0**-60
        speed, y, entry, exit_time = 1 - 8 * u, 0.0, 1 + u, 1 + 28 * u
    else:
        # At 0.5 s the relaunched x estimate moves from 4.25 to 4.75 s.
        # Only the disconnected exit narrows the cutoff to 4.5 s.
        start, x, gap = 2.0**50, 2.0**52, 2.0**-11
        speed, y, entry, exit_time = 1 / 4.25, 0.5, 1.25, 1.25
    bounds = {
        "a": ((x - 4, 0, 0), (x + 1, 1, 1)),
        "b": ((x + 1, 0, 0), (x + 4, 1, 1)),
        "c": ((x - 4, 0, -4), (x + 1, 1, 0)),
        "d": ((-2, 0, 4), (2, 1, 5)),
    }
    if case == "middle":
        bounds["g"] = ((x - 4, -1.25, -4), (x + 1, 0, 0))
    if sign < 0:
        bounds = {
            k: ((-hi[0], *lo[1:]), (-lo[0], *hi[1:]))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (sign * (x + 1 - distance), y, 0.5))
    q = tracer("q", "c", (sign * (x - 1), 0.25, -entry))
    r = tracer("r", "b", (sign * (np.longdouble(x + 4) - gap), 0.25, 0.5))
    s = tracer("s", "d", (0, 0.25, 4.5))
    rows = (p, q, r, s) if case in ("peer", "middle") else (p, q, r)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (sign * speed, 1, slip),
        "b": (sign * gap / exit_time, 0, slip),
        "c": (0, 0, 1 + slip),
        "d": (0, 0, 1 + slip),
    }
    expected = [("p", contact, start + (1 - y))]
    cells = ["a", "c", "b"]
    retained = (("p", 1, 1),) if contact == "retain" else ()
    if case == "middle":
        # q retains on y before its deferred z transfer. Its own
        # source must still block t on the next link of the chain.
        rows = (*rows, tracer("t", "g", (sign * (x - 2), -1.25, -2)))
        wind["c"] = (0, 1, 1 + slip)
        wind["g"] = (0, 1, slip)
        expected.append(("q", "retain", start + 0.5))
        cells.append("g")
        retained += (("q", 1, 1),)
    if case in ("peer", "middle"):
        expected.append(("s", "open", start + 0.5))
    state = MotionState(start, rows)
    for duration in (1.0, np.longdouble(1)):
        result = advance_motion(
            cluster,
            state,
            duration=duration,
            air_velocity=wind,
            capacity=capacity,
            boundaries={
                ("a", 1, 1): contact,
                ("b", 0, sign): "open",
                ("d", 2, 1): "open",
            },
            device=device,
        )
        assert [(e.particle, e.kind, e.time) for e in result.events] == expected
        assert [row.cell for row in result.particles] == cells
        assert result.retained == retained
        assert result.particles[1].position[2] == 1 - entry


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("contact", [None, "retain", "periodic", "open"])
@pytest.mark.parametrize("entry", ["z", "x", "late_x"])
def test_contact_before_deferred_axis(trace, device, contact, capacity, entry):
    """Only a departure frees the slot, even for simultaneous x hits."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u = math.ulp(1.0)
    y = 33 + 32 * u
    gap = 2.0**-58
    same = entry != "z"
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, y - 4, 0), (1, y + 1, 1)),
            "b": ((0, y + 1, 0), (1, y + 4, 1)),
            "c": ((-4, y - 4, 0), (0, y + 1, 1))
            if same
            else ((0, y - 4, -4), (1, y + 1, 0)),
        },
    )
    p = tracer("p", "a", (0, y, 0.5))
    q = tracer(
        "q", "c", (-1 - u, y - 1, 0.25) if same else (0.25, y - 1, -1 - u)
    )
    r = tracer("r", "b", (0.25, np.longdouble(y + 4) - gap, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    vx = 1 - 4 * u if entry == "late_x" else 1
    wind = {
        "a": (vx if contact else 0, 1 - 16 * u, slip),
        "b": (0, gap / (1 + 3 * u), slip),
        "c": (1, 0, slip) if same else (0, 0, 1 + slip),
    }
    rules = {("a", 0, 1): contact or "retain", ("b", 1, 1): "open"}
    # With c on the left a periodic hit is a real transfer to c.
    # Only the ordinary clock groups q's return into that same batch.
    swap = same and contact == "periodic"
    state = MotionState(0.0, (p, q, r))
    opts = dict(
        capacity=capacity, device=device, air_velocity=wind, boundaries=rules
    )
    for duration in (np.longdouble(1), 1.0):
        grouped = isinstance(duration, float)
        admitted = grouped or entry != "late_x"
        if swap and admitted and not grouped and capacity == 1:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, duration=duration, **opts)
            assert not state.events
            continue
        result = advance_motion(cluster, state, duration=duration, **opts)
        expected = [("p", contact)] if contact and admitted else []
        cells = ["a", "c", "b"]
        if (swap or contact == "open") and admitted:
            if swap:
                cells[0] = "c"
            else:
                cells.pop(0)
            if grouped:
                expected.append(("q", "cross"))
                cells[-2] = "a"
        assert [(e.particle, e.kind) for e in result.events] == expected
        assert [row.cell for row in result.particles] == cells


@pytest.mark.parametrize("contact", ["retain", "periodic"])
@pytest.mark.parametrize("wall", ["open", "deposit", "periodic", "cross"])
@pytest.mark.parametrize("axes", [(0, 1, 2), (0, 2, 1), (1, 2, 0)])
def test_contact_preserves_a_deferred_corner(
    trace, device, contact, wall, axes
):
    """A same-cell contact cannot release a second late face."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    entry, corner, normal = axes

    def orient(x, y, z):
        point = [0.0] * 3
        point[entry], point[corner], point[normal] = x, y, z
        return tuple(point)

    u = math.ulp(1.0)
    face = 8 - 4 * u
    gap = 2.0**-56
    bounds = {
        "a": ((7, -2, 0), (face, 0, 1)),
        "b": ((face, -2, 0), (10, 0, 1)),
        "d": ((0, -4, 0), (1, -3, 1)),
    }
    rules = {("a", normal, 1): contact, ("b", entry, 1): "open"}
    if wall == "cross":
        bounds["e"] = ((7, 0, 0), (face, 2, 1))
    else:
        rules["a", corner, 1] = wall
    bounds = {k: (orient(*lo), orient(*hi)) for k, (lo, hi) in bounds.items()}
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", orient(face - 0.2, -1 - 4 * u, 0.5))
    r = tracer("r", "b", orient(np.longdouble(10) - gap, -1, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in bounds}
    vx, vy, vz = orient(0.2 * (1 - 12 * u), 1, 0.5)
    wind["a"] = (vx, vy, vz + slip)
    vx, vy, vz = orient(gap / (1 + 13 * u), 0, 0)
    wind["b"] = (vx, vy, vz + slip)
    for duration in (1.0, np.longdouble(1)):
        result = advance_motion(
            cluster,
            MotionState(0.0, (p, r)),
            duration=duration,
            capacity=1,
            air_velocity=wind,
            boundaries=rules,
            device=device,
        )
        assert [
            (e.particle, e.kind, e.axis, e.time) for e in result.events
        ] == [("p", contact, normal, 1.0)]
        assert [row.cell for row in result.particles] == ["a", "b"]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize(
    ("wrap", "floor"),
    [(0.5, -4.5), (0.75, -5.0), (0.75, -4.7), (0.75, -4.6)],
)
def test_peer_before_deferred_patch_after_wrap(
    trace, device, sign, capacity, wrap, floor
):
    """Rounding the launch onto a face cannot invent a wall contact."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    x, start, gap = 2.0**52, 2.0**50, 2.0**-11
    bounds = {
        "a": ((x - 4, -5, 0), (x + 1, 1, 1)),
        "b": ((x + 1, floor, 0), (x + 4, 1, 1)),
        "d": ((x - 4, -5, 4), (x + 4, 1, 5)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (sign * x, 1 - wrap, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(x + 4) - gap), 0, 0.5))
    t = tracer("t", "d", (sign * x, 0, 4.9 - wrap))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        capacity=capacity,
        device=device,
        air_velocity={
            "a": (sign * 0.8, 1, slip),
            "b": (sign * gap / 1.25, 0, slip),
            "d": (0, 0, 1 + slip),
        },
        boundaries={
            ("a", 1, 1): "periodic",
            ("b", 0, sign): "open",
            ("d", 2, 1): "open",
        },
    )
    # The x displacement at the wrap rounds to 0 or 1 m. In either
    # case p reaches the x face at +1.25 s on b's patch. For a wrap
    # at +0.75 s the endpoint is y=-4.75. Reaching y=-4.7 would take
    # another 0.05 s even though both times round to the same clock.
    for rows in ((p, r), (p, r, t)):
        for duration in (1.0, np.longdouble(1)):
            result = advance_motion(
                cluster, MotionState(start, rows), duration=duration, **opts
            )
            assert [
                (e.kind, e.time - start)
                for e in result.events
                if e.particle == "p"
            ] == [("periodic", wrap)]
            assert not result.retained
            assert [row.cell for row in result.particles] == ["a", "b"]
            assert result.particles[0].position[1] == -4 - wrap


@pytest.mark.parametrize("wall", ["retain", "open", "deposit"])
@pytest.mark.parametrize("gap_steps", [0, 8])
def test_rounded_relaunch_before_deferred_opening(
    trace, device, wall, gap_steps
):
    """A rounded zero or positive duration can both precede the patch."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u, gap = math.ulp(1.0), 2.0**-55
    wrap_steps = gap_steps + 1
    distance = 4 if gap_steps else 1
    cluster = _motion_cluster(
        trace,
        {
            "a": ((60, 0, 0), (64, 2, 1)),
            "b": ((64, 0, (wrap_steps + 0.5) * u), (68, 2, 1)),
        },
    )
    p = tracer("p", "a", (64 - distance, 1, wrap_steps * u))
    r = tracer("r", "b", (np.longdouble(68) - gap, 1, 0.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        capacity=1,
        device=device,
        air_velocity={
            "a": (distance * (1 - 2 * u), 0, 1 + slip),
            "b": (gap / (1 + 3 * u), 0, slip),
        },
        boundaries={
            ("a", 2, 1): "periodic",
            ("a", 0, 1): wall,
            ("b", 0, 1): "open",
        },
    )
    # The true x impact is two spacings late. The rounded estimate
    # reaches x one spacing early, still below the receiving patch.
    state = MotionState(0.0, (p, r))
    for duration in (1.0, np.longdouble(1)):
        result = advance_motion(cluster, state, duration=duration, **opts)
        assert [(e.kind, e.time) for e in result.events] == [
            ("periodic", 1 - wrap_steps * u)
        ]
        assert [row.cell for row in result.particles] == ["a", "b"]
        assert not result.retained
        assert result.particles[0].position[2] == wrap_steps * u


@pytest.mark.parametrize(
    ("contact", "split"),
    [("retain", 0.75), ("periodic", 0.25), ("periodic", 0.625)],
)
def test_contact_can_change_a_deferred_patch(trace, device, contact, split):
    """Only a change at the projected impact releases the transfer."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    x = 2.0**52
    start = 2.0**50
    bounds = {
        "a": ((x - 4, 0, 0), (x + 1, 1, 1)),
        "b": ((x + 1, 0, 0), (x + 4, 0.75, 1)),
        "c": ((x + 1, 0.75, 0), (x + 4, 1, 1)),
        "d": ((-2, 0, 4), (0, 1, 5)),
    }
    if contact == "periodic":
        bounds["b"] = ((x + 1, split, 0), (x + 4, 1, 1))
        bounds["c"] = ((x + 1, 0, 0), (x + 4, split, 1))
    cluster = _motion_cluster(trace, bounds)
    gap = 2.0**-11
    p = tracer("p", "a", (x, 0.25, 0.5))
    wide_patch = split == 0.625
    r = tracer(
        "r",
        "b",
        (np.longdouble(x + 4) - gap, 0.75 if wide_patch else 0.25, 0.5),
    )
    peer_time = 0.5 if wide_patch else 0.25
    s = tracer("s", "d", (-peer_time, 0.25, 4.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # At the peer exit p faces occupied b. Retention puts p at y=1.
    # The wrap starts at y=0 but reaches x at y≈0.5, inside c only
    # for the wider lower patch.
    result = advance_motion(
        cluster,
        MotionState(start, (p, r, s)),
        duration=1.0,
        capacity=1,
        air_velocity={
            "a": (0.8, 1, slip),
            "b": (gap / 1.25, 0, slip),
            "c": (0, 0, slip),
            "d": (1, 0, slip),
        },
        boundaries={
            ("a", 1, 1): contact,
            ("b", 0, 1): "open",
            ("d", 0, 1): "open",
        },
        device=device,
    )
    expected = [("s", None, peer_time), ("p", "a", 0.75)]
    if contact == "retain" or wide_patch:
        expected.append(("p", "c", 0.75))
    assert [
        (e.particle, e.destination, e.time - start) for e in result.events
    ] == expected
    assert [row.cell for row in result.particles] == [expected[-1][1], "b"]


@pytest.mark.parametrize(
    ("wall", "occupied"),
    [("open", False), ("deposit", False), ("cross", False), ("cross", True)],
)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
def test_retain_resolves_deferred_face(
    trace, device, wall, occupied, sign, capacity
):
    """A wrap exposes a wall on x. Once x retains, y can proceed."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u = math.ulp(1.0)
    gap = 2.0**-55
    bounds = {
        "a": ((11, 0, 0), (15.25, 2, 1)),
        "b": ((15.25, 0, 0.5), (19, 2, 1)),
    }
    rules = {("a", 2, 1): "periodic", ("b", 0, sign): "open"}
    if wall == "cross":
        bounds["c"] = ((11, 2, 0), (15.25, 4, 1))
    else:
        rules["a", 1, 1] = wall
    if sign < 0:
        bounds = {
            k: ((-hi[0], *lo[1:]), (-lo[0], *hi[1:]))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (sign * 15, 1 - 8 * u, 2 * u))
    r = tracer("r", "b", (sign * (np.longdouble(19) - gap), 1, 0.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in bounds}
    wind["a"] = (sign * 0.25 * (1 - 4 * u), 1, slip + 1)
    wind["b"] = (sign * gap / (1 + 3 * u), 0, slip)
    opts = dict(
        air_velocity=wind, boundaries=rules, capacity=capacity, device=device
    )
    residents = (tracer("s", "c", (sign * 12, 3, 0.25)),) if occupied else ()
    state = MotionState(0.0, (p, r, *residents))
    wrap = 1 - 2 * u
    strict = advance_motion(cluster, state, duration=np.longdouble(1), **opts)
    assert [(e.kind, e.time) for e in strict.events] == [("periodic", wrap)]
    # Extending the receiving patch down to z = 0 leaves x blocked.
    # The wrap alone must not release y.
    lo, hi = bounds["b"]
    full = {**bounds, "b": ((lo[0], 0, 0), hi)}
    blocked = advance_motion(
        _motion_cluster(trace, full), state, duration=1.0, **opts
    )
    assert [(e.kind, e.time) for e in blocked.events] == [("periodic", wrap)]
    # Restart just after the wrap, with no pending route to the upper
    # patch. The lower patch retains x and leaves the y event eligible.
    restart = MotionState(
        wrap,
        (
            replace(p, position=(sign * 15.25, 2 - 10 * u, 0.0)),
            replace(r, position=(sign * 17, 1, 0.75)),
            *residents,
        ),
    )
    retained = replace(restart, retained=(("p", 0, sign),))
    if occupied and capacity == 1:
        for initial, dt in ((retained, 2 * u), (restart, 2 * u), (state, 1.0)):
            before = replace(initial)
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, initial, duration=dt, **opts)
            assert initial == before
        return
    control = advance_motion(cluster, restart, duration=2 * u, **opts)
    assert [(e.kind, e.axis, e.time) for e in control.events] == [
        ("retain", 0, wrap),
        (wall, 1, 1.0),
    ]
    resumed = advance_motion(cluster, retained, duration=2 * u, **opts)
    assert resumed.events == control.events[1:]
    result = advance_motion(cluster, state, duration=1.0, **opts)
    assert [(e.kind, e.axis, e.time) for e in result.events[:1]] == [
        ("periodic", 2, wrap)
    ]
    assert result.events[1:] == control.events
    expected = ["c", "b"] if wall == "cross" else ["b"]
    if occupied:
        expected.append("c")
    assert [row.cell for row in result.particles] == expected


@pytest.mark.parametrize("pair", ["self", "absent", "other"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_excluded_periodic_destination(trace, device, pair, sign):
    """Only a wrap into another cell could release the resident's slot."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u, gap = math.ulp(1.0), 2.0**-55
    bounds = {
        "a": ((0, -2, 0), (4, 0, 1)),
        "b": ((0, 0, 0), (4, 2, 1)),
    }
    if pair != "self":
        y = 0 if pair == "other" else 3
        bounds["c"] = ((-3, y, 0), (-2, y + 2, 1))
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (sign * 2, -1 - 4 * u, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(4) - gap), 1, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in bounds}
    wind["a"] = (0, 1, slip)
    wind["b"] = (sign * gap / (1 + 3 * u), 0, slip)
    state = MotionState(0.0, (p, r))
    opts = dict(
        air_velocity=wind,
        device=device,
        boundaries={("b", 0, sign): "periodic"},
    )
    for capacity in (1, 2):
        if pair != "other" and capacity == 1:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(
                    cluster, state, duration=1.0, capacity=capacity, **opts
                )
            assert not state.events
            continue
        result = advance_motion(
            cluster, state, duration=1.0, capacity=capacity, **opts
        )
        assert [(e.particle, e.destination) for e in result.events] == (
            [] if pair == "other" else [("p", "b")]
        )
    if pair == "absent":
        with pytest.raises(ValueError, match="unpaired periodic"):
            advance_motion(
                cluster,
                MotionState(0.0, (r,)),
                duration=2.0,
                capacity=1,
                **opts,
            )


@pytest.mark.parametrize("patch", ["upper", "lower", "full", "absent", "exit"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_excluded_patch_after_wrap(trace, device, patch, sign):
    """Only a departure still possible after the wrap defers the entry."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u, gap = math.ulp(1.0), 2.0**-55
    bounds = {
        "a": ((0, -2, 0), (4, 0, 1)),
        "b": ((0, 0, 0), (4, 2, 1)),
    }
    if patch != "absent":
        lo = 0 if patch in ("lower", "full") else 0.5
        bounds["c"] = ((4, 0, lo), (5, 2, 0.5 if patch == "lower" else 1))
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (sign * 2, -1 - 6 * u, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(4) - gap), 1, 12 * u))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in bounds}
    wind["a"] = (0, 1, slip)
    wind["b"] = (sign * gap / (1 + 3 * u), 0, 1 + slip)
    wall = "open" if patch == "exit" else "periodic"
    opts = dict(
        air_velocity=wind, device=device, boundaries={("b", 2, 1): wall}
    )
    # At the late x arrival r would be about 15 spacings above z=0.
    # An upper patch can no longer take it. A lower patch now can.
    state = MotionState(0.0, (p, r))
    for cap in (1, 2):
        if cap == 1 and patch in ("upper", "absent"):
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(
                    cluster, state, duration=1.0, capacity=cap, **opts
                )
            assert not state.events and state.particles == (p, r)
            continue
        result = advance_motion(
            cluster, state, duration=1.0, capacity=cap, **opts
        )
        expected = [("r", wall, 1 - 12 * u)]
        if patch not in ("lower", "full"):
            expected.append(("p", "cross", 1.0))
        assert [(e.particle, e.kind, e.time) for e in result.events] == expected


@pytest.mark.parametrize("delay", [10, 12])
@pytest.mark.parametrize("wall", ["open", "deposit", "cross"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_delayed_face_after_wrap(trace, device, delay, wall, sign):
    """Rounding x away from the new wall must not suppress y."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u, gap = math.ulp(1.0), 2.0**-55
    bounds = {
        "a": ((60, 0, 0), (64, 2, 1)),
        "b": ((64, 0, 0.5), (68, 2, 1)),
    }
    rules = {("a", 2, 1): "periodic", ("b", 0, sign): "open"}
    if wall == "cross":
        bounds["c"] = ((60, 2, 0), (64, 4, 1))
    else:
        rules["a", 1, 1] = wall
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (sign * 62.875, 1 - delay * u, u))
    r = tracer("r", "b", (sign * (np.longdouble(68) - gap), 1, 0.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in bounds}
    wind["a"] = (sign * 1.125 * (1 - 14 * u), 1, slip + 1)
    wind["b"] = (sign * gap / (1 + 3 * u), 0, slip)
    opts = dict(air_velocity=wind, device=device, boundaries=rules, capacity=1)
    # After the wrap, x arrives about 27.44 spacings late. Only the
    # later y estimate groups x into the ordinary 16-spacing window.
    point = (sign * (64 - 32 * u), 2 - (delay + 1) * u, 0.0)
    restart = MotionState(1 - u, (replace(p, position=point), r))
    control = advance_motion(cluster, restart, duration=u, **opts)
    expected = [("retain", 0)] if delay == 12 else []
    assert [(e.kind, e.axis) for e in control.events] == [*expected, (wall, 1)]
    state = MotionState(0.0, (p, r))
    # The wrap starts at zero but reaches z=u by the endpoint. A low
    # rim still receives the pending x transfer, so y must wait.
    for low in (0.0, u / 2):
        bounds["b"] = ((64, 0, low), (68, 2, 1))
        lower = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
        held = advance_motion(lower, state, duration=1.0, **opts)
        assert [(e.kind, e.time) for e in held.events] == [("periodic", 1 - u)]
        assert [row.cell for row in held.particles] == ["a", "b"]
    result = advance_motion(cluster, state, duration=1.0, **opts)
    assert result.events[0].kind == "periodic"
    assert result.events[1:] == control.events
    if wall == "cross":
        s = tracer("s", "c", (sign * 62, 3, 0.25))
        full = MotionState(0.0, (p, r, s))
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, full, duration=1.0, **opts)
        assert not full.events


def test_grouped_retain_without_pending_transfer(trace, device):
    """A committed retain can still slide before the checkpoint."""
    u = math.ulp(1.0)
    cluster = _motion_cluster(
        trace,
        {
            "a": ((11, 0, 0), (15.25, 4, 1)),
            "b": ((15.25, 1 - u, 0), (19, 3, 1)),
            "s": ((-2, 6, 0), (0, 8, 1)),
        },
    )
    p = tracer("p", "a", (15, 0, 0.5))
    s = tracer("s", "s", (-1 + 2 * u, 7, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # At the peer exit the ordinary batch retains p one spacing
    # below the opening. No blocked transfer precedes the retain.
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, s)),
        duration=1.0,
        capacity=1,
        device=device,
        air_velocity={
            "a": (0.25 * (1 - 4 * u), 1, slip),
            "b": (0, 0, slip),
            "s": (1, 0, slip),
        },
        boundaries={("s", 0, 1): "open"},
    )
    assert [(e.kind, e.time) for e in end.events] == [
        ("retain", 1 - 2 * u),
        ("open", 1 - 2 * u),
        ("cross", 1 - u),
    ]
    assert [row.cell for row in end.particles] == ["b"]
    assert not end.retained


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
def test_grouped_retain_before_opening(trace, device, sign, capacity):
    """Distinguish a pending flight from a checkpoint on the wall."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u, gap = math.ulp(1.0), 2.0**-55
    bounds = {
        "a": ((11, 0, 0), (15.25, 4, 1)),
        "b": ((15.25, 0, u), (19, 2, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (sign * 15, 1 - 8 * u, 2 * u))
    r = tracer("r", "b", (sign * (np.longdouble(19) - gap), 1, 0.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        capacity=capacity,
        device=device,
        air_velocity={
            "a": (sign * 0.25 * (1 - 4 * u), 1, slip + 1),
            "b": (sign * gap / (1 + 3 * u), 0, slip),
        },
        boundaries={("a", 2, 1): "periodic", ("b", 0, sign): "open"},
    )
    # The wrap rounds x to the wall, but the impact at about 1+4u
    # would be at z≈6u inside b. That transfer is still pending.
    for duration in (1.0, np.longdouble(1)):
        end = advance_motion(
            cluster, MotionState(0.0, (p, r)), duration=duration, **opts
        )
        assert [(e.kind, e.time) for e in end.events] == [
            ("periodic", 1 - 2 * u)
        ]
        assert not end.retained
        assert [row.cell for row in end.particles] == ["a", "b"]
        assert end.particles[0].position[2] == 2 * u
    # A stored point on the wall really does reach the opening at
    # z=u one spacing later, with or without an existing retain.
    wall = replace(p, position=(sign * 15.25, 2 - 10 * u, 0.0))
    restart = MotionState(1 - 2 * u, (wall, r), retained=(("p", 0, sign),))
    for state in (restart, replace(restart, retained=())):
        dt = 1 - state.time
        if capacity == 1:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, duration=dt, **opts)
            assert not state.events
            continue
        result = advance_motion(cluster, state, duration=dt, **opts)
        last = result.events[-1]
        assert (last.kind, last.destination, last.time) == ("cross", "b", 1 - u)
        assert last.record.position[2] == u
        assert not result.retained


@pytest.mark.parametrize("wall", ["periodic", "retain"])
@pytest.mark.parametrize("targeted", [False, True])
@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("sign", [-1, 1])
def test_reroute_after_window_shrinks(
    trace, device, wall, targeted, capacity, sign
):
    """Both patches still have a resident when the window halves."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u = math.ulp(1.0)
    gap = 2.0**-60
    # Initially p faces b. A wrap returns to the bottom patch, while
    # retention reaches the top patch after an earlier x exit.
    split = 0.5 if wall == "periodic" else 1 - 12 * u
    lower, upper = ("c", "b") if wall == "periodic" else ("b", "c")
    bounds = {
        "a": ((-4, 0, 0), (1, 1, 1)),
        lower: ((1, 0, 0), (4, split, 1)),
        upper: ((1, split, 0), (4, 1, 1)),
        "e": ((1, 0, -4), (4, 1, 0)),
        "d": ((-2, 2, 0), (0, 3, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (0, 0, 0.5))
    x = sign * (np.longdouble(4) - gap)
    y = {lower: split / 2, upper: (split + 1) / 2}
    rows = [
        p,
        tracer("r", "b", (x, y["b"], 0.5)),
        tracer("t", "c", (x, y["c"], 0.5)),
    ]
    if targeted:
        rows.append(tracer("q", "e", (2 * sign, y["c"], -1 - 4 * u)))
    expected = []
    if wall == "retain":
        rows.append(tracer("s", "d", (sign * (-1 + 24 * u), 2.5, 0.5)))
        expected.append(("s", "open", -1.5 - 24 * u))
    expected.append(("p", wall, -1.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (sign * (1 - 8 * u), 1, slip),
        "b": (sign * gap / (1 + 28 * u), 0, slip),
        "c": (sign * gap / (1 + 28 * u), 0, slip),
        "e": (0, 0, 1 + slip),
        "d": (sign, 0, slip),
    }
    rules = {(k, 0, sign): "open" for k in ("b", "c", "d")}
    rules["a", 1, 1] = wall
    for duration in (np.longdouble(1), 1.0):
        result = advance_motion(
            cluster,
            MotionState(-2.5, tuple(rows)),
            duration=duration,
            capacity=capacity,
            device=device,
            air_velocity=wind,
            boundaries=rules,
        )
        assert [(e.particle, e.kind, e.time) for e in result.events] == expected
        assert {r.id: r.cell for r in result.particles} == {
            r.id: r.cell for r in rows if r.id != "s"
        }


def _mirror_motion_boxes(bounds, sign):
    """Reflect the x coordinates and preserve the order of each pair."""
    if sign > 0:
        return bounds
    return {
        k: ((-hi[0], *lo[1:]), (-lo[0], *hi[1:]))
        for k, (lo, hi) in bounds.items()
    }


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("earlier", [False, True])
@pytest.mark.parametrize("lead", [20, 33, None])
def test_later_entry_after_window_shrinks(
    trace, device, capacity, sign, earlier, lead
):
    """The excluded resident blocks w with or without an earlier entry."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    u = math.ulp(1.0)
    face = 33 + 32 * u
    gap = 2.0**-58
    bounds = {
        "a": ((30, 0, 0), (face, 1, 1)),
        "b": ((face, 0, 0), (36, 1, 1)),
        "d": ((face, 0, -2), (36, 1, 0)),
        "e": ((-2, 2, 0), (0, 3, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (sign * (face - 1), 0.5, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(36) - gap), 0.5, 0.5))
    exit_delay = 0.6 if lead is None else 1 - lead * u
    s = tracer("s", "e", (-sign * exit_delay, 2.5, 0.5))
    w = tracer("w", "d", (sign * 35, 0.5, -1 - 13 * u))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # At -2.5 s the window spans 32 spacings. Only the exit 20
    # spacings early groups through the endpoint. At every later
    # batch the window can see w at +13 but misses r at +31.
    wind = {
        "a": (sign * (1 - 10 * u), 0, slip),
        "b": (sign * gap / (1 + 31 * u), 0, slip),
        "d": (0, 0, 1 + slip),
        "e": (sign, 0, slip),
    }
    rows = (p, r, s, w) if earlier else (r, s, w)
    for duration in (np.longdouble(1), 1.0):
        result = advance_motion(
            cluster,
            MotionState(-2.5, rows),
            duration=duration,
            air_velocity=wind,
            boundaries={("b", 0, sign): "open", ("e", 0, sign): "open"},
            capacity=capacity,
            device=device,
        )
        assert [(e.particle, e.time) for e in result.events] == [
            ("s", -2.5 + exit_delay)
        ]
        assert [r.cell for r in result.particles] == (
            ["a", "b", "d"] if earlier else ["b", "d"]
        )
    if lead is None and not earlier:
        # A real departure after s still releases the slot. The
        # ordinary window then permits w to enter at the checkpoint.
        released = advance_motion(
            cluster,
            MotionState(
                -2.5, (replace(r, position=(r.position[0], 0.125, 0.5)), s, w)
            ),
            duration=1.0,
            air_velocity={**wind, "b": (wind["b"][0], 1, slip)},
            boundaries={
                ("b", 0, sign): "open",
                ("b", 1, 1): "open",
                ("e", 0, sign): "open",
            },
            capacity=capacity,
            device=device,
        )
        assert [(e.particle, e.kind, e.time) for e in released.events] == [
            ("s", "open", -1.9),
            ("r", "open", -1.625),
            ("w", "cross", -1.5),
        ]
        assert [(row.id, row.cell) for row in released.particles] == [
            ("w", "b")
        ]


@pytest.mark.parametrize("width", [3, 9])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("kind", ["retain", "open", "deposit", "cross"])
def test_pending_cycle_after_retain(trace, device, width, sign, kind):
    """An independent exit cannot free either slot of a deferred cycle."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    x, start, gap = 2.0**52, 2.0**50, 2.0**-11
    end = x + 1 + width
    bounds = {
        "a": ((x - 4, 0, 0), (x + 1, 1, 1)),
        "b": ((x + 1, 0, 0), (end, 0.75, 1)),
        "c": ((x + 1, 0.75, 0), (end, 1, 1)),
        "d": ((x - 4, 2, 4), (end, 3, 5)),
        "e": ((x - 4, 4, 4), (end, 5, 5)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(bounds, sign))
    p = tracer("p", "a", (sign * x, 0.25, 0.5))
    q = tracer("q", "c", (sign * (end - 1), 0.875, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(end) - gap), 0.25, 0.5))
    s = tracer("s", "d", (sign * end, 2.25, 4.5))
    t = tracer("t", "e", (sign * x, 4.25, 4.2))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (sign * 0.8, 1, slip),
        "b": (sign * gap / 1.25, 0, slip),
        "c": (sign * 0.8, 0, slip),
        "d": (sign, 0, slip),
        "e": (0, 0, 1 + slip),
    }
    rules = {
        ("a", 0, -sign): "periodic",
        ("b", 0, sign): "open",
        ("c", 0, sign): "periodic",
        ("d", 0, sign): "open",
        ("e", 2, 1): "open",
    }
    # A departure on the other axis can also remove p or change its
    # wind. It must happen before the tentative x exchange.
    if kind != "retain":
        cells = bounds.copy()
        flow = wind.copy()
        walls = rules.copy()
        if kind == "cross":
            cells["f"] = ((x - 4, 1, 0), (x + 1, 2, 1))
            flow["f"] = (0, 0, slip)
        else:
            walls["a", 1, 1] = kind
        domain = _motion_cluster(trace, _mirror_motion_boxes(cells, sign))
        span = 4 if width == 9 else 2
        ordinary = replace(r, position=(sign * (end - span), 0.3125, 0.5))
        # In the narrow cell an x gap of 0.4 m rounds to zero.
        # Use a transverse exit there to keep the departure excluded.
        walls["b", 1, -1] = "open"
        velocity = (3.2, 0) if width == 9 else (0.25, -0.25)
        for occupant, mode, (vx, vy) in (
            (r, "open", (gap / 1.25, 0)),
            (ordinary, "periodic", velocity),
        ):
            walls["b", 0, sign] = mode
            flow["b"] = (sign * vx, vy, slip)
            result = advance_motion(
                domain,
                MotionState(start, (p, q, occupant, s)),
                duration=1.0,
                capacity=1,
                device=device,
                air_velocity=flow,
                boundaries=walls,
            )
            (event,) = [e for e in result.events if e.particle == "p"]
            assert (event.kind, event.time - start) == (kind, 0.75)
            assert [row.cell for row in result.particles if row.id == "p"] == (
                ["f"] if kind == "cross" else []
            )
        return
    # s is on its face. At +0.75 s p retains and now faces c instead
    # of b. Both legs of the resulting a <-> c cycle are due at +1.25 s.
    for rows in ((p, q, r, s), (p, q, r, s, t)):
        for duration in (np.longdouble(1), 1.0):
            result = advance_motion(
                cluster,
                MotionState(start, rows),
                duration=duration,
                capacity=1,
                device=device,
                air_velocity=wind,
                boundaries=rules,
            )
            assert [
                (e.particle, e.kind, e.time - start)
                for e in result.events
                if e.particle != "t"
            ] == [("s", "open", 0.0), ("p", "retain", 0.75)]
            assert [row.cell for row in result.particles] == ["a", "c", "b"]
            assert [e.kind for e in result.events if e.particle == "t"] == (
                ["open"] if t in rows else []
            )
    if width == 9:
        # The earlier retain changes the receiving patch even for an
        # ordinary resident with an excluded departure on another axis.
        resident = replace(r, position=(sign * (end - 4), 0.3125, 0.5))
        ordinary = {
            **rules,
            ("b", 0, sign): "periodic",
            ("b", 1, -1): "open",
            ("b", 2, 1): "deposit",
        }
        for speed in (
            (sign * 3.2, 0, slip),
            (sign * 0.25, -0.25, slip),
            (sign * 0.25, 0, slip + 0.4),
        ):
            for dt in (1.0, np.longdouble(1.0)):
                result = advance_motion(
                    cluster,
                    MotionState(start, (p, q, resident, s)),
                    duration=dt,
                    capacity=1,
                    device=device,
                    air_velocity={**wind, "b": speed},
                    boundaries=ordinary,
                )
                assert [
                    (e.particle, e.kind, e.time - start) for e in result.events
                ] == [("s", "open", 0), ("p", "retain", 0.75)]
                assert [row.cell for row in result.particles] == ["a", "c", "b"]
        # Opening c on a different axis really frees its slot.
        leaving = replace(q, position=(*q.position[:2], 0.95))
        released = advance_motion(
            cluster,
            MotionState(start, (p, leaving, r, s)),
            duration=1.0,
            capacity=1,
            device=device,
            air_velocity={**wind, "c": (sign * 0.8, 0, slip + 0.0625)},
            boundaries={**rules, ("c", 2, 1): "open"},
        )
        assert [(e.particle, e.kind) for e in released.events[-2:]] == [
            ("q", "open"),
            ("p", "cross"),
        ]
        assert [row.cell for row in released.particles] == ["c", "b"]
        # Ordinary simultaneous exchanges with no deferred route still
        # use the shared capacity of the batch.
        swap = advance_motion(
            cluster,
            MotionState(
                start, (replace(p, position=(sign * x, 0.875, 0.5)), q)
            ),
            duration=1.0,
            capacity=1,
            device=device,
            air_velocity={**wind, "a": wind["c"]},
            boundaries=rules,
        )
        assert [row.cell for row in swap.particles] == ["c", "a"]


@pytest.mark.parametrize("arrival", [None, 1.0, 1.25])
@pytest.mark.parametrize("sign", [-1, 1])
def test_deferred_checkpoint_finishes_flights(trace, device, sign, arrival):
    """A deferred estimate cannot set the checkpoint or another hit's time."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    x = 2.0**52
    z = 3.125 if arrival == 1.25 else 3.0
    bounds = {
        "a": ((x - 4, 0, 0), (x + 1, 1, 2)),
        "b": ((x + 1, 0, 0), (x + 4, 1, 0.9375)),
        "c": ((x + 1, 0, 0.9375), (x + 4, 1, 2)),
        "d": ((-2, 0, 2), (16, 1, z)),
        "e_hi": ((0, 0, z), (16, 1, 4)),
        "e_low": ((-2, 0, z), (0, 1, 4)),
        "east": ((0, 1, 2), (16, 2, 3)),
        "west": ((-2, 1, 2), (0, 2, 3)),
    }
    if sign < 0:
        bounds = {
            k: ((-hi[0], *lo[1:]), (-lo[0], *hi[1:]))
            for k, (lo, hi) in bounds.items()
        }
    cluster = _motion_cluster(trace, bounds)
    gap = 2.0**-11
    p = tracer("p", "a", (sign * x, 0.25, 0.5))
    r = tracer("r", "b", (sign * (np.longdouble(x + 4) - gap), 0.5, 0.5))
    q = tracer("q", "d", (-sign, 0.5, 2.5))
    # At 0.75 s q would enter e_low. At 1 s it reaches the rim and
    # selects e_hi. A late transfer there must wait for its resident.
    other = tracer(
        "s", "e_hi", (sign * (np.longdouble(16) - 2.0**-56), 0.5, 3.5)
    )
    peers = (other,) if arrival == 1.25 else ()
    state = MotionState(2.0**50, (p, q, r, *peers))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # At the 0.75 s retain, x rounds onto the shared face at z=0.875.
    # That candidate points into b. Moving to the endpoint before
    # routing it would select c instead. The true x flight lasts 1.25 s.
    wind = {
        "a": (sign * 0.8, 1, slip + 0.5),
        "b": (sign * gap / 1.25, 0, slip),
        "c": (0, 0, slip),
        "d": (sign, 0, slip + (0.5 if arrival else 0)),
        "e_hi": (sign * 2.0**-56 / 1.25, 0, slip),
        "e_low": (0, 0, slip),
        "east": (0, 0, slip),
        "west": (0, 0, slip),
    }
    for duration in (1.0, np.longdouble(1)):
        opts = dict(
            duration=duration,
            air_velocity=wind,
            capacity=1,
            boundaries={("b", 0, sign): "open", ("e_hi", 0, sign): "open"},
            device=device,
        )
        solo = advance_motion(
            cluster, MotionState(state.time, (q, *peers)), **opts
        )
        end = advance_motion(cluster, state, **opts)
        assert end.time == state.time + 1
        assert [(e.particle, e.kind, e.time) for e in end.events[:1]] == [
            ("p", "retain", state.time + 0.75)
        ]
        assert end.events[1:] == solo.events
        assert end.particles[1] == solo.particles[0]
        assert end.particles[1].position == (0.0, 0.5, 3.0 if arrival else 2.5)
        assert end.particles[0].position == (sign * (x + 1), 1.0, 1.0)
        assert [row.cell for row in end.particles] == [
            "a",
            "e_hi" if arrival == 1.0 else "d",
            "b",
            *(row.cell for row in peers),
        ]
        if arrival:
            assert [e.time for e in end.events[1:]] == (
                [state.time + 1] if arrival == 1.0 else []
            )
            continue
        # A stop at 0.75 s would route q into west on restart. On the
        # rim the lower parcel ID wins in either orientation.
        restart = {k: (0, 0, slip) for k in bounds}
        restart["d"] = (0, 1, slip)
        continued = advance_motion(
            cluster,
            end,
            duration=np.longdouble(0.5),
            air_velocity=restart,
            capacity=1,
            boundaries=opts["boundaries"],
            device=device,
        )
        assert continued.particles[1].cell == "east"


def test_unreachable_periodic_corner_with_wide_peer(trace, device):
    """Only a reachable periodic face needs a matching patch."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (2, 2, 1)),
            "b": ((5, -2, 0), (6, -1, 1)),
        },
    )
    gap = 2.0**-61
    x = 1 - 2.0**-51
    p = tracer("p", "a", (x, x, 0.5))
    r = tracer("r", "b", (np.longdouble(6) - gap, -1.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        duration=1.0,
        capacity=1,
        boundaries={
            ("a", 0, 1): "open",
            ("a", 1, 1): "periodic",
            ("b", 0, 1): "open",
        },
        device=device,
    )
    for rows in ((p,), (r, p)):
        state = MotionState(0.0, rows)
        wind = {"a": (0, 1, slip), "b": (gap / (1 + math.ulp(1.0)), 0, slip)}
        with pytest.raises(ValueError, match="unpaired periodic face"):
            advance_motion(cluster, state, air_velocity=wind, **opts)
        assert not state.events and state.particles == rows
        wind["a"] = (1, 1, slip)
        end = advance_motion(cluster, state, air_velocity=wind, **opts)
        assert [(e.particle, e.axis, e.kind, e.time) for e in end.events] == [
            ("p", 0, "open", 1.0)
        ]


@pytest.mark.parametrize("reverse", [False, True])
def test_wide_translated_peer_at_restart(trace, device, reverse, tmp_path):
    """Only the disconnected particle needs extra precision on restart."""
    if np.finfo(np.longdouble).nmant != 63:
        pytest.skip("the translated fixture uses 64-bit significand rounding")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "b": ((1, 0, 0), (2, 1, 1)),
            "d": ((0, 0, 2), (1, 2, 3)),
        },
    )
    p = tracer("p", "a", (0.5 + 2.0**-51, 0.5, 0.5))
    r = tracer("r", "b", (1.5, 0.5, 0.5))
    q = tracer("q", "d", (0.5, 1.0, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    t = 1 + 2.0**-32
    m = 1 + 3 * 2.0**-31
    opts = dict(
        mesh_velocity=(0, m, 0),
        capacity=1,
        device=device,
        boundaries={("b", 0, 1): "open"},
    )
    wind = {k: (int(k != "d"), m, slip) for k in cluster.bounds}
    for group in ((p, r), (p, r, q)):
        mid = advance_motion(
            cluster,
            MotionState(0.0, group),
            duration=np.longdouble(t),
            air_velocity=(0, m, slip),
            **opts,
        )
        for row in mid.particles:
            local = row.position[1] - m * mid.time
            assert local == (
                np.longdouble(1) + 2.0**-63 if row.id == "q" else 0.5
            )
        if reverse:
            mid = replace(mid, particles=mid.particles[::-1])
        end = advance_motion(
            cluster, mid, duration=0.5 - 2.0**-52, air_velocity=wind, **opts
        )
        when = t + 0.5 - 2.0**-51
        assert [(e.particle, e.destination, e.time) for e in end.events] == [
            ("p", "b", when),
            ("r", None, when),
        ]
        path = tmp_path / "ordinary.json"
        end.save(path)
        assert MotionState.load(path) == end


@pytest.mark.parametrize("peer", ["none", "ordinary", "wide"])
def test_ordinary_restart_single_rounding(trace, device, peer, tmp_path):
    """A separate retain must not round a transverse displacement twice."""
    if peer == "wide" and np.finfo(np.longdouble).nmant < 62:
        pytest.skip("the peer's sub-float64 offset needs a wider significand")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 2, 1)),
            "b": ((1, 0, 0), (2, 1, 1)),
            "c": ((1, 1, 0), (2, 2, 1)),
            "d": ((0, 0, 2), (1, 1, 3)),
        },
    )
    p = tracer("p", "a", (0.0, 1.0, 0.5))
    r = tracer("r", "d", (0.5, 0.5, 2.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    t = 1 + 2.0**-32
    mid = advance_motion(
        cluster,
        MotionState(0.0, (p,) if peer == "none" else (p, r)),
        duration=np.longdouble(t),
        air_velocity=(0, 0, slip),
        capacity=1,
        device=device,
    )
    if peer == "wide":
        y = np.longdouble(0.5) + 2.0**-63
        mid = replace(
            mid,
            particles=(mid.particles[0], replace(r, position=(0.5, y, 2.5))),
        )
    # The displacement in one second is just above half a float64 spacing.
    wind = {k: (1, 0, slip) for k in cluster.bounds}
    wind["a"] = (1, math.nextafter(2.0**-53, 1.0), slip)
    for dt in (1.0, np.longdouble(1)):
        end = advance_motion(
            cluster,
            mid,
            duration=dt,
            air_velocity=wind,
            capacity=1,
            device=device,
        )
        impact = end.events[-1]
        assert (impact.particle, impact.destination, impact.time) == (
            "p",
            "c",
            t + 1,
        )
        assert impact.record.position[1] == math.nextafter(1.0, 2.0)
        if isinstance(dt, float):
            path = tmp_path / "restart.json"
            end.save(path)
            assert MotionState.load(path) == end


@pytest.mark.parametrize("offset, destination", [(1, "b"), (2, "b"), (3, "c")])
@pytest.mark.parametrize("slide", [False, True])
@pytest.mark.parametrize("dtype", [float, np.longdouble])
def test_wide_position_at_restart_rim(
    trace, device, tmp_path, offset, destination, slide, dtype
):
    """A representable restart time can accompany a sub-float64 rim offset."""
    if np.finfo(np.longdouble).nmant != 63:
        pytest.skip("the translated fixture uses 64-bit significand rounding")
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 2, 1)),
            "b": ((1, 0, 0), (2, 1, 1)),
            "c": ((1, 1, 0), (2, 2, 1)),
            "d": ((-1, 0, 2), (0, 1, 3)),
            "e": ((0, 0.25, 2), (1, 1, 3)),
        },
    )
    p = tracer("p", "a", (0.25, 1.0, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    t = 1 + 2.0**-32
    m = 1 + offset * 2.0**-31
    opts = dict(mesh_velocity=(0, m, 0), capacity=1, device=device)
    mid = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=np.longdouble(t),
        air_velocity=(0, m, slip),
        **opts,
    )
    # Adding the translation to y = 1 rounds the world coordinate at
    # twice the local spacing. Subtraction leaves -1, 0 or +1 local unit.
    shift = m * mid.time
    y = mid.particles[0].position[1] - shift
    assert mid.time == t
    assert y - 1 == (offset - 2) * 2.0**-63
    assert float(y) == 1.0
    if slide:
        r = tracer("r", "d", (0, shift, 2.5))
        mid = replace(
            mid, particles=(*mid.particles, r), retained=(("r", 0, 1),)
        )
    wind = {k: (1, m, slip) for k in cluster.bounds}
    wind.update(d=(1, m + 1, slip), e=(0, m, slip))
    end = advance_motion(
        cluster, mid, duration=dtype(0.75), air_velocity=wind, **opts
    )
    assert [(e.particle, e.destination, e.time) for e in end.events] == (
        ([("r", "e", t + 0.25)] if slide else [])
        + [("p", destination, t + 0.75)]
    )
    assert end.particles[0].cell == destination
    assert end.events[-1].record.masses == p.masses
    path = tmp_path / "restart.json"
    if dtype is float:
        end.save(path)
        assert MotionState.load(path) == end
    else:
        assert isinstance(end.time, np.longdouble)
        with pytest.raises(TypeError):
            end.save(path)


@pytest.mark.parametrize("duration", [0.5, 1.0])
def test_wide_position_before_face(trace, device, duration):
    """Time a sub-float64 distance to the face from the stored position."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    gap = 2.0**-54
    x = np.longdouble(1) - gap
    p = tracer("p", "0", (x, 0.5, 0.5))
    end = advance_motion(
        column(trace, (2, 1, 1)),
        MotionState(0.0, (p,)),
        duration=duration,
        air_velocity=(gap, 0, 0),
        capacity=1,
        device=device,
    )
    assert [(e.destination, e.time) for e in end.events] == (
        [] if duration < 1 else [("1", 1.0)]
    )


def test_wide_departure_rounds_to_endpoint(trace, device):
    """A corrected hit at 1 + 2⁻⁵⁵ s rounds onto a float64 endpoint."""
    if np.finfo(np.longdouble).nmant < 55:
        pytest.skip("the stored gap needs a wider significand")
    x = np.longdouble(0.5) - 2.0**-56
    p = tracer("p", "0", (x, 0.5, 0.5))
    cluster = column(trace, (2, 1, 1))
    for duration in (math.nextafter(1.0, 0.0), 1.0, np.longdouble(1)):
        end = advance_motion(
            cluster,
            MotionState(0.0, (p,)),
            duration=duration,
            air_velocity=(0.5, 0, 0),
            capacity=1,
            device=device,
        )
        admitted = isinstance(duration, float) and duration == 1.0
        assert [(e.destination, e.time) for e in end.events] == (
            [("1", 1.0)] if admitted else []
        )


@pytest.mark.parametrize("occupied", [False, True])
def test_exact_wide_start_json_restart(trace, device, tmp_path, occupied):
    """A float64 step from an exact start produces a savable checkpoint."""
    cluster = column(trace, (1, 1, 1))
    p = tracer("p", "0", (0.5, 0.5, 0.5))
    start = MotionState(np.longdouble(0), (p,) if occupied else ())
    opts = dict(air_velocity=(0.25, 0, 0), capacity=1, device=device)
    end = advance_motion(cluster, start, duration=0.25, **opts)
    assert end.time == 0.25
    path = tmp_path / "restart.json"
    end.save(path)
    assert MotionState.load(path) == end
    wide = advance_motion(cluster, start, duration=np.longdouble(0.25), **opts)
    assert isinstance(wide.time, np.longdouble)
    resumed = advance_motion(cluster, wide, duration=0.25, **opts)
    resumed.save(path)
    assert MotionState.load(path) == resumed
    assert resumed.time == 0.5


@pytest.mark.parametrize("dtype", [float, np.longdouble])
@pytest.mark.parametrize(
    "split, rest, distance",
    [(0.25, 0.25, 1.5), (0.25, 0.75, 1.5), (0.75, 0.25, 0.875)],
)
def test_wide_restart_between_clock_ticks(
    trace, device, dtype, split, rest, distance
):
    """Preserve the fractional clock as well as the checkpoint position."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("longdouble has no extra precision on this platform")
    limit = sys.float_info.max
    tick = math.ulp(limit)
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-2.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "b": ((0.0, 0.0, 0.0), (2.0, 1.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-distance, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(air_velocity=(1 / tick, 0, slip), capacity=1, device=device)
    start = MotionState(limit - tick, (p,))
    mid = advance_motion(
        cluster, start, duration=np.longdouble(split * tick), **opts
    )
    assert not mid.events
    end = advance_motion(cluster, mid, duration=dtype(rest * tick), **opts)
    full = advance_motion(
        cluster, start, duration=np.longdouble((split + rest) * tick), **opts
    )
    assert end.time == mid.time + np.longdouble(rest * tick)
    assert end == full
    assert end.particles[0].position == (split + rest - distance, 0.5, 0.5)
    assert end.particles[0].cell == ("b" if distance < 1 else "a")


def test_rounded_arrival_with_overflowing_duration(trace, device):
    """A representable arrival can require a flight longer than float64."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    wall = 2.0**1023
    cluster = ParcelCluster.custom(
        {k: replace(trace, parcel_id=k) for k in ("a", "d")},
        centers={"a": (0.0, 0.5, 0.5), "d": (-0.5 * tick, 2.5, 0.5)},
        bounds={
            "a": ((-limit / 2, 0.0, 0.0), (wall, 1.0, 1.0)),
            "d": ((-tick, 2.0, 0.0), (0.0, 3.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-limit / 2, 0.5, 0.5))
    q = tracer("q", "d", (-0.375 * tick, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # The wall is limit + 0.5 tick away. Its absolute arrival is only
    # 0.125 tick past the limit and rounds back to the finite endpoint.
    for group in ((p,), (p, q)):
        end = advance_motion(
            cluster,
            MotionState(-0.375 * tick, group),
            duration=limit,
            air_velocity=(1, 0, slip),
            capacity=1,
            device=device,
            boundaries={("a", 0, 1): "open", ("d", 0, 1): "open"},
        )
        assert not end.particles
        assert [(e.particle, e.time) for e in end.events] == (
            ([("q", 0.0)] if q in group else []) + [("p", limit)]
        )
        assert end.events[-1].record.position == (wall, 0.5, 0.5)


def test_deferred_exit_at_clock_limit(trace, device):
    """Validate the occupant's departure when a slide splits the batch."""
    if np.finfo(np.longdouble).maxexp <= sys.float_info.max_exp:
        pytest.skip("longdouble has no extra range on this platform")
    limit = sys.float_info.max
    tick = math.ulp(limit)
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-3.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "b": ((0.0, 0.0, 0.0), (5.0, 1.0, 1.0)),
            "d": ((-1.0, 2.0, 0.0), (0.0, 4.0, 1.0)),
            "e": ((0.0, 3.0, 0.0), (1.0, 4.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-3.0, 0.5, 0.5))
    q = tracer("q", "b", (1.0, 0.5, 0.5))
    slider = tracer("r", "d", (0.0, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1 / tick, 0.0, slip) for k in cluster.bounds}
    wind["d"] = (1 / tick, 0.125 / tick, slip)
    wind["e"] = (0.0, 0.0, slip)
    opts = dict(
        air_velocity=wind,
        capacity=1,
        device=device,
        boundaries={("b", 0, 1): "open"},
    )
    start = MotionState(
        limit - 4 * tick, (p, q, slider), retained=(("r", 0, 1),)
    )
    for duration in (4 * tick, np.longdouble(tick) * 6):
        end = advance_motion(cluster, start, duration=duration, **opts)
        assert [(e.particle, e.time) for e in end.events] == [
            ("p", limit - tick),
            ("q", limit - tick),
            ("r", limit),
        ]
    late = replace(q, position=(0.0, 0.5, 0.5))
    full = replace(start, particles=(p, late, slider))
    for duration, reason in (
        (4 * tick, "destination capacity"),
        (np.longdouble(tick) * 6, "event time"),
    ):
        with pytest.raises(ValueError, match=reason):
            advance_motion(cluster, full, duration=duration, **opts)
        assert full == replace(start, particles=(p, late, slider))


@pytest.mark.parametrize("mode", ["empty", "open", "slide"])
def test_motion_endpoint_overflow(trace, device, mode):
    """Reject a nonfinite clock before moving or returning a checkpoint."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-2.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            "d": ((-1.0, 2.0, 0.0), (0.0, 4.0, 1.0)),
            "e": ((0.0, 3.0, 0.0), (1.0, 4.0, 1.0)),
        },
    )
    p = tracer("p", "a", (-1.0, 0.5, 0.5))
    r = tracer("r", "d", (0.0, 2.5, 0.5))
    particles = {"empty": (), "open": (p,), "slide": (p, r)}[mode]
    retained = (("r", 0, 1),) if mode == "slide" else ()
    start = MotionState(limit - tick, particles, retained=retained)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "a": (1 / tick, 0.0, slip),
            "d": (1.0, 1 / tick, slip),
            "e": (0.0, 0.0, slip),
        },
        capacity=1,
        boundaries={("a", 0, 1): "open"},
        device=device,
    )
    with pytest.raises(ValueError, match="finite motion endpoint"):
        advance_motion(cluster, start, duration=2 * tick, **opts)
    assert start == MotionState(limit - tick, particles, retained=retained)
    end = advance_motion(cluster, start, duration=tick, **opts)
    assert end.time == limit
    assert [e.particle for e in end.events if e.kind == "open"] == (
        [] if mode == "empty" else ["p"]
    )
    if np.finfo(np.longdouble).maxexp > sys.float_info.max_exp:
        wide = advance_motion(
            cluster, start, duration=np.longdouble(2 * tick), **opts
        )
        assert np.isfinite(wide.time) and wide.time > limit
        assert wide.events == end.events
        resumed = advance_motion(cluster, wide, duration=tick, **opts)
        assert resumed.time == wide.time + tick
        assert resumed.events == wide.events


@pytest.fixture
def bounded_crossings(monkeypatch):
    """Fail promptly if the next face keeps reappearing at the endpoint."""
    cross = parcel_motion._cross_faces
    batches = []

    def guarded(*args, **kwargs):
        batches.append(args[11])
        assert len(batches) <= 8, "unexpected repeated face crossings"
        return cross(*args, **kwargs)

    monkeypatch.setattr(parcel_motion, "_cross_faces", guarded)
    return batches


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("cells", [1, 2])
def test_periodic_flight_budget(
    trace, device, bounded_crossings, tmp_path, start, sign, cells
):
    """A new flight needs travel time, even after an endpoint wrap."""
    cluster = column(trace, (cells, 1, 1))
    source = "0" if sign < 0 else str(cells - 1)
    target = str(cells - 1) if sign < 0 else "0"
    face = float(cells if sign > 0 else 0)
    entry = cells - face
    p = Particle(
        "p",
        source,
        (face - sign * 0.5, 1.0, 0.5),
        5e-6,
        1000.0,
        5.0,
        (3e-15, 7e-15),
        -4.0,
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    initial = MotionState(start, (p,), retained=(("p", 1, 1),))
    opts = dict(
        air_velocity=(sign, 1.0, slip),
        boundaries={
            ("0", 0, -1): "periodic",
            (str(cells - 1), 0, 1): "periodic",
        },
        capacity=1,
        device=device,
    )
    full = advance_motion(cluster, initial, duration=4.0, **opts)
    assert full.time == start + 4.0
    assert full.particles == (p,)
    assert full.retained == initial.retained
    assert len(full.events) == 4
    for i, event in enumerate(full.events):
        wrap = i % cells == 0
        assert event.time - start == i + 0.5
        assert event.kind == ("periodic" if wrap else "cross")
        assert event.destination == (target if wrap else source)
        assert event.record == replace(
            p,
            cell=source if wrap else target,
            position=(face if wrap else 1.0, 1.0, 0.5),
        )

    bounded_crossings.clear()
    before = advance_motion(cluster, initial, duration=0.25, **opts)
    assert not before.events
    assert before.particles == (
        replace(p, position=(face - sign * 0.25, 1.0, 0.5)),
    )
    hit = advance_motion(cluster, before, duration=0.25, **opts)
    assert hit.time == start + 0.5
    assert hit.events == full.events[:1]
    assert hit.particles == (
        replace(p, cell=target, position=(entry, 1.0, 0.5)),
    )
    path = tmp_path / "wrapped.json"
    hit.save(path)
    resumed = advance_motion(
        cluster, MotionState.load(path), duration=0.25, **opts
    )
    assert resumed.events == hit.events
    assert resumed.particles == (
        replace(p, cell=target, position=(entry + sign * 0.25, 1.0, 0.5)),
    )
    interior = advance_motion(cluster, resumed, duration=0.25, **opts)
    assert interior.events == hit.events
    assert interior.particles == (
        replace(p, cell=target, position=(entry + sign * 0.5, 1.0, 0.5)),
    )
    assert advance_motion(cluster, interior, duration=3.0, **opts) == full


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("peer", [False, True])
def test_periodic_endpoint_with_peer(
    trace, device, bounded_crossings, start, peer
):
    """A disconnected exit cannot fund a third wrap or change the survivor."""
    cluster = _motion_cluster(
        trace,
        {"a": ((0, 0, 0), (1, 1, 1)), "b": ((0, 2, 0), (1, 3, 1))},
    )
    p = tracer("p", "a", (0.5, 0.5, 0.5))
    q = replace(
        p, id="q", cell="b", position=(0.0, 2.5, 0.5), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    result = advance_motion(
        cluster,
        MotionState(start, (q, p) if peer else (p,)),
        duration=2.0,
        device=device,
        capacity=1,
        air_velocity=(1.0, 0.0, slip),
        boundaries={("a", 0, 1): "periodic", ("b", 0, 1): "open"},
    )
    assert result.time == start + 2.0
    assert result.particles == (p,)
    assert [e.time - start for e in result.events if e.particle == "p"] == [
        0.5,
        1.5,
    ]
    assert [e.record for e in result.events if e.kind == "open"] == (
        [replace(q, position=(1.0, 2.5, 0.5))] if peer else []
    )


@pytest.mark.parametrize(
    ("start", "flight"), [(0.0, 2.0**-50), (2.0**48, 2.0**-6)]
)
def test_periodic_short_flights(
    trace, device, bounded_crossings, start, flight
):
    """Resolve all four wraps even when their recorded times coincide."""
    p = tracer("p", "0", (0.5, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    out = advance_motion(
        column(trace, (1, 1, 1)),
        MotionState(start, (p,)),
        duration=4 * flight,
        device=device,
        capacity=1,
        air_velocity=(1 / flight, 0, slip),
        boundaries={("0", 0, 1): "periodic"},
    )
    assert out.time == start + 4 * flight
    assert out.particles == (p,)
    assert [e.time for e in out.events] == [
        start + (i + 0.5) * flight for i in range(4)
    ]


@pytest.mark.parametrize("mode", ["open", "deposit", "retain"])
@pytest.mark.parametrize("axis", [0, 1])
def test_periodic_wall_order(trace, device, bounded_crossings, mode, axis):
    """The sixth lap starts after the transverse wall contact."""
    p = tracer("p", "0", (0.5, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    start = 2.0**48
    duration = 0.625 if mode == "retain" else 2.0
    out = advance_motion(
        column(trace, (1, 1, 1)),
        MotionState(start, (p,)),
        duration=duration,
        device=device,
        capacity=1,
        air_velocity=(1, 10, slip) if axis else (10, 1, slip),
        boundaries={("0", axis, 1): "periodic", ("0", 1 - axis, 1): mode},
    )
    expected = [("periodic", start + (i + 0.5) / 10) for i in range(5)]
    expected.append((mode, start + 0.5))
    if mode == "retain":
        expected.append(("periodic", start + 0.55))
        position = (1.0, 0.75, 0.5) if axis else (0.75, 1.0, 0.5)
        assert out.particles == (replace(p, position=position),)
        assert out.retained == (("p", 1 - axis, 1),)
    else:
        assert not out.particles
    assert [(e.kind, e.time) for e in out.events] == expected
    assert out.events[5].record.position[axis] == 0.5


@pytest.mark.parametrize("start", [0.0, 2.0**48])
def test_periodic_translated_endpoint(trace, device, bounded_crossings, start):
    """Rounding onto a self-wrap face cannot supply the missing travel."""
    lo = 2.0**50
    cluster = _motion_cluster(trace, {"a": ((lo, 0, 0), (lo + 1, 1, 1))})
    p = tracer("p", "a", (lo + 0.5, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    out = advance_motion(
        cluster,
        MotionState(start, (p,)),
        duration=0.375,
        device=device,
        capacity=1,
        air_velocity=(1, 0, slip),
        boundaries={("a", 0, 1): "periodic"},
    )
    assert out.time == start + 0.375
    assert not out.events
    assert out.particles == (replace(p, position=(lo + 1, 0.5, 0.5)),)


@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_short_rounding(trace, device, bounded_crossings, sign):
    """Subtraction rounds away a gap before the device divides by speed."""
    cluster = _motion_cluster(trace, {"a": ((-1, 0, 0), (1, 1, 1))})
    p = tracer("p", "a", (-sign * 2.0**-53, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    speed = 1e16
    arrival = (Fraction(1) + Fraction(1, 2**53)) / Fraction(speed)
    below = float.fromhex("0x1.cd2b297d889bdp-54")
    above = math.nextafter(below, 1)
    assert Fraction(1 / speed) < Fraction(below) < arrival < Fraction(above)
    for dt in (1 / speed, below, above):
        out = advance_motion(
            cluster,
            MotionState(0.0, (p,)),
            duration=dt,
            device=device,
            capacity=1,
            air_velocity=(sign * speed, 0, slip),
            boundaries={("a", 0, sign): "periodic"},
        )
        wraps = int(Fraction(dt) >= arrival)
        x = Fraction(p.position[0]) + sign * (
            Fraction(dt) * int(speed) - 2 * wraps
        )
        assert len(out.events) == wraps
        assert out.particles == (replace(p, position=(float(x), 0.5, 0.5)),)


@pytest.mark.parametrize("departure", [0.515625, 0.546875])
def test_periodic_slot_after_contact(
    trace, device, bounded_crossings, tmp_path, departure
):
    """The z retain must precede the x wrap that frees a slot for y."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((1, 0, 0), (2, 1, 3)),
            "b": ((0, 0, 0), (1, 1, 3)),
            "c": ((1, -1, 0), (2, 0, 3)),
        },
    )
    p = tracer("p", "a", (2 - departure, 0.5, 2.75))
    q = replace(
        p, id="q", cell="c", position=(1.5, -0.5625, 0.5), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        air_velocity={
            "a": (1, 0, slip + 1),
            "b": (0, 0, slip),
            "c": (0, 1, slip),
        },
        boundaries={("a", 0, 1): "periodic"},
    )
    start = 2.0**48
    state = MotionState(start, (q, p))
    full = advance_motion(cluster, state, duration=0.5625, capacity=1, **opts)
    cut = advance_motion(cluster, state, duration=0.5, capacity=1, **opts)
    path = tmp_path / "retain.json"
    cut.save(path)
    assert full == advance_motion(
        cluster, MotionState.load(path), duration=0.0625, capacity=1, **opts
    )
    assert [(e.kind, e.time) for e in full.events] == [
        ("retain", start + 0.25),
        ("periodic", start + departure),
        ("cross", start + 0.5625),
    ]
    assert full.particles == (
        replace(p, cell="b", position=(0, 0.5, 3)),
        replace(q, cell="a", position=(1.5, 0, 0.5)),
    )
    bounded_crossings.clear()
    early = replace(q, position=(1.5, -0.5, 0.5))
    due = MotionState(start, (early, p))
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, due, duration=0.5, capacity=1, **opts)
    assert due == MotionState(start, (early, p))
    retry = advance_motion(cluster, due, duration=0.5, capacity=2, **opts)
    assert retry.particles == (cut.particles[0], full.particles[1])


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("length", [2, 4])
def test_periodic_slot_chain(
    trace, device, bounded_crossings, tmp_path, start, length
):
    """A pending departure leaves each upstream slot occupied in turn."""
    cells = "cdef"[:length]
    boxes = {"a": ((1, 0, 0), (2, 1, 3)), "b": ((0, 0, 0), (1, 1, 3))}
    p = tracer("p", "a", (2 - 0.546875, 0.5, 2.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {"a": (1, 0, slip + 1), "b": (0, 0, slip)}
    rows = [p]
    expected = [replace(p, cell="b", position=(0, 0.5, 3))]
    for i, cell in enumerate(cells):
        boxes[cell] = ((1, -i - 1, 0), (2, -i, 3))
        wind[cell] = (0, 0.5, slip)
        row = replace(
            p,
            id=f"q{length - i}",
            cell=cell,
            position=(1.5, -i - 0.28125, 0.5),
            count=7 + i,
            charge=i + 2,
        )
        rows.append(row)
        expected.append(
            replace(row, cell=rows[i].cell, position=(1.5, -i, 0.5))
        )
    cluster = _motion_cluster(trace, boxes)
    opts = dict(
        device=device, air_velocity=wind, boundaries={("a", 0, 1): "periodic"}
    )
    state = MotionState(start, tuple(rows))
    full = advance_motion(cluster, state, duration=0.5625, capacity=1, **opts)
    cut = advance_motion(cluster, state, duration=0.5, capacity=1, **opts)
    path = tmp_path / "chain.json"
    cut.save(path)
    assert full == advance_motion(
        cluster, MotionState.load(path), duration=0.0625, capacity=1, **opts
    )
    assert full.particles == tuple(sorted(expected, key=lambda row: row.id))
    assert [(e.kind, e.time - start) for e in full.events] == [
        ("retain", 0.25),
        ("periodic", start + 0.546875 - start),
        *[("cross", 0.5625)] * length,
    ]
    # The last entrant cannot use a slot before its occupant leaves.
    bounded_crossings.clear()
    early = replace(rows[-1], position=(1.5, 0.875 - length, 0.5))
    due = MotionState(start, (*rows[:-1], early))
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, due, duration=0.5625, capacity=1, **opts)
    assert due == MotionState(start, (*rows[:-1], early))
    retry = advance_motion(cluster, due, duration=0.5625, capacity=2, **opts)
    assert retry.particles[1] == replace(
        early, cell=cells[-2], position=(1.5, 1.15625 - length, 0.5)
    )
    # A different occupant really leaving at +0.25 s frees this slot.
    bounded_crossings.clear()
    leaving = replace(rows[-2], id="s", position=(1.25, 1.875 - length, 0.5))
    shared = MotionState(start, (*due.particles, leaving))
    released = advance_motion(
        cluster, shared, duration=0.5625, capacity=2, **opts
    )
    assert released.particles[:-1] == retry.particles
    assert released.particles[-1].cell == rows[-3].cell


@pytest.mark.parametrize("start", [0.0, 3e7, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_ring_window(trace, device, bounded_crossings, start, sign):
    """Resolve decimal near ties in either order using the local clock."""
    boxes = {"a": ((0, 0, 0), (1, 1, 1)), "b": ((1, 0, 0), (2, 1, 1))}
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    for x, delta in (
        (0.9, 0),
        (0.3, 0),
        (0.5, 16),
        (0.5, -16),
        (0.5, 17),
        (0.5, -17),
    ):
        bounded_crossings.clear()
        p = tracer("p", "a", (sign * x, 0.5, 0.5))
        y = 1 + x + delta * u
        q = replace(
            p,
            id="q",
            cell="b",
            position=(sign * y, 0.5, 0.5),
            count=7,
            charge=2,
        )
        slip = get_particle_settling_velocity_via_system_state(
            p.radius, p.density, 288.15, 101325.0
        )
        opts = dict(
            device=device,
            air_velocity=(sign, 0, slip),
            boundaries={
                ("b", 0, sign): "periodic",
                ("a", 0, -sign): "periodic",
            },
        )
        state = MotionState(start, (q, p))
        if abs(delta) > 16:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, duration=1.0, capacity=1, **opts)
        out = advance_motion(
            cluster,
            state,
            duration=1.0,
            capacity=1 if abs(delta) <= 16 else 2,
            **opts,
        )
        assert out.time == start + 1 and len(out.events) == 2
        assert out.particles == (
            replace(p, cell="b", position=(sign * (1 + x), 0.5, 0.5)),
            replace(q, cell="a", position=(sign * (y - 1), 0.5, 0.5)),
        )
        if abs(delta) == 16:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(
                    cluster,
                    state,
                    duration=np.longdouble(1.0),
                    capacity=1,
                    **opts,
                )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("wrapped", [False, True])
def test_periodic_release_chain(
    trace, device, bounded_crossings, tmp_path, start, wrapped
):
    """A zero-normal resident needs a second release before it can leave."""
    x = -2 if wrapped else 1
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "b": ((x, 0, 0), (x + 1, 1, 1)),
            "c": ((x, 1, 0), (x + 1, 2, 1)),
        },
    )
    p = tracer("p", "a", (0.5, 0.5, 0.5))
    q = tracer("q", "b", (x + 0.25, 0.625, 0.5))
    r = tracer("r", "c", (x + 0.5, 1.25, 0.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        boundaries={
            ("a" if wrapped else "b", 0, 1): "periodic",
            ("c", 2, 1): "open",
        },
        air_velocity={
            "a": (1, 0, slip),
            "b": (0, 1, slip),
            "c": (0, 0, 1 + slip),
        },
    )
    state = MotionState(start, (p, q, r))
    out = advance_motion(cluster, state, duration=0.625, **opts)
    assert [(e.particle, e.kind, e.time - start) for e in out.events] == [
        ("r", "open", 0.25),
        ("q", "cross", 0.375),
        ("p", "periodic" if wrapped else "cross", 0.5),
    ]
    assert out.particles == (
        replace(p, cell="b", position=(x, 0.625, 0.5)),
        replace(q, cell="c", position=(x + 0.25, 1, 0.75)),
    )
    assert out.time == start + 0.625
    for t in (0.25, 0.375, 0.5):
        bounded_crossings.clear()
        cut = advance_motion(cluster, state, duration=t, **opts)
        path = tmp_path / "release.json"
        cut.save(path)
        assert (
            advance_motion(
                cluster, MotionState.load(path), duration=0.625 - t, **opts
            )
            == out
        )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
def test_periodic_transverse_chain(trace, device, bounded_crossings, start):
    """Time a transverse release and a competitor for the receiving cell."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "c": ((0, 2, 0), (1, 3, 1)),
    }
    p = tracer("p", "a", (0.5, 0.5, 0.5))
    q = tracer("q", "b", (0.5, 1.625, 0.5))
    r = tracer("r", "c", (0.5, 2.5, 0.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {"a": (0.5, 1, slip), "b": (0, 1, slip), "c": (0, 0, 1 + slip)}
    opts = dict(
        device=device,
        air_velocity=wind,
        boundaries={("a", 0, 1): "periodic", ("c", 2, 1): "open"},
    )
    cluster = _motion_cluster(trace, boxes)
    for dt in (0.625, np.longdouble(0.625)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, (p, q, r)),
            duration=dt,
            capacity=1,
            **opts,
        )
        assert [(e.particle, e.time - start) for e in out.events] == [
            ("r", 0.25),
            ("q", 0.375),
            ("p", 0.5),
        ]
    # A turn from below also needs this transverse chain before
    # the incoming parcel has felt the wind in a.
    boxes["below"] = ((0, 0, -1), (1, 1, 0))
    wind["below"] = (0, 0, 1 + slip)
    bounded_crossings.clear()
    out = advance_motion(
        _motion_cluster(trace, boxes),
        MotionState(
            start, (replace(p, cell="below", position=(0.5, 0.5, -0.125)), q, r)
        ),
        duration=0.75,
        capacity=1,
        **opts,
    )
    assert [(e.particle, e.destination) for e in out.events] == [
        ("p", "a"),
        ("r", None),
        ("q", "c"),
        ("p", "b"),
    ]
    del boxes["below"], wind["below"]
    # A competing entry due at +0.515625 s cannot join q at the cut.
    boxes["d"] = ((1, 2, 0), (2, 3, 1))
    wind["d"] = (-1, 0, slip)
    w = tracer("w", "d", (1.515625, 2.5, 0.5))
    cluster = _motion_cluster(trace, boxes)
    for capacity in (1, 2):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, (p, q, w)),
            duration=0.5,
            capacity=capacity,
            **opts,
        )
        assert out.particles[-1] == replace(w, position=(1.015625, 2.5, 0.5))
        assert [e.particle for e in out.events] == ["q", "p"]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("lead", [0, 6])
def test_periodic_earlier_release(
    trace, device, bounded_crossings, start, wrapped, capacity, lead
):
    """Wait together for a z exit without restarting the x window."""
    x = -2 if wrapped else 2
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "b": ((1, 0, 0), (2, 1, 1)),
            "c": ((x, 0, 0), (x + 1, 1, 1)),
        },
    )
    u = math.ulp(1.0)
    p = tracer("p", "a", (0.5 + lead * u, 0.5, 0.5))
    r = tracer("r", "c", (x + 0.5, 0.5, 0.5 + 4 * u))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity={"a": 1, "b": 1, "c": capacity},
        boundaries={
            ("b" if wrapped else "c", 0, 1): "periodic",
            ("c", 2, 1): "open",
        },
        air_velocity={
            "a": (1, 0, slip),
            "b": (1, 0, slip),
            "c": (0, 0, 1 + slip),
        },
    )
    # Anchor at the first change, even when p reaches b before r
    # leaves c. A free slot in c cannot extend that window.
    for delay in (0, 4, 10, 12, 14, 18):
        q = tracer("q", "b", (1.5 - delay * u, 0.5, 0.5))
        state = MotionState(start, (p, q, r))
        for dt in (0.75, np.longdouble(0.75)):
            bounded_crossings.clear()
            if delay + max(lead, 4) > 16 or (
                (lead or delay) and isinstance(dt, np.longdouble)
            ):
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(cluster, state, duration=dt, **opts)
                assert state == MotionState(start, (p, q, r))
                continue
            out = advance_motion(cluster, state, duration=dt, **opts)
            assert out.particles == (
                replace(p, cell="b", position=(1.25 + lead * u, 0.5, 0.5)),
                replace(q, cell="c", position=(x, 0.5, 0.75 - delay * u)),
            )
            assert [e.particle for e in out.events] == ["r", "p", "q"]
            assert out.events[0].record == replace(
                r, position=(x + 0.5, 0.5, 1)
            )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_dormant_approach(
    trace, device, bounded_crossings, tmp_path, start, wrapped, sign
):
    """Order a release chain before a turn activates the incoming wind."""
    x = -2 if wrapped else 1
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((x, 0, 0), (x + 1, 1, 1)),
        "c": ((x, 1, 0), (x + 1, 2, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * 0.25, 0.5, -0.125))
    q = tracer("q", "b", (sign * (x + 0.5), 0.5, 0.5))
    r = tracer("r", "c", (sign * (x + 0.5), 1.5, 0.625))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        boundaries={
            ("a" if wrapped else "b", 0, sign): "periodic",
            ("c", 2, 1): "deposit",
        },
        air_velocity={
            "d": (0, 0, 1 + slip),
            "a": (sign, 0, slip),
            "b": (0, 1, slip),
            "c": (sign * 0.25, 0, 1 + slip),
        },
    )
    state = MotionState(start, (p, q, r))
    cut = advance_motion(cluster, state, duration=0.125, capacity=1, **opts)
    assert [e.particle for e in cut.events] == ["p"]
    path = tmp_path / "turn.json"
    cut.save(path)
    for initial, cap in product((state, MotionState.load(path)), (1, 2)):
        bounded_crossings.clear()
        dt = 0.9375 - (initial.time - start)
        out = advance_motion(
            cluster, initial, duration=dt, capacity=cap, **opts
        )
        assert [(e.particle, e.kind) for e in out.events] == [
            ("p", "cross"),
            ("r", "deposit"),
            ("q", "cross"),
            ("p", "periodic" if wrapped else "cross"),
        ]
        # p may set the batch timestamp, but r must reach its own
        # impact at +0.375 s, before q enters at +0.5 s.
        assert out.events[1].record == replace(
            r, position=(sign * (x + 0.59375), 1.5, 1)
        )
        assert [e.time - start for e in out.events[2:]] == [0.5, 0.875]
        assert out.particles == (
            replace(p, cell="b", position=(sign * x, 0.5625, 0.0)),
            replace(q, cell="c", position=(sign * (x + 0.609375), 1, 0.9375)),
        )
        assert out.time == start + 0.9375


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize(
    "outlet, lead, middle",
    [
        (None, 4, False),
        ("open", 4, False),
        ("deposit", 4, False),
        ("open", 7, False),
        ("deposit", 7, True),
        ("deposit", 12, True),
        ("deposit", 13, True),
    ],
)
def test_periodic_switched_release(
    trace, device, bounded_crossings, start, capacity, outlet, lead, middle
):
    """Switching from x to y clears the way for two more y transfers."""
    shift = int(middle)
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "f": ((0, 1, 0), (1, 2, 1)),
        "g": ((0, -1 - shift, 0), (1, -shift, 1)),
        "k": ((0, -2 - shift, 0), (1, -1 - shift, 1)),
    }
    if middle:
        boxes["j"] = ((0, -1, 0), (1, 0, 1))
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    p = tracer("p", "a", (0.5 - 8 * u, 0.5 - 6 * u, 0.5))
    q = tracer("q", "b", (1.5, 0.5, 0.5 + lead * u))
    first = tracer("u", "g", (0.5, -0.5 - 8 * u, 0.5))
    second = tracer("v", "k", (0.5, -1.5 - 7 * u, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # The initial x wait for q can suggest an earlier z outlet for
    # u. Once p takes y, u is free to commit with it on that axis.
    if outlet:
        p = replace(p, position=(0.5 - 8 * u, 0.5 - 4 * u, 0.5))
        first = replace(
            first, position=(0.5, -0.5 - shift - 10 * u, 0.5 - 9 * u)
        )
        second = replace(second, position=(0.5, -1.5 - shift - 11 * u, 0.5))
    link = (tracer("j", "j", (0.5, -0.5 - 6 * u, 0.5)),) if middle else ()
    for vx, dt in product((0, 1), (0.5, 0.75) if outlet else (0.75,)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, (p, q, first, second) + link),
            duration=dt,
            capacity=capacity,
            device=device,
            boundaries={
                ("a", 0, -1): "periodic",
                ("b", 0, 1): "periodic",
                ("b", 2, 1): "open",
                ("k", 1, -1): "periodic",
                ("f", 1, 1): "periodic",
                ("g", 2, 1): outlet or "retain",
            },
            air_velocity={
                "a": (vx, 1, slip),
                "b": (0.1, 0, 1 + slip),
                "f": (0, 0, slip),
                "g": (0, 1, 1 + slip if outlet else slip),
                "k": (0, 1, slip),
                **({"j": (0, 1, slip)} if middle else {}),
            },
        )
        if lead != 4:
            # At zero, a 7u lead admits the z outlet but misses u's
            # y transfer. At 13u p starts a separate batch after q.
            expected = {
                "p": "b" if not start and lead == 13 and vx else "f",
                "u": "j" if middle else "a",
                "v": "g",
                "q": None,
            }
            if not start and lead == 7:
                expected["u"] = None
            if middle:
                expected["j"] = "a"
            assert sorted(
                (e.particle, e.destination) for e in out.events
            ) == sorted(expected.items())
            continue
        assert [(e.particle, e.destination) for e in out.events] == [
            ("p", "f"),
            ("u", "a"),
            ("v", "g"),
            ("q", None),
        ]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("upstream", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_opposing_path(
    trace, device, bounded_crossings, start, upstream, sign
):
    """An opposite entry misses a self-wrap or upstream cell by 1/16 s."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "c": ((1, 0, 0), (2, 0.5, 1)),
    }
    source = target = "a"
    if upstream:
        boxes["b"] = ((1, 0.5, 0), (2, 1, 1))
        boxes["d"] = ((-1, 0, 0), (0, 1, 1))
        source, target = "b", "d"
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", source, (sign * (0.25 + int(upstream)), 0.75, 0.5))
    q = tracer("q", "c", (sign * 1.78125, 0.25, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (sign * 0.5, 0, slip) for k in boxes}
    wind["c"] = (-sign * 0.5, 0, slip)
    for capacity, dt in product((1, 2), (1.5, np.longdouble(1.5))):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, (p, q)),
            duration=dt,
            capacity=capacity,
            device=device,
            boundaries={(source, 0, sign): "periodic"},
            air_velocity=wind,
        )
        assert [(e.particle, e.kind) for e in out.events] == [("p", "periodic")]
        assert out.particles == (
            replace(
                p, cell=target, position=(-sign if upstream else 0, 0.75, 0.5)
            ),
            replace(q, position=(sign * 1.03125, 0.25, 0.5)),
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("kind", ["open", "deposit"])
@pytest.mark.parametrize("speed", [0.0, 0.1])
def test_periodic_transverse_release(
    trace, device, bounded_crossings, start, kind, speed
):
    """The z release matters even if the occupant never approaches x."""
    cluster = _motion_cluster(
        trace, {"a": ((0, 0, 0), (1, 1, 1)), "b": ((1, 0, 0), (2, 1, 1))}
    )
    p = tracer("p", "a", (0.5, 0.5, 0.5))
    q = tracer("q", "b", (1, 0.5, 0.625))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        boundaries={("b", 0, 1): "periodic", ("b", 2, 1): kind},
        air_velocity={"a": (1, 0, slip), "b": (speed, 0, 1 + slip)},
    )
    # q leaves at +0.375 s. The +0.4375 s checkpoint separates that
    # release from p's +0.5 s entry even on the coarse clock.
    state = MotionState(start, (p, q))
    split = advance_motion(cluster, state, duration=0.4375, **opts)
    expected = advance_motion(cluster, split, duration=0.1875, **opts)
    for dt in (0.625, np.longdouble(0.625)):
        bounded_crossings.clear()
        out = advance_motion(cluster, state, duration=dt, **opts)
        assert out.particles == expected.particles
        assert [(e.kind, e.time - start) for e in out.events] == [
            (kind, 0.375),
            ("cross", 0.5),
        ]
        occupied = MotionState(start, (p, replace(q, position=(1, 0.5, 0.375))))
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, occupied, duration=dt, **opts)


@pytest.mark.parametrize("speed", [0.0, 0.1])
def test_periodic_release_cut(trace, device, bounded_crossings, speed):
    """A departure admitted only by grouping cannot free a slot retroactively."""
    cluster = _motion_cluster(
        trace, {"a": ((0, 0, 0), (1, 1, 1)), "b": ((1, 0, 0), (2, 1, 1))}
    )
    u = math.ulp(1.0)
    p = tracer("p", "a", (0.5, 0.5 - 4 * u, 0.5))
    q = tracer("q", "b", (1.5 - 8 * u, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    state = MotionState(0.0, (p, q))
    opts = dict(
        device=device,
        boundaries={("a", 1, 1): "open", ("b", 0, 1): "periodic"},
        air_velocity={"a": (speed, 1, slip), "b": (1, 0, slip)},
    )
    strict = advance_motion(
        cluster, state, duration=np.longdouble(0.5), capacity=1, **opts
    )
    assert not strict.events
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, duration=0.5, capacity=1, **opts)
    grouped = advance_motion(cluster, state, duration=0.5, capacity=2, **opts)
    assert [e.kind for e in grouped.events] == ["periodic", "open"]
    for dt in (0.625, np.longdouble(0.625)):
        bounded_crossings.clear()
        out = advance_motion(cluster, state, duration=dt, capacity=1, **opts)
        assert [e.kind for e in out.events] == ["open", "periodic"]
        assert [(row.id, row.cell) for row in out.particles] == [("q", "a")]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("bx,hx", [(0.1, 0.1), (0, 0.1), (0.1, 0), (0, 0)])
def test_periodic_exposed_release(
    trace, device, bounded_crossings, start, sign, fast, bx, hx
):
    """After two exits, the newly exposed y transfer must wait for w."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "f": ((0, 1, 0), (1, 2, 1)),
        "h": ((1, 1, 0), (2, 2, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    p = tracer("p", "a", (sign * (0.5 - 8 * u), 0.5 - 6 * u, 0.5))
    q = tracer("q", "b", (sign, 0.5, 0.5 + 4 * u))
    r = replace(q, id="r", cell="h", position=(sign, 1.5, 0.5 + 4 * u))
    x = 0.5 - 4 * u if fast else 1 - u
    w = tracer("w", "f", (sign * x, 1.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # Both residents leave through z before the x entries. Their
    # motion normal to the periodic face may be zero.
    exit_kind = "open" if hx and bx else "deposit"
    opts = dict(
        device=device,
        boundaries={
            ("a", 0, -sign): "periodic",
            ("b", 0, sign): "periodic",
            ("b", 2, 1): "open",
            ("f", 0, -sign): "periodic",
            ("h", 0, sign): "periodic",
            ("h", 2, 1): exit_kind,
        },
        air_velocity={
            "a": (sign, 1, slip),
            "b": (sign * bx, 0, 1 + slip),
            "f": (sign * (1 if fast else 2 * u), 0, slip),
            "h": (sign * hx, 0, 1 + slip),
        },
    )
    state = MotionState(start, (p, q, r, w))
    for dt in (0.75, np.longdouble(0.75)):
        # With b free, ordinary x priority still selects a -> b.
        bounded_crossings.clear()
        free = advance_motion(
            cluster, MotionState(start, (p,)), duration=dt, capacity=1, **opts
        )
        assert free.particles[0].cell == "b"
        for capacity in (1, 2):
            bounded_crossings.clear()
            # p enters f at x = 1 - 2u. Only the faster wind takes it
            # on to the already occupied h before the checkpoint.
            if fast and capacity == 1:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster, state, duration=dt, capacity=1, **opts
                    )
                assert state == MotionState(start, (p, q, r, w))
                continue
            out = advance_motion(
                cluster, state, duration=dt, capacity=capacity, **opts
            )
            assert [row.cell for row in out.particles] == [
                "h" if fast else "f",
                "h",
            ]
            assert [e.particle for e in out.events] == ["q", "r", "w", "p"] + [
                "p"
            ] * fast
            assert [e.kind for e in out.events[:2]] == ["open", exit_kind]
            assert out.time == start + dt


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_perpendicular_ring(
    trace, device, bounded_crossings, start, sign
):
    """Both positions round onto faces. Only a real tie frees b in time."""
    lo = 2.0**50
    boxes = {
        "a": ((lo + 1, lo, 0), (lo + 2, lo + 1, 1)),
        "b": ((lo + 1, lo + 1, 0), (lo + 2, lo + 2, 1)),
        "c": ((lo, lo + 1, 0), (lo + 1, lo + 2, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "a", (sign * (lo + 1.5), lo + 0.5, 0.5))
    q = tracer("q", "b", (sign * (lo + 1.5), lo + 1.5, 0.5))
    state = MotionState(start, (p, q))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for speed in (15 / 16, 125 / 128, 63 / 64):
        opts = dict(
            device=device,
            capacity=1,
            boundaries={
                ("b", 0, sign): "periodic",
                ("c", 0, -sign): "periodic",
            },
            air_velocity={
                "a": (0, 63 / 64, slip),
                "b": (sign * speed, 0, slip),
                "c": (0, 0, slip),
            },
        )
        bounded_crossings.clear()
        strict = advance_motion(
            cluster, state, duration=np.longdouble(0.5), **opts
        )
        assert not strict.events
        for dt in (0.5, 0.75):
            if speed != 63 / 64:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(cluster, state, duration=dt, **opts)
                assert state == MotionState(start, (p, q))
            else:
                out = advance_motion(cluster, state, duration=dt, **opts)
                assert [row.cell for row in out.particles] == ["b", "c"]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("kind", ["retain", "cross", "open", "deposit"])
@pytest.mark.parametrize("speed", [0.8, 0.9, 15 / 16])
def test_periodic_slide_cycle(
    trace, device, bounded_crossings, sign, kind, speed
):
    """Slide timing excludes late exchanges even at a rounded endpoint."""
    # At this epoch +16/15 s rounds to the +1 s cut, while +1.25 s
    # rounds past it. Both positions round onto x at the y contact.
    x, start = 2.0**52, 2.0**50
    boxes = {
        "a": ((x - 4, 0, 0), (x + 1, 1, 1)),
        "b": ((x + 1, 0, 0), (x + 10, 0.75, 1)),
        "c": ((x + 1, 0.75, 0), (x + 10, 1, 1)),
        "d": ((x - 4, 2, 4), (x + 10, 3, 5)),
        "s": ((x - 4, 10, 0), (x - 3.5, 12, 1)),
        "t": ((x - 3.5, 11, 0), (x - 3, 12, 1)),
    }
    p = tracer("p", "a", (sign * x, 0.25, 0.5))
    q = tracer("q", "c", (sign * (x + 9), 0.875, 0.5))
    r = tracer("r", "b", (sign * (x + 6), 0.3125, 0.5))
    d = tracer("d", "d", (sign * (x + 10), 2.25, 4.5))
    s = tracer("s", "s", (sign * (x - 3.5), 10.9375, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (sign * speed, 1, slip),
        "b": (sign * 3.2, 0, slip),
        "c": (sign * speed, 0, slip),
        "d": (sign, 0, slip),
        "s": (sign, 1, slip),
        "t": (0, 0, slip),
    }
    rules = {
        ("a", 0, -sign): "periodic",
        ("b", 0, sign): "periodic",
        ("c", 0, sign): "periodic",
        ("d", 0, sign): "open",
    }
    if kind == "cross":
        boxes["f"] = ((x - 4, 1, 0), (x + 1, 2, 1))
        wind["f"] = (0, 0, slip)
    else:
        rules["a", 1, 1] = kind
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    opts = dict(device=device, capacity=1, boundaries=rules, air_velocity=wind)
    out = advance_motion(
        cluster,
        MotionState(start, (p, q, r, d, s), retained=(("s", 0, sign),)),
        duration=1.0,
        **opts,
    )
    assert [(e.particle, e.kind) for e in out.events] == [
        ("d", "open"),
        ("s", "cross"),
        ("p", kind),
    ]
    assert out.events[-1].time - start == 0.75
    assert [row.cell for row in out.particles if row.id in ("q", "r")] == [
        "c",
        "b",
    ]
    # Without a slide, x already rounds onto the face at the y hit.
    # Starting opposite c keeps the same patch and permits the ordinary
    # tied exchange. The extended clock requires the full travel time.
    p = replace(p, position=(sign * x, 0.8, 0.5))
    wind["a"] = (sign * speed, 0.2 / 0.75, slip)
    for dt, expected in ((1.0, "cross"), (np.longdouble(1), kind)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster, MotionState(start, (p, q, r, d)), duration=dt, **opts
        )
        assert [e.kind for e in out.events if e.particle == "p"] == [expected]
        assert [row.cell for row in out.particles if row.id == "q"] == [
            "c" if isinstance(dt, np.longdouble) else "a"
        ]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("outlet", ["open", "deposit", "cross", "retain"])
def test_periodic_slide_exchange(
    trace, device, bounded_crossings, sign, outlet
):
    """The y face of a particle that has wrapped cannot keep its old slot."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "d": ((0, 5, 0), (0.5, 7, 1)),
        "e": ((0.5, 6, 0), (1, 7, 1)),
    }
    u = math.ulp(1.0)
    s = tracer("s", "d", (sign * 0.5, 5.9375, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        s.radius, s.density, 288.15, 101325.0
    )
    wind = {
        "a": (sign, 0, slip),
        "b": (sign, 1, slip),
        "d": (sign, 1, slip),
        "e": (0, 0, slip),
    }
    rules = {("b", 0, sign): "periodic"}
    if outlet == "cross":
        boxes["g"] = ((1, 1, 0), (2, 2, 1))
        wind["g"] = (0, 0, slip)
    else:
        rules["b", 1, 1] = outlet
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    opts = dict(
        duration=0.5,
        device=device,
        capacity=1,
        boundaries=rules,
        air_velocity=wind,
    )
    # The projected y hit can fall inside or outside the first batch.
    # Compare x arrivals separated by 12, 16 and 20 spacings.
    for rx, ry, pg in ((4, 4, 8), (8, 12, 8), (8, 12, 12)):
        p = tracer("p", "a", (sign * (0.5 - pg * u), 0.5, 0.5))
        r = tracer("r", "b", (sign * (1.5 + rx * u), 0.5 - ry * u, 0.5))
        for state in (
            MotionState(0.0, (p, r)),
            MotionState(0.0, (p, r, s), retained=(("s", 0, sign),)),
        ):
            bounded_crossings.clear()
            if rx + pg > 16:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(cluster, state, **opts)
                continue
            out = advance_motion(cluster, state, **opts)
            assert [
                (e.particle, e.kind) for e in out.events if e.particle != "s"
            ] == [("p", "cross"), ("r", "periodic")]
            assert [row.cell for row in out.particles[:2]] == ["b", "a"]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("wrapped", [False, True])
def test_periodic_receiver_chain_turn(
    trace, device, bounded_crossings, start, sign, wrapped
):
    """Two intermediate cells precede the receiver's slot at +0.5 s."""
    x = -2 if wrapped else 2
    boxes = {
        "e": ((0, 0, -1), (1, 1, 0)),
        "d": ((0, 0, 0), (1, 1, 1)),
        "a": ((1, 0, 0), (2, 1, 1)),
        "b": ((x, 0, 0), (x + 1, 1, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "e", (sign * 0.5, 0.5, -0.125))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.75,
        boundaries={
            ("a" if wrapped else "b", 0, sign): "periodic",
            ("b", 2, 1): "deposit",
        },
        air_velocity={
            "e": (0, 0, 1 + slip),
            "d": (4 * sign, 0, slip),
            "a": (4 * sign, 0, slip),
            "b": (sign * 0.25, 0, 1 + slip),
        },
    )
    for release, cap in product((0.375, 0.5625), (1, 2)):
        bounded_crossings.clear()
        r = tracer("r", "b", (sign * (x + 0.5), 0.5, 1 - release))
        state = MotionState(start, (p, r))
        if release > 0.5 and cap == 1:
            saved = repr(state)
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=cap, **opts)
            assert repr(state) == saved
            continue
        out = advance_motion(cluster, state, capacity=cap, **opts)
        assert out.particles == (
            replace(p, cell="b", position=(sign * (x + 0.0625), 0.5, 0.25)),
        )
        assert [e.particle for e in out.events] == list(
            "pprp" if release < 0.5 else "pppr"
        )
        assert out.time == start + 0.75


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("late", [False, True])
def test_periodic_turn_competitor(
    trace, device, bounded_crossings, start, sign, late
):
    """The slot in b belongs to p between +0.5 and +0.5625 s."""
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((-2, 0, 0), (-1, 1, 1)),
        "e": ((-2, -1, 0), (-1, 0, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * 0.625, 0.9375, -0.125))
    r = tracer("r", "b", (sign * -1.5, 0.625, 0.5))
    arrival = 0.75 + 4 * math.ulp(1.0) if late else 0.625
    w = tracer("w", "e", (sign * -1.5, -arrival, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for peer, cap in product(((), (r,)), (1, 2)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, (p, w) + peer),
            device=device,
            duration=0.75,
            capacity=cap,
            boundaries={("a", 0, sign): "periodic", ("b", 1, 1): "open"},
            air_velocity={
                "d": (0, 0, 1 + slip),
                "a": (sign, 0, slip),
                "b": (sign * 0.25, 1, slip),
                "e": (0, 1, slip),
            },
        )
        assert out.particles == (
            replace(
                w,
                cell="b",
                position=(sign * -1.5, 0.0, 0.5)
                if late
                else (sign * -1.46875, 0.125, 0.5),
            ),
        )
        assert [e.particle for e in out.events] == list(
            "prppw" if peer else "pppw"
        )
        assert out.time == start + 0.75


@pytest.mark.parametrize("start", [0.0, 1.5, 2.0**47, 2.0**48])
def test_periodic_post_wrap_same_source(
    trace, device, bounded_crossings, start
):
    """Two arrivals from c need two slots in b despite a nearby y outlet."""
    cluster = _motion_cluster(
        trace, {"b": ((1, 0, 0), (2, 1, 1)), "c": ((2, 0, 0), (3, 1, 1))}
    )
    u = math.ulp(1.0)
    p = tracer("p", "c", (2.5 - 30 * u, 0.5 + 12 * u, 0.5))
    q = tracer("q", "c", (2.5, 0.5 - 14 * u, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    state = MotionState(start, (p, q))
    for seams in (
        {(k, 2, d): "periodic" for k in "bc" for d in (-1, 1)},
        {("b", 0, -1): "periodic", ("c", 0, 1): "periodic"},
        {},
    ):
        bounded_crossings.clear()
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(
                cluster,
                state,
                device=device,
                duration=0.5,
                capacity={"b": 1, "c": 2},
                boundaries={**seams, ("c", 1, -1): "open"},
                air_velocity={"b": (-0.5, -1, slip), "c": (-1, -1, slip)},
            )
        assert state == MotionState(start, (p, q))


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_post_wrap_held_wall(
    trace, device, bounded_crossings, tmp_path, start, sign
):
    """A retained y wall can reach a strip after x wraps in the same cell."""
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "e": ((0.25, 1, 0), (0.5, 2, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * 0.75, 0.75, -0.125))
    r = replace(
        tracer("r", "e", (sign * 0.359375, 1.5, 0.5)), count=5, charge=2
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        boundaries={("a", 0, sign): "periodic", ("e", 0, sign): "deposit"},
        air_velocity={
            "d": (0, 0, 1 + slip),
            "a": (2 * sign, 4, slip),
            "e": (0.25 * sign, 0, slip),
        },
    )
    state = MotionState(start, (p, r))
    # At 2**48 the last exactly representable cut before the wrap
    # is the retain itself. At 2**47 the midpoint is also exact.
    cut = 0.1875 if start == 2.0**48 else 0.21875
    mid = advance_motion(cluster, state, duration=cut, capacity=1, **opts)
    assert mid.retained == (("p", 1, 1),)
    path = tmp_path / "held.json"
    mid.save(path)
    for initial, duration in (
        (state, 0.75),
        (MotionState.load(path), 0.75 - cut),
    ):
        saved = repr(initial)
        bounded_crossings.clear()
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(
                cluster, initial, duration=duration, capacity=1, **opts
            )
        assert repr(initial) == saved
        bounded_crossings.clear()
        out = advance_motion(
            cluster, initial, duration=duration, capacity=2, **opts
        )
        assert out.time == start + 0.75
        assert out.particles == (
            replace(p, cell="e", position=(sign * 0.34375, 1, 0)),
        )
        assert [(e.kind, e.time - start) for e in out.events] == [
            ("cross", 0.125),
            ("retain", 0.1875),
            ("periodic", 0.25),
            ("cross", 0.375),
            ("deposit", 0.5625),
        ]
        assert out.events[-1].record == replace(
            r, position=(sign * 0.5, 1.5, 0.5)
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("corner", [True, False])
def test_periodic_post_wrap_lower_contact(
    trace, device, bounded_crossings, start, corner
):
    """A grouped z outlet cannot erase a lower-axis slide into e."""
    y = 0 if corner else 0.5
    boxes = {
        "b": ((0, 0, 0), (1, 1, 1)),
        "e": ((1, y, 0), (2, y + 0.5, 1)),
    }
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    pos = (
        (0.875, 0.875, 0.875)
        if corner
        else (0.875, 0.375 - 2 * u, 0.875 - 8 * u)
    )
    p = tracer("p", "b", pos)
    r = tracer("r", "e", (1.4375, y + 0.25, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.75,
        boundaries={
            ("b", 1, 1): "periodic",
            ("b", 2, 1): "open",
            ("e", 0, 1): "deposit",
        },
        air_velocity={"b": (1, 1, 1 + slip), "e": (1, 0, slip)},
    )
    state = MotionState(start, (p, r))
    saved = repr(state)
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, capacity=1, **opts)
    assert repr(state) == saved
    bounded_crossings.clear()
    out = advance_motion(cluster, state, capacity=2, **opts)
    assert [(e.kind, e.axis) for e in out.events] == [
        ("retain", 0),
        *([("periodic", 1)] if corner else []),
        ("cross", 0),
        ("deposit", 0),
    ]
    assert out.events[-1].time == start + 0.5625
    assert out.events[-2].destination == "e"
    assert out.events[-2].record.position[1] == y


@pytest.mark.parametrize("start", [0.0, 2.0**48])
@pytest.mark.parametrize("chain", [False, True])
def test_periodic_post_wrap_second_release(
    trace, device, bounded_crossings, start, chain
):
    """Deferring x exposes y with or without a second y entrant."""
    boxes = {
        k: ((x, y, z), (x + 1, y + 1, z + 1))
        for k, x, y, z in (
            ("a", 0, 0, -1),
            ("c", 0, 0, 0),
            ("d", 1, 0, 0),
            ("e", 0, 1, 0),
            ("f", -1, 1, 0),
            ("g", 2, 0, 0),
        )
    }
    boxes.update(s=((5, 0, 0), (7, 0.5, 1)), t=((6, 0.5, 0), (7, 1, 1)))
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    a = tracer("a", "a", (0.5, 0.5, -0.5 + 2 * u))
    p = tracer("p", "c", (0.5 - 8 * u, 0.5 - 4 * u, 0.5))
    r = tracer("r", "d", (1.25, 0.5, 0.5 + 2 * u))
    s = tracer("s", "s", (5.875, 0.5, 0.5))
    h = tracer("h", "c", (0.125, 0.5 - 4 * u, 0.5))
    d = tracer("d", "d", (1.5 - 4 * u, 0.5, 0.125))
    e = tracer("e", "e", (0.5 + 4 * u, 1.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for peer in ((), (h,)):
        bounded_crossings.clear()
        rows = (a, p, r, s) + peer + ((d, e) if chain else ())
        state = MotionState(start, rows, retained=(("s", 1, 1),))
        out = advance_motion(
            cluster,
            state,
            duration=0.5,
            capacity=3,
            device=device,
            boundaries={("c", 2, 1): "periodic", ("d", 2, 1): "open"},
            air_velocity={
                **{k: (0, 0, slip) for k in boxes},
                "a": (0, 0, 1 + slip),
                "c": (1, 1, slip),
                "s": (1, 1, slip),
                "d": (int(chain), 0, 1 + slip),
                "e": (-int(chain), 0, slip),
            },
        )
        # a's z entry supports both axes. r's earlier departure exposes
        # p's y route, so only e can use that arrival to leave on x.
        expected = {"a": "c", "p": "e", "s": "t"}
        if peer:
            expected["h"] = "e"
        if chain:
            expected.update(d="d", e="f")
        assert {row.id: row.cell for row in out.particles} == expected


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_post_wrap_upstream_turn(
    trace, device, bounded_crossings, tmp_path, start, sign
):
    """Two incoming legs precede a gap, a shared leg and a side outlet."""
    boxes = {
        k: ((x, y, z), (x + 1, y + 1, z + 1))
        for k, x, y, z in (
            ("g", 0, 0, -2),
            ("d", 0, 0, -1),
            ("a", 0, 0, 0),
            ("b", -3, 0, 0),
            ("c", -2, 0, 0),
            ("e", -2, 1, 0),
            ("f", -2, 1, -1),
        )
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "g", (sign * 0.5, 0.5, -1.125))
    w = tracer("w", "f", (-sign * 1.5, 1.5, -0.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        boundaries={("a", 0, sign): "periodic", ("e", 1, 1): "open"},
        air_velocity={
            "g": (0, 0, 1 + slip),
            "d": (0, 0, 8 + slip),
            "a": (8 * sign, 0, slip),
            "b": (8 * sign, 0, slip),
            "c": (0, 8, slip),
            "e": (0, 8, slip),
            "f": (0, 0, 1 + slip),
        },
    )
    # A retain in g at +0.0625 brings p to e's rim at +0.4375.
    # A resident due to deposit at +0.75 still occupies that slot.
    r = tracer("r", "e", (-sign * 1.75, 1.5, 0.5))
    held = MotionState(
        start, (replace(p, position=(sign * 0.5, 0.75, -1.125)), r)
    )
    wind = dict(opts["air_velocity"], g=(0, 4, 1 + slip), e=(sign, 0, slip))
    walls = {("a", 0, sign): "periodic", ("e", 0, sign): "deposit"}
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(
            cluster,
            held,
            duration=0.875,
            capacity=1,
            device=device,
            air_velocity=wind,
            boundaries=walls,
        )
    state = MotionState(start, (p, w))
    for cut in (0, 0.0625, 0.1875):
        bounded_crossings.clear()
        initial = state
        if cut:
            mid = advance_motion(cluster, state, duration=cut, **opts)
            assert [e.particle for e in mid.events] == (
                [] if cut < 0.125 else ["p"]
            )
            assert w.id in {
                q.id
                for q in mid.particles
                if q.cell == "f" and q.position[2] == -0.75 + cut
            }
            path = tmp_path / "approach.json"
            mid.save(path)
            initial = MotionState.load(path)
        out = advance_motion(cluster, initial, duration=0.875 - cut, **opts)
        assert out.time == start + 0.875
        assert not out.particles
        assert [
            (e.particle, e.destination, e.time - start) for e in out.events
        ] == [
            ("p", "d", 0.125),
            ("p", "a", 0.25),
            ("p", "b", 0.3125),
            ("p", "c", 0.4375),
            ("p", "e", 0.5),
            ("p", None, 0.625),
            ("w", "e", 0.75),
            ("w", None, 0.8125),
        ]


@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_slide_blocked_release(trace, device, bounded_crossings, sign):
    """A blocked late x contact cannot promote a still later y release."""
    boxes = {
        "a": ((0, 0, -1), (1, 1, 0)),
        "c": ((0, 0, 0), (1, 1, 1)),
        "d": ((1, 0, 0), (2, 1, 1)),
        "e": ((0, 1, 0), (1, 2, 1)),
        "s": ((5, 0, 0), (7, 0.5, 1)),
        "t": ((6, 0.5, 0), (7, 1, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    a = tracer("a", "a", (sign * 0.5, 0.5, -0.5 + 6 * u))
    p = tracer("p", "c", (sign * (0.5 - 4 * u), 0.5 - 8 * u, 0.5))
    r = tracer("r", "d", (sign * 1.5, 0.5, 0.5 - 12 * u))
    s = tracer("s", "s", (sign * 5.875, 0.5, 0.5))
    state = MotionState(0.0, (a, p, r, s), retained=(("s", 1, 1),))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.5,
        boundaries={("d", 0, sign): "periodic", ("d", 2, 1): "open"},
        air_velocity={
            **{k: (0, 0, 1 + slip) for k in "ad"},
            **{k: (sign, 1, slip) for k in "cs"},
            **{k: (0, 0, slip) for k in "et"},
        },
    )
    # The slide ends at +0.125. The resident's exit lies 18 spacings
    # beyond a's entry, outside the batch that asks p to free c.
    saved = repr(state)
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, capacity=1, **opts)
    assert repr(state) == saved
    bounded_crossings.clear()
    out = advance_motion(cluster, state, capacity=2, **opts)
    assert [(e.particle, e.destination) for e in out.events] == [
        ("s", "t"),
        ("a", "c"),
    ]
    assert {q.id: q.cell for q in out.particles} == dict(
        s="t", a="c", p="c", r="d"
    )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("strip", [False, True])
def test_periodic_post_wrap_grouped_wall(
    trace, device, bounded_crossings, start, strip
):
    """An x retain cannot delay the earlier grouped transfer or self-wrap."""
    u = math.ulp(1.0)
    if strip:
        boxes = {"a": ((0, 0, 0), (1, 1, 1)), "e": ((1, 0, 0), (2, 4 * u, 1))}
        p = tracer("p", "a", (0.875 - 8 * u, 0.875, 0.5))
        r = tracer("r", "e", (1.4375, 2 * u, 0.5))
    else:
        boxes = {
            "a": ((0, 0, 0), (1, 1, 1)),
            "c": ((0, 0, 1), (1, 1, 2)),
            "e": ((1, 0, 1), (2, 1, 2)),
        }
        p = tracer("p", "a", (0.875 - 12 * u, 0.5, 0.875 - 4 * u))
        r = tracer("r", "e", (1.875 - 24 * u, 0.5, 1.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {"e": (1, 0, slip)}
    if strip:
        # The y wrap at +0.125 immediately exposes a strip narrower
        # than the time between that wrap and the grouped x retain.
        wind["a"] = (1, 1, slip)
    else:
        # The z transfer precedes the retain by 8 spacings. The
        # resident leaves 20 spacings after z, outside its window.
        wind.update(a=(1, 0, 1 + slip), c=(4, 0, slip))
    cluster = _motion_cluster(trace, boxes)
    seam = ("a", 1, 1) if strip else ("c", 2, 1)
    state = MotionState(start, (p, r))
    opts = dict(
        device=device,
        duration=0.75 if strip else 0.25,
        boundaries={seam: "periodic", ("e", 0, 1): "deposit"},
        air_velocity=wind,
    )
    saved = repr(state)
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, capacity=1, **opts)
    assert repr(state) == saved
    bounded_crossings.clear()
    out = advance_motion(cluster, state, capacity=2, **opts)
    assert [(e.particle, e.destination) for e in out.events] == [
        ("p", "a"),
        ("p", "a" if strip else "c"),
        ("p", "e"),
        ("r", None),
    ]
    assert out.particles[0].cell == "e"
    assert out.events[-1].record == replace(r, position=(2, *r.position[1:]))


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_post_wrap_bridge(
    trace, device, bounded_crossings, start, sign
):
    """A side exit can reach a second seam across an ordinary cell."""
    boxes = {
        k: ((x, y, z), (x + 1, y + 1, z + 1))
        for k, x, y, z in (
            ("d", 0, 0, -1),
            ("s", 0, 0, 0),
            ("x", 0, 1, 0),
            ("a", 0, 2, 0),
            ("b", -3, 2, 0),
            ("c", -2, 2, 0),
            ("e", -2, 3, 0),
            ("f", -2, 3, -1),
        )
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * 0.5, 0.5, -0.125))
    w = replace(tracer("w", "f", (-sign * 1.5, 3.5, -0.75)), count=5, charge=2)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        boundaries={
            ("s", 0, sign): "periodic",
            ("a", 0, sign): "periodic",
            ("e", 1, 1): "open",
        },
        air_velocity={
            **{k: (0, 0, 1 + slip) for k in "df"},
            **{k: (0, 8, slip) for k in "sxce"},
            **{k: (sign * 8, 0, slip) for k in "ab"},
        },
    )
    # p needs e from +0.625 to +0.75. At the midpoint, a rival
    # that has yet to arrive stays in f. A rival due now collides.
    out = advance_motion(
        cluster, MotionState(start, (p, w)), duration=0.6875, **opts
    )
    assert out.time == start + 0.6875
    assert out.particles == (
        replace(p, cell="e", position=(-sign * 2, 3.5, 0)),
        replace(w, position=(-sign * 1.5, 3.5, -0.0625)),
    )
    assert [e.destination for e in out.events] == ["s", "x", "a", "b", "c", "e"]
    bounded_crossings.clear()
    early = replace(w, position=(-sign * 1.5, 3.5, -0.6875))
    state = MotionState(start, (p, early))
    saved = repr(state)
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, duration=0.875, **opts)
    assert repr(state) == saved


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (0, 2, 1)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_post_wrap_empty_receiver(
    trace, device, bounded_crossings, tmp_path, start, order, sign
):
    """Time two approaches to an initially empty cell before the seam."""
    # In the reference orientation p enters on z at +0.25 s and
    # leaves at +0.375 s. w enters on y and stays for 0.0625 s.
    # Keep the relative speeds exact, including when y and z swap.
    radius = 3.4375e-7
    slip = get_particle_settling_velocity_via_system_state(
        radius, 1000.0, 288.15, 101325.0
    )
    assert (1 + slip - slip, 8 + slip - slip) == (1, 8)

    def point(x, y, z):
        values = (sign * x, sign * y, z)
        return tuple(values[i] for i in order)

    def wind(x, y, z):
        u, v, w = point(x, y, z)
        return u, v, w + slip

    boxes = {}
    for k, y, z in (
        ("g", 0, -3),
        ("d", 0, -2),
        ("b", 0, -1),
        ("a", 0, 0),
        ("w", -1, -1),
    ):
        ends = point(0, y, z), point(1, y + 1, z + 1)
        boxes[k] = np.min(ends, axis=0), np.max(ends, axis=0)
    cluster = _motion_cluster(trace, boxes)
    p = replace(tracer("p", "g", point(0.5, 0.5, -2.125)), radius=radius)
    opts = dict(
        device=device,
        boundaries={("a", order.index(0), sign): "periodic"},
        air_velocity={
            "g": wind(0, 0, 1),
            "d": wind(0, 0, 8),
            "b": wind(0, 0, 8),
            "a": wind(2, 0, 0),
            "w": wind(0, 1, 0),
        },
    )
    for arrival, cap in product((0.125, 0.3125, 0.375, 0.5), (1, 2)):
        w = replace(
            tracer("w", "w", point(0.5, -arrival, -0.5)),
            radius=radius,
            count=5,
            masses=(1e-15, 7e-15),
            charge=2,
        )
        state = MotionState(start, (p, w))
        limits = {**dict.fromkeys(boxes, 3), "b": cap}
        # At an exact tie on different axes the lower axis goes first.
        early_axis = order.index(1) < order.index(2)
        occupied = arrival == 0.3125 or (arrival == 0.375 and early_axis)
        for cut in (0, 0.1875):
            bounded_crossings.clear()
            initial = state
            if cut:
                mid = advance_motion(
                    cluster, state, duration=cut, capacity=limits, **opts
                )
                if arrival > cut:
                    assert not any(e.particle == "w" for e in mid.events)
                path = tmp_path / "receiver.json"
                mid.save(path)
                initial = MotionState.load(path)
                assert initial == mid
            if occupied and cap == 1:
                saved = repr(initial)
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster,
                        initial,
                        duration=0.625 - cut,
                        capacity=limits,
                        **opts,
                    )
                assert repr(initial) == saved
                continue
            out = advance_motion(
                cluster, initial, duration=0.625 - cut, capacity=limits, **opts
            )
            assert out.time == start + 0.625
            assert out.particles == (
                replace(p, cell="a", position=point(0, 0.5, 0)),
                replace(
                    w,
                    cell="a",
                    position=point((0.5 + 2 * (0.5625 - arrival)) % 1, 0, 0),
                ),
            )
            if arrival == 0.5:
                assert [
                    (e.particle, e.time - start)
                    for e in out.events
                    if "b" in (e.source, e.destination)
                ] == [("p", 0.25), ("p", 0.375), ("w", 0.5), ("w", 0.5625)]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("y_hit, x_hit", [(0.28125, 0.3125), (0.375, 0.375)])
def test_periodic_post_wrap_three_approaches(
    trace, device, bounded_crossings, start, y_hit, x_hit
):
    """An upstream entry must not wait on its own batch time."""
    boxes = {
        k: ((x, y, z), (x + 1, y + 1, z + 1))
        for k, x, y, z in (
            ("g", 0, 0, -3),
            ("d", 0, 0, -2),
            ("b", 0, 0, -1),
            ("a", 0, 0, 0),
            ("w", 0, -1, -1),
            ("v", 1, 0, -1),
        )
    }
    cluster = _motion_cluster(trace, boxes)
    radius = 3.4375e-7
    slip = get_particle_settling_velocity_via_system_state(
        radius, 1000.0, 288.15, 101325.0
    )
    p = replace(tracer("p", "g", (0.5, 0.5, -2.125)), radius=radius)
    w = replace(p, id="w", cell="w", position=(0.5, -y_hit, -0.5), count=5)
    v = replace(p, id="v", cell="v", position=(1 + x_hit, 0.5, -0.5), charge=3)
    state = MotionState(start, (p, w, v))
    opts = dict(
        device=device,
        duration=0.5,
        boundaries={("a", 0, 1): "periodic"},
        air_velocity={
            "g": (0, 0, 1 + slip),
            "d": (0, 0, 8 + slip),
            "b": (0, 0, 8 + slip),
            "a": (1, 0, slip),
            "w": (0, 1, slip),
            "v": (-1, 0, slip),
        },
    )
    # All three need b from +0.3125 until w leaves at +0.34375.
    # At the +0.375 tie both lateral entries precede p's z exit.
    saved = repr(state)
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, capacity=2, **opts)
    assert repr(state) == saved
    bounded_crossings.clear()
    out = advance_motion(cluster, state, capacity=3, **opts)
    assert out.time == start + 0.5
    assert {row.id: row for row in out.particles} == {
        "p": replace(p, cell="a", position=(0.625, 0.5, 0)),
        "w": replace(w, cell="a", position=(0.9375 - y_hit, 0, 0)),
        "v": replace(v, cell="a", position=(0.4375 - x_hit, 0.5, 0)),
    }


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_post_wrap_same_axis_reuse(
    trace, device, bounded_crossings, start
):
    """A fast intermediate cell can serve two arrivals on the same axis."""
    boxes = {k: ((x, 0, 0), (x + 1, 1, 1)) for x, k in enumerate("abc")}
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "a", (0.875, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.875,
        capacity={"a": 2, "b": 1, "c": 2},
        boundaries={("c", 1, 1): "periodic"},
        air_velocity={"a": (1, 0, slip), "b": (8, 0, slip), "c": (0, 1, slip)},
    )
    for arrival in (0.1875, 0.25, 0.625):
        bounded_crossings.clear()
        q = tracer("q", "a", (1 - arrival, 0.25, 0.5))
        state = MotionState(start, (p, q))
        if arrival == 0.1875:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, **opts)
            continue
        out = advance_motion(cluster, state, **opts)
        assert out.particles == (
            replace(p, cell="c", position=(2, 0.125, 0.5)),
            replace(q, cell="c", position=(2, 1 - arrival, 0.5)),
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_post_wrap_side_competitor(
    trace, device, bounded_crossings, start, sign
):
    """An entrant at +0.625 s must wait for an earlier side approach."""
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "e": ((0, 1, -1), (1, 2, 0)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * 0.8125, 0.75, -0.125))
    r = tracer("r", "b", (sign * 0.125, 1.5, 0.4375))
    w = tracer("w", "e", (sign * 0.125, 1.5, -0.625))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # p occupies b from +0.25 to +0.4375 s. A resident there until
    # +0.5625 s overlaps p, even though it clears the way for w.
    opts = dict(
        device=device,
        duration=0.75,
        boundaries={
            ("a", 0, sign): "periodic",
            ("b", 0, sign): "open",
            ("b", 2, 1): "deposit",
        },
        air_velocity={
            "d": (0, 0, 1 + slip),
            "a": (0, 2, slip),
            "b": (sign, 0, 1 + slip),
            "e": (0, 0, 1 + slip),
        },
    )
    for peer, cap in product(((), (r,)), (1, 2)):
        bounded_crossings.clear()
        state = MotionState(start, (p, w) + peer)
        if peer and cap == 1:
            saved = repr(state)
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=cap, **opts)
            assert repr(state) == saved
            continue
        out = advance_motion(cluster, state, capacity=cap, **opts)
        assert out.particles == (
            replace(w, cell="b", position=(sign * 0.25, 1.5, 0.125)),
        )
        assert [e.particle for e in out.events] == list(
            "ppprw" if peer else "pppw"
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_post_wrap_unused_turn(
    trace, device, bounded_crossings, start
):
    """A discarded x route cannot reroute an independent x contact."""
    boxes = {
        k: ((x, y, 0), (x + 1, y + 1, 1))
        for k, x, y in (
            ("e", 0, 0),
            ("f", 0, 1),
            ("a", 1, 0),
            ("b", -2, 0),
            ("c", -1, 0),
            ("d", -2, 1),
        )
    }
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    r = tracer("r", "a", (1.5, 0.5, 0.75 + 4 * u))
    p = tracer("p", "e", (0.75 - 4 * u, 0.75 - 2 * u, 0.5))
    q = tracer("q", "b", (-1.5 - 4 * u, 0.5 - 2 * u, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        r.radius, r.density, 288.15, 101325.0
    )
    for peer in ((), (p,)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, (r, q) + peer),
            device=device,
            duration=0.625,
            capacity=2,
            boundaries={("a", 0, 1): "periodic", ("a", 2, 1): "deposit"},
            air_velocity={
                "e": (1, 1, slip),
                "a": (1, 0, 1 + slip),
                "b": (1, 1, slip),
                **{k: (0, 0, slip) for k in "cdf"},
            },
        )
        expected = {"q": "c", "r": None}
        if peer:
            expected["p"] = "f"
        assert {e.particle: e.destination for e in out.events} == expected


@pytest.mark.parametrize("start", [0.0, 2.0**48])
def test_periodic_post_wrap_slide_axes(trace, device, bounded_crossings, start):
    """An earlier y arrival cannot back a later z release and its x peer."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "x": ((0, 1, 1), (1, 2, 2)),
        "z": ((-1, 1, 1), (0, 2, 2)),
        "d": ((5, 0, 0), (7, 0.5, 1)),
        "e": ((6, 0.5, 0), (7, 1, 1)),
    }
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    a = tracer("a", "a", (0.5, 0.5 + 2 * u, 0.5))
    s = tracer("s", "d", (5.875, 0.5, 0.5))
    x = tracer("x", "x", (0.5 + 4 * u, 1.5, 1.5))
    slip = get_particle_settling_velocity_via_system_state(
        a.radius, a.density, 288.15, 101325.0
    )
    for gap, peer in product((-2, 4, 24), ((), (a,))):
        bounded_crossings.clear()
        b = tracer("b", "b", (0.5, 1.5, 0.5 - gap * u))
        out = advance_motion(
            cluster,
            MotionState(start, (b, x, s) + peer, retained=(("s", 1, 1),)),
            device=device,
            duration=0.5,
            capacity=2,
            boundaries={("b", 1, 1): "periodic"},
            air_velocity={
                "a": (0, 1, slip),
                "b": (0, 0, 1 + slip),
                "x": (-1, 0, slip),
                "d": (1, 1, slip),
                "e": (0, 0, slip),
                "z": (0, 0, slip),
            },
        )
        expected = [("s", "e")]
        if gap < 0:
            expected.append(("x", "z"))
        if peer:
            expected.append(("a", "b"))
        if gap < 0:
            expected.append(("b", "x"))
        assert [(e.particle, e.destination) for e in out.events] == expected


@pytest.mark.parametrize("start", [0.0, 2.0**46, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("roof", ["retain", "periodic"])
def test_periodic_post_wrap_roof(
    trace, device, bounded_crossings, start, sign, roof
):
    """A roof contact in b leaves p on course to need c at +0.25 s."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((-3, 0, 0), (-2, 1, 1)),
        "c": ((-2, 0, 0), (-1, 1, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "a", (sign * 0.5, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.625,
        boundaries={
            ("a", 0, sign): "periodic",
            ("b", 2, 1): roof,
            ("c", 1, 1): "open",
        },
        air_velocity={
            "a": (sign * 4, 0, slip),
            "b": (sign * 8, 0, 16 + slip),
            "c": (0, 1, slip),
        },
    )
    for release, cap in product((0.1875, 0.375, 0.5625), (1, 2)):
        bounded_crossings.clear()
        r = tracer("r", "c", (-sign * 1.5, 1 - release, 0.5))
        state = MotionState(start, (p, r))
        if release > 0.25 and cap == 1:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=cap, **opts)
            assert state == MotionState(start, (p, r))
            continue
        out = advance_motion(cluster, state, capacity=cap, **opts)
        z = 1 if roof == "retain" else 0.5
        assert out.time == start + 0.625
        assert out.particles == (
            replace(p, cell="c", position=(-sign * 2, 0.875, z)),
        )
        assert [e.kind for e in out.events if e.particle == "p"] == [
            "periodic"
        ] + [roof] * (1 if roof == "retain" else 2) + ["cross"]
        assert [e.record for e in out.events if e.kind == "open"] == [
            replace(r, position=(-sign * 1.5, 1, 0.5))
        ]


@pytest.mark.parametrize("start", [0.0, 2.0**48])
def test_periodic_post_wrap_lost_partner(
    trace, device, bounded_crossings, start
):
    """When k takes x, its discarded z entry cannot support b or x."""
    boxes = {
        name: ((x, y, z), (x + 1, y + 1, z + 1))
        for name, x, y, z in (
            ("a", 0, 0, 0),
            ("b", 0, 1, 0),
            ("x", 0, 1, 1),
            ("z", -1, 1, 1),
            ("K", 0, 1, -1),
            ("Q", 1, 1, -1),
            ("N", -1, 1, -1),
        )
    }
    boxes.update(d=((5, 0, 0), (7, 0.5, 1)), e=((6, 0.5, 0), (7, 1, 1)))
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    a = tracer("a", "a", (0.5, 0.5 + 2 * u, 0.5))
    b = tracer("b", "b", (0.5, 1.5, 0.5 - 4 * u))
    x = tracer("x", "x", (0.5 + 4 * u, 1.5, 1.5))
    s = tracer("s", "d", (5.875, 0.5, 0.5))
    k = tracer("k", "K", (0.5 - 4 * u, 1.5, -0.5 + 2 * u))
    n = tracer("n", "N", (-0.5 + 2 * u, 1.5, -0.5))
    slip = get_particle_settling_velocity_via_system_state(
        a.radius, a.density, 288.15, 101325.0
    )
    for sender, peer in product(((), (k,)), ((), (n,))):
        bounded_crossings.clear()
        state = MotionState(
            start, (a, b, x, s) + sender + peer, retained=(("s", 1, 1),)
        )
        out = advance_motion(
            cluster,
            state,
            device=device,
            duration=0.5,
            capacity=2,
            boundaries={("b", 1, 1): "periodic"},
            air_velocity={
                **{cell: (0, 0, slip) for cell in boxes},
                "a": (0, 1, slip),
                "b": (0, 0, 1 + slip),
                "x": (-1, 0, slip),
                "d": (1, 1, slip),
                "K": (1, 0, 1 + slip),
                "N": (1, 0, slip),
            },
        )
        # a reaches b on y and cannot support a later z release.
        # Without n, k takes z instead and supplies the missing partner.
        expected = {"a": "b", "b": "b", "x": "x", "s": "e"}
        if peer:
            expected["n"] = "K"
        if sender:
            if peer:
                expected["k"] = "Q"
            else:
                expected.update(k="b", b="x", x="z")
        assert {row.id: row.cell for row in out.particles} == expected


def test_periodic_post_wrap_slide_ring(trace, device, bounded_crossings):
    """Late mixed-axis partners disappear before the slide's y launch."""
    boxes = {
        k + suffix: ((x, y, z), (x + 1, y + 1, z + 1))
        for k, x, y in (("a", 0, 0), ("b", 1, 0), ("c", 1, 1), ("d", 0, 1))
        for z, suffix in ((0, "0"), (1, ""))
    }
    boxes.update(s=((5, 0, 0), (7, 0.5, 1)), t=((6, 0.5, 0), (7, 1, 1)))
    cluster = _motion_cluster(trace, boxes)
    u = 4 * math.ulp(1.0)
    rows = tuple(
        tracer(k, k, (x, y, 1.5 + u))
        for k, x, y in (
            ("a", 0.5 - u, 0.5),
            ("b", 1.5, 0.5 - u),
            ("c", 1.5 + u, 1.5),
            ("d", 0.5, 1.5 + u),
        )
    )
    s = tracer("s", "s", (5.9375, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        s.radius, s.density, 288.15, 101325.0
    )
    for slide in (False, True):
        bounded_crossings.clear()
        state = (
            MotionState(0, rows + (s,), retained=(("s", 1, 1),))
            if slide
            else MotionState(0, rows)
        )
        out = advance_motion(
            cluster,
            state,
            duration=0.5,
            capacity=2,
            device=device,
            boundaries={(k, 2, 1): "periodic" for k in "abcd"},
            air_velocity={
                **{k + "0": (0, 0, 1 + slip) for k in "abcd"},
                "a": (1, 0, 1 + slip),
                "b": (0, 1, 1 + slip),
                "c": (-1, 0, 1 + slip),
                "d": (0, -1, 1 + slip),
                "s": (1, 1, slip),
                "t": (0, 0, slip),
            },
        )
        expected = dict(zip("abcd", "abcd" if slide else "bcda", strict=True))
        for row in rows:
            dst = expected[row.id]
            route = [
                (e.kind, e.destination)
                for e in out.events
                if e.particle == row.id
            ]
            assert route == ([] if slide else [("cross", dst)]) + [
                ("periodic", dst + "0")
            ]
            assert (
                next(p.cell for p in out.particles if p.id == row.id)
                == dst + "0"
            )


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("fallback", ["free", "full", "deposit"])
@pytest.mark.parametrize("duration", [0.75, np.longdouble(0.75)])
def test_periodic_post_wrap_competitor(
    trace, device, bounded_crossings, sign, fallback, duration
):
    """A turn that cannot arrive first leaves the grouped x hit intact."""
    start = 2.0**48
    x = 2.0**52
    boxes = {
        "d": ((x + 2, 0, -1), (x + 4, 1, 0)),
        "a": ((x + 2, 0, 0), (x + 4, 1, 1)),
        "b": ((x + 2, 1, 0), (x + 4, 2, 1)),
        "s": ((x, 1, 0), (x + 2, 2, 1)),
    }
    rules = {("b", 1, 1): "periodic"}
    if fallback == "deposit":
        rules["s", 2, 1] = "deposit"
    else:
        boxes["f"] = ((x, 1, 1), (x + 2, 2, 2))
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * (x + 3), 0.25, -0.125))
    q = tracer("q", "s", (sign * (x + 1), 1.5, 0.5))
    r = tracer("r", "f", (sign * (x + 1), 1.5, 1.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # q reaches z at +0.5 s. Its x position rounds onto the shared
    # face there, so ordinary x priority sends it to b. Even at
    # 1.25 m/s, p reaches b only at +0.725 s, after q's +0.625 s hit.
    for vy in (None, 0.0, 0.25, 0.5, 1.0, 1.25):
        bounded_crossings.clear()
        rows = (q,) if vy is None else (q, p)
        if fallback == "full":
            rows += (r,)
        state = MotionState(start, rows)
        wind = {cell: (0, 0, slip) for cell in boxes}
        wind.update(
            d=(0, 0, 1 + slip),
            a=(0, vy or 0, slip),
            s=(sign * 1.6, 0, 1 + slip),
        )
        out = advance_motion(
            cluster,
            state,
            device=device,
            duration=duration,
            capacity=2 if vy == 1.25 else 1,
            air_velocity=wind,
            boundaries=rules,
        )
        assert out.time == start + 0.75
        assert out.events[0].particle == "q"
        assert out.events[0].time == start + (0.5 if vy is None else 0.125)
        assert [
            (e.axis, e.destination) for e in out.events if e.particle == "q"
        ] == [(0, "b")]
        assert next(row for row in out.particles if row.id == "q") == replace(
            q, cell="b", position=(sign * (x + 2), 1.5, 1.0)
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "route", ["one", "two", "strip", "rim", "miss", "slide", "short", "exit"]
)
def test_periodic_post_wrap_opening(
    trace, device, bounded_crossings, tmp_path, start, sign, route
):
    """A wrap or retain before a turn cannot free a resident's slot."""
    # p arrives in a at +0.125 s. A y slide reaches b at +0.375 s.
    # Otherwise p reaches b at +0.5 s unless the second x hit lands
    # on the strip into c at +0.4375 s or the roof opens first.
    slide = route in ("slide", "short")
    strip = route in ("strip", "rim", "miss")
    duration = 0.3125 if route == "short" else 0.75
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0.5 if slide else 0, 1, 0), (1, 2, 1)),
    }
    if strip:
        hi = {"strip": 1, "rim": 0.875, "miss": 0.75}[route]
        boxes["c"] = ((1, 0.5, 0), (2, hi, 1))
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer(
        "p",
        "d",
        (sign * (0.25 if slide else 0.75), 0.75 if slide else 0.25, -0.125),
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    vx = {"slide": 1, "short": 1, "one": 2}.get(route, 4)
    sinks = ("b", "c") if strip else ("b",)
    rules = {(k, 2, 1): "deposit" for k in sinks}
    rules["a", 0, sign] = "periodic"
    if route == "exit":
        rules["a", 2, 1] = "open"
    opts = dict(
        device=device,
        air_velocity={
            "d": (0, 0, 1 + slip),
            "a": (sign * vx, 2, slip + (4 if route == "exit" else 0)),
            **{k: (sign * 0.25, 0, 1 + slip) for k in sinks},
        },
        boundaries=rules,
    )
    target = {"strip": "c", "rim": "c", "short": "a", "exit": None}.get(
        route, "b"
    )
    for cell, release, cap in product(sinks, (0.3125, 0.5625, 0.875), (1, 2)):
        rx, ry = (1.25, 0.625) if cell == "c" else (0.625, 1.5)
        r = replace(
            tracer("r", cell, (sign * rx, ry, 1 - release)),
            count=11,
            charge=3,
            masses=(5e-15, 9e-15),
        )
        state = MotionState(start, (p, r))
        bounded_crossings.clear()
        path = tmp_path / "side.json"
        advance_motion(
            cluster, state, duration=0.25, capacity=cap, **opts
        ).save(path)
        for initial in (state, MotionState.load(path)):
            bounded_crossings.clear()
            dt = duration - (initial.time - start)
            if cap == 1 and cell == target and release > 0.5:
                saved = repr(initial)
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster, initial, duration=dt, capacity=cap, **opts
                    )
                assert repr(initial) == saved
                continue
            out = advance_motion(
                cluster, initial, duration=dt, capacity=cap, **opts
            )
            assert out.time == start + duration
            expected = [("cross", "a")]
            if slide:
                expected.append(("retain", "a"))
            else:
                expected.extend(
                    [("periodic", "a")] * (2 if route in ("two", "miss") else 1)
                )
            if target != "a":
                expected.append(("open" if target is None else "cross", target))
            assert [
                (e.kind, e.destination) for e in out.events if e.particle == "p"
            ] == expected
            rows = {row.id: row for row in out.particles}
            if target is not None:
                x, y, z = {
                    "a": (0.4375, 1, 0),
                    "b": {
                        "slide": (0.59375, 1, 0.375),
                        "one": (0.5625, 1, 0.25),
                    }.get(route, (0.3125, 1, 0.25)),
                    "c": (1.078125, 0.875, 0.3125),
                }[target]
                assert rows["p"] == replace(
                    p, cell=target, position=(sign * x, y, z)
                )
            else:
                assert next(
                    e.record for e in out.events if e.kind == "open"
                ) == replace(p, cell="a", position=(sign * 0.75, 0.75, 1))
            if release > duration:
                assert rows["r"] == replace(
                    r,
                    position=(
                        sign * (rx + duration * 0.25),
                        ry,
                        1 - release + duration,
                    ),
                )
            else:
                assert [
                    e.record for e in out.events if e.kind == "deposit"
                ] == [
                    replace(r, position=(sign * (rx + release * 0.25), ry, 1))
                ]


@pytest.mark.parametrize("start", [0.0, 2.0**48])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("policy", ["retain", "periodic"])
def test_periodic_post_wrap_rim(
    trace, device, bounded_crossings, start, swap, policy
):
    """A periodic contact and a slide see different sides of the same rim."""

    def orient(point):
        x, y, z = point
        return (y, x, z) if swap else point

    axis = int(swap)
    rules = {
        ("a", axis, 1): policy,
        ("a", 1 - axis, 1): "periodic",
        ("b", 2, 1): "deposit",
        ("c", 2, 1): "deposit",
    }
    # At +0.4375 s x and y coincide. In xyz order the second x hit
    # sees y=1. Interchanging axes exposes the landing at y=0 instead.
    # A retained normal can still reach y=0 after that wrap. At the
    # slower transverse speed the third x hit reaches y=0.25.
    for lo, hi, later in (
        (0, 0.125, False),
        (0.875, 1, False),
        (0, 0.25, True),
    ):
        boxes = {
            "d": ((0, 0, -1), (1, 1, 0)),
            "a": ((0, 0, 0), (1, 1, 1)),
            "c": (orient((1, lo, 0)), orient((2, hi, 1))),
            "b": ((0, 0, 1), (1, 1, 2)),
        }
        cluster = _motion_cluster(trace, boxes)
        speed = 1 if later else 2
        p = tracer("p", "d", orient((0.75, 1 - 0.3125 * speed, -0.125)))
        slip = get_particle_settling_velocity_via_system_state(
            p.radius, p.density, 288.15, 101325.0
        )
        wind = {
            "d": (0, 0, 1 + slip),
            "a": orient((4, speed, speed + slip)),
            "b": orient((0.25, 0, 1 + slip)),
            "c": orient((0.25, 0, 1 + slip)),
        }
        target = (
            "c" if policy == "retain" or later or swap == (lo == 0) else "b"
        )
        for cell, cap in product("bc", (1, 2)):
            r = tracer(
                "r",
                cell,
                orient(
                    (0.25, 0.5, 1.3125)
                    if cell == "b"
                    else (1.25, (lo + hi) * 0.5, 0.25)
                ),
            )
            state = MotionState(start, (p, r))
            opts = dict(
                duration=0.75,
                device=device,
                capacity=cap,
                air_velocity=wind,
                boundaries=rules,
            )
            bounded_crossings.clear()
            if cell == target and cap == 1:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(cluster, state, **opts)
                continue
            out = advance_motion(cluster, state, **opts)
            assert [row.cell for row in out.particles] == [target]
            route = [e for e in out.events if e.particle == "p"]
            assert route[-1].destination == target
            if target == "c":
                expected = lo
                if policy == "periodic" and not swap:
                    expected = hi
                assert route[-1].record.position[1 - axis] == expected


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_post_wrap_first_turn(trace, device, bounded_crossings, start):
    """The first turn matters even when another parcel will arrive sooner."""
    boxes = {
        "d1": ((0, 0, -1), (1, 1, 0)),
        "a1": ((0, 0, 0), (1, 1, 1)),
        "d2": ((0, 1, -1), (1, 2, 0)),
        "a2": ((0, 1, 0), (1, 2, 1)),
        "b": ((-2, 0, 0), (-1, 2, 1)),
        "c": ((-2, 0, 1), (-1, 2, 2)),
        "g": ((-2, 0, 2), (-1, 2, 3)),
    }
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "d1", (0.75, 0.5, -0.5))
    q = tracer("q", "d2", (0.5, 1.5, -0.125))
    r = tracer("r", "b", (-1.5, 0.5, 0.5))
    w = tracer("w", "g", (-1.5, 0.5, 2.25))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # q turns first but needs b at +0.625 s, after p at +0.5625 s.
    # r needs the slot in c at +0.5 s. w occupies it until +0.375 s.
    out = advance_motion(
        cluster,
        MotionState(start, (p, q, r, w)),
        device=device,
        duration=0.75,
        capacity={k: 2 if k == "b" else 1 for k in boxes},
        boundaries={
            ("a1", 0, 1): "periodic",
            ("a2", 0, 1): "periodic",
            ("c", 1, 1): "deposit",
        },
        air_velocity={
            "d1": (0, 0, 1 + slip),
            "d2": (0, 0, 1 + slip),
            "a1": (4, 0, slip),
            "a2": (1, 0, slip),
            "b": (0, 0, 1 + slip),
            "g": (0, 0, -1 + slip),
            "c": (0, 12, slip),
        },
    )
    assert [
        (e.particle, e.destination, e.time - start)
        for e in out.events
        if e.particle in ("r", "w") and e.source != "g"
    ] == [("w", None, 0.375), ("r", "c", 0.5), ("r", None, 0.625)]
    assert [(row.id, row.cell) for row in out.particles] == [
        ("p", "b"),
        ("q", "b"),
    ]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("dormant", [False, True])
def test_periodic_post_wrap_competitor_cut(
    trace, device, bounded_crossings, tmp_path, start, dormant
):
    """An entry into the first side receiver keeps its cutoff before a turn."""
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((-3, 0, 0), (-2, 1, 1)),
        "c": ((-2, 0, 0), (-1, 1, 1)),
        "e": ((-2, 1, 0), (-1, 2, 1)),
        "f": ((-2, 1, -1), (-1, 2, 0)),
    }
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "d", (0.5, 0.5, -0.125))
    w = tracer("w", "f", (-1.9375, 1.5, -0.625))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    rules = {
        ("a", 0, 1): "periodic",
        ("e", 0, 1): "open",
        ("e", 2, 1): "deposit",
    }
    if dormant:
        rules["f", 1, -1] = "periodic"
    opts = dict(
        device=device,
        boundaries=rules,
        air_velocity={
            "d": (0, 0, 1 + slip),
            "a": (4, 0, slip),
            "b": (8, 0, slip),
            "c": (7, 4, slip),
            "e": (2, 0, 1 + slip),
            "f": (0, 0, 1 + slip),
        },
    )
    for cap in (1, 2):
        state = MotionState(start, (p, w))
        bounded_crossings.clear()
        mid = advance_motion(
            cluster, state, duration=0.25, capacity=cap, **opts
        )
        assert mid.particles[1] == replace(w, position=(-1.9375, 1.5, -0.375))
        path = tmp_path / "early.json"
        mid.save(path)
        for initial, dt in ((state, 0.75), (MotionState.load(path), 0.5)):
            bounded_crossings.clear()
            out = advance_motion(
                cluster, initial, duration=dt, capacity=cap, **opts
            )
            assert out.time == start + 0.75
            assert out.particles == (
                replace(w, cell="e", position=(-1.6875, 1.5, 0.125)),
            )
            assert [e.particle for e in out.events] == list("pppppw")


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_post_wrap_deferred_axis(
    trace, device, bounded_crossings, start
):
    """A later arrival cannot change a resident's grouped choice of axis."""
    u = math.ulp(1.0)
    for x in (0.0, 2.0**52):
        if x:
            boxes = {
                "d": ((x + 2, 0, -1), (x + 4, 1, 0)),
                "a": ((x + 2, 0, 0), (x + 4, 1, 1)),
                "b": ((x + 2, 1, 0), (x + 4, 2, 1)),
                "f": ((x + 4, 1, 0), (x + 6, 2, 1)),
            }
            p = tracer("p", "d", (x + 3, 0.25, -0.125))
            r = tracer("r", "b", (x + 3, 1.5, 0.5))
            rules = {("b", 1, 1): "periodic", ("b", 2, 1): "deposit"}
        else:
            boxes = {
                "d": ((0, 0, -1), (1, 1, 0)),
                "a": ((0, 0, 0), (1, 1, 1)),
                "b": ((-2, 0, 0), (-1, 1, 1)),
                "f": ((-1, 0, 0), (0, 1, 1)),
                "g": ((-2, 1, 0), (-1, 2, 1)),
            }
            p = tracer("p", "d", (0.5, 0.5, -0.125))
            r = tracer("r", "b", (-1.375, 0.625 + 4 * u, 0.5))
            rules = {("a", 0, 1): "periodic"}
        slip = get_particle_settling_velocity_via_system_state(
            p.radius, p.density, 288.15, 101325.0
        )
        wind = {k: (0, 0, slip) for k in boxes}
        wind.update(
            d=(0, 0, 1 + slip),
            a=(0, 1.25, slip) if x else (1, 0, slip),
            b=(1.6, 0, 1 + slip) if x else (1, 1, slip),
        )
        cluster = _motion_cluster(trace, boxes)
        for rows in ((r,), (p, r)):
            bounded_crossings.clear()
            out = advance_motion(
                cluster,
                MotionState(start, rows),
                device=device,
                duration=0.75,
                capacity=1,
                air_velocity=wind,
                boundaries=rules,
            )
            # At epoch zero the 0.5 s outlet and 0.625 s x arrival
            # are separate batches. At a coarse epoch x has priority.
            expected = (2, None) if x and start == 0 else (0, "f")
            assert [
                (e.axis, e.destination) for e in out.events if e.particle == "r"
            ] == [expected]


@pytest.mark.parametrize("start", [0.0, 1.5, 2.0**47, 2.0**48])
def test_periodic_post_wrap_pending_slide(
    trace, device, bounded_crossings, start
):
    """An eligible x release rounded onto the cut needs a slot at that cut."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "m": ((1, 0, 0), (2, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "x": ((0, -1, 0), (1, 0, 1)),
        "d": ((5, 0, 0), (7, 0.5, 1)),
        "e": ((6, 0.5, 0), (7, 1, 1)),
    }
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    a = tracer("a", "a", (0.5 - 4 * u, 0.5 + 2 * u, 0.5))
    x = tracer("x", "x", (0.5, -0.5 + 2 * u, 0.5))
    r = tracer("r", "m", (1.5, 0.5, 0.5 - 4 * u))
    s = tracer("s", "d", (5.875, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        a.radius, a.density, 288.15, 101325.0
    )
    state = MotionState(start, (a, x, r, s), retained=(("s", 1, 1),))
    opts = dict(
        device=device,
        duration=0.5,
        boundaries={("b", 1, 1): "periodic", ("m", 2, 1): "deposit"},
        air_velocity={
            "a": (1, 1, slip),
            "x": (0, 1, slip),
            "b": (0, 0, slip),
            "m": (0, 0, 1 + slip),
            "d": (1, 1, slip),
            "e": (0, 0, slip),
        },
    )
    for cap in (1, 2):
        bounded_crossings.clear()
        if cap == 1 and start > 1.5:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=cap, **opts)
            continue
        out = advance_motion(cluster, state, capacity=cap, **opts)
        assert {e.particle: e.destination for e in out.events} == {
            "s": "e",
            "a": "m" if start > 1.5 else "b",
            "x": "a",
        }
        assert next(row for row in out.particles if row.id == "r").cell == "m"


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_post_wrap_pending_entry(
    trace, device, bounded_crossings, start
):
    """An excluded exit cannot free a slot for a partner rounded onto the cut."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((-1, 0, 0), (2, 1, 1)),
            "b": ((2, 0, 0), (3, 1, 1)),
            "d": ((2, 0, -1), (3, 1, 0)),
        },
    )
    u = math.ulp(1.0)
    p = tracer("p", "a", (-24 * u, 0.5, 0.5))
    q = tracer("q", "d", (2.125, 0.5, -1))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    # p's two-second flight allows 32 spacings. q starts a new
    # flight in b after one second and its exit misses the 16 allowed.
    opts = dict(
        device=device,
        duration=2.0,
        air_velocity={
            "a": (1, 0, slip),
            "b": (0.125, 0, 1 / (1 + 20 * u) + slip),
            "d": (0, 0, 1 + slip),
        },
        boundaries={
            ("a", 0, -1): "periodic",
            ("b", 0, 1): "periodic",
            ("b", 2, 1): "open",
        },
    )
    state = MotionState(start, (p, q))
    for cap in (1, 2):
        bounded_crossings.clear()
        if cap == 1 and start:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=cap, **opts)
            continue
        out = advance_motion(cluster, state, capacity=cap, **opts)
        assert [row.cell for row in out.particles] == (
            ["b", "b"] if start else ["a", "b"]
        )


def test_inactive_side_opening(trace, device, bounded_crossings):
    """A wind parallel to the side opening leaves an independent batch alone."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((1, 0, 0), (3, 1, 3)),
            "b": ((0, 0, 0), (1, 1, 3)),
            "c": ((1, -1, 0), (3, 0, 3)),
            "d": ((1, -2, 0), (3, -1, 3)),
        },
    )
    p = tracer("p", "a", (2.5, 0.5, 0.5))
    q = tracer("q", "c", (1.5, -0.3125, 0.5))
    r = tracer("r", "d", (1.5, -1.2578125, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for start in (0.0, 2.0**47, 2.0**48):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, (p, q, r)),
            device=device,
            duration=0.5,
            capacity=2,
            air_velocity={
                "a": (1, 0, slip),
                "b": (0, 0, slip),
                "c": (-0.125, 0, slip),
                "d": (0, 0.5, slip),
            },
            boundaries={("a", 0, 1): "periodic"},
        )
        # r is 1/64 s late. Neither p nor q moves in y, so ordinary
        # coarse grouping still admits r alongside the periodic hit.
        expected = (
            replace(r, cell="c", position=(1.5, -1, 0.5))
            if start
            else replace(r, position=(1.5, -1.0078125, 0.5))
        )
        assert out.particles[-1] == expected


def test_disconnected_settling_speed(trace, device, bounded_crossings):
    """Settling in a disconnected cell cannot open a route from b to c."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((1, 0, 0), (3, 3, 1)),
            "b": ((0, 0, 0), (1, 3, 1)),
            "c": ((0, 0, -1), (1, 3, 0)),
            "d": ((0, 0, -2), (1, 3, -1)),
            "j": ((0, 5, 0), (1, 7, 1)),
        },
    )
    p = tracer("p", "a", (2.5, 0.5, 0.5))
    q = tracer("q", "c", (0.5, 0.5, -0.3125))
    r = tracer("r", "d", (0.5, 0.5, -1.2578125))
    peer = tracer("s", "j", (0.5, 5.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.5,
        air_velocity={
            k: (1 if k == "a" else 0, 0, slip + (0.5 if k == "d" else 0))
            for k in "abcdj"
        },
        boundaries={("a", 0, 1): "periodic"},
    )
    for radius, cap in product((p.radius, 2 * p.radius), (1, 2)):
        bounded_crossings.clear()
        state = MotionState(2.0**48, (p, q, r, replace(peer, radius=radius)))
        if cap == 1:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=cap, **opts)
        else:
            out = advance_motion(cluster, state, capacity=cap, **opts)
            assert out.particles[2] == replace(
                r, cell="c", position=(0.5, 0.5, -1)
            )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "seam,side", [("a", False), ("b", False), ("a", True), ("c", True)]
)
def test_periodic_post_wrap_outlet(
    trace, device, bounded_crossings, tmp_path, start, sign, seam, side
):
    """The first empty cell after a wrap cannot free a later slot."""
    # p enters a at +0.125 s and reaches the occupied cell at +0.5 s.
    # Place the seam before or after the empty shared leg. In the side
    # cases there is one more turn into e at the end of the x path.
    xb = -3 if seam == "a" else 1
    xc = 2 if seam == "c" else -2
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((xb, 0, 0), (xb + 1, 1, 1)),
        "c": ((xc, 0, 0), (xc + 1, 1, 1)),
        "s": ((0, 4, 0), (1, 5, 1)),
    }
    if side:
        boxes["e"] = ((xc, 1, 0), (xc + 1, 2, 1))
    cell = "e" if side else "c"
    y = 1.5 if side else 0.5
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * 0.5, 0.5, -0.125))
    s = tracer("s", "s", (sign * 0.5, 4.5, 0.9375))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "d": (0, 0, 1 + slip),
        "a": (sign * (4 if side else 2), 0, slip),
        "b": (sign * 8, 0, slip),
        cell: (sign * 0.25, 0, 1 + slip),
        "s": (0, 0, 1 + slip),
    }
    if side:
        wind["c"] = (sign * 0.25, 4, slip)
    opts = dict(
        device=device,
        air_velocity=wind,
        boundaries={
            (seam, 0, sign): "periodic",
            (cell, 2, 1): "deposit",
            ("s", 2, 1): "open",
        },
    )
    for release, cap in product((0.375, 0.5625, 0.875), (1, 2)):
        r = replace(
            tracer("r", cell, (sign * (xc + 0.5), y, 1 - release)),
            count=11,
            charge=3,
            masses=(5e-15, 9e-15),
        )
        state = MotionState(start, (p, r, s))
        path = tmp_path / "empty-leg.json"
        bounded_crossings.clear()
        advance_motion(
            cluster, state, duration=0.25, capacity=cap, **opts
        ).save(path)
        for initial in (state, MotionState.load(path)):
            bounded_crossings.clear()
            dt = 0.75 - (initial.time - start)
            if cap == 1 and release > 0.5:
                saved = repr(initial)
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster, initial, duration=dt, capacity=cap, **opts
                    )
                assert repr(initial) == saved
                continue
            out = advance_motion(
                cluster, initial, duration=dt, capacity=cap, **opts
            )
            assert out.time == start + 0.75
            route = [e for e in out.events if e.particle == "p"]
            assert [e.destination for e in route] == list(
                "abce" if side else "abc"
            )
            assert [e.source for e in route if e.kind == "periodic"] == (
                [seam] if seam != "c" else []
            )
            pos = (
                (sign * (xc + 0.09375), 1, 0.25)
                if side
                else (sign * (xc + 0.0625), 0.5, 0.25)
            )
            assert out.particles[0] == replace(p, cell=cell, position=pos)
            exits = [e.record for e in out.events if e.particle == "r"]
            if release > 0.75:
                assert not exits
                assert out.particles[1:] == (
                    replace(r, position=(sign * (xc + 0.6875), y, 0.875)),
                )
            else:
                assert exits == [
                    replace(
                        r, position=(sign * (xc + 0.5 + release * 0.25), y, 1)
                    )
                ]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("kind", ["open", "deposit"])
def test_periodic_receiver_chain_turn_outlet(
    trace, device, bounded_crossings, start, kind
):
    """Track a resident ahead of a side transfer before the path turns."""
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "c": ((0, 2, 0), (1, 3, 1)),
    }
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "d", (0.25, 0.5, -0.125))
    q = tracer("q", "b", (0.5, 1.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.75,
        boundaries={("a", 0, 1): "periodic", ("c", 2, 1): kind},
        air_velocity={
            "d": (0, 0, 1 + slip),
            "a": (0.5, 1, slip),
            "b": (0, 1, slip),
            "c": (0.25, 0, 1 + slip),
        },
    )
    for release, cap in product((0.375, 0.5625, 0.875), (1, 2)):
        bounded_crossings.clear()
        r = replace(
            tracer("r", "c", (0.5, 2.5, 1 - release)),
            count=11,
            charge=3,
            masses=(5e-15, 9e-15),
        )
        state = MotionState(start, (p, q, r))
        if cap == 1 and release > 0.5:
            saved = repr(state)
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=cap, **opts)
            assert repr(state) == saved
            continue
        out = advance_motion(cluster, state, capacity=cap, **opts)
        assert out.time == start + 0.75
        assert [row.cell for row in out.particles[:2]] == ["b", "c"]
        hits = [e for e in out.events if e.particle == "r"]
        if release > 0.75:
            assert not hits
            assert out.particles[2:] == (
                replace(r, position=(0.6875, 2.5, 0.875)),
            )
        else:
            assert len(hits) == 1
            assert hits[0].kind == kind
            assert hits[0].record.position == (0.5 + 0.25 * release, 2.5, 1.0)


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_turn_competitor_cycle(
    trace, device, bounded_crossings, start, sign
):
    """Reconsider g to a after resolving the a, b, m, n cycle."""
    boxes = {
        k: ((x, y, z), (x + 1, y + 1, z + 1))
        for k, x, y, z in (
            ("a", 0, 0, 0),
            ("b", 1, 0, 0),
            ("c", 2, 0, 0),
            ("f", 0, 1, 0),
            ("g", 0, -1, 0),
            ("h", 0, -2, 0),
            ("m", 1, 0, -1),
            ("n", 0, 0, -1),
        )
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    p = tracer("p", "a", (sign * (0.5 - 8 * u), 0.5 - 4 * u, 0.5))
    r1 = tracer("r1", "b", (sign * (1.5 - 6 * u), 0.5, 0.75))
    r2 = tracer("r2", "b", (sign * 1.25, 0.5, 0.5 + 6 * u))
    r3 = tracer("r3", "m", (sign * (1.5 + 6 * u), 0.5, -0.5))
    q = tracer("q", "c", (sign * 2.5, 0.5, 0.5 + 4 * u))
    w = tracer("w", "g", (sign * 0.5, -0.5 - 10 * u, 0.5 - 9 * u))
    v = tracer("v", "h", (sign * 0.5, -1.5 - 11 * u, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for offset, vx in product((6, 32), (0, sign)):
        bounded_crossings.clear()
        r4 = tracer("r4", "n", (sign * 0.5, 0.5, -0.5 - offset * u))
        state = MotionState(start, (p, r1, r2, r3, r4, q, w, v))
        out = advance_motion(
            cluster,
            state,
            duration=0.5,
            device=device,
            capacity={k: 2 if k in "abmn" else 1 for k in boxes},
            boundaries={
                ("a", 0, -sign): "periodic",
                ("c", 0, sign): "periodic",
                ("h", 1, -1): "periodic",
                ("f", 1, 1): "periodic",
                ("c", 2, 1): "open",
                ("g", 2, 1): "deposit",
            },
            air_velocity={
                "a": (vx, 1, slip),
                "b": (sign, 0, -1 + slip),
                "c": (sign * 0.1, 0, 1 + slip),
                "f": (0, 0, slip),
                "g": (0, 1, 1 + slip),
                "h": (0, 1, slip),
                "m": (-sign, 0, slip),
                "n": (0, 0, 1 + slip),
            },
        )
        assert {row.id: row.cell for row in out.particles} == {
            "p": "f",
            "r1": "c",
            "r2": "m",
            "r3": "n",
            "r4": "a" if offset == 6 else "n",
            "w": "a",
            "v": "g",
        }


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("wrapped", [False, True])
def test_periodic_receiver_outlet(
    trace, device, bounded_crossings, tmp_path, start, sign, wrapped
):
    """A turn at +0.125 s must not free a slot due after +0.875 s."""
    x = -2 if wrapped else 1
    boxes = {
        "d": ((0, 0, -1), (1, 1, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((x, 0, 0), (x + 1, 1, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "d", (sign * 0.25, 0.5, -0.125))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        boundaries={
            ("a" if wrapped else "b", 0, sign): "periodic",
            ("b", 2, 1): "deposit",
        },
        air_velocity={
            "d": (0, 0, 1 + slip),
            "a": (sign, 0, slip),
            "b": (sign * 0.125, 0, 1 + slip),
        },
    )
    for exit_at in (0.375, 0.90625, 0.96875):
        r = replace(
            tracer("r", "b", (sign * (x + 0.5), 0.5, 1 - exit_at)),
            count=11,
            charge=2,
            masses=(4e-15, 3e-15),
        )
        state = MotionState(start, (p, r))
        path = tmp_path / "before-turn.json"
        advance_motion(
            cluster, state, duration=0.0625, capacity=1, **opts
        ).save(path)
        for initial, cap in product((state, MotionState.load(path)), (1, 2)):
            bounded_crossings.clear()
            dt = 0.9375 - (initial.time - start)
            if cap == 1 and exit_at > 0.875:
                saved = repr(initial)
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster, initial, duration=dt, capacity=cap, **opts
                    )
                assert repr(initial) == saved
                continue
            out = advance_motion(
                cluster, initial, duration=dt, capacity=cap, **opts
            )
            assert out.time == start + 0.9375
            assert out.particles[0] == replace(
                p, cell="b", position=(sign * (x + 0.0625 * 0.125), 0.5, 0.0625)
            )
            if exit_at > 0.9375:
                assert [e.particle for e in out.events] == ["p", "p"]
                assert out.particles[1:] == (
                    replace(
                        r,
                        position=(
                            sign * (x + 0.5 + 0.9375 * 0.125),
                            0.5,
                            0.96875,
                        ),
                    ),
                )
            else:
                assert len(out.particles) == 1
                (impact,) = [e for e in out.events if e.particle == "r"]
                assert impact.kind == "deposit"
                assert impact.record == replace(
                    r, position=(sign * (x + 0.5 + exit_at * 0.125), 0.5, 1)
                )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_receiver_outlet_restart(
    trace, device, bounded_crossings, tmp_path, start
):
    """A receiver keeps its cutoff after its only possible peer leaves."""
    cluster = _motion_cluster(
        trace, {"a": ((0, 0, 0), (1, 1, 1)), "b": ((1, 0, 0), (2, 1, 1))}
    )
    p = tracer("p", "a", (0.25, 0.25, 0.875))
    r = tracer("r", "b", (1.5, 0.5, 0.375))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        boundaries={
            ("a", 1, 1): "periodic",
            ("a", 2, 1): "open",
            ("b", 2, 1): "deposit",
        },
        air_velocity={"a": (1, 1, 1 + slip), "b": (0, 0, 0.5 + slip)},
    )
    for peer in ((), (p,)):
        state = MotionState(start, peer + (r,))
        path = tmp_path / "after-outlet.json"
        advance_motion(cluster, state, duration=0.125, **opts).save(path)
        for initial in (state, MotionState.load(path)):
            bounded_crossings.clear()
            out = advance_motion(
                cluster,
                initial,
                duration=1.1875 - (initial.time - start),
                **opts,
            )
            assert out.particles == (replace(r, position=(1.5, 0.5, 0.96875)),)
            assert [e.kind for e in out.events] == (["open"] if peer else [])


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "kind", ["open", "deposit", "cross", "retain", "periodic"]
)
def test_periodic_slide_partner(
    trace, device, bounded_crossings, tmp_path, start, sign, kind
):
    """Only a surviving y entry can support a late x release in b."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "g": ((1, 1, 0), (2, 2, 1)),
        "d": ((5, 0, 0), (7, 0.5, 1)),
        "e": ((6, 0.5, 0), (7, 1, 1)),
    }
    u = math.ulp(1.0)
    vx = -sign if kind == "retain" else sign
    p = tracer("p", "a", (sign * 0.5 + vx * 6 * u, 0.5 - 8 * u, 0.5))
    q = tracer("q", "b", (sign * (0.5 - 4 * u), 1.5 + 4 * u, 0.5))
    s = tracer("s", "d", (sign * 5.9375, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (vx, 1, slip),
        "b": (sign, 1, slip),
        "g": (0, 0, slip),
        "d": (sign, 1, slip),
        "e": (0, 0, slip),
    }
    rules = {("b", 1, 1): "periodic"}
    if kind == "cross":
        boxes["f"] = ((1, 0, 0), (2, 1, 1))
        wind["f"] = (0, 0, slip)
    else:
        rules["a", 0, vx] = kind
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    opts = dict(device=device, air_velocity=wind, boundaries=rules)
    state = MotionState(start, (p, q, s), retained=(("s", 1, 1),))
    # Before s leaves the strip, the checkpoint retains the slide.
    # After it leaves, ordinary grouping applies on restart.
    for cut in (0, 0.03125 if start < 2.0**48 else 0.0625, 0.25):
        bounded_crossings.clear()
        initial = state
        if cut:
            path = tmp_path / "strip.json"
            advance_motion(
                cluster, state, duration=cut, capacity=1, **opts
            ).save(path)
            initial = MotionState.load(path)
        exchange = kind == "retain" or cut >= 0.0625
        for cap in (1, 2):
            bounded_crossings.clear()
            if kind == "periodic" and not exchange and cap == 1:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster,
                        initial,
                        duration=0.5 - cut,
                        capacity=cap,
                        **opts,
                    )
                continue
            out = advance_motion(
                cluster, initial, duration=0.5 - cut, capacity=cap, **opts
            )
            assert [e.kind for e in out.events if e.particle == "q"] == [
                "cross" if exchange else "periodic"
            ]
            assert [e.kind for e in out.events if e.particle == "p"] == (
                ["retain", "cross"] if kind == "retain" else [kind]
            )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
def test_periodic_slide_alternative(
    trace, device, bounded_crossings, tmp_path, start, sign, capacity
):
    """A confirmed y release prevents a projected z entry into a."""
    boxes = {
        "up": ((0, -1, -1), (1, 0, 0)),
        "c": ((0, 0, -1), (1, 1, 0)),
        "x": ((0, 1, -1), (1, 2, 0)),
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "y": ((1, 0, 0), (2, 1, 1)),
        "z": ((1, 1, 0), (2, 2, 1)),
        "d": ((5, 0, 0), (7, 0.5, 1)),
        "e": ((6, 0.5, 0), (7, 1, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    p = tracer("p", "up", (sign * 0.5, -0.5 + 2 * u, -0.5))
    a = tracer("a", "a", (sign * (0.5 - 6 * u), 0.5 + 4 * u, 0.5))
    b = replace(
        tracer("b", "b", (sign * (0.5 - 4 * u), 1.25, 0.5)),
        count=7,
        charge=-6,
        masses=(6e-15, 7e-15),
    )
    s = tracer("s", "d", (sign * 5.875, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=capacity,
        boundaries={("b", 1, 1): "periodic", ("a", 2, 1): "periodic"},
        air_velocity={
            "up": (0, 1, slip),
            "c": (0, 1, 1 + slip),
            **{k: (sign, 1, slip) for k in "abd"},
            **{k: (0, 0, slip) for k in "exyz"},
        },
    )
    for peer, near in product((True, False), repeat=2):
        c = tracer(
            "c", "c", (sign * 0.5, 0.5 - 4 * u, -0.5 + 4 * u if near else -0.75)
        )
        state = MotionState(
            start,
            (a, b, c, s) + ((p,) if peer else ()),
            retained=(("s", 1, 1),),
        )
        path = tmp_path / "before-slide.json"
        bounded_crossings.clear()
        advance_motion(cluster, state, duration=0.0625, **opts).save(path)
        for initial in (state, MotionState.load(path)):
            bounded_crossings.clear()
            out = advance_motion(
                cluster, initial, duration=0.5 - (initial.time - start), **opts
            )
            # Only without p can c take z instead of y. Otherwise
            # a has no partner for its x release and must enter b.
            expected = [("s", "e")]
            if near and not peer:
                expected.extend([("a", "y"), ("c", "a")])
            else:
                expected.extend([("b", "z"), ("a", "b")])
            if peer:
                expected.extend([("c", "x"), ("p", "c")])
            assert [(e.particle, e.destination) for e in out.events] == expected
            row = next(row for row in out.particles if row.id == "b")
            assert (row.count, row.masses, row.charge) == (
                b.count,
                b.masses,
                b.charge,
            )
            assert out.time == start + 0.5


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_slide_alternative_cycle(
    trace, device, bounded_crossings, start, sign
):
    """A y exchange must not cancel a release downstream of a lost x hit."""
    boxes = {
        k: ((x, y, 0), (x + 1, y + 1, 1))
        for k, x, y in (
            ("left", -1, 1),
            ("c", 0, 0),
            ("f", 0, 1),
            ("a", 1, 0),
            ("b", 1, 1),
            ("right", 2, 0),
            ("z", 2, 1),
        )
    }
    boxes.update(d=((5, 0, 0), (7, 0.5, 1)), e=((6, 0.5, 0), (7, 1, 1)))
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    c = tracer("c", "c", (sign * (0.5 - 4 * u), 0.5 + 4 * u, 0.5))
    f = tracer("f", "f", (sign * (0.5 + 4 * u), 1.5 + 4 * u, 0.5))
    a = tracer("a", "a", (sign * (1.5 - 4 * u), 0.5 + 4 * u, 0.5))
    b = tracer("b", "b", (sign * (1.5 - 4 * u), 1.5, 0.5))
    s = tracer("s", "d", (sign * 5.9375, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        a.radius, a.density, 288.15, 101325.0
    )
    for pair, cap in product(((), (c, f)), (1, 2)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, pair + (a, b, s), retained=(("s", 1, 1),)),
            duration=0.5,
            capacity=cap,
            device=device,
            boundaries={("f", 1, 1): "periodic", ("b", 1, 1): "periodic"},
            air_velocity={
                **{k: (0, 0, slip) for k in boxes},
                **{k: (sign, 1, slip) for k in "acd"},
                "b": (sign, 0, slip),
                "f": (-sign, 1, slip),
            },
        )
        expected = {"a": "b", "b": "z", "s": "e"}
        if pair:
            expected.update(c="f", f="c")
        assert {row.id: row.cell for row in out.particles} == expected


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_slide_dependency(trace, device, bounded_crossings, start):
    """A dropped transfer cannot authorize the next lateral release."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "f": ((1, 0, 0), (2, 1, 1)),
        "g": ((1, 1, 0), (2, 2, 1)),
        "h": ((2, 1, 0), (3, 2, 1)),
        "d": ((5, 0, 0), (7, 0.5, 1)),
        "e": ((6, 0.5, 0), (7, 1, 1)),
    }
    u = math.ulp(1.0)
    q = tracer("q", "b", (0.5 - 4 * u, 1.5 + 4 * u, 0.5))
    w = tracer("w", "g", (1.5 - 4 * u, 1.5 + 4 * u, 0.5))
    s = tracer("s", "d", (5.9375, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    cluster = _motion_cluster(trace, boxes)
    opts = dict(
        device=device,
        boundaries={("b", 1, 1): "periodic", ("g", 1, 1): "periodic"},
        air_velocity={
            "a": (0, 1, slip),
            "b": (1, 1, slip),
            "f": (0, 1, slip),
            "g": (1, 1, slip),
            "h": (0, 0, slip),
            "d": (1, 1, slip),
            "e": (0, 0, slip),
        },
    )
    out = advance_motion(
        cluster,
        MotionState(start, (q, w, s), retained=(("s", 1, 1),)),
        duration=0.5,
        capacity=2,
        **opts,
    )
    assert [(e.particle, e.destination) for e in out.events] == [
        ("s", "e"),
        ("q", "a"),
        ("w", "f"),
    ]

    # Dropping p's unsupported x transfer exposes its on-time y
    # entry into b. Both downstream x releases now have a partner.
    p = tracer("p", "a", (0.5 - 6 * u, 0.5 + 4 * u, 0.5))
    q = replace(q, position=(0.5 - 4 * u, 1.25, 0.5))
    w = replace(w, position=(1.5 - 6 * u, 1.25, 0.5))
    opts["air_velocity"]["a"] = (1, 1, slip)
    bounded_crossings.clear()
    out = advance_motion(
        cluster,
        MotionState(start, (p, q, w, s), retained=(("s", 1, 1),)),
        duration=0.5,
        capacity=1,
        **opts,
    )
    assert [(e.particle, e.destination) for e in out.events] == [
        ("s", "e"),
        ("q", "g"),
        ("w", "h"),
        ("p", "b"),
    ]


@pytest.mark.parametrize("kind", ["open", "deposit", "cross"])
@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48, 2.0**50])
@pytest.mark.parametrize("sign", [-1, 1])
def test_slide_outlet_priority(
    trace, device, bounded_crossings, kind, start, sign
):
    """Only an exchange keeps its local allowance during slide tracking."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0), (1, 2, 1)),
        "d": ((5, 0, 0), (7, 0.5, 1)),
        "e": ((6, 0.5, 0), (7, 1, 1)),
    }
    u = math.ulp(1.0)
    p = tracer("p", "a", (sign * 0.5, 0.5 - 8 * u, 0.5))
    s = tracer("s", "d", (sign * 5.9375, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": (0, 1, slip),
        "b": (sign, 1, slip),
        "d": (sign, 1, slip),
        "e": (0, 0, slip),
    }
    rules = {("b", 1, 1): "periodic"}
    if kind == "cross":
        boxes["g"] = ((1, 1, 0), (2, 2, 1))
        wind["g"] = (0, 0, slip)
    else:
        rules["b", 0, sign] = kind
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    for delay, sliding in product((-2, 0, 4), (False, True)):
        bounded_crossings.clear()
        q = tracer("q", "b", (sign * (0.5 - delay * u), 1.5 + 4 * u, 0.5))
        state = MotionState(
            start,
            (p, q, s) if sliding else (p, q),
            retained=(("s", 1, 1),) if sliding else (),
        )
        out = advance_motion(
            cluster,
            state,
            duration=0.5,
            capacity=1,
            device=device,
            air_velocity=wind,
            boundaries=rules,
        )
        expected = {"p": "b"}
        if sliding:
            expected["s"] = "e"
        if kind == "cross":
            expected["q"] = "g"
        elif sliding and delay > 0:
            expected["q"] = "a"
        assert {row.id: row.cell for row in out.particles} == expected
        assert [e.kind for e in out.events if e.particle == "q"] == [
            "periodic" if expected.get("q") == "a" else kind
        ]

    # A partial opening away from q's impact cannot turn an outlet
    # into a transfer. A full opening needs a partner in this batch.
    if kind != "cross":
        boxes["g"] = ((1, 1, 0), (2, 1.25, 1))
        wind["g"] = (0, 0, slip)
        cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    late = replace(p, position=(sign * 0.5, 0.125, 0.5))
    q = replace(
        tracer("q", "b", (sign * (0.5 - 4 * u), 1.5 + 4 * u, 0.5)),
        count=7,
        charge=2,
        masses=(2e-15, 9e-15),
    )
    for peer in ((), (late,), (p,)):
        bounded_crossings.clear()
        state = MotionState(start, peer + (q, s), retained=(("s", 1, 1),))
        out = advance_motion(
            cluster,
            state,
            duration=0.5,
            capacity=2,
            device=device,
            air_velocity=wind,
            boundaries=rules,
        )
        exchange = peer == (p,) and kind == "cross"
        assert [e.kind for e in out.events if e.particle == "q"] == [
            "cross" if exchange else "periodic"
        ]
        row = next(row for row in out.particles if row.id == "q")
        assert row == replace(
            q,
            cell="g" if exchange else "a",
            position=(sign, 2, 0.5)
            if exchange
            else (sign * (1 - 8 * u), 4 * u, 0.5),
        )
        assert out.time == start + 0.5

    if kind == "cross" and not start and np.finfo(np.longdouble).nmant >= 60:
        # The late x hit is appended after the on-time y wrap. It must
        # still check the occupied slot first, just as on a regular step.
        wx = np.longdouble(1.5) - 10 * u + 2.0**-56
        w = tracer("w", "g", (sign * wx, 1.5, 0.5))
        rules["g", 0, sign] = "periodic"
        wind["g"] = (sign, 0, slip)
        for cap, slide in product((1, 2), (False, True)):
            bounded_crossings.clear()
            state = MotionState(
                start,
                (q, w, s) if slide else (q, w),
                retained=(("s", 1, 1),) if slide else (),
            )
            out = advance_motion(
                cluster,
                state,
                duration=0.5,
                capacity=cap,
                device=device,
                air_velocity=wind,
                boundaries=rules,
            )
            assert [(r.id, r.cell) for r in out.particles if r.id != "s"] == [
                ("q", "a"),
                ("w", "g"),
            ]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("resident", ["wide", "open", "transverse"])
def test_periodic_slide_resident(
    trace, device, bounded_crossings, sign, resident
):
    """An excluded departure keeps its slot after a saved slide."""
    u = math.ulp(1.0)
    b = 2 if resident == "open" else 1
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((b, 0, 0), (b + 1, 1, 1)),
        "d": ((0, 5, 0), (0.5, 7, 1)),
        "e": ((0.5, 6, 0), (1, 7, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    axis = int(resident == "transverse")
    point = [0.5, 0.5, 0.5]
    point[axis] -= 4 * u
    rules = {("b", 0, sign): "periodic"}
    if resident == "wide":
        if np.finfo(np.longdouble).nmant < 61:
            pytest.skip("the stored gap needs a wider significand")
        point[0] = np.longdouble(0.5 - 2 * u) - 2.0**-61
        rules["a", 0, -sign] = "periodic"
    else:
        rules["a", axis, 1 if axis else sign] = "open"
    point[0] *= sign
    p = tracer("p", "a", tuple(point))
    q = tracer("q", "b", (sign * (b + 0.5 - 8 * u), 0.5, 0.5))
    s = tracer("s", "d", (sign * 0.5, 5.9375, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for capacity in (1, 2):
        out = advance_motion(
            cluster,
            MotionState(0.0, (p, q, s), retained=(("s", 0, sign),)),
            duration=0.5,
            device=device,
            capacity=capacity,
            boundaries=rules,
            air_velocity={
                "a": (0, 1, slip) if axis else (sign, 0, slip),
                "b": (sign, 0, slip),
                "d": (sign, 1, slip),
                "e": (0, 0, slip),
            },
        )
        assert [row.cell for row in out.particles] == ["a", "b", "e"]
        assert [(e.particle, e.kind, e.time) for e in out.events] == [
            ("s", "cross", 0.0625)
        ]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_exposed_axis(trace, device, bounded_crossings, start, sign):
    """A deferred x transfer exposes y, whose destination is still full."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "f": ((0, 1, 0), (1, 2, 1)),
        "g": ((0, 2, 0), (1, 3, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    gaps = [(8 * u, 12 * u, delay) for delay in (0.0, 24 * u, 0.125)]
    if np.finfo(np.longdouble).nmant >= 61:
        gaps.append((np.longdouble(2) ** -61, 2 * u, 4 * u))
    for x_gap, z_gap, delay in gaps:
        bounded_crossings.clear()
        p = tracer("p", "a", (sign * (0.5 - x_gap), 0.5, 0.5))
        q = tracer("q", "b", (sign, 0.5, 0.5 + z_gap))
        w = tracer("w", "f", (sign * 0.5, 1.5 - delay, 0.5))
        slip = get_particle_settling_velocity_via_system_state(
            p.radius, p.density, 288.15, 101325.0
        )
        opts = dict(
            device=device,
            capacity=1,
            air_velocity={
                "a": (sign, 1, slip),
                "b": (sign * 0.1, 0, 1 + slip),
                "f": (0, 1, slip),
                "g": (0, 0, slip),
            },
            boundaries={
                ("a", 0, -sign): "periodic",
                ("b", 0, sign): "periodic",
                ("b", 2, 1): "open",
                ("g", 1, 1): "periodic",
            },
        )
        state = MotionState(start, (p, q, w))
        for dt in (1.0, np.longdouble(1.0)):
            if delay:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(cluster, state, duration=dt, **opts)
                assert state == MotionState(start, (p, q, w))
            else:
                out = advance_motion(cluster, state, duration=dt, **opts)
                assert [row.cell for row in out.particles] == ["f", "g"]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("capacity", [1, 2])
def test_periodic_opposite_entry(
    trace, device, bounded_crossings, start, sign, capacity
):
    """An opposing entrant is still 0.03125 m short when p wraps."""
    for y in (2.0, 3.0):
        bounded_crossings.clear()
        boxes = {"a": (y, y + 2), "b": (0, 1), "c": (1, 2)}
        cluster = _motion_cluster(
            trace,
            {
                key: (
                    (0, min(sign * lo, sign * hi), 0),
                    (1, max(sign * lo, sign * hi), 3),
                )
                for key, (lo, hi) in boxes.items()
            },
        )
        p = tracer("p", "a", (0.5, sign * (y + 0.5), 2.95))
        q = tracer("q", "c", (0.5, sign * 1.78125, 0.5))
        slip = get_particle_settling_velocity_via_system_state(
            p.radius, p.density, 288.15, 101325.0
        )
        for dt in (1.5, np.longdouble(1.5)):
            out = advance_motion(
                cluster,
                MotionState(start, (p, q)),
                duration=dt,
                capacity=capacity,
                device=device,
                boundaries={("a", 1, sign): "periodic", ("b", 2, 1): "open"},
                air_velocity={
                    "a": (0, sign, slip),
                    "b": (0, 0, 1 + slip),
                    "c": (0, -sign * 0.5, slip),
                },
            )
            assert [
                (e.particle, e.kind, e.time - start) for e in out.events
            ] == [("p", "periodic", 1.5)]
            assert out.particles == (
                replace(p, cell="b", position=(0.5, 0, 2.95)),
                replace(q, position=(0.5, sign * 1.03125, 0.5)),
            )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("capacity", [1, 2])
def test_periodic_receiver_gap(
    trace, device, bounded_crossings, start, capacity
):
    """A wrap protects the receiving slot even across empty space."""
    for y in (1.0, 2.0):
        cluster = _motion_cluster(
            trace,
            {
                "a": ((0, y, 0), (1, y + 2, 3)),
                "b": ((0, 0, 0), (1, 1, 3)),
                "c": ((-2, 0, 0), (0, 1, 3)),
            },
        )
        p = tracer("p", "a", (0.5, y + 0.5, 2.95))
        q = tracer("q", "c", (-1.5625, 0.5, 0.5))
        slip = get_particle_settling_velocity_via_system_state(
            p.radius, p.density, 288.15, 101325.0
        )
        out = advance_motion(
            cluster,
            MotionState(start, (p, q)),
            duration=1.5,
            capacity=capacity,
            device=device,
            boundaries={("a", 1, 1): "periodic", ("b", 2, 1): "open"},
            air_velocity={
                "a": (0, 1, slip),
                "b": (0, 0, 1 + slip),
                "c": (1, 0, slip),
            },
        )
        assert [(e.particle, e.kind) for e in out.events] == [("p", "periodic")]
        assert out.particles == (
            replace(p, cell="b", position=(0.5, 0.0, 2.95)),
            replace(q, position=(-0.0625, 0.5, 0.5)),
        )


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("dt", [0.1, 0.5])
def test_periodic_slide_cut(trace, device, bounded_crossings, sign, dt):
    """An earlier slide cannot clip an ordinary exchange at the cut."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "d": ((0, 5, 0), (0.5, 7, 1)),
        "e": ((0.5, 6, 0), (1, 7, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    a, b = (0.9, 1.9) if dt == 0.1 else (0.5, 1.5 - 8 * math.ulp(1.0))
    p = tracer("p", "a", (sign * a, 0.5, 0.5))
    q = replace(
        p, id="q", cell="b", position=(sign * b, 0.5, 0.5), count=7, charge=2
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={
            "a": (sign, 0, slip),
            "b": (sign, 0, slip),
            "d": (sign, 1, slip),
            "e": (0, 0, slip),
        },
        boundaries={("a", 0, -sign): "periodic", ("b", 0, sign): "periodic"},
    )
    for y in (None, 5.4375, 5.9375):
        bounded_crossings.clear()
        state = MotionState(0.0, (p, q))
        if y is not None:
            s = replace(p, id="s", cell="d", position=(sign * 0.5, y, 0.5))
            state = MotionState(0.0, (p, q, s), retained=(("s", 0, sign),))
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, duration=np.longdouble(dt), **opts)
        for duration in (dt + 0.03125, dt):
            out = advance_motion(cluster, state, duration=duration, **opts)
            assert [row.cell for row in out.particles[:2]] == ["b", "a"]
            assert [e.kind for e in out.events if e.particle != "s"] == [
                "cross",
                "periodic",
            ]
            if y == 5.9375:
                assert (
                    out.events[0].time == 0.0625
                    and out.particles[2].cell == "e"
                )
        if dt == 0.5:
            u = math.ulp(1.0)
            for lag in (16, 17):
                bounded_crossings.clear()
                pair = (
                    replace(p, position=(sign * (0.5 - 8 * u), 0.5, 0.5)),
                    replace(q, position=(sign * (1.5 - lag * u), 0.5, 0.5)),
                )
                late = replace(state, particles=pair + state.particles[2:])
                expected = ["b", "a"] if lag == 16 else ["a", "b"]
                out = advance_motion(cluster, late, duration=dt, **opts)
                assert [row.cell for row in out.particles[:2]] == expected
                # The +8u entry rounds onto the coarse cutoff and
                # needs a slot there. Only +16u can supply it.
                bounded_crossings.clear()
                coarse = replace(late, time=2.0**50)
                if lag == 17:
                    with pytest.raises(ValueError, match="capacity"):
                        advance_motion(cluster, coarse, duration=dt, **opts)
                else:
                    out = advance_motion(cluster, coarse, duration=dt, **opts)
                    assert [row.cell for row in out.particles[:2]] == expected


@pytest.mark.parametrize("start", [-(2.0**48), -(2.0**47), 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_rounded_ring(trace, device, bounded_crossings, start, sign):
    """Two positions rounded onto faces still have distinct flight times."""
    lo = 2.0**50
    boxes = {
        k: ((lo + j, 0, 0), (lo + j + 1, 1, 1)) for j, k in enumerate("ab")
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "a", (sign * (lo + 0.5), 0.5, 0.5))
    q = replace(p, id="q", cell="b", position=(sign * (lo + 1.5), 0.5, 0.5))
    state = MotionState(start, (p, q))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for speed in (63 / 64, 125 / 128, 15 / 16):
        bounded_crossings.clear()
        opts = dict(
            device=device,
            capacity=1,
            air_velocity={
                "a": (sign * 63 / 64, 0, slip),
                "b": (sign * speed, 0, slip),
            },
            boundaries={
                ("a", 0, -sign): "periodic",
                ("b", 0, sign): "periodic",
            },
        )
        strict = advance_motion(
            cluster, state, duration=np.longdouble(0.5), **opts
        )
        assert not strict.events
        for dt in (1.0, 0.5):
            if speed == 63 / 64:
                out = advance_motion(cluster, state, duration=dt, **opts)
                assert [row.cell for row in out.particles] == ["b", "a"]
            else:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(cluster, state, duration=dt, **opts)
                assert state == MotionState(start, (p, q))


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("route", ["turn", "direct", "receiving"])
def test_periodic_second_approach(
    trace, device, bounded_crossings, tmp_path, start, capacity, route
):
    """A new y approach changes timing even when z was already checked."""
    boxes = {
        k: ((0, y, z), (1, y + 1, z + 1))
        for k, y, z in (
            ("d", 0, 0),
            ("c", 1, 0),
            ("a", 0, 1),
            ("b", 1, 1),
            ("m", 1, -1),
            ("e", 10, 0),
        )
    }
    if route == "receiving":
        boxes["l"] = ((0, 0, -1), (1, 1, 0))
    cluster = _motion_cluster(trace, boxes)
    u = math.ulp(1.0)
    p = tracer("p", "d", (0.5, 0.5, 0.25))
    m = replace(p, id="m", cell="m", position=(0.5, 1.5, -0.0625))
    r = replace(p, id="r", cell="e", position=(0.5 - 6 * u, 10.5, 0.5))
    # The direct x seam is four seconds away. The receiving flight
    # starts at +1/16 s and has 15/16 s to cover the same y distance.
    vx = 0.125 if route == "direct" else 0
    vy = 8 / 15 if route == "receiving" else 0.5
    z = 0.234375 if route == "receiving" else 0.5
    if route == "receiving":
        p = replace(p, cell="l", position=(0.5, 0.5, -0.03125))
    state = MotionState(start, (p, m, r))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in boxes}
    wind.update(
        d=(vx, vy * (1 - 18 * u), slip + 0.25),
        c=(0, 0, slip + 0.25),
        m=(0, 0, slip + 0.5),
        e=(0.5, 0, slip),
    )
    opts = dict(
        capacity=capacity,
        device=device,
        air_velocity=wind,
        boundaries={
            ("a", 0, 1): "periodic",
            ("b", 0, 1): "periodic",
            ("e", 0, 1): "open",
        },
    )
    if route != "turn":
        opts["boundaries"]["d", 0, 1] = "periodic"
    if route == "receiving":
        wind["l"] = (0, 0, slip + 0.5)
    path = tmp_path / "second.json"
    advance_motion(cluster, state, duration=0.25, **opts).save(path)
    for initial, dt in ((MotionState.load(path), 0.75), (state, 1.0)):
        bounded_crossings.clear()
        out = advance_motion(cluster, initial, duration=dt, **opts)
        assert out.time == start + 1
        assert out.particles == (
            replace(m, cell="c", position=(0.5, 1.5, 0.21875)),
            replace(p, cell="d", position=(0.5 + vx, 1 - 9 * u, z)),
        )
        expected = [("m", "cross"), ("r", "open")]
        # The wider batch at 2**48 groups both hits even at the cut.
        # Its lower x axis then commits before the z transfer.
        if start == 2.0**48:
            expected.reverse()
        if route == "receiving":
            # At large epochs the two z hits commit together in ID order.
            index = expected.index(("m", "cross")) + int(start != 0)
            expected.insert(index, ("p", "cross"))
        assert [(e.particle, e.kind) for e in out.events] == expected


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("x", [0.45, 0.5, 0.25])
def test_periodic_ring_slide(trace, device, bounded_crossings, sign, x):
    """An unrelated slide keeps ordinary slot ties and exact impacts."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "d": ((0, 5, 0), (0.5, 7, 1)),
        "e": ((0.5, 6, 0), (1, 7, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    s = tracer("s", "d", (sign * x, 5.75 if x == 0.5 else 5.5, 0.5))
    retained = (("s", 0, sign),) if x == 0.5 else ()
    slip = get_particle_settling_velocity_via_system_state(
        s.radius, s.density, 288.15, 101325.0
    )
    wind = {k: (sign, 0, slip) for k in "ab"}
    wind.update({"d": (sign, 1, slip), "e": (0, 0, slip)})
    opts = dict(
        device=device,
        air_velocity=wind,
        capacity=1,
        boundaries={("b", 0, sign): "periodic", ("a", 0, -sign): "periodic"},
    )
    for a, b in ((0.9, 1.9), (0.5, 1.5 + 16 * math.ulp(1.0))):
        bounded_crossings.clear()
        p = replace(s, id="p", cell="a", position=(sign * a, 0.5, 0.5))
        q = replace(s, id="q", cell="b", position=(sign * b, 0.5, 0.5))
        state = MotionState(0.0, (p, q, s), retained=retained)
        out = advance_motion(cluster, state, duration=1.0, **opts)
        assert out.particles == (
            replace(p, cell="b", position=(sign * (1 + a), 0.5, 0.5)),
            replace(q, cell="a", position=(sign * (b - 1), 0.5, 0.5)),
            replace(s, cell="e", position=(sign * 0.5, 6, 0.5)),
        )
        assert [
            e.time
            for e in out.events
            if e.particle == "s" and e.kind == "cross"
        ] == [0.25 if retained else 0.5]
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, duration=np.longdouble(1), **opts)


@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_ring_checkpoint(
    trace, device, bounded_crossings, tmp_path, sign
):
    """An exact cut can shorten the allowance for two slow near ties."""
    boxes = {"a": ((0, 0, 0), (1, 1, 1)), "b": ((1, 0, 0), (2, 1, 1))}
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    gap = 4 * math.ulp(1.0)
    p = tracer("p", "a", (sign * 0.5, 0.5, 0.5))
    q = replace(p, id="q", cell="b", position=(sign * (1.5 + gap), 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity=(sign * 2.0**-10, 0, slip),
        boundaries={("b", 0, sign): "periodic"},
    )
    state = MotionState(0.0, (p, q))
    out = advance_motion(cluster, state, duration=600.0, **opts)
    assert [row.cell for row in out.particles] == ["b", "a"]
    cut = advance_motion(cluster, state, duration=500.0, **opts)
    path = tmp_path / "slow.json"
    cut.save(path)
    saved = MotionState.load(path)
    assert saved.particles == (
        replace(p, position=(sign * (0.5 + 500 / 1024), 0.5, 0.5)),
        replace(q, position=(sign * (1.5 + gap + 500 / 1024), 0.5, 0.5)),
    )
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, saved, duration=100.0, **opts)


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("capacity", [1, 2])
def test_periodic_new_turn(
    trace, device, bounded_crossings, tmp_path, start, capacity
):
    """A transfer activates the receiving approach before the next cut."""
    boxes = {k: ((1, -j, 0), (2, 1 - j, 1)) for j, k in enumerate("acd")}
    boxes["b"] = ((0, 0, 0), (1, 1, 1))
    boxes["e"] = ((1, -1, -1), (2, 0, 0))
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "a", (1.5, 0.5, 0.5))
    q = replace(p, id="q", cell="e", position=(1.5, -0.5, -0.03125))
    r = replace(
        p, id="r", cell="d", position=(1.5, -1.50390625, 0.5), count=7, charge=2
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        capacity=capacity,
        device=device,
        boundaries={("a", 0, 1): "periodic"},
        air_velocity={
            "a": (0.25, 0, slip),
            "b": (0, 0, slip),
            "c": (0, 0.125, slip),
            "d": (0, 0.25, slip),
            "e": (0, 0, 0.5 + slip),
        },
    )
    state = MotionState(start, (p, q, r))
    path = tmp_path / "turn.json"
    advance_motion(cluster, state, duration=0.125, **opts).save(path)
    for initial, dt in ((state, 2.0), (MotionState.load(path), 1.875)):
        bounded_crossings.clear()
        out = advance_motion(cluster, initial, duration=dt, **opts)
        assert out.time == start + 2
        assert out.particles == (
            replace(p, cell="b", position=(0, 0.5, 0.5)),
            replace(q, cell="c", position=(1.5, -0.2578125, 0)),
            replace(r, position=(1.5, -1.00390625, 0.5)),
        )
        assert [(e.particle, e.kind) for e in out.events] == [
            ("q", "cross"),
            ("p", "periodic"),
        ]


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("kind", ["open", "deposit", "cross", "retain"])
@pytest.mark.parametrize("axis", [0, 1])
def test_periodic_peer_corner(
    trace, device, bounded_crossings, start, sign, kind, axis
):
    """Only a continuing peer can keep a later hit on the next axis."""
    u = math.ulp(1.0)
    dt = 1.0 if start == 2.0**47 else 2.0
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 0.1)),
        "d": ((0, 0, 10), (3, 3 * dt, 11)),
    }
    p = tracer("p", "a", (sign * 0.5, 0, 0.25))
    q = tracer(
        "q", "d", (sign * (3 - dt - 2 * u * dt), 2 * dt - 4 * u * dt, 10.5)
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    if axis:
        # The peer has not yet committed y when p first reaches x.
        # Its z hit beyond the cut is reachable only after a retain.
        boxes["d"] = ((10, 0, 0), (11, 2 * dt, 2 * dt))
        q = tracer(
            "q", "d", (sign * 10.5, dt * (1.5 - 10 * u), dt * (1 - 4 * u))
        )
    wind = {
        "a": (
            sign * 0.5 / (dt * (0.5 + 8 * u)),
            (1 - 12 * u) / dt,
            slip + 0.75 * (1 - 18 * u) / dt,
        ),
        "b": (sign, 0, slip),
    }
    walls = {("b", 0, sign): "periodic", ("a", 2, 1): "deposit"}
    if kind == "cross":
        boxes["e"] = ((3, 0, 10), (4, 3 * dt, 11))
        if axis:
            boxes["e"] = ((10, 2 * dt, 0), (11, 3 * dt, 2 * dt))
        wind["e"] = (0, 0, slip)
    else:
        walls["d", axis, 1 if axis else sign] = kind
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    for extra in (0, 1):
        bounded_crossings.clear()
        wind["d"] = (0, 1, slip + extra) if axis else (sign, extra, slip)
        out = advance_motion(
            cluster,
            MotionState(start, (p, q)),
            duration=dt,
            capacity=1,
            device=device,
            air_velocity=wind,
            boundaries=walls,
        )
        continuing = kind == "retain" and extra == 1
        assert [e.kind for e in out.events if e.particle == "q"] == (
            [kind, "retain"] if continuing else [kind]
        )
        assert [e.kind for e in out.events if e.particle == "p"] == (
            ["retain", "retain"]
            if continuing
            else ["retain", "retain", "deposit"]
        )
        assert (any(row.id == "p" for row in out.particles)) == continuing
        assert out.time == start + dt


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_early_wall(trace, device, bounded_crossings, start, sign):
    """A peer at the cut cannot lock in a decision at an earlier wall."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 0.1)),
        "e": ((0, 10, 0), (3, 11, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    dt = 2.0 if start == 2.0**48 else 1.0
    wall = dt / 2 if start else 1 - 16 * u
    p = tracer("p", "a", (sign * 0.5, 0, 0.25))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    cases = [
        (wall, delta) for delta in (None, 2 * u if not start else 1 / 32, 0)
    ]
    if start:
        # The two x contacts commit together. No later axis remains
        # on the exiting peer to set another window.
        cases.extend((wall + 8 * u * dt, -late * u * dt) for late in (2, 4))
    else:
        cases.append((1 - 10 * u, -2 * u))
    for hit, delta in cases:
        bounded_crossings.clear()
        rows = (p,)
        if delta is not None:
            rows += (
                replace(
                    p,
                    id="r",
                    cell="e",
                    position=(sign * (3 - dt + delta), 10.5, 0.5),
                ),
            )
        out = advance_motion(
            cluster,
            MotionState(start, rows),
            duration=dt,
            capacity=1,
            device=device,
            air_velocity={
                "a": (
                    sign * 0.5 / hit,
                    (1 - 12 * u) / dt,
                    slip + 0.75 * (1 - 18 * u) / dt,
                ),
                "b": (sign, 0, slip),
                "e": (sign, 0, slip),
            },
            boundaries={
                ("b", 0, sign): "periodic",
                ("a", 1, 1): "retain",
                ("a", 2, 1): "deposit",
                ("e", 0, sign): "open",
            },
        )
        assert [e.kind for e in out.events if e.particle == "p"] == [
            "retain",
            "retain",
            "deposit",
        ]
        assert not out.particles and out.time == start + dt


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_late_ring(trace, device, bounded_crossings, start, sign):
    """Order a grouped swap even if both entries follow the endpoint."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the gap needs a 64-bit significand")
    boxes = {"a": ((0, 0, 0), (1, 1, 1)), "b": ((1, 0, 0), (2, 1, 1))}
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "a", (sign * 0.5, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity=(sign, 0, slip),
        boundaries={("a", 0, -sign): "periodic", ("b", 0, sign): "periodic"},
    )
    u = math.ulp(1.0)
    x, y = np.longdouble(0.5) - 2.0**-61, np.longdouble(1.5) - 2.0**-61
    for a, b in ((x, y), (x, 1.5 - 8 * u), (0.5 - 8 * u, y), (x, y - 2.0**-61)):
        bounded_crossings.clear()
        rows = (
            replace(p, position=(sign * a, 0.5, 0.5)),
            replace(p, id="q", cell="b", position=(sign * b, 0.5, 0.5)),
        )
        state = MotionState(start, rows)
        strict = advance_motion(
            cluster, state, duration=np.longdouble(0.5), **opts
        )
        assert not strict.events
        for dt in (1.0, 0.5):
            if a == x and b == y:
                out = advance_motion(cluster, state, duration=dt, **opts)
                assert [r.cell for r in out.particles] == ["b", "a"]
            else:
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(cluster, state, duration=dt, **opts)


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("cap", [1, 2])
def test_periodic_turn_cut(
    trace, device, bounded_crossings, tmp_path, start, cap
):
    """The receiving wind activates the next slot before a JSON cut."""
    boxes = {
        "a": ((1, 0, 0), (3, 1, 3)),
        "b": ((0, 0, 0), (1, 1, 3)),
        "c": ((1, -2, 0), (3, 0, 3)),
        "d": ((1, -4, 0), (3, -2, 3)),
        "e": ((1, -2, -1), (3, 0, 0)),
    }
    cluster = _motion_cluster(trace, boxes)
    gap = math.ulp(start) / 8
    p = tracer("p", "a", (1.5, 0.5, 0.5))
    r = replace(p, id="r", cell="e", position=(1.5, -1.375 - 2 * gap, -0.125))
    q = replace(p, id="q", cell="d", position=(1.5, -3.5 - 3 * gap, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        capacity=cap,
        device=device,
        boundaries={("a", 0, 1): "periodic"},
        air_velocity={
            "a": (1, 0, slip),
            "b": (0, 0, slip),
            "c": (0, 1, slip),
            "d": (0, 1, slip),
            "e": (0, 0, 1 + slip),
        },
    )
    path = tmp_path / "turn-cut.json"
    for cuts in ((), (1.5,), (0.25, 1.5)):
        bounded_crossings.clear()
        state = MotionState(start, (p, q, r))
        for dt in cuts:
            advance_motion(
                cluster, state, duration=dt - (state.time - start), **opts
            ).save(path)
            state = MotionState.load(path)
        out = advance_motion(
            cluster, state, duration=1.75 - (state.time - start), **opts
        )
        assert out.particles == (
            replace(p, cell="b", position=(0, 0.5, 0.5)),
            replace(q, cell="c", position=(1.5, -1.75 - 3 * gap, 0.5)),
            replace(r, cell="a", position=(1.75 - 2 * gap, 0, 0)),
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_wide_release(trace, device, bounded_crossings, start, sign):
    """Rounding onto a shared face cannot release a wider resident early."""
    if np.finfo(np.longdouble).nmant < 60:
        pytest.skip("the stored gap needs a wider significand")
    lo = 2.0**50
    boxes = {
        k: ((lo + j, 0, 0), (lo + j + 1, 1, 1)) for j, k in enumerate("ab")
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "a", (sign * (lo + 0.75), 0.5, 0.5))
    x = np.longdouble(lo) + 1.75 - 0.0078125
    q = replace(p, id="q", cell="b", position=(sign * x, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity=(sign * 0.5, 0, slip),
        boundaries={("b", 0, sign): "periodic", ("a", 0, -sign): "periodic"},
    )
    for duration in (1.0, np.longdouble(0.5), 0.5):
        bounded_crossings.clear()
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(
                cluster, MotionState(start, (p, q)), duration=duration, **opts
            )
    # A float64 departure at +32/63 s also rounds onto the face.
    opts["air_velocity"] = {
        "a": (sign, 0, slip),
        "b": (sign * 63 / 64, 0, slip),
    }
    p = replace(p, position=(sign * (lo + 0.5), 0.5, 0.5))
    q = replace(q, position=(sign * (lo + 1.5), 0.5, 0.5))
    for duration in (1.0, np.longdouble(0.5), 0.5):
        bounded_crossings.clear()
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(
                cluster, MotionState(start, (p, q)), duration=duration, **opts
            )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("wide", ["p", "q", "pq"])
def test_periodic_mixed_ring(
    trace, device, bounded_crossings, start, sign, wide
):
    """One genuinely wider coordinate makes its own exchange exact."""
    if np.finfo(np.longdouble).nmant < 63:
        pytest.skip("the stored gap needs a 64-bit significand")
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((1, 0, 0), (2, 1, 1)),
        "c": ((0, 2, 0), (1, 3, 1)),
        "d": ((1, 2, 0), (2, 3, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    # This independent ordinary ring must exchange at the local limit.
    r = tracer("r", "c", (sign * 0.5, 2.5, 0.5))
    s = replace(r, id="s", cell="d", position=(sign * (1.5 + 16 * u), 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        r.radius, r.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        air_velocity=(sign, 0, slip),
        boundaries={("b", 0, sign): "periodic", ("d", 0, sign): "periodic"},
    )
    for gap in (-8, 0, 8):
        bounded_crossings.clear()
        x, y = 0.5, 1.5 + gap * u
        if "p" in wide:
            x = np.longdouble(x) + 2.0**-61
        if "q" in wide:
            y = np.longdouble(y) + 2.0**-61
        p = replace(
            r, id="p", cell="a", position=(sign * x, 0.5, 0.5), charge=2
        )
        q = replace(r, id="q", cell="b", position=(sign * y, 0.5, 0.5), count=7)
        state = MotionState(start, (p, q, r, s))
        tied = wide == "pq" and gap == 0
        if not tied:
            # At the cut one of the grouped hits can still be just
            # beyond the endpoint. It cannot release a slot early.
            for duration in (0.5, 1.0):
                with pytest.raises(ValueError, match="capacity"):
                    advance_motion(
                        cluster, state, capacity=1, duration=duration, **opts
                    )
                assert state == MotionState(start, (p, q, r, s))
                bounded_crossings.clear()
        capacity = {
            "a": 1 if tied else 2,
            "b": 1 if tied else 2,
            "c": 1,
            "d": 1,
        }
        out = advance_motion(
            cluster, state, duration=1.0, capacity=capacity, **opts
        )
        assert out.time == start + 1 and len(out.events) == 4
        assert out.particles == (
            replace(p, cell="b", position=(sign * float(x + 1), 0.5, 0.5)),
            replace(q, cell="a", position=(sign * float(y - 1), 0.5, 0.5)),
            replace(r, cell="d", position=(sign * 1.5, 2.5, 0.5)),
            replace(s, cell="c", position=(sign * (0.5 + 16 * u), 2.5, 0.5)),
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("gap", [16, 17])
def test_periodic_ring_span(trace, device, bounded_crossings, start, gap):
    """Adjacent short gaps cannot extend the first window around a ring."""
    cluster = column(trace, (4, 1, 1))
    rows = tuple(
        replace(
            tracer(
                f"{i}-{j}", str(i), (i + 0.5 - delay * math.ulp(1.0), 0.5, 0.5)
            ),
            charge=j,
        )
        for i, delay in enumerate((8, gap, 8, 0))
        for j in range(2)
    )
    slip = get_particle_settling_velocity_via_system_state(
        rows[0].radius, rows[0].density, 288.15, 101325.0
    )
    state = MotionState(start, rows)
    opts = dict(
        device=device,
        duration=1.0,
        capacity=2,
        air_velocity=(1, 0, slip),
        boundaries={("3", 0, 1): "periodic"},
    )
    if gap == 17:
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, **opts)
        assert state == MotionState(start, rows)
    else:
        out = advance_motion(cluster, state, **opts)
        assert len(out.events) == len(rows)
        assert out.particles == tuple(
            replace(
                p,
                cell=str((int(p.cell) + 1) % 4),
                position=((p.position[0] + 1) % 4, 0.5, 0.5),
            )
            for p in rows
        )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize(
    ("arrival", "turn"),
    [(t, False) for t in (0.4375, 0.5, 0.5625, 0.625, 0.6875)]
    + [
        (t, turn)
        for t in (0.50390625, 0.515625, 0.53125, 0.75)
        for turn in (False, True)
    ],
)
def test_periodic_endpoint_chain(
    trace,
    device,
    bounded_crossings,
    tmp_path,
    start,
    swap,
    retain,
    arrival,
    turn,
):
    """Only entries already due can consume a slot at the wrap checkpoint."""

    def xyz(x, y, z):
        return (y, x, z) if swap else (x, y, z)

    def upstream_point(elapsed):
        # At the turn, z motion stops and the new wind moves along y.
        distance = (elapsed - arrival) / 2
        if turn:
            return xyz(1.5, -0.75 + max(distance, 0), min(distance, 0))
        return xyz(1.5, -1 + distance, 0.5)

    cluster = _motion_cluster(
        trace,
        {
            "a": (xyz(1, 0, 0), xyz(3, 1, 3)),
            "b": (xyz(0, 0, 0), xyz(1, 1, 3)),
            "c": (xyz(1, -1, 0), xyz(3, 0, 3)),
            "d": (xyz(1, -1, -1), xyz(3, 0, 0))
            if turn
            else (xyz(1, -2, 0), xyz(3, -1, 3)),
        },
    )
    p = tracer("p", "a", xyz(2.5, 0.5, 2.75 if retain else 0.5))
    q = replace(p, id="q", cell="c", position=xyz(1.5, -0.3125, 0.5), count=7)
    r = replace(q, id="r", cell="d", position=upstream_point(0), charge=2)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        boundaries={("a", int(swap), 1): "periodic"},
        air_velocity={
            "a": xyz(1, 0, slip + int(retain)),
            "b": xyz(0, 0, slip),
            "c": xyz(0, 0.5, slip),
            "d": xyz(0, 0, slip + 0.5) if turn else xyz(0, 0.5, slip),
        },
    )
    state = MotionState(start, (p, q, r))
    if arrival < 0.625:
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, duration=0.75, capacity=1, **opts)
        bounded_crossings.clear()
    if arrival <= 0.5:
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, duration=0.5, capacity=1, **opts)
        assert state == MotionState(start, (p, q, r))
        bounded_crossings.clear()
    cut = advance_motion(
        cluster,
        state,
        duration=0.5,
        capacity=2 if arrival <= 0.5 else 1,
        **opts,
    )
    wrapped = replace(p, cell="b", position=xyz(0, 0.5, 3 if retain else 0.5))
    assert cut.time == start + 0.5
    assert cut.particles == (
        wrapped,
        replace(q, position=xyz(1.5, -0.0625, 0.5)),
        replace(
            r,
            cell="c" if arrival <= 0.5 else "d",
            position=upstream_point(0.5),
        ),
    )
    if 0.5 < arrival < 0.625:
        # With a spare slot, premature admission would silently move r.
        bounded_crossings.clear()
        assert (
            advance_motion(cluster, state, duration=0.5, capacity=2, **opts)
            == cut
        )
    path = tmp_path / "edge.json"
    cut.save(path)
    saved = MotionState.load(path)
    bounded_crossings.clear()
    if 0.5 < arrival < 0.625:
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, saved, duration=0.25, capacity=1, **opts)
        assert saved == cut
    if arrival == 0.75:
        # q has vacated c. A restart still needs the directed transfer
        # to recognize the upstream flight until r actually reaches c.
        released = advance_motion(
            cluster, saved, duration=0.125, capacity=1, **opts
        )
        released.save(path)
        gap = advance_motion(
            cluster, MotionState.load(path), duration=0.0625, capacity=1, **opts
        )
        assert gap.particles[-1] == replace(r, position=upstream_point(0.6875))
        assert gap.events == released.events
    cap = 2 if arrival < 0.625 else 1
    for initial, dt in ((saved, 0.25), (state, 0.75)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster, initial, duration=dt, capacity=cap, **opts
        )
        assert out.time == start + 0.75
        assert out.particles == (
            wrapped,
            replace(
                q, cell="a", position=xyz(1.625, 0, 0.625 if retain else 0.5)
            ),
            replace(r, cell="c", position=upstream_point(0.75)),
        )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("x", [0.5, 0.75])
def test_periodic_slot_ring(trace, device, bounded_crossings, start, x):
    """An occupied cycle can exchange slots only at simultaneous hits."""
    cluster = column(trace, (2, 1, 1))
    a, b = sorted(cluster.bounds, key=lambda k: cluster.bounds[k][0][0])
    p = tracer("p", a, (x, 0.5, 0.5))
    q = replace(p, id="q", cell=b, position=(1.5, 0.5, 0.5), charge=2)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.875,
        air_velocity=(1, 0, slip),
        boundaries={(b, 0, 1): "periodic"},
    )
    state = MotionState(start, (p, q))
    if x > 0.5:
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, capacity=1, **opts)
    out = advance_motion(cluster, state, capacity=2 if x > 0.5 else 1, **opts)
    assert out.particles == (
        replace(p, cell=b, position=(x + 0.875, 0.5, 0.5)),
        replace(q, cell=a, position=(0.375, 0.5, 0.5)),
    )
    assert [e.kind for e in out.events] == ["cross", "periodic"]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("arrival", [0.5546875, 0.5625, 0.59375])
def test_periodic_upstream_slot(
    trace, device, bounded_crossings, tmp_path, start, arrival
):
    """Wrapping on x cannot release an upstream y slot ahead of its exit."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((1, 0, 0), (2, 1, 3)),
            "b": ((0, 0, 0), (1, 1, 3)),
            "c": ((1, -1, 0), (2, 0, 3)),
            "d": ((1, -2, 0), (2, -1, 3)),
        },
    )
    p = tracer("p", "a", (2 - 0.546875, 0.5, 2.75))
    q = replace(p, id="q", cell="c", position=(1.5, -0.28125, 0.5), count=7)
    r = replace(
        q, id="r", cell="d", position=(1.5, -1 - arrival / 2, 0.5), charge=2
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        air_velocity={
            "a": (1, 0, slip + 1),
            "b": (0, 0, slip),
            "c": (0, 0.5, slip),
            "d": (0, 0.5, slip),
        },
        boundaries={("a", 0, 1): "periodic"},
    )
    state = MotionState(start, (p, q, r))
    cut = advance_motion(cluster, state, duration=0.5, capacity=1, **opts)
    path = tmp_path / "slots.json"
    cut.save(path)
    for initial, dt in ((state, 0.625), (MotionState.load(path), 0.125)):
        early = arrival < 0.5625
        if early:
            bounded_crossings.clear()
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(
                    cluster, initial, duration=dt, capacity=1, **opts
                )
            assert initial == (
                MotionState(start, (p, q, r)) if initial is state else cut
            )
        bounded_crossings.clear()
        out = advance_motion(
            cluster, initial, duration=dt, capacity=2 if early else 1, **opts
        )
        assert out.time == start + 0.625
        assert out.particles == (
            replace(p, cell="b", position=(0, 0.5, 3)),
            replace(q, cell="a", position=(1.5625, 0, 0.5625)),
            replace(
                r, cell="c", position=(1.5, -1 + (0.625 - arrival) / 2, 0.5)
            ),
        )
        assert [(e.particle, e.kind) for e in out.events[:2]] == [
            ("p", "retain"),
            ("p", "periodic"),
        ]
        assert [e.particle for e in out.events[2:]] == (
            ["r", "q"] if early else ["q", "r"]
        )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("length", [1, 2])
@pytest.mark.parametrize("wall", ["open", "retain"])
def test_periodic_waiting_contact(
    trace, device, bounded_crossings, tmp_path, start, length, wall
):
    """An upstream particle transfers before it reaches its old ceiling."""
    p = tracer("p", "a", (2 - 0.515625, 0.5, 2.75))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    boxes = {"a": ((1, 0, 0), (2, 1, 3)), "b": ((0, 0, 0), (1, 1, 3))}
    wind = {"a": (1, 0, slip + 1), "b": (0, 0, slip)}
    rows = [p]
    for i, cell in enumerate("ce"[:length]):
        last = i + 1 == length
        boxes[cell] = ((1, -i - 1, 0), (2, -i, 1 if last else 3))
        wind[cell] = (0, 1, slip + int(last))
        rows.append(
            replace(
                p,
                id=f"q{i}",
                cell=cell,
                position=(1.5, -i - 0.5625, 0.4 if last else 0.5),
                count=7 + i,
                charge=2 + i,
            )
        )
    cluster = _motion_cluster(trace, boxes)
    entrant = rows[-1]
    opts = dict(
        device=device,
        capacity=1,
        air_velocity=wind,
        boundaries={("a", 0, 1): "periodic", (entrant.cell, 2, 1): wall},
    )
    state = MotionState(start, tuple(rows))
    full = advance_motion(cluster, state, duration=0.625, **opts)
    bounded_crossings.clear()
    cut = advance_motion(cluster, state, duration=0.5, **opts)
    path = tmp_path / "waiting.json"
    cut.save(path)
    assert full == advance_motion(
        cluster, MotionState.load(path), duration=0.125, **opts
    )
    assert [e.kind for e in full.events] == ["retain", "periodic"] + [
        "cross"
    ] * length
    assert full.particles[-1] == replace(
        entrant,
        cell=rows[-2].cell,
        position=(1.5625, 0, 1.025) if length == 1 else (1.5, -0.9375, 0.9625),
    )
    # An earlier contact must still commit while the slot is occupied.
    bounded_crossings.clear()
    earlier = replace(entrant, position=(*entrant.position[:2], 0.875))
    out = advance_motion(
        cluster,
        MotionState(start, (*rows[:-1], earlier)),
        duration=0.625,
        **opts,
    )
    first = next(e for e in out.events if e.particle == entrant.id)
    assert first.record == replace(
        earlier, position=(1.5, 1 - length - 0.4375, 1)
    )
    assert first.kind == wall
    assert (entrant.id in {r.id for r in out.particles}) == (wall == "retain")


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_local_window(
    trace, device, bounded_crossings, tmp_path, start, sign
):
    """A single transverse flight cannot borrow a second timing window."""
    cluster = _motion_cluster(
        trace, {"a": ((0, 0, 0), (1, 1, 1)), "d": ((0, 10, 0), (1, 11, 1))}
    )
    p = tracer("p", "a", (0.5, 0.5, 0.5))
    q = replace(p, id="q", cell="d", position=(0.75, 10.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    speed = 0.5 - 12 * math.ulp(1.0)
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={"a": (sign, sign * speed, slip), "d": (1, 0, slip)},
        boundaries={
            ("a", 0, sign): "periodic",
            ("a", 1, sign): "open",
            ("d", 0, 1): "open",
        },
    )
    state = MotionState(start, (p,))
    solo = advance_motion(cluster, state, duration=1.0, **opts)
    peer = advance_motion(
        cluster, MotionState(start, (p, q)), duration=1.0, **opts
    )
    cut = advance_motion(cluster, state, duration=0.5, **opts)
    path = tmp_path / "window.json"
    cut.save(path)
    assert solo == advance_motion(
        cluster, MotionState.load(path), duration=0.5, **opts
    )
    assert (
        solo.particles
        == peer.particles
        == (replace(p, position=(0.5, 0.5 + sign * speed, 0.5)),)
    )
    assert [e.kind for e in solo.events] == ["periodic"]


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("source,x", [("a", 0.25), ("a", 0.875), ("b", 1.875)])
@pytest.mark.parametrize("wall", [False, True])
def test_periodic_shared_turn(
    trace, device, bounded_crossings, tmp_path, start, sign, source, x, wall
):
    """A shared turn off a periodic path starts a receiving flight."""
    boxes = {"a": ((0, 0, 0), (1, 1, 1)), "d": ((0, 1, 0), (1, 2, 1))}
    if source == "b":
        boxes["b"] = ((1, 0, 0), (2, 1, 1))
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", source, (sign * x, 0.75, 0.75 if wall else 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {cell: (sign, 1, slip) for cell in boxes}
    wind["d"] = (0, 1, slip + int(wall))
    opts = dict(
        device=device,
        capacity=1,
        air_velocity=wind,
        boundaries={(source, 0, sign): "periodic", ("d", 1, 1): "open"},
    )
    state = MotionState(start, (p,))
    full = advance_motion(cluster, state, duration=0.75, **opts)
    point = (sign * (0.5 if x == 0.25 else 0.125), 1.5, 1 if wall else 0.5)
    assert full.particles == (replace(p, cell="d", position=point),)
    expected = [("periodic", 0.125)] if x > 0.75 else []
    expected.append(("cross", 0.25))
    if wall:
        expected.append(("retain", 0.5))
    assert [(e.kind, e.time - start) for e in full.events] == expected
    for dt in (0.25, 0.5):
        bounded_crossings.clear()
        cut = advance_motion(cluster, state, duration=dt, **opts)
        path = tmp_path / "turn.json"
        cut.save(path)
        assert (
            advance_motion(
                cluster, MotionState.load(path), duration=0.75 - dt, **opts
            )
            == full
        )
    bounded_crossings.clear()
    due = advance_motion(cluster, full, duration=0.5, **opts)
    assert due == advance_motion(cluster, state, duration=1.25, **opts)
    assert not due.particles and due.events[-1].time == start + 1.25
    assert due.events[-1].record == replace(
        p, cell="d", position=(point[0], 2, point[2])
    )
    assert due.events[-1].kind == "open"


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("peer", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_receiving_chain(
    trace, device, bounded_crossings, tmp_path, start, peer, sign
):
    """A second shared transfer still starts the next wind at impact."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "d": ((0, 1, 0), (1, 2, 1)),
        "e": ((0, 2, 0), (1, 3, 1)),
        "f": ((0, 10, 0), (1, 11, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "a", (sign * 0.875, 0.75, 0.5))
    q = replace(
        p,
        id="q",
        cell="f",
        position=(sign * 0.5, 10.5, 0.125),
        count=7,
        charge=3,
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        boundaries={
            ("a", 0, sign): "periodic",
            ("e", 2, 1): "deposit",
            ("f", 2, 1): "open",
        },
        air_velocity={
            "a": (sign, 1, slip),
            "d": (0, 1, slip),
            "e": (0, 0, slip + 1),
            "f": (0, 0, slip + 1),
        },
    )
    state = MotionState(start, (q, p) if peer else (p,))
    full = advance_motion(cluster, state, duration=1.5, **opts)
    assert full.time == start + 1.5
    x = sign * 0.125
    assert full.particles == (replace(p, cell="e", position=(x, 2, 0.75)),)
    assert [e.kind for e in full.events if e.particle == "p"] == [
        "periodic",
        "cross",
        "cross",
    ]
    if peer:
        assert [e.record for e in full.events if e.kind == "open"] == [
            replace(q, position=(sign * 0.5, 10.5, 1))
        ]
    for dt in (1.25, 1.375):
        bounded_crossings.clear()
        cut = advance_motion(cluster, state, duration=dt, **opts)
        assert cut.particles == (
            replace(p, cell="e", position=(x, 2, dt - 0.75)),
        )
        path = tmp_path / "chain.json"
        cut.save(path)
        resumed = advance_motion(
            cluster, MotionState.load(path), duration=1.5 - dt, **opts
        )
        assert resumed == full
    bounded_crossings.clear()
    due = advance_motion(cluster, full, duration=0.25, **opts)
    direct = advance_motion(cluster, state, duration=1.75, **opts)
    # An uninterrupted call can group the deposit with the peer exit.
    assert due.events[-1].time == start + 1.75
    for out in (due, direct):
        assert not out.particles and out.time == start + 1.75
        (loss,) = (e for e in out.events if e.kind == "deposit")
        assert loss.record == replace(p, cell="e", position=(x, 2, 1))
        expected = (
            0.875 if out is direct and peer and start == 2.0**48 else 1.75
        )
        assert loss.time == start + expected


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_rounded_checkpoint(
    trace, device, bounded_crossings, tmp_path, start
):
    """Two different flights can publish the same rounded face at a cut."""
    lo = 2.0**50
    cluster = _motion_cluster(
        trace,
        {
            "a": ((lo, 0, 0), (lo + 1, 1, 1)),
            "b": ((lo + 1, 0, 0), (lo + 2, 1, 1)),
        },
    )
    p = tracer("p", "b", (lo + 1.5, 0.59375, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={"a": (0, 1, slip), "b": (1, 0, slip)},
        boundaries={("b", 0, 1): "periodic", ("a", 1, 1): "open"},
    )
    checkpoints = []
    for delta in (0.0, -0.0625 if start else 0.03125):
        bounded_crossings.clear()
        state = MotionState(start + delta, (p,))
        full = advance_motion(cluster, state, duration=0.875 - delta, **opts)
        if delta < 0:
            assert not full.particles
        else:
            assert full.particles == (
                replace(p, cell="a", position=(lo, 0.96875 - delta, 0.5)),
            )
        cut = advance_motion(cluster, state, duration=0.4375 - delta, **opts)
        path = tmp_path / "cut.json"
        cut.save(path)
        checkpoints.append(path.read_bytes())
        resumed = advance_motion(
            cluster, MotionState.load(path), duration=0.4375, **opts
        )
        assert not resumed.particles
        assert [(e.kind, e.time) for e in resumed.events] == [
            ("periodic", start + 0.4375),
            ("open", start + 0.84375),
        ]
    assert checkpoints[0] == checkpoints[1]


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("wall", ["open", "deposit"])
@pytest.mark.parametrize("z", [0.01, 0.1])
def test_periodic_transverse_entry(
    trace, device, bounded_crossings, start, wall, z
):
    """A diagonal entrant drifts on z while the resident wraps on x."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((1, 0, 0.6), (2, 1, 3)),
            "b": ((0, 0, 0.6), (1, 1, 3)),
            "c": ((1, -1, 0), (2, 0, 3)),
        },
    )
    p = tracer("p", "a", (2 - 0.515625, 0.5, 2.75))
    q = replace(
        p, id="q", cell="c", position=(1.5, -0.5625, z), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    out = advance_motion(
        cluster,
        MotionState(start, (p, q)),
        device=device,
        duration=0.625,
        capacity=1,
        air_velocity={
            "a": (1, 0, slip + 1),
            "b": (0, 0, slip),
            "c": (0, 1, slip + 1),
        },
        boundaries={("a", 0, 1): "periodic", ("c", 1, 1): wall},
    )
    assert out.particles[0] == replace(p, cell="b", position=(0, 0.5, 3))
    (hit,) = [e for e in out.events if e.particle == "q"]
    assert hit.record == replace(q, position=(1.5, 0, z + 0.5625))
    if z == 0.1:
        assert hit.kind == "cross"
        assert out.particles[1] == replace(
            q, cell="a", position=(1.5625, 0, 0.725)
        )
    else:
        assert hit.kind == wall and len(out.particles) == 1


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("case", ["lower", "higher", "tall"])
@pytest.mark.parametrize("split", [False, True])
def test_periodic_contact_point(
    trace, device, bounded_crossings, start, case, split
):
    """All components must use the first impact, including a near tie."""
    h = 2.0**49 if case == "tall" else 1
    z = 0.9 if case == "higher" else 0.4
    axis = int(case != "lower")
    boxes = {"a": ((0, 0, 0), (1, 1, h)), "f": ((0, 10, 0), (2, 11, 1))}
    if axis:
        boxes["b"] = ((1, 0, 0), (2, 1, h))
    x, y = 1 - axis, axis
    boxes["upper"] = ((x, y, z), (x + 1, y + 1, h))
    if split:
        boxes["lower"] = ((x, y, 0), (x + 1, y + 1, z))
    cluster = _motion_cluster(trace, boxes)
    near = 0.5 - 16 * math.ulp(1.0)
    position = {
        "lower": (near, 0.5, 0.25),
        "higher": (0.25, 0.5, near),
        "tall": (0.25, 0.5, 0.25),
    }[case]
    p = tracer("p", "a", position)
    q = replace(p, id="q", cell="f", position=(0.5, 11 - 0.0625, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in boxes}
    wind.update(
        {
            "a": (1 if axis else 2, 2, slip + (2 if case == "higher" else 1)),
            "f": (0, 1, slip),
        }
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity=wind,
        boundaries={
            ("b" if axis else "upper", 0, 1): "periodic",
            ("a", axis, 1): "open",
            ("f", 1, 1): "open",
        },
    )
    for dt in (0.5, 1.0):
        out = advance_motion(
            cluster, MotionState(start, (p, q)), duration=dt, **opts
        )
        point = (
            0.5 if axis else 1,
            1,
            1 - 16 * math.ulp(1.0) if case == "higher" else 0.5,
        )
        assert out.particles == (replace(p, cell="upper", position=point),)
        assert out.events[0].record == replace(p, position=point)


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("wall", [False, True])
def test_periodic_unvisited(
    trace, device, bounded_crossings, tmp_path, start, sign, swap, wall
):
    """Restart recognizes a candidate path after a turn or a partial wall."""

    def xyz(x, y, z):
        return (y, x, z) if swap else (x, y, z)

    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0, 1, 0.5 if wall else 0), (1, 2, 1)),
    }
    if not wall:
        boxes["d"] = ((1, 0, 0), (2, 1, 1))
    cluster = _motion_cluster(
        trace,
        {
            k: (xyz(*lo), xyz(*hi))
            for k, (lo, hi) in _mirror_motion_boxes(boxes, sign).items()
        },
    )
    axis = int(swap)
    pos = (0.25, 0.9, 0.25) if wall else (0.75, 0.25, 0.5)
    p = tracer("p", "a", xyz(sign * pos[0], *pos[1:]))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {
        "a": xyz(sign * (0.5 if wall else 1), 1, slip),
        "b": xyz(0, 0, slip),
    }
    rules = {("b", axis if wall else 2, sign if wall else 1): "periodic"}
    if wall:
        rules["a", axis, sign] = "open"
    else:
        wind["d"] = xyz(sign, 0, slip)
        rules["d", axis, sign] = "deposit"
    opts = dict(device=device, capacity=1, air_velocity=wind, boundaries=rules)
    expected = (
        replace(p, position=xyz(sign * 0.75, 1, 0.25))
        if wall
        else replace(p, cell="d", position=xyz(sign * 1.75, 0.5, 0.5))
    )
    for dt in (0.0, 0.25, 0.5):
        bounded_crossings.clear()
        state = MotionState(start, (p,))
        if dt:
            path = tmp_path / "approach.json"
            advance_motion(cluster, state, duration=dt, **opts).save(path)
            state = MotionState.load(path)
        out = advance_motion(cluster, state, duration=1 - dt, **opts)
        assert out.particles == (expected,)
        assert [e.kind for e in out.events] == ["retain" if wall else "cross"]
        end = advance_motion(
            cluster, out, duration=0.5 if wall else 0.25, **opts
        )
        assert not end.particles
        assert end.events[-1].kind == ("open" if wall else "deposit")
        assert end.events[-1].time == start + (1.5 if wall else 1.25)


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_turn_after_wrap(
    trace, device, bounded_crossings, tmp_path, start
):
    """The receiving wind follows the wrap and shared turn through restart."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "b": ((1, 0, 0), (2, 1, 1)),
            "d": ((0, 1, 0), (2, 2, 1)),
        },
    )
    p = tracer("p", "b", (1.75, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={
            "a": (0, 1, slip + 0.25),
            "b": (1, 0, slip),
            "d": (0, 0.5, slip),
        },
        boundaries={
            ("b", 0, 1): "periodic",
            ("d", 0, -1): "periodic",
            ("d", 0, 1): "periodic",
            ("d", 1, 1): "open",
        },
    )
    state = MotionState(start, (p,))
    path = tmp_path / "turn.json"
    advance_motion(cluster, state, duration=1.5, **opts).save(path)
    for initial, dt in ((state, 2.25), (MotionState.load(path), 0.75)):
        bounded_crossings.clear()
        out = advance_motion(cluster, initial, duration=dt, **opts)
        assert out.particles == (
            replace(p, cell="d", position=(0, 1.75, 0.625)),
        )
        end = advance_motion(cluster, out, duration=0.5, **opts)
        assert not end.particles
        assert end.events[-1].time == start + 2.75


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_two_releases(trace, device, bounded_crossings, start, sign):
    """An earlier tie cannot erase a later dependency on a retaining wall."""
    boxes = {
        "a": ((0, 1, 0), (1, 2, 1)),
        "e": ((1, 1, 0), (2, 2, 1)),
        "b": ((0, 0, 0), (1, 1, 1)),
        "f": ((1, 0, 0), (2, 1, 1)),
        "c": ((-1, 0, 0), (0, 1, 1)),
    }
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    u = math.ulp(1.0)
    p = tracer("p", "a", (sign * 0.5, 1.5, 0.5))
    q1 = replace(p, id="q1", cell="b", position=(sign * 0.1, 0.375, 0.1))
    q2 = replace(
        q1, id="q2", position=(sign * (0.5 - 4 * u), 0.1, 0.51), count=7
    )
    r = replace(
        p,
        id="r",
        cell="c",
        position=(-sign * (0.5 + 8 * u), 0.5, 0.5),
        charge=2,
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (sign, 0, slip) for k in boxes}
    wind["b"] = (sign, 1, slip + 1)
    # q2 retains first, then leaves b four spacings before r needs its slot.
    for x in (0.375, 0.5):
        bounded_crossings.clear()
        rows = (replace(p, position=(sign * x, 1.5, 0.5)), q1, q2, r)
        out = advance_motion(
            cluster,
            MotionState(start, rows),
            duration=0.75,
            capacity=2,
            device=device,
            air_velocity=wind,
            boundaries={("e", 0, sign): "periodic", ("f", 0, sign): "periodic"},
        )
        assert [row.cell for row in out.particles] == ["e", "a", "f", "b"]
        assert [e.kind for e in out.events if e.particle == "q2"] == [
            "retain",
            "cross",
        ]
        assert out.particles[-1] == replace(
            r,
            cell="b",
            position=(sign * (0.25 - 8 * u), 0.75 - 8 * u, 0.75 - 8 * u),
        )


@pytest.mark.parametrize(
    ("start", "dt", "grouped"),
    [
        (0.0, 1.0, False),
        (2.0**47, 1.0, False),
        (2.0**48, 2.0, False),
        (2.0**47, 2.0, True),
        (2.0**48, 1.0, True),
    ],
)
def test_periodic_disjoint_batch(
    trace, device, bounded_crossings, start, dt, grouped
):
    """A disjoint batch cannot decide the next particle's second contact."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "d": ((0, 5, 0), (3, 6, 1)),
            "e": ((0, 10, 0), (3, 11, 1)),
        },
    )
    u = math.ulp(1.0)
    first = dt / 2 if start else 1 - 16 * u
    p = tracer("p", "a", (0.125, 0, 0))
    q = replace(p, id="q", cell="d", position=(3 - first, 5.5, 0.5))
    r = replace(q, id="r", cell="e", position=(3 - dt, 10.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    for rows in ((p,), (p, q), (p, q, r)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, rows),
            duration=dt,
            device=device,
            capacity=1,
            air_velocity={
                "a": (0.125, (1 - 12 * u) / dt, slip + (1 - 18 * u) / dt),
                "d": (1, 0, slip),
                "e": (1, 0, slip),
            },
            boundaries={
                ("a", 0, 1): "periodic",
                ("a", 2, 1): "deposit",
                ("d", 0, 1): "open",
                ("e", 0, 1): "open",
            },
        )
        # For the two grouped controls the retain joins r at the
        # endpoint, or joins q even before r is present.
        miss = grouped and (r in rows or (start == 2.0**48 and q in rows))
        assert [e.kind for e in out.events if e.particle == "p"] == (
            ["retain"] if miss else ["retain", "deposit"]
        )
        assert len(out.particles) == int(miss)


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("arrival", [0.5625, 0.625, 0.6875])
def test_periodic_three_entries(
    trace, device, bounded_crossings, tmp_path, start, arrival
):
    """A checkpoint after a turn keeps the next two transfers in order."""
    boxes = {k: ((1, -j, 0), (2, 1 - j, 3)) for j, k in enumerate("acde")}
    boxes["b"] = ((0, 0, 0), (1, 1, 3))
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "a", (1.5, 0.5, 0.5))
    q = replace(p, id="q", cell="c", position=(1.5, -0.28125, 0.5))
    r = replace(q, id="r", cell="d", position=(1.5, -1.3125, 0.5), count=7)
    s = replace(
        q, id="s", cell="e", position=(1.5, -2 - arrival / 2, 0.5), charge=2
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0.5, slip) for k in "cde"}
    wind.update({"a": (1, 0, slip), "b": (0, 0, slip)})
    opts = dict(
        device=device, air_velocity=wind, boundaries={("a", 0, 1): "periodic"}
    )
    state = MotionState(start, (p, q, r, s))
    if arrival < 0.625:
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, duration=0.5625, capacity=1, **opts)
        bounded_crossings.clear()
    cap = 2 if arrival < 0.625 else 1
    cut = advance_motion(cluster, state, duration=0.5625, capacity=cap, **opts)
    assert cut.particles[2] == replace(r, position=(1.5, -1.03125, 0.5))
    path = tmp_path / "three.json"
    cut.save(path)
    for initial, dt in ((state, 0.75), (MotionState.load(path), 0.1875)):
        bounded_crossings.clear()
        out = advance_motion(
            cluster, initial, duration=dt, capacity=cap, **opts
        )
        assert out.particles == (
            replace(p, cell="b", position=(0, 0.5, 0.5)),
            replace(q, cell="a", position=(1.6875, 0, 0.5)),
            replace(r, cell="c", position=(1.5, -0.9375, 0.5)),
            replace(
                s, cell="d", position=(1.5, -2 + (0.75 - arrival) / 2, 0.5)
            ),
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_partial_slide(
    trace, device, bounded_crossings, tmp_path, start
):
    """Retaining below a shared opening keeps the slide and turn timed."""
    cluster = _motion_cluster(
        trace,
        {
            "c": ((0, 0, 0), (1, 1, 1)),
            "a": ((1, 0, 0.5), (2, 1, 1)),
            "d": ((0, 1, 0), (1, 2.5, 1)),
        },
    )
    p = tracer("p", "c", (0.75, 0, 0.25))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={"c": (1, 1, slip), "a": (1, 0, slip), "d": (0, 1, slip)},
        boundaries={("a", 0, 1): "periodic", ("d", 1, 1): "deposit"},
    )
    for dt in (0.0, 0.25, 0.5, 1.25):
        bounded_crossings.clear()
        st = MotionState(start, (p,))
        if dt:
            path = tmp_path / "slide.json"
            advance_motion(cluster, st, duration=dt, **opts).save(path)
            st = MotionState.load(path)
        out = advance_motion(cluster, st, duration=2.25 - dt, **opts)
        assert out.particles == (
            replace(p, cell="d", position=(1, 2.25, 0.25)),
        )
        assert [e.kind for e in out.events] == ["retain", "cross"]
        end = advance_motion(cluster, out, duration=0.25, **opts)
        assert end.events[-1].kind == "deposit" and end.time == start + 2.5
        assert not end.particles


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("wall", ["open", "retain"])
def test_periodic_late_patch(
    trace, device, bounded_crossings, start, split, sign, wall
):
    """The late x candidate cannot move y's earlier patch to a peer's clock."""
    lo = 2.0**50
    boxes = {
        "a": ((lo, 0, 0), (lo + 1, 1, 1)),
        "upper": ((lo + 1, 0, 0.5), (lo + 2, 1, 1)),
        "f": ((0, 10, 0), (2, 11, 1)),
    }
    if split:
        boxes["lower"] = ((lo + 1, 0, 0), (lo + 2, 1, 0.5))
    cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
    p = tracer("p", "a", (sign * (lo + 0.75), 0.625, 0.25))
    q = replace(p, id="q", cell="f", position=(sign * 0.5, 10.9375, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {cell: (0, 0, slip) for cell in boxes}
    wind.update({"a": (sign * 0.5, 1, slip + 1), "f": (0, 1, slip)})
    cases = [(p,), (q, p)]
    rules = {
        ("upper", 0, sign): "periodic",
        ("a", 0, sign): "open",
        ("a", 1, 1): wall,
        ("f", 1, 1): "open",
    }
    if split:
        # At the peer's +0.0625 s exit, p points into the lower patch.
        # Its actual first contact at +0.375 s is above that resident.
        r = replace(
            p, id="r", cell="lower", position=(sign * (lo + 1.25), 0.5, 0.25)
        )
        wind["lower"] = (sign * 0.1, 1, slip)
        rules["lower", 0, sign] = "periodic"
        rules["lower", 1, 1] = "open"
        cases.extend(((p, r), (q, p, r)))
    for rows in cases:
        bounded_crossings.clear()
        out = advance_motion(
            cluster,
            MotionState(start, rows),
            duration=0.4375,
            capacity=1,
            device=device,
            air_velocity=wind,
            boundaries=rules,
        )
        point = (sign * (lo + 1), 1, 0.625)
        expected = (replace(p, cell="upper", position=point),)
        if rows[-1].id == "r":
            expected += (
                replace(rows[-1], position=(sign * (lo + 1.25), 0.9375, 0.25)),
            )
        assert out.particles == expected
        assert out.events[0].record == replace(p, position=point)

    if split:
        # Both particles now participate in a late swap. The lower
        # resident remains unrelated even when q sets an early clock.
        # Keep the disjoint cell inside the periodic x extent.
        boxes["f"] = ((lo, 10, 0), (lo + 2, 11, 1))
        cluster = _motion_cluster(trace, _mirror_motion_boxes(boxes, sign))
        q = replace(q, position=(sign * (lo + 0.5), 10.9375, 0.5))
        t = replace(
            p, id="t", cell="upper", position=(sign * (lo + 1.75), 0.5, 0.75)
        )
        wind["upper"] = (sign * 0.5, 0, slip)
        cases = [(p, r, t), (q, p, r, t)]
        if np.finfo(np.longdouble).nmant >= 63:
            # Extra precision along a stationary axis cannot change
            # the normal departure time on the provisional patch.
            wide = replace(
                r, position=(*r.position[:2], np.longdouble(0.25) + 2.0**-61)
            )
            cases.extend([(p, wide, t), (q, p, wide, t)])
        for rows in cases:
            bounded_crossings.clear()
            out = advance_motion(
                cluster,
                MotionState(start, rows),
                duration=0.4375,
                capacity=1,
                device=device,
                air_velocity=wind,
                boundaries=rules,
            )
            assert out.particles == (
                replace(p, cell="upper", position=(sign * (lo + 1), 1, 0.75)),
                replace(r, position=(sign * (lo + 1.25), 0.9375, 0.25)),
                replace(t, cell="a", position=(sign * lo, 0.5, 0.75)),
            )
            assert out.events[0].record == replace(p, position=point)


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("wall", ["open", "deposit"])
def test_periodic_grouped_release(
    trace, device, bounded_crossings, start, wall
):
    """A near tie with a retain still releases capacity after an earlier entry."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((1, 0, 0), (2, 1, 3)),
            "b": ((0, 0, 0), (1, 1, 3)),
            "c": ((1, -1, 0), (2, 0, 3)),
        },
    )
    p = tracer(
        "p", "a", (2 - 0.59375, 1 - 0.515625, 3 - 0.515625 + 8 * math.ulp(1.0))
    )
    q = replace(p, id="q", cell="c", position=(1.5, -0.4375, 0.5), charge=2)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=0.625,
        air_velocity={
            "a": (1, 1, slip + 1),
            "b": (0, 0, slip),
            "c": (0, 1, slip),
        },
        boundaries={("a", 0, 1): "periodic", ("a", 1, 1): wall},
    )
    state = MotionState(start, (p, q))
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, capacity=1, **opts)
    assert state == MotionState(start, (p, q))
    retry = advance_motion(cluster, state, capacity=2, **opts)
    assert retry.particles == (
        replace(q, cell="a", position=(1.6875, 0.1875, 0.6875)),
    )
    assert [(e.particle, e.kind) for e in retry.events] == [
        ("q", "cross"),
        ("p", wall),
    ]


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
def test_periodic_entry_after_retain(
    trace, device, bounded_crossings, tmp_path, start
):
    """A retained approach into a periodic cell survives either JSON cut."""
    cluster = _motion_cluster(
        trace, {"a": ((0, 0, 0), (1, 1, 1)), "d": ((0, 1, 0), (1, 2, 1))}
    )
    p = tracer("p", "a", (0.9, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={"a": (1, 1, slip), "d": (0, 1, slip)},
        boundaries={("d", 2, 1): "periodic", ("d", 1, 1): "open"},
    )
    state = MotionState(start, (p,))
    full = advance_motion(cluster, state, duration=1.0, **opts)
    assert full.particles == (replace(p, cell="d", position=(1, 1.5, 0.5)),)
    assert [e.kind for e in full.events] == ["retain", "cross"]
    for dt in (0.25, 0.5):
        bounded_crossings.clear()
        cut = advance_motion(cluster, state, duration=dt, **opts)
        path = tmp_path / "entry.json"
        cut.save(path)
        assert (
            advance_motion(
                cluster, MotionState.load(path), duration=1 - dt, **opts
            )
            == full
        )
    due = advance_motion(cluster, full, duration=0.5, **opts)
    assert not due.particles and due.events[-1].kind == "open"
    assert due.events[-1].time == start + 1.5


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
def test_periodic_diagonal_retain(trace, device, bounded_crossings, start):
    """An earlier z retain leaves the x drift toward the y opening intact."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((1.6, 0, 0), (2, 1, 3)),
            "b": ((0, 0, 0), (1, 1, 3)),
            "c": ((1, -1, 0), (3, 0, 3)),
        },
    )
    p = tracer("p", "a", (2 - 0.390625, 0.5, 2.75))
    q = replace(p, id="q", cell="c", position=(1.1, -0.5625, 2.8), count=7)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    out = advance_motion(
        cluster,
        MotionState(start, (p, q)),
        duration=0.625,
        device=device,
        capacity=1,
        air_velocity={
            "a": (1, 0, slip + 1),
            "b": (0, 0, slip),
            "c": (1, 1, slip + 1),
        },
        boundaries={("a", 0, 1): "periodic", ("c", 1, 1): "open"},
    )
    assert out.particles == (
        replace(p, cell="b", position=(0, 0.5, 3)),
        replace(q, cell="a", position=(1.1 + 0.625, 0, 3)),
    )
    assert [e.kind for e in out.events if e.particle == "q"] == [
        "retain",
        "cross",
    ]


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("wrapped", [False, True])
def test_periodic_first_patch(trace, device, bounded_crossings, start, wrapped):
    """An earlier y hit limits travel to a competing rounded x patch."""
    lo = 2.0**50
    if wrapped:
        boxes = {
            "a": ((lo, 0, 0), (lo + 1, 0.875, 1)),
            "w": ((lo, 0.875, 0), (lo + 1, 1.875, 1)),
            "d1": ((lo + 1, 0, 0), (lo + 2, 0.875, 0.54)),
            "d2": ((lo + 1, 0, 0.54), (lo + 2, 0.875, 1)),
            "f": ((0, 10, 0), (2, 11, 1)),
        }
        p = tracer("p", "w", (lo, 1.375, 0))
        rows = (p, replace(p, id="q", cell="f", position=(0.5, 10.75, 0.5)))
        rules = {("w", 1, 1): "periodic", ("f", 1, 1): "open"}
        expected = "d1"
    else:
        boxes = {
            "a": ((lo, 0, 0), (lo + 1, 1, 1)),
            "b": ((lo + 1, 0, 0), (lo + 2, 1, 0.45)),
            "src": ((lo + 1, 0, 0.54), (lo + 2, 1, 1)),
            "d": ((lo, -1, 0), (lo + 1, 0, 1)),
        }
        p = tracer("p", "a", (lo, 0.875, 0))
        rows = (p,)
        rules = {("a", 0, 1): "periodic"}
        expected = "d"
    cluster = _motion_cluster(trace, boxes)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (0, 0, slip) for k in boxes}
    wind["a"] = (1, 1 if wrapped else -1, slip + 0.6)
    if wrapped:
        wind.update({"w": (0, 1, slip), "f": (0, 1, slip)})
    for dt in (1.375, 1.5) if wrapped else (0.875, 0.95):
        out = advance_motion(
            cluster,
            MotionState(start, rows),
            duration=dt,
            capacity=1,
            device=device,
            air_velocity=wind,
            boundaries=rules,
        )
        assert out.particles == (
            replace(
                p,
                cell=expected,
                position=(lo + 1, 0.875 if wrapped else 0, 0.6 * 0.875),
            ),
        )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("axis", [0, 2])
def test_periodic_secondary_window(
    trace, device, bounded_crossings, start, axis
):
    """The first arrival must be close to both the checkpoint and its peer."""
    cluster = _motion_cluster(
        trace, {"a": ((0, 0, 0), (1, 1, 1)), "d": ((0, 10, 0), (1, 11, 1))}
    )
    p = tracer("p", "a", (0.125, 0, 0.5))
    q = replace(
        p,
        id="q",
        cell="d",
        position=(0.75, 10.5, 0) if axis else (0, 10.5, 0.5),
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    u = math.ulp(1.0)
    opts = dict(
        device=device,
        capacity=1,
        boundaries={
            ("a", 0, 1): "periodic",
            ("a", 1, 1): "open",
            ("d", axis, 1): "open",
        },
    )
    for delay in (6, 12):
        wind = (
            (0, 0, slip + 1 - delay * u) if axis else (1 - delay * u, 0, slip)
        )
        assert wind[axis] - (slip if axis else 0) == 1 - delay * u
        for pair in ((p, q), (q, p)):
            out = advance_motion(
                cluster,
                MotionState(start, pair),
                duration=1.0,
                air_velocity={"a": (0.125, 1 - 24 * u, slip), "d": wind},
                **opts,
            )
            assert [e.particle for e in out.events] == (
                ["q"] if delay == 6 else ["p", "q"] if axis else ["q", "p"]
            )
            assert len(out.particles) == int(delay == 6)
    bounded_crossings.clear()
    short = replace(p, position=(0.125, 1 - 24 * u, 0.5))
    out = advance_motion(
        cluster,
        MotionState(start, (short,)),
        duration=2.0**-60,
        air_velocity=(1, 1, slip),
        **opts,
    )
    assert out.particles == (short,) and not out.events


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("route", ["deposit", "occupied", "turn"])
def test_periodic_secondary_retain(
    trace, device, bounded_crossings, start, axis, route
):
    """Only a continuing transverse flight keeps its admitted endpoint."""
    boxes = {"a": ((0, 0, 0), (1, 1, 1)), "d": ((0, 10, 0), (1, 11, 1))}
    p = tracer("p", "a", (0.125, 0, 0))
    q = replace(
        p,
        id="q",
        cell="d",
        count=7,
        charge=3,
        position=(0.75, 10.5, 0) if axis else (0, 10.5, 0.5),
    )
    rows = (p, q)
    if route == "occupied":
        boxes["b"] = ((0, 0, 1), (1, 1, 2))
        r = replace(p, id="r", cell="b", position=(0.5, 0.5, 1.5))
        rows += (r,)
    elif route == "turn":
        boxes["b"] = ((0, 1, 0), (1, 2, 1))
    cluster = _motion_cluster(trace, boxes)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    u = math.ulp(1.0)
    # If the peer or the retain precedes the checkpoint, the other
    # contact still reaches it in the same batch. Neither order can
    # admit the deposit at +24 spacings via a second window.
    early = {0.0: 2 * u, 2.0**47: 0.25, 2.0**48: 0.5}[start]
    for delay, offset, wall in (
        (6, 0, 14),
        (12, 0, 14),
        (0, early, 14),
        (12, 0, -2),
    ):
        bounded_crossings.clear()
        q = replace(
            q, position=(0.75, 10.5, offset) if axis else (offset, 10.5, 0.5)
        )
        rows = (p, q, *rows[2:])
        state = MotionState(start, rows)
        wind = {cell: (0, 0, slip) for cell in boxes}
        wind["a"] = (0.125, 1 - wall * u, slip + 1 - 24 * u)
        wind["d"] = (
            (0, 0, slip + 1 - delay * u) if axis else (1 - delay * u, 0, slip)
        )
        opts = dict(
            device=device,
            duration=1.0,
            air_velocity=wind,
            boundaries={
                ("a", 0, 1): "periodic",
                ("d", axis, 1): "open",
                ("a", 2, 1): "deposit",
            },
        )
        admitted = delay == 12 and wall == 14
        enter = route == "occupied" and admitted
        if enter:
            with pytest.raises(ValueError, match="capacity"):
                advance_motion(cluster, state, capacity=1, **opts)
            assert state == MotionState(start, rows)
            bounded_crossings.clear()
        out = advance_motion(cluster, state, capacity=2 if enter else 1, **opts)
        assert out.time == start + 1
        assert [e.record for e in out.events if e.particle == "q"] == [
            replace(q, position=(0.75, 10.5, 1) if axis else (1, 10.5, 0.5))
        ]
        events = [e for e in out.events if e.particle == "p"]
        if route == "turn":
            assert [e.kind for e in events] == ["cross"]
            # The receiving wind is still. A turn before the checkpoint
            # stops both transverse components at that earlier time.
            stop = min(1.0, 1 / (1 - wall * u))
            point = (0.125 * (1 + stop), 1, (1 - 24 * u) * stop)
            assert out.particles == (replace(p, cell="b", position=point),)
        elif not admitted:
            assert [e.kind for e in events] == ["retain"]
            assert (
                out.particles
                == (replace(p, position=(0.25, 1, 1 - 24 * u)),) + rows[2:]
            )
        else:
            assert [e.kind for e in events] == [
                "retain",
                "cross" if enter else "deposit",
            ]
            impact = replace(p, position=(0.25, 1, 1))
            assert events[-1].record == impact
            assert out.particles == (
                (replace(impact, cell="b"), r) if enter else ()
            )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
def test_periodic_secondary_capacity(trace, device, bounded_crossings, start):
    """A late contact admitted by an independent exit still needs a slot."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "b": ((0, 1, 0), (1, 2, 1)),
            "d": ((0, 10, 0), (1, 11, 1)),
        },
    )
    p = tracer("p", "a", (0.125, 0, 0.5))
    q = replace(p, id="q", cell="d", position=(0, 10.5, 0.5))
    r = replace(p, id="r", cell="b", position=(0.5, 1.5, 0.5))
    u = math.ulp(1.0)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        duration=1.0,
        air_velocity={
            "a": (0.125, 1 - 24 * u, slip),
            "b": (0, 0, slip),
            "d": (1 - 12 * u, 0, slip),
        },
        boundaries={("a", 0, 1): "periodic", ("d", 0, 1): "open"},
    )
    state = MotionState(start, (p, q, r))
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, capacity=1, **opts)
    assert state == MotionState(start, (p, q, r))
    retry = advance_motion(cluster, state, capacity=2, **opts)
    assert retry.particles == (replace(p, cell="b", position=(0.25, 1, 0.5)), r)
    assert [(e.particle, e.kind) for e in retry.events] == [
        ("q", "open"),
        ("p", "cross"),
    ]


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("wall", ["open", "deposit"])
@pytest.mark.parametrize("rotate", [False, True])
def test_periodic_slot_after_exit(
    trace, device, bounded_crossings, tmp_path, start, wall, rotate
):
    """A transverse loss after a retain can free the slot before a wrap."""

    def xyz(x, y, z):
        return (z, y, x) if rotate else (x, y, z)

    cluster = _motion_cluster(
        trace,
        {
            "a": (xyz(1, 0, 0), xyz(2, 1, 3)),
            "b": (xyz(0, 0, 0), xyz(1, 1, 3)),
            "c": (xyz(1, -1, 0), xyz(2, 0, 3)),
        },
    )
    p = tracer("p", "a", xyz(2 - 0.59375, 1 - 0.515625, 2.75))
    q = replace(
        p, id="q", cell="c", position=xyz(1.5, -0.5625, 0.5), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        air_velocity={
            "a": (1, 1, slip + 1),
            "b": (0, 0, slip),
            "c": (0, 1, slip),
        },
        boundaries={
            ("a", 2 if rotate else 0, 1): "periodic",
            ("a", 1, 1): wall,
        },
    )
    state = MotionState(start, (p, q))
    full = advance_motion(cluster, state, duration=0.625, capacity=1, **opts)
    cut = advance_motion(cluster, state, duration=0.5, capacity=1, **opts)
    path = tmp_path / "exit.json"
    cut.save(path)
    assert full == advance_motion(
        cluster, MotionState.load(path), duration=0.125, capacity=1, **opts
    )
    assert full.particles == (
        replace(q, cell="a", position=xyz(1.5625, 0.0625, 0.5625)),
    )
    assert [(e.kind, e.record) for e in full.events] == [
        ("retain", replace(p, position=xyz(1.65625, 0.734375, 3))),
        (wall, replace(p, position=xyz(1.921875, 1, 3))),
        ("cross", replace(q, position=xyz(1.5, 0, 0.5))),
    ]
    # A second entrant can use q's slot only once q can enter a.
    bounded_crossings.clear()
    r = replace(q, id="r", cell="e", position=xyz(1.5, -1.5625, 0.5))
    chain = _motion_cluster(
        trace, {**cluster.bounds, "e": (xyz(1, -2, 0), xyz(2, -1, 3))}
    )
    wind = {**opts["air_velocity"], "e": (0, 1, slip)}
    out = advance_motion(
        chain,
        MotionState(start, (p, q, r)),
        duration=0.625,
        capacity=1,
        **{**opts, "air_velocity": wind},
    )
    assert out.particles == (
        *full.particles,
        replace(r, cell="c", position=xyz(1.5, -0.9375, 0.5)),
    )
    for dt in (0.4375, 0.5):
        bounded_crossings.clear()
        early = MotionState(start, (p, replace(q, position=xyz(1.5, -dt, 0.5))))
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, early, duration=0.625, capacity=1, **opts)
        assert not early.events and early.particles[0] == p
        retry = advance_motion(
            cluster, early, duration=0.625, capacity=2, **opts
        )
        elapsed = 0.625 - dt
        assert retry.particles == (
            replace(
                q, cell="a", position=xyz(1.5 + elapsed, elapsed, 0.5 + elapsed)
            ),
        )
        assert [e.kind for e in retry.events if e.kind != "retain"] == [
            "cross",
            wall,
        ]


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("mode", ["ordinary", "wide", "slide"])
def test_periodic_diagonal_entry(
    trace, device, bounded_crossings, tmp_path, start, mode
):
    """At the earlier batch x=1.35 misses the entry patch at x>=1.5."""
    boxes = {
        "a": ((1.5, 0, 0), (2.5, 1, 3)),
        "b": ((0, 0, 0), (1, 1, 3)),
        "c": ((1, -1, 0), (2.5, 0, 3)),
    }
    p = tracer("p", "a", (2.5 - 0.515625, 0.5, 2.75))
    q = replace(
        p, id="q", cell="c", position=(1.1, -0.5625, 0.5), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {"a": (1, 0, slip + 1), "b": (0, 0, slip), "c": (1, 1, slip)}
    rows = (p, q)
    retained = ()
    if mode == "slide":
        boxes.update(
            {"s1": ((0, 5, 0), (2, 6, 1)), "s2": ((0.75, 6, 0), (2, 7, 1))}
        )
        wind.update({"s1": (1, 1, slip), "s2": (0, 0, slip)})
        rows += (replace(p, id="s", cell="s1", position=(0.125, 6, 0.5)),)
        retained = (("s", 1, 1),)
    cluster = _motion_cluster(trace, boxes)
    state = MotionState(start, rows, retained=retained)
    opts = dict(
        device=device, air_velocity=wind, boundaries={("a", 0, 1): "periodic"}
    )
    duration = np.longdouble(0.5625) if mode == "wide" else 0.625
    full = advance_motion(cluster, state, duration=duration, capacity=1, **opts)
    assert [(e.particle, e.kind) for e in full.events[:3]] == [
        ("p", "retain"),
        ("p", "periodic"),
        ("q", "cross"),
    ]
    assert full.events[2].record == replace(q, position=(1.6625, 0, 0.5))
    assert full.particles[:2] == (
        replace(p, cell="b", position=(0, 0.5, 3)),
        replace(q, cell="a", position=(1.1 + duration, 0, duration - 0.0625)),
    )
    if mode == "slide":
        assert full.particles[-1] == replace(
            rows[-1], cell="s2", position=(0.75, 6, 0.5)
        )
    for dt in (0.5, np.longdouble(0.5)):
        bounded_crossings.clear()
        cut = advance_motion(cluster, state, duration=dt, capacity=1, **opts)
        if isinstance(dt, float):
            path = tmp_path / "diagonal.json"
            cut.save(path)
            cut = MotionState.load(path)
        assert full == advance_motion(
            cluster, cut, duration=duration - dt, capacity=1, **opts
        )
    bounded_crossings.clear()
    early = replace(
        state, particles=(p, replace(q, position=(1.1, -0.5, 0.5)), *rows[2:])
    )
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, early, duration=duration, capacity=1, **opts)
    assert not early.events and early.retained == retained
    retry = advance_motion(
        cluster, early, duration=duration, capacity=2, **opts
    )
    assert retry.particles[1] == replace(
        q, cell="a", position=(1.1 + duration, 0, duration)
    )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("wall", [False, True])
def test_periodic_stopped_restart(
    trace, device, bounded_crossings, tmp_path, start, sign, wall
):
    """A retained contact and a JSON restart preserve the receiving wind."""
    a = int(sign < 0)
    cluster = _motion_cluster(
        trace,
        {"a": ((a, 0, 0), (a + 1, 1, 1)), "b": ((1 - a, 0, 0), (2 - a, 1, 1))},
    )
    p = tracer(
        "p", "b", (1 + sign * 0.5, 0.5 + sign * 0.0625, 0.75 if wall else 0.5)
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={
            "a": (0, sign * 0.5, slip + int(wall)),
            "b": (sign, 0, slip),
        },
        boundaries={("b", 0, sign): "periodic", ("a", 1, sign): "open"},
    )
    state = MotionState(start, (p,))
    full = advance_motion(cluster, state, duration=0.875, **opts)
    cut = advance_motion(cluster, state, duration=0.5, **opts)
    path = tmp_path / "stopped.json"
    cut.save(path)
    assert full == advance_motion(
        cluster, MotionState.load(path), duration=0.375, **opts
    )
    z = 1 if wall else 0.5
    assert full.particles == (
        replace(p, cell="a", position=(2 * a, 0.5 + sign * 0.25, z)),
    )
    expected = [("periodic", 0.5)]
    if wall:
        expected.append(("retain", 0.75))
    assert [(e.kind, e.time - start) for e in full.events] == expected
    bounded_crossings.clear()
    full.save(path)
    due = advance_motion(cluster, MotionState.load(path), duration=0.5, **opts)
    assert due == advance_motion(cluster, state, duration=1.375, **opts)
    assert not due.particles
    assert due.events[-1].kind == "open"
    assert due.events[-1].time == start + 1.375
    assert due.events[-1].record == replace(
        p, cell="a", position=(2 * a, 1 - a, z)
    )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
def test_periodic_transverse_patch(trace, device, bounded_crossings, start):
    """The exit patch is independent of whether the next seam fits."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "b": ((1, 0, 0), (2, 1, 1)),
            "left": ((0, 1, 0), (0.4, 11, 1)),
            "right": ((0.4, 1, 0), (2, 11, 1)),
            "c": ((0, 101, 0), (2, 102, 1)),
        },
    )
    p = tracer("p", "a", (0.25, 0.5, 0.5))
    q = replace(p, id="q", cell="c", position=(1, 101.9375, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = {k: (1, 2, slip) for k in cluster.bounds}
    wind.update({"c": (0, 1, slip), "left": (0, 0, slip)})
    for duration in (0.5, 1.0):
        out = advance_motion(
            cluster,
            MotionState(start, (p, q)),
            duration=duration,
            capacity=1,
            device=device,
            air_velocity=wind,
            boundaries={("b", 0, 1): "periodic", ("c", 1, 1): "open"},
        )
        assert out.events[0].time == start + 0.0625
        assert out.events[0].record == replace(p, position=(0.5, 1, 0.5))
        assert out.particles == (
            replace(
                p,
                cell="right",
                position=(0.25 + duration, 0.5 + 2 * duration, 0.5),
            ),
        )


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize(
    "peer_axis,lower", [(0, "patch"), (1, "patch"), (1, "open"), (1, "deposit")]
)
def test_periodic_rounded_outlet(
    trace, device, bounded_crossings, tmp_path, start, peer_axis, lower
):
    """The receiving wind determines which patch a rounded contact reaches."""
    lo = 2.0**50
    boxes = {
        "a": ((0, lo, 0), (1, lo + 1, 2)),
        "b": ((1, lo, 0), (2, lo + 1, 2)),
        "c": ((0, lo + 1, 0), (1, lo + 2, 0.40625)),
        "e": ((0, lo + 1, 0.40625), (1, lo + 2, 2)),
        "d": ((0, lo + 3, 0), (2, lo + 4, 2)),
    }
    if lower != "patch":
        del boxes["c"]
    if peer_axis:
        boxes["d"] = ((0, lo, 3), (2, lo + 1, 4))
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "b", (1.5, lo + 0.5, 0.25))
    point = (1.75, lo + 0.75, 3.5) if peer_axis else (1.75, lo + 3.5, 0.5)
    q = replace(p, id="q", cell="d", position=point)
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={
            "a": (0, 1, slip + 0.5),
            "b": (1, 0, slip),
            "c": (0, 0, slip),
            "e": (0, 0, slip),
            "d": (0, 1, slip) if peer_axis else (1, 0, slip),
        },
        boundaries={("b", 0, 1): "periodic", ("d", peer_axis, 1): "open"},
    )
    if lower != "patch":
        opts["boundaries"]["a", 1, 1] = lower
        del opts["air_velocity"]["c"]
    state = MotionState(start, (p, q))
    solo = advance_motion(
        cluster, MotionState(start, (p,)), duration=0.875, **opts
    )
    full = advance_motion(cluster, state, duration=0.875, **opts)
    cut = advance_motion(cluster, state, duration=0.5, **opts)
    path = tmp_path / "rounded.json"
    cut.save(path)
    resumed = advance_motion(
        cluster, MotionState.load(path), duration=0.375, **opts
    )
    assert (
        full.particles
        == solo.particles
        == (replace(p, cell="e", position=(0, lo + 1, 0.4375)),)
    )
    assert resumed.events[-1] == solo.events[-1]
    assert resumed.events[-1].time == start + 0.875
    if peer_axis and start == 2.0**48:
        # The peer remains in the same batch. Only the reported clock
        # changes, never the patch, physical coordinates or inventory.
        wrap, peer, crossing = resumed.events
        assert full.events == (wrap, replace(crossing, time=start + 0.25), peer)
        assert replace(full, events=resumed.events) == resumed
    else:
        assert full == resumed
    bounded_crossings.clear()
    wide = advance_motion(cluster, state, duration=np.longdouble(0.875), **opts)
    assert wide.particles[0].cell == "a"
    assert wide.particles[0].position[2] == 0.4375
    end = advance_motion(cluster, state, duration=np.longdouble(1), **opts)
    assert end.particles == (replace(p, cell="e", position=(0, lo + 1, 0.5)),)


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("peer", [False, True])
@pytest.mark.parametrize("duration", [0.8125, 1.375])
def test_periodic_transverse_outlet(
    trace, device, bounded_crossings, tmp_path, start, sign, peer, duration
):
    """The outlet needs 1.375 s even when the next wrap is out of reach."""
    cluster = _motion_cluster(
        trace, {"a": ((0, 0, 0), (1, 1, 1)), "d": ((0, 3, 0), (1, 4, 1))}
    )
    p = tracer("p", "a", (0.5, 0.5 - sign * 0.1875, 0.5))
    q = replace(
        p, id="q", cell="d", position=(0.75, 3.5, 0.5), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={"a": (sign, sign * 0.5, slip), "d": (1, 0, slip)},
        boundaries={
            ("a", 0, sign): "periodic",
            ("a", 1, sign): "open",
            ("d", 0, 1): "open",
        },
    )
    state = MotionState(start, (p, q) if peer else (p,))
    full = advance_motion(cluster, state, duration=duration, **opts)
    cut = advance_motion(cluster, state, duration=0.5, **opts)
    side = (1 + sign) / 2
    assert cut.particles == (
        replace(p, position=(1 - side, 0.5 + sign * 0.0625, 0.5)),
    )
    path = tmp_path / "outlet.json"
    cut.save(path)
    assert full == advance_motion(
        cluster, MotionState.load(path), duration=duration - 0.5, **opts
    )
    assert full.time == start + duration
    assert [e.record for e in full.events if e.particle == "q"] == (
        [replace(q, position=(1, 3.5, 0.5))] if peer else []
    )
    events = [e for e in full.events if e.particle == "p"]
    assert events[0].kind == "periodic"
    assert events[0].time == start + (0.25 if peer else 0.5)
    if duration < 1.375:
        assert len(events) == 1
        assert full.particles == (
            replace(
                p, position=(0.5 - sign * 0.1875, 0.5 + sign * 0.21875, 0.5)
            ),
        )
    else:
        assert not full.particles
        assert [(e.kind, e.time, e.record) for e in events[1:]] == [
            (
                "open",
                start + 1.375,
                replace(p, position=(0.5 + sign * 0.375, side, 0.5)),
            )
        ]


@pytest.mark.parametrize("mode", ["open", "retain", "split"])
@pytest.mark.parametrize("duration", [0.8, 1.375, 1.4, 1.5])
def test_periodic_shifted_outlet(
    trace, device, bounded_crossings, tmp_path, mode, duration
):
    """The unrounded flight reaches a partial opening before the next lap."""
    boxes = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "b": ((0.75, 1, 0), (1, 2, 1)),
        "d": ((0, 3, 0), (1, 4, 1)),
    }
    if mode == "split":
        boxes["c"] = ((0, 1, 0), (0.75, 2, 1))
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "a", (0.5, 0.3125, 0.5))
    q = replace(
        p, id="q", cell="d", position=(0.75, 3.5, 0.5), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={
            "a": (1, 0.5, slip),
            "b": (0, 0, slip),
            "c": (0, 0, slip),
            "d": (1, 0, slip),
        },
        boundaries={
            ("a", 0, 1): "periodic",
            ("a", 1, 1): "retain" if mode == "split" else mode,
            ("d", 0, 1): "open",
        },
    )
    start = 2.0**47 if duration == 0.8 else 2.0**48
    state = MotionState(start, (p, q))
    full = advance_motion(cluster, state, duration=duration, **opts)
    cut = advance_motion(cluster, state, duration=0.5, **opts)
    path = tmp_path / "wrap.json"
    cut.save(path)
    assert full == advance_motion(
        cluster, MotionState.load(path), duration=duration - 0.5, **opts
    )
    assert full.time == start + duration
    if duration == 0.8:
        # The absolute endpoint leaves 0.8125 s of travel.
        assert full.particles == (replace(p, position=(0.3125, 0.71875, 0.5)),)
        assert [e.kind for e in full.events] == ["periodic", "open"]
        return
    assert full.particles == (replace(p, cell="b", position=(0.875, 1, 0.5)),)
    assert [(e.kind, e.record) for e in full.events] == [
        ("periodic", replace(p, position=(1, 0.5625, 0.5))),
        ("open", replace(q, position=(1, 3.5, 0.5))),
        ("cross", replace(p, position=(0.875, 1, 0.5))),
    ]
    assert full.events[-1].time == start + 1.375


@pytest.mark.parametrize("start", [2.0**47, 2.0**48])
@pytest.mark.parametrize("upper", [0.45, 0.5])
def test_periodic_partial_peer(trace, device, bounded_crossings, start, upper):
    """A simultaneous exit cannot place a late hit at the seam launch."""
    lo = 2.0**50
    cluster = _motion_cluster(
        trace,
        {
            "a": ((lo, 0, 0), (lo + 1, 1, 1)),
            "b": ((lo + 1, 0, 0), (lo + 2, upper, 1)),
            "src": ((lo + 1, 0.5, 0), (lo + 2, 1, 1)),
            "f": ((lo, 5, 0), (lo + 2, 6, 1)),
        },
    )
    p = tracer("p", "src", (lo + 1.5, 0.6, 0.5))
    q = replace(p, id="q", cell="f", position=(lo + 1.75, 5.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        duration=1.375,
        air_velocity={
            "a": (1, -0.125, slip),
            "b": (0, 0, slip),
            "src": (1, 0, slip),
            "f": (0, 1, slip),
        },
        boundaries={
            ("src", 0, 1): "periodic",
            ("a", 0, 1): "periodic",
            ("f", 1, 1): "open",
        },
    )
    solo = advance_motion(cluster, MotionState(start, (p,)), **opts)
    out = advance_motion(cluster, MotionState(start, (p, q)), **opts)
    expected = "a" if upper == 0.45 else "b"
    assert (
        out.particles
        == solo.particles
        == (replace(p, cell=expected, position=(lo + 1, 0.490625, 0.5)),)
    )
    assert [e.kind for e in out.events if e.particle == "p"] == (
        ["periodic"] if upper == 0.45 else ["periodic", "cross"]
    )
    assert [e.record for e in out.events if e.kind == "open"] == [
        replace(q, position=(lo + 1.75, 6, 0.5))
    ]


@pytest.mark.parametrize("vy", [-0.5, 0.5])
def test_periodic_fallback_at_batch(trace, device, bounded_crossings, vy):
    """Use the patch at the grouped position, even for transverse motion."""
    lo = 2.0**50
    cluster = _motion_cluster(
        trace,
        {
            "a": ((lo, 0, 0), (lo + 1, 1, 1)),
            "b": ((lo + 1, 0.5, 0), (lo + 2, 1, 1)),
        },
    )
    p = tracer("p", "a", (lo + 0.5, 0.5 - 0.5 * vy, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    out = advance_motion(
        cluster,
        MotionState(2.0**48, (p,)),
        duration=0.375,
        device=device,
        capacity=1,
        air_velocity={"a": (1, vy, slip), "b": (0, 0, slip)},
        boundaries={("a", 0, 1): "periodic", ("b", 0, 1): "periodic"},
    )
    # Both projected impacts are at y=0.5. Only the descending path
    # is already on the shared patch at the rounded checkpoint.
    assert [e.kind for e in out.events] == (["cross"] if vy < 0 else [])
    assert out.particles == (
        replace(
            p,
            cell="b" if vy < 0 else "a",
            position=(lo + 1, 0.5 - 0.125 * vy, 0.5),
        ),
    )


@pytest.mark.parametrize("upper", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("shadow", [False, True])
def test_periodic_shared_patch(trace, device, bounded_crossings, upper, shadow):
    """A shared patch takes precedence over a periodic fallback."""
    lo = 2.0**50
    cluster = _motion_cluster(
        trace,
        {
            "a": ((lo, 0, 0), (lo + 1, 1, 1)),
            "b": ((lo + 1, 0, 0), (lo + 2, upper, 1)),
            "c": ((lo, -1, 0), (lo + 1, 0, 1)),
        },
    )
    p = tracer("p", "a", (lo + 0.5, 0.5, 0.5))
    q = replace(p, id="q", cell="c", position=(lo + 0.25, -0.375, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    boundaries = {("b", 0, 1): "periodic"}
    if shadow:
        boundaries["a", 0, 1] = "periodic"
    opts = dict(
        device=device,
        duration=0.375,
        capacity=1,
        air_velocity={"a": (1, 0, slip), "b": (0, 0, slip), "c": (0, 1, slip)},
        boundaries=boundaries,
    )
    start = 2.0**48
    state = MotionState(start, (p, q))
    if upper < 0.5:
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(cluster, state, **opts)
        assert state == MotionState(start, (p, q))
        if shadow:
            out = advance_motion(cluster, MotionState(start, (p,)), **opts)
            assert not out.events
            assert out.particles == (replace(p, position=(lo + 1, 0.5, 0.5)),)
        return
    out = advance_motion(cluster, state, **opts)
    assert [(e.particle, e.kind, e.destination) for e in out.events] == [
        ("p", "cross", "b"),
        ("q", "cross", "a"),
    ]
    assert out.particles == (
        replace(p, cell="b", position=(lo + 1, 0.5, 0.5)),
        replace(q, cell="a", position=(lo + 0.25, 0, 0.5)),
    )


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("wall", [None, "retain", "open", "cross"])
def test_periodic_receiving_wind(trace, device, bounded_crossings, start, wall):
    """Travel starts at the wrap even when the normal wind stops."""
    height = 4.0 if wall is None else 1.0
    boxes = {
        "a": ((0, 0, 0), (1, height, 1)),
        "b": ((1, 0, 0), (2, height, 1)),
        "d": ((0, 5, 0), (2, 6, 1)),
    }
    rules = {("b", 0, 1): "periodic", ("d", 0, 1): "open"}
    if wall == "cross":
        boxes["c"] = ((0, 1, 0), (1, 3, 1))
    elif wall:
        rules["a", 1, 1] = wall
    cluster = _motion_cluster(trace, boxes)
    p = tracer("p", "b", (1.5, 0.25, 0.5))
    q = replace(p, id="q", cell="d", position=(1.75, 5.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={
            "a": (0, 2, slip),
            "b": (1, 0, slip),
            "c": (0, 1, slip),
            "d": (1, 0, slip),
        },
        boundaries=rules,
    )
    state = MotionState(start, (p, q))
    full = advance_motion(cluster, state, duration=1.0, **opts)
    cut = advance_motion(cluster, state, duration=0.5, **opts)
    assert cut.particles == (replace(p, cell="a", position=(0, 0.25, 0.5)),)
    assert full == advance_motion(cluster, cut, duration=0.5, **opts)
    events = [e for e in full.events if e.particle == "p"]
    assert events[0].kind == "periodic"
    if wall:
        assert [(e.kind, e.time - start) for e in events[1:]] == [(wall, 0.875)]
    if wall == "open":
        assert not full.particles
    else:
        cell = "c" if wall == "cross" else "a"
        y = {None: 1.25, "cross": 1.125, "retain": 1.0}[wall]
        assert full.particles == (replace(p, cell=cell, position=(0, y, 0.5)),)


@pytest.mark.parametrize("peer", [True, False])
@pytest.mark.parametrize("vx", [0.0, 0.2])
def test_periodic_outlet_not_reached(
    trace, device, bounded_crossings, peer, vx
):
    """Neither wind component reaches another wall after the transfer."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (0.5, 17, 1)),
            "b": ((1, 0, 0), (2, 17, 1)),
            "d": ((0, 18, 0), (2, 19, 1)),
        },
    )
    p = tracer("p", "b", (1.5, 0, 0.5))
    q = replace(p, id="q", cell="d", position=(1.75, 18.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    start = 2.0**47
    full = advance_motion(
        cluster,
        MotionState(start, (p, q) if peer else (p,)),
        duration=1.65,
        device=device,
        capacity=1,
        air_velocity={
            "a": (vx, 10, slip),
            "b": (1, 0, slip),
            "d": (1, 0, slip),
        },
        boundaries={
            ("b", 0, 1): "periodic",
            ("d", 0, 1): "open",
            ("a", 1, 1): "open",
        },
    )
    assert full.time - start == 1.65625
    assert full.particles == (
        replace(p, cell="a", position=(vx * 1.15625, 11.5625, 0.5)),
    )
    assert [e.kind for e in full.events if e.particle == "p"] == ["periodic"]


@pytest.mark.parametrize("exit_time", [0.25, 1.25])
@pytest.mark.parametrize("duration", [1.0, 2.0])
def test_periodic_transverse_wind(
    trace, device, bounded_crossings, exit_time, duration
):
    """Time in the faster cell is independent of another particle's exit."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 100, 1)),
            "b": ((1, 0, 0), (2, 100, 1)),
            "c": ((0, 101, 0), (2, 102, 1)),
        },
    )
    p = tracer("p", "a", (0.5, 0.0, 0.5))
    q = replace(p, id="q", cell="c", position=(2 - exit_time, 101.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    out = advance_motion(
        cluster,
        MotionState(2.0**47, (p, q)),
        duration=duration,
        device=device,
        capacity=1,
        air_velocity={"a": (1, 0, slip), "b": (1, 10, slip), "c": (1, 0, slip)},
        boundaries={("b", 0, 1): "periodic", ("c", 0, 1): "open"},
    )
    events = [e for e in out.events if e.particle == "p"]
    if duration == 1:
        assert out.particles[0] == replace(
            p, cell="b", position=(1.5, 5.0, 0.5)
        )
        assert len(events) == 1
    else:
        assert out.particles == (replace(p, position=(0.5, 10.0, 0.5)),)
        assert [e.kind for e in events] == ["cross", "periodic"]
        assert events[1].record.position == (2.0, 10.0, 0.5)


@pytest.mark.parametrize("duration", [2.0, np.longdouble(2)])
@pytest.mark.parametrize("vx, vy", [(1, 1), (1, 2), (2, 1)])
def test_competing_periodic_axes(
    trace, device, bounded_crossings, vx, vy, duration
):
    """Resolve a corner before allowing the next lap on either axis."""
    p = tracer("p", "0", (0.5, 0.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    start = 2.0**48
    out = advance_motion(
        column(trace, (1, 1, 1)),
        MotionState(start, (p,)),
        duration=duration,
        device=device,
        capacity=1,
        air_velocity=(vx, vy, slip),
        boundaries={("0", 0, 1): "periodic", ("0", 1, 1): "periodic"},
    )
    assert out.particles == (p,)
    assert [(e.time - start, e.axis) for e in out.events] == sorted(
        ((i + 0.5) / speed, axis)
        for axis, speed in enumerate((vx, vy))
        for i in range(2 * speed)
    )


@pytest.mark.parametrize(
    "start, duration",
    [(2.0**48, 0.5), (2.0**48, 2.0), (2.0**52, 1.0), (2.0**52, 2.0)],
)
@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.parametrize(
    "vx, vy, x",
    [(1, 0, 0.484375), (1, 0, 0.5), (2, 1, 0.5), (1, 2, 0.5), (1, 1, 0.5)],
)
def test_periodic_motion_with_slide(
    trace, device, bounded_crossings, start, duration, extended, vx, vy, x
):
    """A real slide in a separate cell leaves periodic travel unchanged."""
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0, 0, 0), (1, 1, 1)),
            "d": ((0, 2, 0), (0.5, 4, 1)),
            "e": ((0.5, 3, 0), (1, 4, 1)),
        },
    )
    p = tracer("p", "a", (x, 0.5, 0.5))
    q = replace(
        p, id="q", cell="d", position=(0.5, 2.75, 0.5), count=7, charge=3
    )
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    span = np.longdouble(duration) if extended else duration
    out = advance_motion(
        cluster,
        MotionState(start, (p, q), retained=(("q", 0, 1),)),
        duration=span,
        device=device,
        capacity=1,
        air_velocity={
            "a": (vx, vy, slip),
            "d": (1, 1, slip),
            "e": (0, 0, slip),
        },
        boundaries={("a", 0, 1): "periodic", ("a", 1, 1): "periodic"},
    )
    assert out.time == start + span
    assert not out.retained
    assert out.particles == (
        replace(
            p,
            position=((x + duration * vx) % 1, (0.5 + duration * vy) % 1, 0.5),
        ),
        replace(q, cell="e", position=(0.5, 3.0, 0.5)),
    )
    expected = sorted(
        ((i + 1 - p.position[axis]) / speed, axis)
        for axis, speed in enumerate((vx, vy))
        for i in range(int(p.position[axis] + duration * speed))
    )
    assert [(e.time, e.axis) for e in out.events if e.particle == "p"] == [
        (start + t, a) for t, a in expected
    ]
    assert [
        (e.time, e.destination) for e in out.events if e.particle == "q"
    ] == [(start + 0.25, "e")]


@pytest.mark.parametrize("start", [0.0, 2.0**47, 2.0**48])
@pytest.mark.parametrize("shared", [False, True])
def test_periodic_intermediate_position(
    trace, device, bounded_crossings, start, shared
):
    """A grouped launch cannot overshoot the next transverse patch."""
    bounds = {
        "a": ((0, 0, 0), (1, 1, 1)),
        "d": ((0, 3, 0), (1, 4, 1)),
    }
    if shared:
        bounds["b"] = ((0, 1, 0), (1, 2, 1))
    cluster = _motion_cluster(trace, bounds)
    p = tracer("p", "a", (0.5, 0.3125, 0.5))
    q = replace(p, id="q", cell="d", position=(0.75, 3.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=1,
        air_velocity={
            "a": (1, 0.5, slip),
            "b": (0, 0, slip),
            "d": (1, 0, slip),
        },
        boundaries={
            ("a", 0, 1): "periodic",
            ("b" if shared else "a", 1, 1): "periodic",
            ("d", 0, 1): "open",
        },
    )
    state = MotionState(start, (p, q))
    full = advance_motion(cluster, state, duration=2.0, **opts)
    bounded_crossings.clear()
    mid = advance_motion(cluster, state, duration=0.5, **opts)
    assert full == advance_motion(cluster, mid, duration=1.5, **opts)
    wraps = [e for e in full.events if e.particle == "p"]
    assert wraps[0].record == replace(p, position=(1.0, 0.5625, 0.5))
    assert wraps[1].record == replace(p, position=(0.875, 1.0, 0.5))
    assert wraps[1].time == start + 1.375
    expected = [(0, "periodic", "a")]
    if shared:
        expected.append((1, "cross", "b"))
        assert full.particles == (replace(wraps[1].record, cell="b"),)
    else:
        expected.extend([(1, "periodic", "a"), (0, "periodic", "a")])
        assert wraps[2].time == start + 1.5
        assert wraps[2].record == replace(p, position=(1.0, 0.0625, 0.5))
        assert full.particles == (p,)
    assert [(e.axis, e.kind, e.destination) for e in wraps] == expected


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("departure", [0.515625, 0.546875])
@pytest.mark.parametrize("retain", [False, True])
def test_excluded_periodic_departure(
    trace, device, bounded_crossings, capacity, departure, retain
):
    """Keep the slot through a retain even when the exit rounds down."""
    cluster = _motion_cluster(
        trace,
        {
            "b": ((0, 0, 0), (1, 1, 1)),
            "a": ((1, 0, 0), (5, 1, 1)),
            "c": ((1, -1, 0), (5, 0, 1)),
        },
    )
    p = tracer("p", "a", (5 - departure, 0.75, 0.5))
    q = tracer("q", "c", (2.0, -0.5625, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        device=device,
        capacity=capacity,
        air_velocity={
            "a": (1, int(retain), slip),
            "b": (0, 0, slip),
            "c": (0, 1, slip),
        },
        boundaries={("a", 0, 1): "periodic"},
    )
    start = 2.0**48
    state = MotionState(start, (p, q))
    out = advance_motion(cluster, state, duration=0.5, **opts)
    assert [(e.particle, e.kind, e.time - start) for e in out.events] == (
        [("p", "retain", 0.25)] if retain else []
    )
    assert out.particles == (
        replace(p, position=(5.5 - departure, 1.0 if retain else 0.75, 0.5)),
        replace(q, position=(2.0, -0.0625, 0.5)),
    )
    if capacity == 1:
        early = replace(q, position=(2.0, -0.5, 0.5))
        with pytest.raises(ValueError, match="capacity"):
            advance_motion(
                cluster, MotionState(start, (p, early)), duration=0.5, **opts
            )
    if not retain:
        retry = advance_motion(cluster, state, duration=0.5625, **opts)
        assert [e.destination for e in retry.events] == ["b", "a"]
    assert state == MotionState(start, (p, q))


def test_periodic_endpoint_capacity(trace, device, bounded_crossings):
    """A genuine endpoint entry needs a slot. Retry from the same state."""
    cluster = column(trace, (2, 1, 1))
    p = tracer("p", "1", (1.5, 0.5, 0.5))
    q = replace(
        p, id="q", cell="0", position=(0.25, 0.5, 0.5), count=7, charge=3
    )
    state = MotionState(2.0**48, (p, q))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        duration=0.5,
        air_velocity={"1": (1, 0, slip), "0": (0, 0, slip)},
        boundaries={("1", 0, 1): "periodic"},
        device=device,
    )
    with pytest.raises(ValueError, match="capacity"):
        advance_motion(cluster, state, capacity=1, **opts)
    assert state == MotionState(2.0**48, (p, q))
    result = advance_motion(cluster, state, capacity=2, **opts)
    assert result.particles == (
        replace(p, cell="0", position=(0.0, 0.5, 0.5)),
        q,
    )
    assert len(result.events) == 1
    assert result.events[0].time == result.time == state.time + 0.5


@pytest.mark.parametrize("with_slide", [False, True])
def test_periodic_flights_at_clock_limit(
    trace, device, monkeypatch, with_slide
):
    """Wrap five times without restarting a flight from a rounded time."""
    limit = sys.float_info.max
    tick = math.ulp(limit)
    cluster = _motion_cluster(
        trace,
        {
            "a": ((0.0, 0.0, 0.0), (0.25, 1.0, 1.0)),
            "d": ((0.0, 2.0, 0.0), (0.125, 4.0, 1.0)),
            "e": ((0.125, 3.0, 0.0), (0.25, 4.0, 1.0)),
        },
    )
    p = tracer("p", "a", (0.0, 0.5, 0.5))
    r = tracer("r", "d", (0.125, 2.5, 0.5))
    slip = get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    cross = parcel_motion._cross_faces
    batches = 0

    def bounded_cross(*args, **kwargs):
        nonlocal batches
        batches += 1
        # Limit the loop even if a wrap incorrectly resets its epoch.
        assert batches <= 6
        return cross(*args, **kwargs)

    monkeypatch.setattr(parcel_motion, "_cross_faces", bounded_cross)
    end = advance_motion(
        cluster,
        MotionState(
            limit - tick,
            (p, r) if with_slide else (p,),
            retained=(("r", 0, 1),) if with_slide else (),
        ),
        air_velocity={
            "a": (1 / tick, 0.0, slip),
            "d": (1.0, 1 / tick, slip),
            "e": (0.0, 0.0, slip),
        },
        capacity=1,
        boundaries={("a", 0, 1): "periodic"},
        duration=tick,
        device=device,
    )
    # The fifth arrival rounds to the limit. The sixth would overflow.
    wraps = [e for e in end.events if e.particle == "p"]
    assert [e.kind for e in wraps] == ["periodic"] * 5
    assert wraps[-1].time == end.time == limit
    assert end.particles[0] == p


def test_motion_exit_before_overflowing_interval(trace, device):
    """Select a finite flight when the endpoint difference overflows."""
    duration = sys.float_info.max
    epoch = -1.5 * math.ulp(duration)
    end = _unit_flight(trace, device, epoch, duration)
    assert end.time == epoch + duration
    assert not end.particles
    assert end.events[0].time == epoch + 0.5
    assert end.events[0].record.position[0] == 1.0


def test_corner_crosses_adjacent_faces(trace, device):
    """Resolve simultaneous corner events through oriented shared faces."""
    cluster = column(trace, (2, 2, 1))
    p = tracer("a", "0", (0.5, 0.5, 0.5))
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=0.5,
        air_velocity=(1.0, 1.0, 0.0),
        capacity=1,
        device=device,
    )
    assert [e.time for e in end.events] == [0.5, 0.5]
    assert [(e.axis, e.source, e.destination) for e in end.events] == [
        (0, "0", "2"),
        (1, "2", "3"),
    ]


def test_retained_contact_restart_and_separating_geometry(trace, device):
    """Keep a retaining contact once and require explicit new shared faces."""
    c = column(trace, (2, 1, 1))
    p = tracer("A", "1", (1.5, 0.5, 0.5))
    opts = dict(air_velocity=(1.0, 0, 0), capacity=1, device=device)
    contact = advance_motion(c, MotionState(0.0, (p,)), duration=0.5, **opts)
    later = advance_motion(c, contact, duration=0.25, **opts)
    assert len(later.events) == len(contact.events) == 1
    boxes = {"0": ((0, 0, 0), (1, 1, 1)), "1": ((1.1, 0, 0), (2.1, 1, 1))}
    separated = ParcelCluster.custom(c.traces, centers=c.centers, bounds=boxes)
    assert not separated.faces
    rebound = later.rebind_geometry(separated)
    end = advance_motion(separated, rebound, duration=0.25, **opts)
    assert end.particles[0].position[0] == 2.1


@pytest.mark.parametrize(
    ("destination_wind", "boundary", "final_x", "events"),
    [
        (-1.0, "retain", 0.75, ["retain", "cross"]),
        (1.0, "retain", 1.0, ["retain", "cross"]),
        (1.0, "open", None, ["retain", "cross", "open"]),
    ],
)
def test_sliding_contact_across_cells(
    trace, device, destination_wind, boundary, final_x, events
):
    """A sliding particle obeys the velocity and wall policy of its new cell."""
    cluster = column(trace, (1, 2, 1))
    start = MotionState(0.0, (tracer("A", "0", (0.75, 0.5, 0.5)),))
    opts = dict(
        air_velocity={"0": (1.0, 1.0, 0.0), "1": (destination_wind, 1.0, 0.0)},
        boundaries={("1", 0, 1): boundary},
        capacity=1,
        device=device,
    )
    full = advance_motion(cluster, start, duration=0.75, **opts)
    at_face = advance_motion(cluster, start, duration=0.5, **opts)
    resumed = advance_motion(cluster, at_face, duration=0.25, **opts)
    assert [e.kind for e in full.events] == events
    assert [e.time for e in full.events[:2]] == [0.25, 0.5]
    assert full.events == resumed.events
    assert full.retained == resumed.retained
    if final_x is None:
        assert full.particles == resumed.particles == ()
        assert full.events[-1].time == 0.5
    else:
        np.testing.assert_allclose(
            full.particles[0].position,
            resumed.particles[0].position,
            atol=1e-15,
        )
        assert full.particles[0].position[:2] == (final_x, 1.25)
