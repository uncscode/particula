"""Analytical geometry, trajectory and extensive-inventory checks for parcels."""

from collections import Counter
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import warp as wp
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

# Absolute roundoff allowance for metre-scale float64 trajectories and times.
KINEMATIC_ATOL = 1e-13


def _custom_cluster(trace, bounds):
    centers = {
        key: (np.asarray(lower) + upper) / 2
        for key, (lower, upper) in bounds.items()
    }
    return ParcelCluster.custom(
        {key: replace(trace, parcel_id=key) for key in bounds},
        centers=centers,
        bounds=bounds,
    )


def test_geometric_volumes_use_all_three_side_lengths(trace):
    """A cell's spatial volume is its translated cuboid volume in m³."""
    cluster = _custom_cluster(
        trace,
        {
            "wide": ((-4.0, 2.0, -3.0), (0.0, 5.0, 2.0)),
            "thin": ((0.0, 2.0, -3.0), (0.5, 5.0, 2.0)),
        },
    )

    assert cluster.geometric_volumes == {"wide": 60.0, "thin": 7.5}


def test_regular_grid_places_anisotropic_cells_in_physical_axes(trace):
    """Unequal metre widths set each cell's lower corner and midpoint."""
    cluster = ParcelCluster.regular(
        {key: replace(trace, parcel_id=key) for key in "dcba"},
        shape=(2, 1, 2),
        widths=(2.0, 0.5, 4.0),
    )

    assert cluster.bounds == {
        "d": ((0.0, 0.0, 0.0), (2.0, 0.5, 4.0)),
        "c": ((0.0, 0.0, 4.0), (2.0, 0.5, 8.0)),
        "b": ((2.0, 0.0, 0.0), (4.0, 0.5, 4.0)),
        "a": ((2.0, 0.0, 4.0), (4.0, 0.5, 8.0)),
    }
    assert cluster.centers == {
        "d": (1.0, 0.25, 2.0),
        "c": (1.0, 0.25, 6.0),
        "b": (3.0, 0.25, 2.0),
        "a": (3.0, 0.25, 6.0),
    }


def test_geometry_requires_positive_area_for_a_shared_face(trace):
    """A 2 m by 2 m patch connects cells; edge and point contacts do not."""
    cluster = _custom_cluster(
        trace,
        {
            "right": ((0.0, 1.0, 0.0), (3.0, 3.0, 4.0)),
            "left": ((-2.0, 0.0, -1.0), (0.0, 4.0, 2.0)),
            "edge": ((0.0, 4.0, 0.0), (3.0, 5.0, 4.0)),
            "corner": ((0.0, 4.0, -3.0), (3.0, 5.0, -1.0)),
        },
    )

    assert cluster.faces == (("left", "right", 0),)


def test_rebind_geometry_uses_bounds_at_checkpoint_time(trace):
    """Updated boxes translate by mesh velocity times absolute seconds."""
    mesh = (1.5, -0.5, 0.25)
    particle = Particle(
        "p", "cell", (8.0, -1.0, 1.0), 1e-6, 1000.0, 1.0, (4e-15,), 0.0
    )
    checkpoint = MotionState(4.0, (particle,))
    cluster = _custom_cluster(
        trace, {"cell": ((1.0, 0.0, -1.0), (3.0, 2.0, 1.0))}
    )

    # At 4 s this box is [7, 9] × [-2, 0] × [0, 2] metres in world coordinates.
    rebound = checkpoint.rebind_geometry(cluster, mesh_velocity=mesh)
    assert rebound.particles == (particle,)
    assert rebound.time == 4.0

    excluded = replace(
        checkpoint, particles=(replace(particle, position=(2.0, 1.0, 0.0)),)
    )
    with pytest.raises(ValueError, match="excludes a live particle"):
        excluded.rebind_geometry(cluster, mesh_velocity=mesh)


@pytest.mark.parametrize(
    ("y", "expected"), [(2.0, "b_upper"), (1.0, "a_lower")]
)
def test_negative_periodic_destination_matches_transverse_patch(
    trace, y, expected
):
    """At y=1 m both patches have area, so the smallest ID wins the tie."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0.0, 0.0, 0.0), (2.0, 3.0, 2.0)),
            "b_upper": ((5.0, 1.0, 0.0), (7.0, 3.0, 2.0)),
            "a_lower": ((4.0, 0.0, 0.0), (7.0, 1.0, 2.0)),
        },
    )

    assert parcel_motion._destination(
        cluster,
        "source",
        0,
        -1,
        np.array([0.0, y, 0.75]),
        {name: np.asarray(box) for name, box in cluster.bounds.items()},
        periodic=True,
    ) == (expected, 7.0)


@pytest.mark.parametrize("y", [0.0, np.nextafter(1.0, 2.0), 1.5])
def test_periodic_point_must_lie_on_a_shared_patch(trace, y):
    """Reject an edge at y=0 and gaps even one float beyond the patch."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((1, 0, 0), (2, 2, 1)),
            "edge": ((0, -1, 0), (1, 0, 1)),
            "patch": ((0, 0.5, 0), (1, 1, 1)),
        },
    )
    with pytest.raises(ValueError, match="unpaired periodic face"):
        parcel_motion._destination(
            cluster,
            "source",
            0,
            1,
            np.array([2.0, y, 0.5]),
            {name: np.asarray(box) for name, box in cluster.bounds.items()},
            periodic=True,
        )


@pytest.mark.parametrize("vy", [-5.5, 5.5, 5.5 - 1e-13])
def test_periodic_corner_bounds_roundoff_before_first_crossing(
    trace, device, vy
):
    """At 5.5 m/s the simultaneous y hit rounds just past the source rim."""
    source = ((-0.25, -0.1, 0), (0.1, 0.1, 1))
    receiver = ((-1, -0.2, 0), (-0.5, 0.2, 1))
    cluster = _custom_cluster(trace, {"source": source, "receiver": receiver})
    particle = Particle(
        "p", "source", (0.0, 0.0, 0.5), 1e-6, 1000.0, 1.0, (4e-15,), 0.0
    )
    result = advance_motion(
        cluster,
        MotionState(0.0, (particle,)),
        duration=0.03,
        air_velocity={"source": (5.5, vy, 0), "receiver": (0, 0, 0)},
        boundaries={("source", 0, 1): "periodic"},
        capacity=1,
        device=device,
    )
    (event,) = result.events
    assert (event.axis, event.kind, event.destination) == (
        0,
        "periodic",
        "receiver",
    )
    assert event.time == pytest.approx(0.1 / 5.5, rel=0, abs=KINEMATIC_ATOL)
    # The slightly slower y motion is grouped with x but still inside.
    y = np.copysign(0.1, vy) if abs(vy) == 5.5 else vy * (0.1 / 5.5)
    assert event.record.position[:2] == (0.1, y)
    assert result.particles[0].position[:2] == (-1, y)
    assert not result.retained


@pytest.mark.parametrize("lower", ["a", "z"])
@pytest.mark.parametrize("sign", [1, -1])
def test_periodic_slide_ignores_edge_only_cell(
    trace, device, tmp_path, lower, sign
):
    """A shelf-floor contact wraps into the updraft above the lower cell."""
    shelf, target = (1, 0) if sign > 0 else (0, 1)
    cluster = _custom_cluster(
        trace,
        {
            "shelf": ((shelf, 0, 1), (shelf + 1, 1, 2)),
            "upper": ((target, 0, 1), (target + 1, 1, 2)),
            lower: ((target, 0, 0), (target + 1, 1, 1)),
        },
    )
    mass = 4 * np.pi * (5e-6) ** 3 * 1000 / 3
    particle = Particle(
        "p",
        "shelf",
        (1 + sign * 0.2, 0.5, 1.001),
        5e-6,
        1000.0,
        5.0,
        (0.3 * mass, 0.7 * mass),
        -4.0,
    )
    start = MotionState(0.0, (particle,))
    opts = dict(
        air_velocity={
            "shelf": (sign, 0, 0),
            "upper": (0, 0, 0.01),
            lower: (0, 0, 0),
        },
        boundaries={
            ("shelf", 0, sign): "periodic",
            ("upper", 0, -sign): "periodic",
            ("upper", 2, 1): "open",
            (lower, 2, -1): "deposit",
        },
        temperature=290.0,
        pressure=100000.0,
        device=device,
    )
    full = advance_motion(cluster, start, duration=400.0, capacity=1, **opts)
    assert not full.particles and not full.retained
    assert [(e.kind, e.source, e.destination) for e in full.events] == [
        ("retain", "shelf", "shelf"),
        ("periodic", "shelf", "upper"),
        ("open", "upper", None),
    ]
    # Settle 1 mm, wrap after 0.8 m, then rise 1 m against terminal slip.
    np.testing.assert_allclose(
        [e.time for e in full.events],
        [0.324751, 0.8, 145.293753],
        rtol=0,
        atol=5e-7,
    )
    outlet = full.events[-1].record
    assert outlet.count == 5 and outlet.count * outlet.charge == -20
    np.testing.assert_allclose(
        outlet.count * np.array(outlet.masses),
        [1.5 * mass, 3.5 * mass],
        rtol=1e-15,
        atol=0,
    )

    contact = advance_motion(cluster, start, duration=0.6, capacity=1, **opts)
    assert contact.retained == (("p", 2, -1),)
    contact.save(tmp_path / "slide.json")
    restored = MotionState.load(tmp_path / "slide.json")
    with pytest.raises(ValueError, match="destination capacity"):
        advance_motion(
            cluster,
            restored,
            duration=399.4,
            capacity={"shelf": 1, "upper": 0, lower: 1},
            **opts,
        )
    assert restored == contact
    resumed = advance_motion(
        cluster,
        restored,
        duration=399.4,
        capacity={"shelf": 1, "upper": 1, lower: 0},
        **opts,
    )
    assert [e.kind for e in resumed.events] == ["retain", "periodic", "open"]
    np.testing.assert_allclose(
        [e.time for e in resumed.events],
        [e.time for e in full.events],
        rtol=0,
        atol=KINEMATIC_ATOL,
    )
    assert resumed.events[-1].record == outlet


def test_retained_lower_wall_uses_settling_relative_to_rising_mesh():
    """Only the faster slot settles against the 2⁻¹⁴ m/s relative updraft."""
    slower = Particle(
        "slow", "cell", (0.5, 0.5, 0.0), 0.5e-6, 1000.0, 1.0, (4e-15,), 0.0
    )
    faster = replace(slower, id="fast", radius=1e-6)

    assert parcel_motion._retained_contacts(
        (("slow", 2, -1), ("fast", 2, -1)),
        {"slow": slower, "fast": faster},
        {"cell": np.array([0.0, 0.0, 2.0**-12])},
        np.array([0.0, 0.0, 3 * 2.0**-14]),
        {"slow": 2.0**-15, "fast": 2.0**-13},
    ) == {("fast", 2): -1}


def test_advance_to_face_groups_only_earliest_simultaneous_hits():
    """A global 0.5 s event stops every trajectory before a later arrival."""
    first = Particle(
        "first", "cell", (1.0, 3.0, 0.5), 1e-6, 1000.0, 1.0, (4e-15,), 0.0
    )
    second = replace(first, id="second", position=(1.0, 1.0, 1.5))
    positions = {p.id: np.asarray(p.position) for p in (first, second)}

    now, hits = parcel_motion._advance_to_face(
        (first.id, second.id),
        {p.id: p for p in (first, second)},
        positions,
        {"cell": np.array([[0.0, 0.0, 0.0], [4.0, 4.0, 2.0]])},
        np.array([[2.0, 2.0, -0.5], [-2.0, 1.0, 0.0]]),
        3.0,
        5.0,
        {"dtype": wp.float64, "device": "cpu"},
        "cpu",
    )

    assert now == 3.5
    assert hits == [[0, 1], [1, 0]]
    np.testing.assert_array_equal(positions["first"], [2.0, 4.0, 0.25])
    np.testing.assert_array_equal(positions["second"], [0.0, 1.5, 1.5])


def test_cross_faces_swaps_full_cells_without_changing_inventory(trace):
    """A shared-face crossing can exchange two weighted slots simultaneously."""
    cluster = _custom_cluster(
        trace,
        {
            "lower": ((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
            "upper": ((0.0, 0.0, 2.0), (2.0, 2.0, 5.0)),
        },
    )
    # At the event, world x is shifted by 0.25 m/s × 4 s.
    rising = Particle(
        "A", "lower", (1.5, 0.5, 2.0), 1e-6, 1000.0, 3.0, (2e-15, 5e-15), -2.0
    )
    falling = Particle(
        "B", "upper", (2.5, 0.5, 2.0), 2e-6, 1000.0, 8.0, (7e-15, 1e-15), 3.0
    )
    live = {"A": rising, "B": falling}
    mesh = np.array([0.25, 0.0, 0.0])
    drift = 2.0**-13
    air = np.array([0.25, 0.0, 2 * drift])
    events = []

    occupancy = parcel_motion._cross_faces(
        cluster,
        [[0, 2], [1, 2]],
        ["A", "B"],
        live,
        np.array([[0.0, 0.0, drift], [0.0, 0.0, -drift]]),
        {"A": np.array([0.5, 0.5, 2.0]), "B": np.array([1.5, 0.5, 2.0])},
        {key: np.asarray(box) for key, box in cluster.bounds.items()},
        {},
        {},
        Counter(lower=1, upper=1),
        mesh,
        4.0,
        {"lower": 1, "upper": 1},
        events,
        {"lower": air, "upper": air},
        {"A": drift, "B": 3 * drift},
    )

    assert occupancy == {"lower": 1, "upper": 1}
    assert [(event.source, event.destination) for event in events] == [
        ("lower", "upper"),
        ("upper", "lower"),
    ]
    assert [event.record for event in events] == [rising, falling]
    # Track represented count, both species (kg), and charge (in e) by cell.
    inventory = {
        p.cell: p.count * np.array([1.0, *p.masses, p.charge])
        for p in live.values()
    }
    np.testing.assert_allclose(
        inventory["upper"], [3.0, 6e-15, 15e-15, -6.0], rtol=1e-15, atol=0
    )
    np.testing.assert_allclose(
        inventory["lower"], [8.0, 56e-15, 8e-15, 24.0], rtol=1e-15, atol=0
    )


def test_advance_motion_is_galilean_invariant_from_nonzero_epoch(trace, device):
    """A three-axis boost preserves event timing and shifts world positions."""
    cluster = _custom_cluster(
        trace,
        {
            "near": ((0.0, 0.0, 0.0), (1.0, 4.0, 8.0)),
            "far": ((1.0, 0.0, 0.0), (3.0, 4.0, 8.0)),
        },
    )
    # A 1 µm particle settles in the creeping-flow regime in both frames.
    particle = Particle(
        "p", "near", (0.5, 0.5, 3.0), 1e-6, 1000.0, 1.0, (4e-15,), 0.0
    )
    start = 2.0
    boost = np.array([0.75, -0.5, 0.25])
    air = {
        "near": np.array([1.0, 0.25, 0.5]),
        "far": np.array([2.0, 0.25, 0.5]),
    }

    still = advance_motion(
        cluster,
        MotionState(start, (particle,)),
        duration=1.0,
        air_velocity=air,
        capacity=1,
        device=device,
    )
    moving = advance_motion(
        cluster,
        MotionState(
            start,
            (
                replace(
                    particle, position=tuple(particle.position + boost * start)
                ),
            ),
        ),
        duration=1.0,
        air_velocity={cell: v + boost for cell, v in air.items()},
        mesh_velocity=boost,
        capacity=1,
        device=device,
    )

    (event,) = still.events
    (shifted_event,) = moving.events
    assert event.time == shifted_event.time == 2.5
    assert event.destination == shifted_event.destination == "far"
    # The 0.5 m approach takes 0.5 s, then the faster wind adds 1 m.
    np.testing.assert_allclose(
        still.particles[0].position[:2],
        [2.0, 0.75],
        rtol=0,
        atol=KINEMATIC_ATOL,
    )
    np.testing.assert_allclose(
        shifted_event.record.position,
        event.record.position + boost * 2.5,
        rtol=0,
        atol=KINEMATIC_ATOL,
    )
    np.testing.assert_allclose(
        moving.particles[0].position,
        still.particles[0].position + boost * 3.0,
        rtol=0,
        atol=KINEMATIC_ATOL,
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_translated_wall_restart(trace, device, tmp_path, sign):
    """Recover the retained face without admitting the next point outside."""
    wall = sign * 0.9
    lo, hi = sorted((0.0, wall))
    cluster = _custom_cluster(trace, {"box": ((lo, 0, 0), (hi, 1, 2))})
    p = Particle(
        "p", "box", (sign * 0.25, 0.5, 1.0), 2.5e-6, 1500, 300, (9.8e-14,), -8
    )
    start = MotionState(0.0, (p,))
    vx = sign * 8.5
    opts = dict(
        mesh_velocity=(vx, 0, 0),
        air_velocity=(vx + sign * 0.01, 0, 0),
        capacity=1,
        device=device,
    )
    full = advance_motion(cluster, start, duration=300.0, **opts)
    mid = advance_motion(cluster, start, duration=260.0, **opts)
    (event,) = mid.events
    assert (event.kind, event.axis, event.destination) == ("retain", 0, "box")
    assert event.time == pytest.approx(65.0, abs=2e-12)
    assert mid.retained == (("p", 0, sign),)
    (held,) = mid.particles
    x, y, z = held.position
    assert x == vx * mid.time + wall
    assert sign * (x - vx * mid.time) > sign * wall
    path = tmp_path / "wall.json"
    mid.save(path)
    for state in (mid, MotionState.load(path)):
        end = advance_motion(cluster, state, duration=40.0, **opts)
        assert end.events == mid.events == full.events
        assert end.retained == mid.retained == full.retained
        (final,) = end.particles
        height = final.position[2]
        assert final == replace(p, position=(sign * 2550.9, 0.5, height))
        assert 0 < height < z < 1
        assert height == pytest.approx(full.particles[0].position[2], abs=1e-15)

    outside = replace(held, position=(np.nextafter(x, sign * np.inf), y, z))
    invalid = replace(mid, particles=(outside,))
    with pytest.raises(ValueError, match="outside its claimed cell"):
        advance_motion(cluster, invalid, duration=40.0, **opts)
    assert invalid.particles == (outside,)
    assert mid == MotionState.load(path)

    # Rebinding clears contacts. The new wall must retain the particle
    # immediately, without rewriting the previous geometry's history.
    rebound = mid.rebind_geometry(cluster, mesh_velocity=opts["mesh_velocity"])
    assert not rebound.retained
    rebound.save(path)
    for state in (rebound, MotionState.load(path)):
        end = advance_motion(cluster, state, duration=40.0, **opts)
        (resumed,) = end.particles
        assert resumed == replace(p, position=resumed.position)
        np.testing.assert_allclose(
            resumed.position, full.particles[0].position, rtol=0, atol=1e-15
        )
        assert end.retained == mid.retained
        assert end.events == (
            *mid.events,
            replace(event, time=260, record=held),
        )


@pytest.mark.parametrize("kind", ["cross", "periodic"])
def test_translated_arrival_restart(trace, device, tmp_path, kind):
    """Resume from the receiving face without repeating the transfer."""
    bounds = {"box": ((0, 0, 0), (0.9, 1, 2))}
    source, x = "box", 260 / 512
    if kind == "cross":
        bounds["right"] = ((0.9, 0, 0), (1.8, 1, 2))
        source, x = "right", 0.9 + x
    cluster = _custom_cluster(trace, bounds)
    p = Particle("p", source, (x, 0.5, 1.0), 2.5e-6, 1500, 300, (9.8e-14,), -8)
    start = MotionState(0.0, (p,))
    opts = dict(
        mesh_velocity=(8.5, 0, 0),
        air_velocity=(8.5 - 1 / 512, 0, 0),
        boundaries={("box", 0, -1): "periodic"} if kind == "periodic" else {},
        capacity=1,
        device=device,
    )
    full = advance_motion(cluster, start, duration=300.0, **opts)
    mid = advance_motion(cluster, start, duration=260.0, **opts)
    (event,) = mid.events
    assert (event.kind, event.source, event.destination) == (
        kind,
        source,
        "box",
    )
    assert not mid.retained and mid.particles[0].position[0] == 2210.9
    path = tmp_path / "arrival.json"
    mid.save(path)
    for state in (mid, MotionState.load(path)):
        end = advance_motion(cluster, state, duration=40.0, **opts)
        assert not end.retained
        assert end.events == mid.events == full.events
        (final,) = end.particles
        assert final == replace(p, cell="box", position=final.position)
        assert final.position[:2] == (2550.9 - 40 / 512, 0.5)
        assert final.position[2] == pytest.approx(
            full.particles[0].position[2], abs=1e-15
        )


@pytest.mark.parametrize("sliding", [False, True])
def test_translated_near_wall_restart(trace, device, tmp_path, sliding):
    """World rounding can reach a wall before the local flight does."""
    cluster = _custom_cluster(trace, {"box": ((0, 0, 0), (0.9, 0.9, 2))})
    # Stop 50 fm short of the y wall, less than half a world-coordinate ULP.
    y = 0.9 - 260 / 512 - 5e-14
    p = Particle("p", "box", (0.25, y, 1.0), 2.5e-6, 1500, 300, (9.8e-14,), -8)
    opts = dict(
        mesh_velocity=(8.5, 8.5, 0),
        air_velocity=(8.51 if sliding else 8.5, 8.5 + 1 / 512, 0),
        capacity=1,
        device=device,
    )
    start = MotionState(0.0, (p,))
    mid = advance_motion(cluster, start, duration=260.0, **opts)
    full = advance_motion(cluster, start, duration=300.0, **opts)
    assert full.events[-1].time > mid.time
    assert mid.retained == ((("p", 0, 1),) if sliding else ())
    (held,) = mid.particles
    x, y, z = held.position
    assert y == 2210.9
    path = tmp_path / "near.json"
    mid.save(path)
    for state in (mid, MotionState.load(path)):
        end = advance_motion(cluster, state, duration=40.0, **opts)
        assert end.events[:-1] == mid.events
        hit = end.events[-1]
        assert (hit.kind, hit.axis, hit.time, hit.record) == (
            "retain",
            1,
            260,
            held,
        )
        assert end.retained == (*mid.retained, ("p", 1, 1))
        (final,) = end.particles
        assert final == replace(p, position=final.position)
        assert final.position[:2] == (2550.9 if sliding else 2550.25, 2550.9)
        assert final.position[2] == pytest.approx(
            full.particles[0].position[2], abs=1e-15
        )
    outside = replace(held, position=(x, np.nextafter(y, np.inf), z))
    with pytest.raises(ValueError, match="outside its claimed cell"):
        advance_motion(
            cluster, replace(mid, particles=(outside,)), duration=40.0, **opts
        )


def test_translated_wall_slide_and_nearby_particle(trace, device):
    """Only the retained particle starts at the wall and slides to the rim."""
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, 0, 0), (0.9, 2, 1)),
            "outlet": ((0.9, 0, 0), (2, 1, 1)),
        },
    )
    # At 260 s the slider has 20 s left to travel to y = 1 m.
    p = Particle(
        "p", "room", (2210.9, 1 + 20 / 512, 0.5), 1e-6, 1000, 1, (4e-15,), 0
    )
    inside = np.nextafter(2210.9, -np.inf)
    q = replace(p, id="q", position=(inside, 1.5, 0.5))
    state = MotionState(260.0, (p, q), retained=(("p", 0, 1),))
    end = advance_motion(
        cluster,
        state,
        duration=40.0,
        mesh_velocity=(8.5, 0, 0),
        air_velocity=(8.5 + 0.01, -1 / 512, 0),
        capacity=2,
        device=device,
    )
    hit, cross = end.events
    assert (hit.particle, hit.kind) == ("q", "retain")
    assert hit.time == pytest.approx(
        260 + (0.9 - (inside - 2210)) / 0.01, abs=1e-13
    )
    assert (cross.particle, cross.kind, cross.time) == ("p", "cross", 280)
    assert cross.record.position[:2] == (2380.9, 1.0)
    assert [particle.cell for particle in end.particles] == ["outlet", "room"]
    assert end.retained == (("q", 0, 1),)
    assert state.particles == (p, q)


def _side_opening(trace, *, split=False):
    bounds = {
        "room": ((0, int(split), 0), (1, 2, 1)),
        "outlet": ((1, 0, 0), (2, 1, 1)),
    }
    if split:
        bounds["hall"] = ((0, 0, 0), (1, 1, 1))
    mass = 4 * np.pi / 3 * 1000 * (1e-6) ** 3
    p = Particle("p", "room", (0.75, 1.25, 0.5), 1e-6, 1000, 8, (mass,), -2)
    return _custom_cluster(trace, bounds), MotionState(0.0, (p,))


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("stop", [None, 0.75, 1.0, 1.5])
def test_slide_to_outlet(trace, device, tmp_path, split, stop):
    """Splitting the room at the opening must not change outlet delivery."""
    cluster, state = _side_opening(trace, split=split)
    opts = dict(
        air_velocity=(0.5, -0.25, 0),
        boundaries={("outlet", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    if stop is not None:
        state = advance_motion(cluster, state, duration=stop, **opts)
        state.save(tmp_path / "slide.json")
        state = MotionState.load(tmp_path / "slide.json")
        (p,) = state.particles
        assert p.cell == ("room" if stop < 1 else "outlet")
        assert p.position[:2] == (1 + 0.5 * max(stop - 1, 0), 1.25 - stop / 4)
        assert state.retained == ((("p", 0, 1),) if stop < 1 else ())

    end = advance_motion(cluster, state, duration=3.5 - state.time, **opts)
    assert not end.particles and not end.retained
    expected = [(0.5, "retain", "room")]
    if split:
        expected.append((1.0, "cross", "hall"))
    expected.extend([(1.0, "cross", "outlet"), (3.0, "open", None)])
    assert [(e.time, e.kind, e.destination) for e in end.events] == expected
    assert end.events[-2].record.position[:2] == (1, 1)
    exported = end.events[-1].record
    assert exported.position[:2] == (2, 0.5)
    assert exported.count == 8 and exported.count * exported.charge == -16
    assert exported.count * exported.masses[0] == pytest.approx(
        3.351032163829112e-14, rel=1e-14, abs=0
    )


@pytest.mark.parametrize(
    ("y", "vy", "events"),
    [
        (1.25, 0, [(0.5, "retain")]),
        (1.25, 0.125, [(0.5, "retain")]),
        (0.75, 0, [(0.5, "cross"), (2.5, "open")]),
    ],
)
def test_outlet_requires_contact_with_opening(trace, device, y, vy, events):
    """Stationary and receding slides keep contact on the solid wall."""
    cluster, start = _side_opening(trace)
    p = replace(start.particles[0], position=(0.75, y, 0.5))
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=2.5,
        air_velocity=(0.5, vy, 0),
        boundaries={("outlet", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    assert [(e.time, e.kind) for e in end.events] == events
    if y > 1:
        assert end.retained == (("p", 0, 1),)
        assert end.particles[0].position[:2] == (1, y + 2.5 * vy)
    else:
        assert not end.particles and not end.retained


def test_slide_reserves_capacity_with_simultaneous_exit(trace, device):
    """Reject a full outlet atomically unless its occupant exits at entry."""
    cluster, start = _side_opening(trace)
    opts = dict(
        air_velocity=(0.5, -0.25, 0),
        boundaries={("outlet", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    contact = advance_motion(cluster, start, duration=0.75, **opts)
    occupant = replace(
        start.particles[0], id="q", cell="outlet", position=(1.75, 0.5, 0.5)
    )
    full = replace(contact, particles=(*contact.particles, occupant))
    with pytest.raises(ValueError, match="destination capacity"):
        advance_motion(cluster, full, duration=0.25, **opts)
    assert full.particles == (*contact.particles, occupant)
    assert full.events == contact.events and full.retained == (("p", 0, 1),)

    leaving = replace(occupant, position=(1.875, 0.5, 0.5))
    swap = replace(contact, particles=(*contact.particles, leaving))
    end = advance_motion(cluster, swap, duration=0.25, **opts)
    assert [(e.time, e.particle, e.kind) for e in end.events[1:]] == [
        (1, "p", "cross"),
        (1, "q", "open"),
    ]
    assert [(p.id, p.cell) for p in end.particles] == [("p", "outlet")]


@pytest.mark.parametrize("epoch", [1.5, np.float32(1.5)])
def test_restart_inside_opening(trace, device, epoch):
    """Release a previously blocked contact at the supplied restart time."""
    cluster, start = _side_opening(trace)
    p = replace(start.particles[0], position=(1, 0.875, 0.5))
    stale = MotionState(epoch, (p,), retained=(("p", 0, 1),))
    end = advance_motion(
        cluster,
        stale,
        duration=0.5,
        air_velocity=(0.5, 0, 0),
        capacity=1,
        device=device,
    )
    (event,) = end.events
    assert (event.time, event.kind, event.destination) == (
        1.5,
        "cross",
        "outlet",
    )
    assert end.particles[0].position[:2] == (1.25, 0.875)
    assert not end.retained


@pytest.mark.parametrize("vy", [0, 0.25, 0.5])
def test_settle_through_shelf(trace, device, vy):
    """Reach the opening at x=1 m only if still within its y extent."""
    cluster = _custom_cluster(
        trace,
        {
            "shelf": ((0, 0, 1), (2, 2, 2)),
            "b": ((1, 0, 0.999), (2, 0.5, 1)),
            "a": ((1, 0.5, 0.999), (2, 0.75, 1)),
        },
    )
    mass = 4 * np.pi * (5e-6) ** 3 * 1000 / 3
    p = Particle("p", "shelf", (0.75, 0.5, 1.001), 5e-6, 1000, 8, (mass,), -2)
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=1.5,
        air_velocity={"shelf": (0.25, vy, 0), "a": (0, 0, 0), "b": (0, 0, 0)},
        temperature=290.0,
        pressure=100000.0,
        boundaries={("a", 2, -1): "deposit"},
        capacity=1,
        device=device,
    )
    if vy == 0.5:
        assert end.retained == (("p", 2, -1),)
        assert end.particles[0].position == (1.125, 1.25, 1)
        assert len(end.events) == 1
        return
    # At y=0.5 both patches contain the rim. The smaller ID wins.
    assert [(e.kind, e.destination) for e in end.events] == [
        ("retain", "shelf"),
        ("cross", "a"),
        ("deposit", None),
    ]
    # Two 1 mm falls at 3.0793 mm/s separated by a slide until t=1 s.
    np.testing.assert_allclose(
        [e.time for e in end.events], [0.324751, 1, 1.324751], rtol=0, atol=5e-7
    )
    assert end.events[-1].record == replace(
        p, cell="a", position=(1, 0.5 + vy, 0.999)
    )
    assert not end.particles and not end.retained


def test_slide_reaches_narrow_patch_once(trace, device):
    """Rounding 5.5 * (0.09 / 5.5) below the rim must not repeat contact."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, 0, 0), (1, 1, 1)),
            "far": ((-1, 0.2, 0), (0, 0.3, 1)),
            "near": ((-1, 0.09, 0), (0, 0.1, 1)),
        },
    )
    p = Particle("p", "source", (0, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=0.05,
        air_velocity={
            "source": (-1, 5.5, 0),
            "near": (-1, 0, 0),
            "far": (0, 0, 0),
        },
        capacity=1,
        device=device,
    )
    retain, cross = end.events
    assert (retain.time, retain.kind) == (0, "retain")
    assert (cross.kind, cross.destination) == ("cross", "near")
    assert cross.time == pytest.approx(0.09 / 5.5, rel=1e-15, abs=0)
    assert cross.record.position[:2] == (0, 0.09)
    assert not end.retained


@pytest.mark.parametrize("order", ["ab", "ba"])
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("vz", [5.5, np.nextafter(5.5, 0)])
def test_slide_shared_rim_uses_cell_id(trace, device, order, restart, vz):
    """Equal entry times meet at the rim. A slower ascent reaches only b."""
    patches = {
        "a": ((-1, 0, 0.09), (0, 0.09, 0.2)),
        "b": ((-1, 0.09, 0), (0, 0.2, 0.09)),
    }
    cluster = _custom_cluster(
        trace,
        {"source": ((0, 0, 0), (1, 1, 1)), **{k: patches[k] for k in order}},
    )
    p = Particle("p", "source", (0, 0, 0), 1e-6, 1000, 1, (4e-15,), 0)
    # Cancel slip to prescribe the exact relative vertical speed for geometry.
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "source": (-1, 5.5, vz + slip),
            "a": (-1, 0, slip),
            "b": (-1, 0, slip),
        },
        capacity=1,
        device=device,
    )
    state = MotionState(0.0, (p,))
    if restart:
        state = advance_motion(cluster, state, duration=1 / 128, **opts)
        assert state.retained == (("p", 0, -1),)
    end = advance_motion(cluster, state, duration=0.03 - state.time, **opts)
    retain, cross = end.events
    assert (retain.kind, cross.kind) == ("retain", "cross")
    assert cross.time == pytest.approx(0.09 / 5.5, rel=1e-15, abs=0)
    assert (
        cross.destination
        == end.particles[0].cell
        == ("a" if vz == 5.5 else "b")
    )
    assert cross.record.position[:2] == (0, 0.09)
    if vz == 5.5:
        assert cross.record.position[2] == 0.09
    else:
        assert cross.record.position[2] < 0.09


@pytest.mark.parametrize(
    "height",
    [
        np.nextafter(0.006136363636363635, 0),
        0.006136363636363635,
        np.nextafter(0.006136363636363635, 1),
    ],
)
def test_slide_rim_independent_of_simultaneous_arrival(trace, device, height):
    """An unrelated x arrival cannot erase a simultaneous y opening."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, 0, 0), (1, 1, 1)),
            "a": ((0.09, -1, 0), (0.2, 0, height)),
            "extra": ((0, 2, 0), (0.09, 3, 1)),
        },
    )
    p = Particle("p", "source", (0, 0, 0), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="extra", position=(0, 2.5, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        duration=0.03,
        air_velocity={
            "source": (5.5, -1, 0.375 + slip),
            "a": (0, -1, slip),
            "extra": (5.5, 0, slip),
        },
        capacity=1,
        device=device,
    )
    alone = advance_motion(cluster, MotionState(0.0, (p,)), **opts)
    both = advance_motion(cluster, MotionState(0.0, (p, q)), **opts)
    assert tuple(e for e in both.events if e.particle == "p") == alone.events
    # At x=0.09, z/x = 0.375/5.5 = 3/44. Rounding the two times
    # separately would put the middle case on the rim despite the gap.
    entry_height = Fraction(0.09) * 3 / 44
    if Fraction(height) >= entry_height:
        assert [(e.particle, e.kind) for e in both.events] == [
            ("p", "retain"),
            ("q", "retain"),
            ("p", "cross"),
        ]
        assert both.events[-1].record.position == (0.09, 0, float(entry_height))
        assert both.particles[0].cell == "a"
    else:
        assert len(alone.events) == 1
        assert both.particles[0].cell == "source"


@pytest.mark.parametrize("direction", [-1, 1])
def test_slide_disjoint_openings_with_same_float_time(trace, device, direction):
    """Losing a tiny gap in the time calculation cannot merge two patches."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, -2, 0), (1, 2, 1)),
            "a": ((-1, -2e-17, 0), (0, -1e-17, 1)),
            "b": ((-1, 1e-17, 0), (0, 2e-17, 1)),
        },
    )
    p = Particle(
        "p", "source", (0, -direction, 0.5), 1e-6, 1000, 1, (4e-15,), 0
    )
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=1.0,
        air_velocity={
            "source": (-1, direction, 0),
            "a": (-1, 0, 0),
            "b": (-1, 0, 0),
        },
        capacity=1,
        device=device,
    )
    assert end.particles[0].cell == ("a" if direction > 0 else "b")
    assert end.events[-1].record.position[1] == -direction * 2e-17


def test_slide_near_simultaneous_arrival_keeps_entry_time(trace, device):
    """A deferred opening just after another particle's hit stays later."""
    earlier = 0.5 - 2**-50
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, 0, 0), (1, 1, 1)),
            "a": ((0.5, -1, 0), (1, 0, 1)),
            "extra": ((0, 2, 0), (earlier, 3, 1)),
        },
    )
    p = Particle("p", "source", (0, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="extra", position=(0, 2.5, 0.5))
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q)),
        duration=0.75,
        air_velocity={
            "source": (1, -1, 0),
            "a": (0, -1, 0),
            "extra": (1, 0, 0),
        },
        capacity=1,
        device=device,
    )
    assert [(e.particle, e.time, e.kind) for e in end.events] == [
        ("p", 0, "retain"),
        ("q", earlier, "retain"),
        ("p", 0.5, "cross"),
    ]


@pytest.mark.parametrize(
    ("stop", "left", "height"),
    [
        (None, 0.2, 0.1),
        (0.1, 0.2, 0.1),
        (None, 0.2, np.nextafter(0.1, 0)),
        (0.1, 0.2, np.nextafter(0.1, 0)),
        # Splitting here can round the saved x onto the next float.
        (None, np.nextafter(0.2, np.inf), 0.1),
    ],
)
def test_slide_exact_corner_after_rounded_subtraction(
    trace, device, stop, left, height
):
    """The x entry at (0.2 + 0.1)/3 coincides with y=0.1 in exact arithmetic."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, 0, 0), (1, 1, 1)),
            "floor": ((left, 0, -1), (0.3, height, 0)),
        },
    )
    p = Particle("p", "source", (-0.1, 0, 0), 1e-6, 1000, 1, (4e-15,), 0)
    state = MotionState(0.0, (p,))
    opts = dict(
        air_velocity={"source": (3, 1, 0), "floor": (0, 0, 0)},
        capacity=1,
        device=device,
    )
    hits = left == 0.2 and height == 0.1
    if stop is not None:
        state = advance_motion(cluster, state, duration=stop, **opts)
        assert state.particles[0].cell == ("floor" if hits else "source")
    end = advance_motion(cluster, state, duration=0.2 - state.time, **opts)
    if hits:
        retain, cross = end.events
        assert (retain.kind, cross.kind, cross.destination) == (
            "retain",
            "cross",
            "floor",
        )
        assert cross.time == 0.1
        assert cross.record.position == (0.2, 0.1, 0.0)
    else:
        assert len(end.events) == 1 and end.particles[0].cell == "source"


def test_slide_deferred_floor_corner(trace, device):
    """A simultaneous x hit must not lose a z opening to y overshoot."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, 0, 0), (1, 1, 1)),
            "floor": ((0.1, 0, -1), (0.2, 0.1, 0)),
            "extra": ((0, 2, 0), (0.1, 3, 1)),
        },
    )
    p = Particle("p", "source", (0, 0, 0), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="extra", position=(0, 2.5, 0.5))
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q)),
        duration=0.03,
        air_velocity={
            "source": (5.5, 5.5, 0),
            "floor": (0, 0, 0),
            "extra": (5.5, 0, 0),
        },
        capacity=1,
        device=device,
    )
    _, other, cross = end.events
    assert other.particle == "q" and other.time == cross.time == 0.1 / 5.5
    assert cross.destination == "floor"
    assert cross.record.position == (0.1, 0.1, 0)


@pytest.mark.parametrize("gap", [0.0, 2e-17, 2e-16])
@pytest.mark.parametrize("restart", [False, True])
def test_slide_diagonal_requires_intersection(trace, device, gap, restart):
    """A trajectory with x=y cannot simultaneously have x>=gap and y<=-gap."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-2, -2, 0), (2, 2, 1)),
            "floor": ((gap, -1, -1), (1, -gap, 0)),
        },
    )
    p = Particle("p", "source", (-1, -1, 0), 1e-6, 1000, 1, (4e-15,), 0)
    opts = dict(
        air_velocity={"source": (1, 1, 0), "floor": (0, 0, 0)},
        capacity=1,
        device=device,
    )
    state = MotionState(0.0, (p,))
    if restart:
        state = advance_motion(cluster, state, duration=1, **opts)
    end = advance_motion(cluster, state, duration=1.25 - state.time, **opts)
    if gap:
        assert len(end.events) == 1 and end.retained == (("p", 2, -1),)
        assert end.particles[0].position == (0.25, 0.25, 0)
    else:
        assert end.particles[0].cell == "floor"
        assert end.events[-1].time == 1
        assert end.events[-1].record.position == (0, 0, 0)


@pytest.mark.parametrize(
    "earlier", [0.09, 0.09999999999999962, 0.09999999999999996]
)
@pytest.mark.parametrize("left", [0.2, np.nextafter(0.2, np.inf)])
def test_slide_keeps_trajectory_across_other_events(
    trace, device, earlier, left
):
    """Stopping the event loop at another particle's hit cannot move a corner."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, 0, 0), (1, 1, 1)),
            "floor": ((left, 0, -1), (0.3, 0.1, 0)),
            "extra": ((0, 2, 0), (earlier, 3, 1)),
        },
    )
    p = Particle("p", "source", (-0.1, 0, 0), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="a", cell="extra", position=(0, 2.5, 0.5))
    opts = dict(
        air_velocity={
            "source": (3, 1, 0),
            "floor": (0, 0, 0),
            "extra": (1, 0, 0),
        },
        duration=0.15,
        device=device,
    )
    # Removing q at the open boundary also changes p's index in the batch.
    opts["boundaries"] = {("extra", 0, 1): "open"}
    start = MotionState(0.0, (p, q))
    limits = {"source": 1, "floor": 0, "extra": 1}
    if left == 0.2:
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=limits, **opts)
        assert start == MotionState(0.0, (p, q))
        limits["floor"] = 1
    end = advance_motion(cluster, start, capacity=limits, **opts)
    assert (end.events[1].kind, end.events[1].time) == ("open", earlier)
    if left == 0.2:
        assert end.particles[0].cell == "floor"
        assert end.events[-1].time == 0.1
        assert end.events[-1].record.position == (0.2, 0.1, 0)
    else:
        assert len(end.events) == 2 and end.particles[0].cell == "source"


def test_slide_subnormal_drift_stays_on_wall(trace, device):
    """A finite drift too slow to reach a patch must not overflow."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, 0, 0), (1, 1, 1)),
            "left": ((-1, 0.1, 0), (0, 0.5, 1)),
        },
    )
    p = Particle("p", "source", (0, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=1,
        air_velocity=(-1, 1e-320, 0),
        capacity=1,
        device=device,
    )
    assert end.retained == (("p", 0, -1),)
    assert len(end.events) == 1 and end.particles[0].cell == "source"


def test_slide_rechecks_opening_after_own_corner_crossing(trace, device):
    """Crossing x first leaves only an edge contact with the old floor."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, 0, 0), (1, 2, 1)),
            "floor": ((0, 1, -1), (1, 2, 0)),
            "next": ((1, 0, 0), (2, 2, 1)),
        },
    )
    p = Particle("p", "source", (0, 0, 0), 1e-6, 1000, 1, (4e-15,), 0)
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=1.25,
        air_velocity=(1, 1, 0),
        capacity={"source": 1, "floor": 0, "next": 1},
        device=device,
    )
    assert [(e.axis, e.kind, e.destination) for e in end.events] == [
        (2, "retain", "source"),
        (0, "cross", "next"),
    ]
    assert end.particles[0].position == (1.25, 1.25, 0)
    assert end.retained == (("p", 2, -1),)


@pytest.mark.parametrize("intervene", [False, True])
@pytest.mark.parametrize("offset", [0.0, -1e-15, 1e-15])
def test_slide_capacity_uses_physical_arrival_order(
    trace, device, intervene, offset
):
    """A rounded subtraction must not separate a slide from a matching exit."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.2, 1)),
            "outlet": ((0.2, -0.2, 0), (1, 0.2, 1)),
            "extra": ((0, 2, 0), (0.09, 3, 1)),
        },
    )
    p = Particle("p", "source", (-0.1, -0.2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="outlet", position=(0.5, -0.1 + offset, 0.5))
    extra = replace(p, id="a", cell="extra", position=(0, 2.5, 0.5))
    start = MotionState(0.0, (p, q, extra) if intervene else (p, q))
    opts = dict(
        duration=0.15,
        air_velocity={
            "source": (3, 1, 0),
            "outlet": (0, 3, 0),
            "extra": (1, 0, 0),
        },
        boundaries={("outlet", 1, 1): "open", ("extra", 0, 1): "open"},
        device=device,
    )
    # Both distances are exactly 3 * 0.1 at zero offset, even for the
    # binary inputs. The other cases differ by less than the grouping window.
    free = advance_motion(cluster, start, capacity=2, **opts)
    times = {e.particle: e.time for e in free.events if e.kind != "retain"}
    assert times["p"] == 0.1
    if offset < 0:
        assert times["q"] > times["p"]
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
        assert start.particles == ((p, q, extra) if intervene else (p, q))
        assert not start.events and not start.retained
    else:
        full = advance_motion(cluster, start, capacity=1, **opts)
        assert full == free
        assert [(p.id, p.cell) for p in full.particles] == [("p", "outlet")]
        if offset == 0:
            assert times["q"] == times["p"]
            assert [e.particle for e in full.events[-2:]] == ["p", "q"]
            # The rounded device arrival is just past the endpoint.
            endpoint = advance_motion(
                cluster, start, capacity=1, **{**opts, "duration": 0.1}
            )
            assert endpoint.events == full.events
        else:
            assert times["q"] < times["p"]


@pytest.mark.parametrize("timing", ["early", "tie", "late"])
def test_slide_capacity_rechecks_exit_after_velocity_change(
    trace, device, timing
):
    """Start the occupant's flight at its own crossing into the outlet."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.2, 1)),
            "outlet": ((0.2, -0.2, 0), (1, 0.2, 1)),
            "inlet": ((1, -0.2, 0), (2, 0.2, 1)),
        },
    )
    p = Particle("p", "source", (-0.1, -0.2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    # The original 0.25 / 5 s launch is just before binary 0.05.
    # A launch at 1/16 s lets us construct an exact tie and its neighbor.
    speed = 5 if timing == "early" else 4
    y = -0.2 if timing == "early" else 0.2 - 8 * (0.1 - 1 / 16)
    if timing == "late":
        y = float(np.nextafter(y, -np.inf))
    launch = Fraction(1, 4 * speed)
    entry = (Fraction(0.2) - Fraction(-0.1)) / 3
    departure = launch + (Fraction(0.2) - Fraction(y)) / 8
    assert (departure < entry) == (timing == "early")
    assert (departure > entry) == (timing == "late")
    q = replace(p, id="q", cell="inlet", position=(1.25, y, 0.5))
    start = MotionState(0.0, (p, q))
    opts = dict(
        duration=0.125 if timing == "late" else 0.1,
        air_velocity={
            "source": (3, 1, 0),
            "inlet": (-speed, 0, 0),
            "outlet": (0, 8, 0),
        },
        boundaries={("outlet", 1, 1): "open"},
        device=device,
    )
    end = advance_motion(cluster, start, capacity=2, **opts)
    incoming = (0.1, "p", "cross")
    outgoing = (0.1, "q", "open")
    assert [(e.time, e.particle, e.kind) for e in end.events] == [
        (0, "p", "retain"),
        (float(launch), "q", "cross"),
        *([outgoing, incoming] if departure < entry else [incoming, outgoing]),
    ]
    if departure > entry:
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
    else:
        assert advance_motion(cluster, start, capacity=1, **opts) == end


@pytest.mark.parametrize("moment", [0.08, 0.09])
def test_slide_capacity_at_large_coordinates(trace, device, moment):
    """Rounding at an intermediate event can shift the exit either way."""
    y = 10000.0
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, y - 1, 0), (1, y - 0.5, 1)),
            "outlet": ((0.5, y - 0.5, 0), (1, y + 0.5, 1)),
            "extra": ((0, 2, 0), (moment, 3, 1)),
        },
    )
    p = Particle(
        "p", "source", (0.25, y - 0.5, 0.5), 1e-6, 1000, 1, (4e-15,), 0
    )
    q = replace(p, id="q", cell="outlet", position=(0.8, y, 0.5))
    extra = replace(p, id="a", cell="extra", position=(0, 2.5, 0.5))
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q, extra)),
        duration=0.15,
        air_velocity={
            "source": (2, 1, 0),
            "outlet": (0, 4, 0),
            "extra": (1, 0, 0),
        },
        boundaries={("outlet", 1, 1): "open", ("extra", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    # Both 0.25 / 2 and 0.5 / 4 are exactly 0.125 s.
    assert [(e.time, e.particle, e.kind) for e in end.events[1:]] == [
        (moment, "a", "open"),
        (0.125, "p", "cross"),
        (0.125, "q", "open"),
    ]


@pytest.mark.parametrize("moment", [0.08, 0.09])
def test_perpendicular_retain_preserves_exit_time(trace, device, moment):
    """Stopping x at the outlet wall leaves the y flight unchanged."""
    y = 10000.0
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, y - 1, 0), (1, y - 0.5, 1)),
            "outlet": ((0.5, y - 0.5, 0), (1, y + 0.5, 1)),
        },
    )
    p = Particle(
        "p", "source", (0.25, y - 0.5, 0.5), 1e-6, 1000, 1, (4e-15,), 0
    )
    q = replace(p, id="q", cell="outlet", position=(0.75, y, 0.5))
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q)),
        duration=0.15,
        air_velocity={"source": (2, 1, 0), "outlet": (0.25 / moment, 4, 0)},
        boundaries={("outlet", 1, 1): "open"},
        capacity=1,
        device=device,
    )
    assert [(e.time, e.particle, e.axis, e.kind) for e in end.events] == [
        (0, "p", 1, "retain"),
        (moment, "q", 0, "retain"),
        (0.125, "p", 1, "cross"),
        (0.125, "q", 1, "open"),
    ]


@pytest.mark.parametrize("offset", [None, 0.0, -1e-15, 1e-15])
def test_disjoint_ordinary_exchange_during_slide(trace, device, offset):
    """A slide must not separate a distant full-cell exchange into two hits."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.2, 1)),
            "outlet": ((0.2, -0.2, 0), (1, 0.2, 1)),
            "lower": ((2, -1, 0), (3, 0.2, 1)),
            "upper": ((2, 0.2, 0), (3, 0.6, 1)),
        },
    )
    p = Particle("p", "source", (-0.1, -0.2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="lower", position=(2.5, -0.1, 0.5))
    r = replace(p, id="r", cell="upper", position=(2.5, 0.3 - 1e-15, 0.5))
    opts = dict(
        duration=0.15,
        air_velocity={
            "source": (3, 1, 0),
            "outlet": (0, 3, 0),
            "lower": (0, 3, 0),
            "upper": (0, 3, 0),
        },
        boundaries={("outlet", 1, 1): "open", ("upper", 1, 1): "open"},
        capacity=1,
        device=device,
    )
    alone = advance_motion(cluster, MotionState(0.0, (q, r)), **opts)
    particles = (p, q, r)
    if offset is not None:
        occupant = replace(
            p, id="s", cell="outlet", position=(0.5, -0.1 + offset, 0.5)
        )
        particles += (occupant,)
    start = MotionState(0.0, particles)
    if offset is not None and offset < 0:
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, **opts)
        assert start == MotionState(0.0, particles)
        return
    together = advance_motion(cluster, start, **opts)
    mapped = [e for e in together.events if e.particle in ("q", "r")]
    assert mapped[0].time == mapped[1].time
    assert len(mapped) == len(alone.events) == 2
    for actual, expected in zip(mapped, alone.events, strict=True):
        assert (actual.particle, actual.kind, actual.destination) == (
            expected.particle,
            expected.kind,
            expected.destination,
        )
        assert actual.time == pytest.approx(expected.time, abs=np.spacing(0.1))
        np.testing.assert_allclose(
            actual.record.position,
            expected.record.position,
            rtol=0,
            atol=KINEMATIC_ATOL,
        )
    assert [(p.id, p.cell) for p in together.particles] == [
        ("p", "outlet"),
        ("q", "upper"),
    ]


@pytest.mark.parametrize("moment", [0.08, 0.09])
def test_perpendicular_retain_preserves_slide_time(trace, device, moment):
    """A second retaining wall stops x while y still reaches the floor rim."""
    y = 10000.0
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, y - 1, 0), (1, y + 1, 1)),
            "floor": ((0, y + 0.5, -0.5), (1, y + 1, 0)),
        },
    )
    p = Particle("p", "source", (0.75, y, 0), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="floor", position=(0.75, y + 0.75, 0))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q)),
        duration=0.15,
        air_velocity={
            "source": (0.25 / moment, 4, 0),
            "floor": (0, 0, -4 + slip),
        },
        boundaries={("floor", 2, -1): "open"},
        capacity=1,
        device=device,
    )
    assert [(e.time, e.particle, e.axis, e.kind) for e in end.events] == [
        (0, "p", 2, "retain"),
        (moment, "p", 0, "retain"),
        (0.125, "p", 2, "cross"),
        (0.125, "q", 2, "open"),
    ]
    assert end.events[2].record.position == (1, y + 0.5, 0)


@pytest.mark.parametrize(
    "direction, length, wrap", [(1, 2, False), (-1, 3, False), (1, 2, True)]
)
@pytest.mark.parametrize("delta", [-2e-15, 0.0, 5e-16, 2e-15, 2e-14, 2e-8])
def test_slide_respects_ordinary_capacity_chain(
    trace, device, direction, length, wrap, delta
):
    """One slide cannot break a batch of ordinary full-cell transfers."""
    edge = 0.2 + delta
    faces = (-0.2, 0.2, 0.6, 1.0)
    cells = ("outlet", "upper", "last")[:length]
    bounds = {"source": ((-1, -1, 0), (1, -0.2, 1))}
    velocity = {"source": (3, direction, 0)}
    p = Particle(
        "p", "source", (-0.1, -0.2 * direction, 0.5), 1e-6, 1000, 1, (4e-15,), 0
    )
    chain = []
    for i, cell in enumerate(cells):
        bounds[cell] = ((edge, faces[i], 0), (1, faces[i + 1], 1))
        velocity[cell] = (0, 3 * direction, 0)
        y = (-0.1, 0.3 - 1e-15, 0.7 - 1e-15)[i]
        chain.append(
            replace(
                p, id="qrs"[i], cell=cell, position=(0.5, y * direction, 0.5)
            )
        )
    boundaries = {(cells[-1], 1, direction): "open"}
    if wrap:
        bounds["upper"] = ((edge, -2, 0), (1, -1.6, 1))
        chain[1] = replace(chain[1], position=(0.5, -1.9 - 1e-15, 0.5))
        boundaries["outlet", 1, 1] = "periodic"
    if direction < 0:
        bounds = {
            cell: ((lo[0], -hi[1], 0), (hi[0], -lo[1], 1))
            for cell, (lo, hi) in bounds.items()
        }
    cluster = _custom_cluster(trace, bounds)
    opts = dict(
        duration=0.15,
        air_velocity=velocity,
        boundaries=boundaries,
        device=device,
    )
    alone = advance_motion(
        cluster, MotionState(0.0, tuple(chain)), capacity=1, **opts
    )
    assert len(alone.events) == length
    assert len({e.time for e in alone.events}) == 1
    start = MotionState(0.0, (p, *chain))
    free = advance_motion(cluster, start, capacity=2, **opts)
    entry = next(
        e for e in free.events if e.particle == "p" and e.kind == "cross"
    )
    batch = [e for e in free.events if e.particle != "p"]
    assert entry.time == float((Fraction(edge) - Fraction(-0.1)) / 3)
    assert [(e.particle, e.source, e.destination, e.kind) for e in batch] == [
        (e.particle, e.source, e.destination, e.kind) for e in alone.events
    ]
    assert len({e.time for e in batch}) == 1
    if delta < 0:
        assert entry.time < batch[0].time
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
        assert start == MotionState(0.0, (p, *chain))
    else:
        if delta == 0:
            assert entry.time == batch[0].time
        else:
            assert entry.time > batch[0].time
        assert advance_motion(cluster, start, capacity=1, **opts) == free


@pytest.mark.parametrize("delta", [-5e-16, 0.0])
def test_slide_chain_with_earlier_downstream_exit(trace, device, delta):
    """Another pending slide cannot let an early downstream exit free two slots."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.2, 1)),
            "outlet": ((0.2 + delta, -0.2, 0), (1, 0.2, 1)),
            "upper": ((0.2, 0.2, 0), (1, 0.6, 1)),
            "other": ((-1, -1, 2), (1, -0.2, 3)),
            "side": ((0.2 - 7e-16, -0.2, 2), (1, 0.2, 3)),
        },
    )
    p = Particle("p", "source", (-0.1, -0.2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="outlet", position=(0.5, -0.1, 0.5))
    r = replace(p, id="r", cell="upper", position=(0.5, 0.3 + 1e-15, 0.5))
    a = replace(p, id="a", cell="other", position=(-0.1, -0.2, 2.5))
    start = MotionState(0.0, (p, q, r, a))
    opts = dict(
        duration=0.15,
        air_velocity={
            "source": (3, 1, 0),
            "outlet": (0, 3, 0),
            "upper": (0, 3, 0),
            "other": (3, 1, 0),
            "side": (0, 0, 0),
        },
        boundaries={("upper", 1, 1): "open"},
        device=device,
    )
    free = advance_motion(cluster, start, capacity=2, **opts)
    times = {e.particle: e.time for e in free.events if e.kind == "cross"}
    assert times["a"] < times["p"]
    if delta < 0:
        assert times["p"] < times["q"]
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
    else:
        assert times["q"] == times["p"] == 0.1
        assert advance_motion(cluster, start, capacity=1, **opts) == free


@pytest.mark.parametrize("occupied", [True, False])
@pytest.mark.parametrize("speed", [8, 10, 3, 49])
@pytest.mark.parametrize("capacity", [1, 2])
def test_slide_released_axis_joins_current_exchange(
    trace, device, occupied, speed, capacity
):
    """The z release shares the x contact time even when 1/speed rounds."""
    cluster = _custom_cluster(
        trace,
        {
            "top": ((-1, 0, 1), (1, 1, 2)),
            "outlet": ((0, 0, 0), (1, 1, 1)),
            "floor": ((0.5, 0.5, -1), (1, 1, 0)),
        },
    )
    s = Particle("a", "top", (-1, 0.5, 1), 1e-6, 1000, 1, (4e-15,), 0)
    p = replace(s, id="p", cell="outlet", position=(0, 0, 0.5))
    q = replace(s, id="q", cell="floor", position=(0.75, 0.75, -0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    when = 1 / speed
    end = advance_motion(
        cluster,
        MotionState(0.0, (s, p, q) if occupied else (s, p)),
        duration=when * 1.2,
        air_velocity={
            "top": (speed, 0, -1 + slip),
            "outlet": (speed, speed / 2, -speed + slip),
            "floor": (0, 0, -speed / 2 + slip),
        },
        boundaries={("floor", 2, -1): "open"},
        capacity=capacity,
        device=device,
    )
    expected = [
        ("a", 0, 2, "retain"),
        ("p", when / 2, 2, "retain"),
        ("p", when, 0, "retain"),
        ("a", when, 2, "cross"),
        ("p", when, 2, "cross"),
    ]
    if occupied:
        expected.append(("q", when, 2, "open"))
    assert [
        (e.particle, e.time, e.axis, e.kind) for e in end.events
    ] == expected
    assert [(p.id, p.cell) for p in end.particles] == [
        ("a", "outlet"),
        ("p", "floor"),
    ]


@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("offset", [-1e-15, 1e-15])
def test_slide_capacity_checks_other_departure_axes(
    trace, device, axis, offset
):
    """An earlier independent arrival cannot release the outlet's slot."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.2, 1)),
            "outlet": ((0.2, -0.2, 0), (1, 0.2, 1)),
            "extra": ((2, -1, 0), (3, 1, 1))
            if axis == 0
            else ((0.2, -0.2, 2), (1, 0.2, 3)),
        },
    )
    p = Particle("p", "source", (-0.1, -0.2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    pos = [0.5, 0, 0.5]
    pos[axis] = 0.7 + offset
    q = replace(p, id="q", cell="outlet", position=tuple(pos))
    pos[axis] = 2.7 + 1e-15
    u = replace(p, id="u", cell="extra", position=tuple(pos))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    drift = (3, 0, 0) if axis == 0 else (0, 0, 3 + slip)
    opts = dict(
        duration=0.15,
        air_velocity={"source": (3, 1, 0), "outlet": drift, "extra": drift},
        boundaries={("outlet", axis, 1): "open", ("extra", axis, 1): "open"},
        device=device,
    )
    for particles in ((p, q), (p, q, u)):
        start = MotionState(0.0, particles)
        free = advance_motion(cluster, start, capacity=2, **opts)
        times = {e.particle: e.time for e in free.events if e.kind != "retain"}
        assert times["p"] == 0.1
        if offset < 0:
            assert times["q"] > times["p"]
            with pytest.raises(ValueError, match="destination capacity"):
                advance_motion(cluster, start, capacity=1, **opts)
            assert start == MotionState(0.0, particles)
        else:
            assert times["q"] < times["p"]
            assert advance_motion(cluster, start, capacity=1, **opts) == free


@pytest.mark.parametrize("occupied", [False, True])
@pytest.mark.parametrize("vx", [1, -1])
def test_distant_slide_preserves_ordinary_patch_contact(
    trace, device, occupied, vx
):
    """A slide in another room cannot move an exit across a patch rim."""
    edge = 0.6 - vx * 5e-16
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.2, 1)),
            "outlet": ((0.2, -0.2, 0), (1, 0.2, 1)),
            "far": ((0.2, 2, 0), (1, 3, 1)),
            "patch": ((edge, 3, 0), (1, 4, 1)),
        },
    )
    p = Particle("p", "source", (-0.1, -0.2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="outlet", position=(0.5, -0.1, 0.5))
    u = replace(
        p, id="u", cell="far", position=(0.6 - vx * 0.1, 2.7 + 3e-15, 0.5)
    )
    s = replace(p, id="s", cell="patch", position=(0.8, 3.5, 0.5))
    opts = dict(
        duration=0.15,
        air_velocity={
            "source": (3, 1, 0),
            "outlet": (0, 3, 0),
            "far": (vx, 3, 0),
            "patch": (0, 0, 0),
        },
        boundaries={("outlet", 1, 1): "open", ("far", 1, 1): "open"},
        device=device,
    )
    when = (Fraction(3) - Fraction(u.position[1])) / 3
    enters = Fraction(u.position[0]) + vx * when >= Fraction(edge)
    assert enters == (vx < 0)
    pair = (q, u, s) if occupied else (q, u)
    for particles in (pair, (p, *pair)):
        start = MotionState(0.0, particles)
        if occupied and enters:
            with pytest.raises(ValueError, match="destination capacity"):
                advance_motion(cluster, start, capacity=1, **opts)
            assert start == MotionState(0.0, particles)
        end = advance_motion(
            cluster, start, capacity=2 if occupied and enters else 1, **opts
        )
        (event,) = [e for e in end.events if e.particle == "u"]
        assert event.time == float(when) < 0.1
        assert event.record.position[0] == float(
            Fraction(u.position[0]) + vx * when
        )
        assert event.kind == ("cross" if enters else "open")
        if p in particles:
            assert [(e.particle, e.time) for e in end.events[-2:]] == [
                ("p", 0.1),
                ("q", 0.1),
            ]


def test_slide_near_periodic_capacity_cycle(trace, device):
    """A downstream wrap back into the first cell reserves each slot once."""
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.2, 1)),
            "outlet": ((0.2, -0.2, 0), (1, 0.2, 1)),
            "lower": ((2, -1, 0), (3, 0, 1)),
            "upper": ((2, 0, 0), (3, 1, 1)),
        },
    )
    p = Particle("p", "source", (-0.1, -0.2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    lower = replace(p, id="b", cell="lower", position=(2.5, -0.3 + 1e-15, 0.5))
    upper = replace(p, id="a", cell="upper", position=(2.5, 0.7 - 1e-15, 0.5))
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, lower, upper)),
        duration=0.15,
        air_velocity={
            "source": (3, 1, 0),
            "outlet": (0, 0, 0),
            "lower": (0, 3, 0),
            "upper": (0, 3, 0),
        },
        boundaries={("upper", 1, 1): "periodic"},
        capacity=1,
        device=device,
    )
    when = -lower.position[1] / 3
    assert [
        (e.time, e.particle, e.kind, e.destination) for e in end.events[1:]
    ] == [
        (when, "a", "periodic", "lower"),
        (when, "b", "cross", "upper"),
        (0.1, "p", "cross", "outlet"),
    ]


@pytest.mark.parametrize("speed", [8, 10, 3, 49])
@pytest.mark.parametrize("epoch", [0.0, 1.0])
@pytest.mark.parametrize("gap", [0.0, np.spacing(1.0)])
@pytest.mark.parametrize("slide", [False, True])
def test_slide_corner_axis_order_at_rounded_epoch(
    trace, device, speed, epoch, gap, slide
):
    """A second flight after the x crossing must follow the pending z entry."""
    edge = 1.0 + gap
    boxes = {
        "source": ((0, -1, 1), (1, 1, 2)),
        "inlet": ((-1, 0, 0), (0, 1, 1)),
        "outlet": ((0, 0, 0), (1, 2 if slide else edge, 1)),
    }
    if slide:
        boxes["floor"] = ((0, edge, -1), (1, 2, 0))
    cluster = _custom_cluster(trace, boxes)
    p = Particle("p", "source", (0.5, -1, 1), 1e-6, 1000, 1, (4e-15,), 0)
    # An ordinary departure wins a tie by axis. A sliding departure on
    # the same axis as p wins a tie by particle ID.
    q = replace(
        p,
        id="a" if slide else "q",
        cell="inlet",
        position=(-1, 0, 0 if slide else 0.5),
    )
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    vertical = -1 + slip if slide else slip
    air = {
        "source": (0, speed, -1 + slip),
        "inlet": (speed, speed, vertical),
        "outlet": (0, 300, vertical),
    }
    if slide:
        air["floor"] = (0, 0, vertical)
    start = MotionState(epoch, (p, q))
    opts = dict(
        duration=1 / speed + 0.001,
        air_velocity=air,
        boundaries={("outlet", 1, 1): "open"},
        device=device,
    )
    free = advance_motion(cluster, start, capacity=2, **opts)
    instant = Fraction(epoch) + Fraction(1, speed)
    # A one-spacing gap takes less than one float spacing in time to
    # traverse. Only the zero-gap departure can free the slot immediately.
    delay = Fraction(gap) / 300
    assert delay < np.spacing(float(instant))
    entry = ("p", 2, "cross")
    departure = (q.id, 2, "cross") if slide else (q.id, 1, "open")
    contacts = 2 if slide else 1
    assert [e.kind for e in free.events[:contacts]] == ["retain"] * contacts
    transfers = free.events[contacts:]
    assert transfers[0].time == transfers[1].time == float(instant)
    assert float(instant) <= transfers[2].time <= float(instant + delay)
    assert [(e.particle, e.axis, e.kind) for e in transfers] == [
        (q.id, 0, "cross"),
        *([entry, departure] if gap else [departure, entry]),
    ]
    if gap:
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
        assert not start.events and not start.retained
    else:
        assert advance_motion(cluster, start, capacity=1, **opts) == free


@pytest.mark.parametrize("y", [-1.1e-16, 0.0])
@pytest.mark.parametrize("extra", [False, True])
def test_slide_compares_full_warp_batch(trace, device, y, extra):
    """The last batched arrival can round across a slide outside the window."""
    speed = 1 + 1e-6
    rounded = (1 - y) / speed
    entry = float(np.nextafter(rounded, np.inf))
    earlier = float(rounded - 16 * np.spacing(1.0))
    exit_time = (1 - Fraction(y)) / Fraction(speed)
    assert (exit_time > Fraction(entry)) == (y < 0)
    cluster = _custom_cluster(
        trace,
        {
            "source": ((-1, -1, 0), (1, -0.5, 1)),
            "outlet": ((entry, -0.5, 0), (1, 1, 1)),
            "extra": ((2, 0, 0), (3, earlier, 1)),
        },
    )
    p = Particle("p", "source", (0, -0.5, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="outlet", position=(0.9999999, y, 0.5))
    u = replace(p, id="u", cell="extra", position=(2.5, 0, 0.5))
    start = MotionState(0.0, (p, q, u) if extra else (p, q))
    opts = dict(
        duration=1.0,
        air_velocity={
            "source": (1, 1, 0),
            "outlet": (0, speed, 0),
            "extra": (0, 1, 0),
        },
        boundaries={("outlet", 1, 1): "open", ("extra", 1, 1): "open"},
        device=device,
    )
    free = advance_motion(cluster, start, capacity=2, **opts)
    # Distinct exact times can round to the same recorded float.
    order = [e.particle for e in free.events[1:] if e.particle != "u"]
    if exit_time > Fraction(entry):
        assert order == ["p", "q"]
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
        assert not start.events and not start.retained
    else:
        assert order == ["q", "p"]
        assert advance_motion(cluster, start, capacity=1, **opts) == free
        if extra:
            assert free.events[1].time == free.events[2].time == earlier


def test_slide_release_and_second_entry_share_floor_at_one_third(trace, device):
    """A release and a second slide use both slots as two occupants depart."""
    cluster = _custom_cluster(
        trace,
        {
            "top": ((-1, 0, 1), (1, 1, 2)),
            "outlet": ((0, 0, 0), (1, 1, 1)),
            "floor": ((0.5, 0.5, -1), (2, 1, 0)),
            "side": ((1.5, 0.5, 0), (2.5, 1, 1)),
        },
    )
    a = Particle("a", "top", (-1, 0.5, 1), 1e-6, 1000, 1, (4e-15,), 0)
    b = replace(a, id="b", cell="side", position=(2.5, 0.75, 0))
    p = replace(a, id="p", cell="outlet", position=(0, 0, 0.5))
    q1 = replace(a, id="q1", cell="floor", position=(0.75, 0.75, 0))
    q2 = replace(q1, id="q2", position=(1.25, 0.75, 0))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q2, q1, b, a)),
        duration=0.35,
        air_velocity={
            "top": (3, 0, -1 + slip),
            "side": (-1.5, 0, -1 + slip),
            "outlet": (3, 1.5, -3 + slip),
            "floor": (0, 0, -3 + slip),
        },
        boundaries={("floor", 2, -1): "open"},
        capacity=2,
        device=device,
    )
    assert [
        (e.particle, e.destination)
        for e in end.events
        if e.time == 1 / 3 and e.axis == 2
    ] == [
        ("a", "outlet"),
        ("b", "floor"),
        ("p", "floor"),
        ("q1", None),
        ("q2", None),
    ]


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("inlet_height", [1, 2])
@pytest.mark.parametrize(
    "speed, outlet_speed",
    [(3, 2.5), (3, 3), (3, 4), (10, 10.5), (49, 45), (49, 49)],
)
def test_slide_after_ordinary_corner_batch(
    trace, device, extra, inlet_height, speed, outlet_speed
):
    """The next flight starts at the occupant's crossing within the batch."""
    edge = float(np.nextafter(1.0, np.inf))
    launch = Fraction(1, speed)
    entry = Fraction(edge) / speed
    departure = launch + (Fraction(edge) - 1) / Fraction(outlet_speed)
    earlier = float(launch) - 1e-15
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, -2, 1), (1, 1, 2)),
            "inlet": ((-1, 0, 0), (0, inlet_height, 1)),
            "outlet": ((0, 0, 0), (1, edge, 1)),
            "extra": ((-1, 2, 0), (0, 3, 1)),
        },
    )
    p = Particle("p", "source", (0.5, -edge, 1), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="inlet", position=(-1, 0, 0.5))
    u = replace(p, id="u", cell="extra", position=(-earlier, 2.5, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    start = MotionState(0.0, (p, q, u) if extra else (p, q))
    opts = dict(
        duration=float(launch) + 0.001,
        air_velocity={
            "source": (0, speed, -1 + slip),
            "inlet": (speed, speed, slip),
            "outlet": (0, outlet_speed, slip),
            "extra": (1, 0, slip),
        },
        boundaries={("outlet", 1, 1): "open", ("extra", 0, 1): "open"},
        device=device,
    )
    end = advance_motion(cluster, start, capacity=2, **opts)
    batch = end.events[1:-2]
    assert [e.particle for e in batch] == (["q", "u"] if extra else ["q"])
    assert all(e.time == (earlier if extra else float(launch)) for e in batch)
    order = [e.particle for e in end.events[-2:]]
    assert next(
        e.time for e in end.events if e.particle == "p" and e.kind == "cross"
    ) == float(entry)
    if departure > entry:
        assert order == ["p", "q"]
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
        assert not start.events and not start.retained
    else:
        assert order == ["q", "p"]
        assert advance_motion(cluster, start, capacity=1, **opts) == end


@pytest.mark.parametrize(
    "legs, restart", [(1, False), (2, False), (3, False), (2, True)]
)
@pytest.mark.parametrize(
    "speed, slow", [(3, False), (10, False), (8, False), (3, True)]
)
@pytest.mark.parametrize("offset", [-0.25, 0.0, 0.25])
def test_slide_fractional_transfer_oracle(
    trace, device, tmp_path, legs, restart, speed, slow, offset
):
    """Integrate a piecewise constant wind independently of the event solver."""
    # Each route covers one metre in 1/speed s and reaches y = 2/speed.
    # The last two routes include a leg with zero transverse velocity.
    routes = {
        1: [(1, speed, 2)],
        2: [(0.5, speed, 4), (0.5, speed, 0)],
        3: [(0.5, speed, 3), (0.25, 0.75 * speed, 1.5), (0.25, 1.5 * speed, 0)],
    }
    # The 8 m/s case has macroscopic gaps. The 3 and 10 m/s routes
    # round 2/speed in opposite directions. A very slow outlet converts
    # that rounding error into a time shift larger than the device batch.
    distance = 1.25 if speed == 8 or slow else float(np.nextafter(1.0, np.inf))
    edge = 0.375 if speed == 8 else float(np.nextafter(2 / speed, np.inf))
    tie_speed = (Fraction(edge) * speed - 2) / (Fraction(distance) - 1)
    outlet_speed = (
        float(tie_speed) * (1 + offset) if slow else float(tie_speed) + offset
    )
    p = Particle("p", "source", (0.5, -distance, 1), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="leg0", position=(-1, 0, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    boxes = {
        "source": ((0, -2, 1), (1, 1, 2)),
        "outlet": ((0, 0, 0), (1, edge, 1)),
    }
    air = {"source": (0, speed, -1 + slip), "outlet": (0, outlet_speed, slip)}
    x = -1.0
    for i, (width, vx, vy) in enumerate(routes[legs]):
        boxes[f"leg{i}"] = ((x, 0, 0), (x + width, 2, 1))
        air[f"leg{i}"] = (vx, vy, slip)
        x += width
    cluster = _custom_cluster(trace, boxes)
    start = MotionState(0.0, (p, q))
    opts = dict(
        air_velocity=air, boundaries={("outlet", 1, 1): "open"}, device=device
    )
    if restart:
        checkpoint = advance_motion(
            cluster, start, duration=0.75 / speed, capacity=1, **opts
        )
        checkpoint.save(tmp_path / "transfer.json")
        start = MotionState.load(tmp_path / "transfer.json")
        p, q = start.particles
        assert q.cell == "leg1"
        # Continuation only has the binary coordinates saved on disk.
        launch = -Fraction(q.position[0]) / speed
        y = Fraction(q.position[1])
    else:
        launch = y = Fraction(0)
        for width, vx, vy in routes[legs]:
            duration = Fraction(width) / Fraction(vx)
            launch += duration
            y += duration * Fraction(vy)
        assert (launch, y) == (Fraction(1, speed), Fraction(2, speed))
    entry = -Fraction(p.position[1]) / speed
    departure = launch + (Fraction(edge) - y) / Fraction(outlet_speed)
    if not restart:
        assert (departure == entry) == (offset == 0)
        assert (departure > entry) == (offset < 0)
    opts["duration"] = float(entry) + 0.01
    end = advance_motion(cluster, start, capacity=2, **opts)
    # The y exit wins a tie with the z slide. Rounded timestamps alone
    # cannot tell whether the outlet still holds q when p arrives.
    order = [
        e.particle
        for e in end.events
        if e.kind == "open" or e.destination == "outlet" and e.particle == "p"
    ]
    if departure > entry:
        assert order == (["p"] if departure > opts["duration"] else ["p", "q"])
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
        assert start.particles == (p, q)
    else:
        assert order == ["q", "p"]
        assert advance_motion(cluster, start, capacity=1, **opts) == end


@pytest.mark.parametrize("shelf", [False, True])
@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_slide_alternating_transfer_axes(trace, device, shelf, shift):
    """Follow x, y, x, y through four different winds before a z entry."""
    # With a shelf, q first slides 1 m at 5 m/s while drifting in y.
    # Otherwise its first ordinary transfer precedes any sliding contact.
    delay = Fraction(1, 5) if shelf else Fraction(0)
    first_y = delay + Fraction(1, 3)
    second_x = (1 - first_y) / 5
    third_y = 1 + 2 * (1 - second_x) / 7
    departure = first_y + second_x + (1 - second_x) / 7 + (2 - third_y) / 3
    # Use a binary distance and speed whose ratio is the exact exit time.
    distance = departure.numerator / 256
    speed = departure.denominator / 256
    if shift:
        speed = float(np.nextafter(speed, shift * np.inf))
    entry = Fraction(distance) / Fraction(speed)
    assert (entry == departure) == (shift == 0)
    assert (entry < departure) == (shift > 0)
    boxes = {
        "a": ((-1, 0, 0), (0, 1, 1)),
        "b": ((0, 0, 0), (1, 1, 1)),
        "c": ((0, 1, 0), (1, 2, 1)),
        "outlet": ((1, 1, 0), (2, 2, 1)),
        "source": ((1, -distance, 1), (2, 2, 2)),
    }
    p = Particle(
        "p", "source", (1.5, 1 - distance, 1.375), 1e-6, 1000, 1, (4e-15,), 0
    )
    q = replace(p, id="q", cell="a", position=(-1, 0, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    air = {
        "a": (3, 1, -1 + slip),
        "b": (1, 5, slip),
        "c": (7, 2, slip),
        "outlet": (0, 3, slip),
        "source": (0, speed, -1 + slip),
    }
    if shelf:
        boxes["shelf"] = ((-2, 0, 1), (0, 1, 2))
        q = replace(q, cell="shelf", position=(-2, 0, 1))
        air["shelf"] = (5, 1, -1 + slip)
    cluster = _custom_cluster(trace, boxes)
    start = MotionState(0.0, (p, q))
    opts = dict(
        duration=float(entry) + 0.02,
        air_velocity=air,
        boundaries={("outlet", 1, 1): "open"},
        device=device,
    )
    free = advance_motion(cluster, start, capacity=2, **opts)
    path = [
        e.destination
        for e in free.events
        if e.particle == "q" and e.kind == "cross"
    ]
    assert path == (["a"] if shelf else []) + ["b", "c", "outlet"]
    order = [e.particle for e in free.events[-2:]]
    if entry < departure:
        assert order == ["p", "q"]
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
        assert not start.events
    else:
        assert order == ["q", "p"]
        assert advance_motion(cluster, start, capacity=1, **opts) == free


@pytest.mark.parametrize("speed", [0.25, 0.5, 1.0])
def test_slide_keeps_contact_across_fractional_floor_transfer(
    trace, device, speed
):
    """The exact y at the x transfer lies just short of the floor opening."""
    edge = float(np.nextafter(1.0, np.inf))
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, -2, 1), (1, 1, 2)),
            "inlet": ((-1, 0, 0), (0, 2, 1)),
            "outlet": ((0, 0, 0), (1, 1, 1)),
            "floor": ((0, 0.2, -1), (1, 1, 0)),
        },
    )
    p = Particle("p", "source", (0.5, -edge, 1), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="inlet", position=(-1, 0, 0))
    start = MotionState(0.0, (p, q))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        duration=0.11,
        air_velocity={
            "source": (0, 10, -1 + slip),
            "inlet": (10, 2, -1 + slip),
            "outlet": (0, speed, -1 + slip),
            "floor": (0, 0, -1 + slip),
        },
        device=device,
    )
    entry = Fraction(edge) / 10
    departure = Fraction(1, 10) + (Fraction(0.2) - Fraction(1, 5)) / Fraction(
        speed
    )
    free = advance_motion(cluster, start, capacity=2, **opts)
    # The same-axis tie follows stable particle order and shares a slot.
    incoming = ("p", float(entry), "outlet")
    outgoing = ("q", float(departure), "floor")
    assert [(e.particle, e.time, e.destination) for e in free.events[-2:]] == (
        [incoming, outgoing] if entry <= departure else [outgoing, incoming]
    )
    if entry < departure:
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(cluster, start, capacity=1, **opts)
    else:
        assert advance_motion(cluster, start, capacity=1, **opts) == free


@pytest.mark.parametrize(
    "vx, vy, edge, rounded",
    [
        (0, 10, 1 - 5e-15, False),
        (0, 1, 1 - 1e-15, False),
        (0, 10, 1, False),
        (1, 0, 2, False),
        (0, 10, 1, True),
    ],
)
def test_slide_starts_at_individual_floor_contact(
    trace, device, vx, vy, edge, rounded
):
    """A grouped transfer cannot search behind or beyond its own launch."""
    speed = 75 if rounded else 3
    launch = Fraction(1, speed)
    earlier = float(launch) - 1e-15
    cluster = _custom_cluster(
        trace,
        {
            "inlet": ((-1, -7, 1), (0, 2, 2)),
            "outlet": ((0, 0, 1), (1, 10, 2)),
            "below": ((0.5 if vx else 0, 1 if vx else 0, 0), (1, edge, 1)),
            "other": ((3, -1, 2), (4, 1, 3)),
            "side": ((3, 0, 1), (4, 1, 2)),
            "extra": ((-1, 3, 0), (0, 4, 1)),
        },
    )
    q = Particle(
        "q", "inlet", (-1, -6 if rounded else 0, 1), 1e-6, 1000, 1, (4e-15,), 0
    )
    p = replace(q, id="p", cell="other", position=(3.5, -0.35, 2))
    u = replace(q, id="u", cell="extra", position=(-earlier, 3.5, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(0.0, (p, q) if rounded else (p, q, u)),
        duration=0.9 if vx else 0.4,
        air_velocity={
            "inlet": (speed, 525 if rounded else 3, -1 + slip),
            "outlet": (vx, vy, -1 + slip),
            "below": (0, 0, -1 + slip),
            "other": (0, 1, -1 + slip),
            "side": (0, 0, -1 + slip),
            "extra": (1, 0, slip),
        },
        boundaries={("extra", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    # Both inlet trajectories reach y = 1 exactly at x = 0. The new
    # wind can only reach patches at or ahead of that coordinate.
    hits = [e for e in end.events if e.particle == "q" and e.kind == "cross"]
    assert hits[0].time == (float(launch) if rounded else earlier)
    if edge < 1:
        assert len(hits) == 1 and ("q", 2, -1) in end.retained
    else:
        assert len(hits) == 2 and hits[1].destination == "below"
        assert hits[1].time == float(launch + Fraction(vx, 2))
        assert hits[1].record.position[1] == 1


@pytest.mark.parametrize(
    "vx, vy, exit_speed, approach, distance, extra",
    [
        (3, 3, 2.5, 11, 3.666666666667106, False),
        (3, 3, 4, 1, 0.3333333333333582, True),
        (6, 5, 1, 1, 1 / 3, False),
    ],
)
def test_slide_just_before_occupied_exit(
    trace, device, vx, vy, exit_speed, approach, distance, extra
):
    """A slide may start after the transfer or meet a nonbinary y origin."""
    edge = 1 + 1e-13 if vx == 3 else 1.0
    launch = Fraction(1, vx)
    departure = launch + (Fraction(edge) - vy * launch) / Fraction(exit_speed)
    entry = Fraction(distance) / approach
    assert launch < entry < departure
    height = 1 + float(launch) + 2e-14 if vx == 3 else 1.0
    if vx == 3:
        assert launch < Fraction(height) - 1 < entry
    cluster = _custom_cluster(
        trace,
        {
            "source": ((0, -20, 1), (1, 1, 2)),
            "inlet": ((-1, 0, 0), (0, 2, 1)),
            "outlet": ((0, 0, 0), (1, edge, 1)),
            "extra": ((-1, 3, 0), (0, 4, 1)),
        },
    )
    p = Particle(
        "p", "source", (0.5, -distance, height), 1e-6, 1000, 1, (4e-15,), 0
    )
    q = replace(p, id="q", cell="inlet", position=(-1, 0, 0.5))
    u = replace(
        p, id="u", cell="extra", position=(1e-15 - float(launch), 3.5, 0.5)
    )
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    start = MotionState(0.0, (p, q, u) if extra else (p, q))
    opts = dict(
        duration=0.4,
        air_velocity={
            "source": (0, approach, -1 + slip),
            "inlet": (vx, vy, slip),
            "outlet": (0, exit_speed, slip),
            "extra": (1, 0, slip),
        },
        boundaries={("outlet", 1, 1): "open", ("extra", 0, 1): "open"},
        device=device,
    )
    free = advance_motion(cluster, start, capacity=2, **opts)
    assert [(e.particle, e.kind) for e in free.events[-2:]] == [
        ("p", "cross"),
        ("q", "open"),
    ]
    with pytest.raises(ValueError, match="destination capacity"):
        advance_motion(cluster, start, capacity=1, **opts)
    assert not start.events and not start.retained


@pytest.mark.parametrize(
    "width, face, finish",
    [
        (1e16, 1.0, 0.0),
        (1e16, 1.0, 2.0),
        (1e16, 2.0, 2.0),
        (1e16, -1.0, 0.0),
        (1000.0, 5e-14, 0.0),
        (1000.0, 5e-14, 1.0),
        (1000.0, 1e-12, 1.0),
        (1000.0, 0.0, 0.0),
        (1000.0, -5e-14, 0.0),
    ],
)
@pytest.mark.parametrize("intervene", [False, True])
def test_slide_remaining_time_across_zero(
    trace, device, width, face, finish, intervene
):
    """A slide at zero must not erase the rest of another particle's flight."""
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, -width, 0), (1, 2, 1)),
            "outlet": ((1, 0, 0), (2, 1, 1)),
            "other": ((-width, 3, 0), (face, 4, 1)),
            "extra": ((-width, 5, 0), (0.5, 6, 1)),
        },
    )
    p = Particle("p", "room", (1, -width, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(-width, 3.5, 0.5))
    r = replace(q, id="r", cell="extra", position=(-width, 5.5, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(-width, (p, q, r) if intervene else (p, q)),
        duration=width + finish,
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "other": (1, 0, slip),
            "extra": (1, 0, slip),
        },
        boundaries={("other", 0, 1): "open", ("extra", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    # In the mesh frame q has x(t) = t. Its exact exit time is the face
    # coordinate even when width + face rounds to width.
    expected = [(-width, "p", "retain"), (0.0, "p", "cross")]
    live = [replace(p, cell="outlet", position=(1, 0, 0.5))]
    exits = [(q, face)]
    if intervene:
        exits.append((r, 0.5))
    for particle, exit_time in exits:
        if exit_time <= finish:
            expected.append((exit_time, particle.id, "open"))
        else:
            live.append(
                replace(particle, position=(finish, *particle.position[1:]))
            )
    assert end.particles == tuple(live)
    assert end.time == finish
    assert [(e.time, e.particle, e.kind) for e in end.events] == sorted(
        expected
    )


@pytest.mark.parametrize("face", [1.0, 100.0])
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("intervene", [False, True])
def test_slide_from_negative_epoch(trace, device, face, restart, intervene):
    """The outlet flight starts one second after a large negative epoch."""
    width = 1e16
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, -width - 2, 0), (1, 2, 1)),
            "outlet": ((1, -width, 0), (2, face, 1)),
            "other": ((0, 101, 0), (64, 102, 1)),
        },
    )
    p = Particle("p", "room", (1, -width - 2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, 101.5, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "room": (1, 2, slip),
            "outlet": (0, 1, slip),
            "other": (1, 0, slip),
        },
        boundaries={("outlet", 1, 1): "open", ("other", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    state = MotionState(-width, (p, q) if intervene else (p,))
    # Reach y = -width after one second. In the outlet y(t) = t - 1.
    if restart:
        state = advance_motion(cluster, state, duration=width, **opts)
        assert state.time == 0
        assert state.particles == (
            replace(p, cell="outlet", position=(1, -1, 0.5)),
        )
    end = advance_motion(
        cluster, state, duration=(face + 1 if restart else width + 102), **opts
    )
    assert not end.particles
    expected = [(-width, "retain"), (-width, "cross")]
    if intervene:
        expected.append((-width + 64, "open"))
    expected.append((face + 1, "open"))
    assert [(e.time, e.kind) for e in end.events] == expected


@pytest.mark.parametrize("face", [-5e-17, 0.0, 5e-17, 5e-14])
@pytest.mark.parametrize("finish", [0.0, 1.0])
def test_slide_before_zero_preserves_exit(trace, device, face, finish):
    """Rounding the delay from t = -1 can erase a small absolute exit time."""
    width = 1000.0
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, -width, 0), (1, 2, 1)),
            "outlet": ((1, -1, 0), (2, 1, 1)),
            "other": ((-width, 3, 0), (face, 4, 1)),
        },
    )
    p = Particle("p", "room", (1, -width, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(-width, 3.5, 0.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(-width, (p, q)),
        duration=width + finish,
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "other": (1, 0, slip),
        },
        boundaries={("other", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    expected = [(-width, "retain"), (-1, "cross")]
    live = [replace(p, cell="outlet", position=(1, -1, 0.5))]
    if face <= finish:
        expected.append((face, "open"))
    else:
        live.append(replace(q, position=(0, 3.5, 0.5)))
    assert [(e.time, e.kind) for e in end.events] == expected
    assert end.particles == tuple(live)


def test_slide_rounded_endpoint_never_reverses(trace, device):
    """A step ending at float(1/3) accepts the crossing without backing up."""
    cluster = _custom_cluster(
        trace,
        {
            "room": ((-1, -1, 0), (0, 1, 1)),
            "outlet": ((0, 0, 0), (1, 1, 1)),
        },
    )
    p = Particle("p", "room", (0, -1, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    end = advance_motion(
        cluster,
        MotionState(0.0, (p,)),
        duration=1 / 3,
        air_velocity={"room": (1, 3, 0), "outlet": (1, 0, 0)},
        capacity=1,
        device=device,
    )
    assert end.events[-1].time == end.time
    assert end.particles[0].cell == "outlet"
    assert end.particles[0].position[0] == 0


@pytest.mark.parametrize("epoch", [-1e16, 0.0, 64.0, 1e16])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("speed", [0.5, 1.0])
@pytest.mark.parametrize("intervene", [False, True])
def test_slide_checkpoint_across_clock_translations(
    trace, device, epoch, direction, speed, intervene
):
    """An unrelated exit and a clock shift leave the outlet flight intact."""
    width = 1e16
    duration = 2 * width + 4 if speed == 0.5 else width
    # At epoch = width the exit at 2 * width + 2 rounds down to the
    # faster particle's checkpoint. Its position still belongs to 2 * width.
    interrupt = width + 2 if speed == 0.5 or epoch == width else width - 64
    room = (-width - 2, 2) if direction > 0 else (-2, width + 2)
    outlet = (-width, 100) if direction > 0 else (-100, width)
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, room[0], 0), (1, room[1], 1)),
            "outlet": ((1, outlet[0], 0), (2, outlet[1], 1)),
            "other": ((0, 103, 2), (interrupt, 104, 3)),
        },
    )
    p = Particle(
        "p",
        "room",
        (1, -direction * (width + 2), 0.5),
        1e-6,
        1000,
        1,
        (4e-15,),
        0,
    )
    q = replace(p, id="q", cell="other", position=(0, 103.5, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "room": (1, 2 * direction, slip),
            "outlet": (0, speed * direction, slip),
            "other": (1, 0, slip),
        },
        boundaries={("outlet", 1, direction): "open", ("other", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    start = MotionState(epoch, (p, q) if intervene else (p,))
    checkpoint = advance_motion(cluster, start, duration=duration, **opts)
    # The first second belongs to the slide. Keep it in the subtraction
    # even when duration - 1 rounds back to duration.
    y = direction * (1.5 if speed == 0.5 else -1)
    assert checkpoint.particles == (
        replace(p, cell="outlet", position=(1, y, 0.5)),
    )
    if intervene:
        assert checkpoint.events[-1].particle == "q"
        assert checkpoint.events[-1].time == epoch + interrupt
    resumed = advance_motion(cluster, checkpoint, duration=256, **opts)
    direct = advance_motion(cluster, start, duration=duration + 256, **opts)
    assert not direct.particles
    assert resumed == direct
    assert direct.events[-1].time == float(
        Fraction(epoch) + 1 + (Fraction(width) + 100) / Fraction(speed)
    )


@pytest.mark.parametrize("patch", [(1, 3), (-1, 1), (-1, 3)])
@pytest.mark.parametrize("extra", [0, 4, 128])
@pytest.mark.parametrize("batch", ["single", "earlier", "deferred"])
def test_slide_companion_impact(trace, device, patch, extra, batch):
    """An accepted x impact uses its own y, even at a rounded endpoint."""
    w = 1e16
    lo, hi = patch
    boxes = {
        "room": ((0, -w - 2, 0), (1, 2, 1)),
        "outlet": ((1, -w, 0), (2, 100, 1)),
        "other": ((0, -w, 2), (w + 2, 4, 3)),
        "receiver": ((w + 2, lo, 2), (w + 10, hi, 3)),
    }
    p = Particle("p", "room", (1, -w - 2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, -w, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    air = {
        "room": (1, 2, slip),
        "outlet": (0, 1, slip),
        "other": (1, 1, slip),
        "receiver": (0, 0, slip),
    }
    particles = (p, q)
    if batch != "single":
        # u enters q's full cell in the same x batch. A simultaneous
        # slide makes q's later departure conditional on that transfer.
        deferred = batch == "deferred"
        if deferred:
            boxes["outlet"] = ((1, 0, 0), (2, 100, 1))
            air["room"] = (1, 1, slip)
            p = replace(p, position=(1, -w, 0.5))
        boxes["inlet"] = ((-w, -w, 2), (0, 4, 3))
        air["inlet"] = (1, 0, slip)
        x = -w if deferred else -w + 8
        u = replace(q, id="u", cell="inlet", position=(x, -w, 2.5))
        particles = (p, q, u)
    cluster = _custom_cluster(trace, boxes)
    start = MotionState(w, particles)
    opts = dict(
        duration=w + extra,
        air_velocity=air,
        boundaries={("other", 0, 1): "open"},
        capacity=1,
        device=device,
    )
    end = advance_motion(cluster, start, **opts)
    live = {p.id: p for p in end.particles}
    if batch != "deferred" and extra == 0:
        assert live["p"].position == (1, -1, 0.5)
    if batch != "single":
        assert live["u"].cell == "other"
    # At x = w + 2, q has moved from -w to 2 in y. Its impact time
    # rounds down to 2w, where a bystander would still have y = 0.
    (hit,) = [e for e in end.events if e.particle == "q"]
    assert hit.time == 2 * w - (8 if batch == "earlier" else 0)
    assert hit.record == replace(q, position=(w + 2, 2, 2.5))
    if lo <= 2 <= hi:
        assert hit.kind == "cross" and hit.destination == "receiver"
        assert live["q"] == replace(hit.record, cell="receiver")
        with pytest.raises(ValueError, match="destination capacity"):
            advance_motion(
                cluster,
                start,
                **{
                    **opts,
                    "capacity": {**dict.fromkeys(boxes, 1), "receiver": 0},
                },
            )
        assert not start.events and start.particles == particles
    else:
        assert hit.kind == "open" and hit.destination is None
        assert "q" not in live
        if batch == "single" and extra == 0:
            # A closed exterior retains q beyond the patch. Rewinding
            # its y to zero would put it inside the patch on restart.
            opts["boundaries"] = {}
            retained = advance_motion(cluster, start, **opts)
            assert retained.particles[-1] == hit.record
            assert retained.retained == (("q", 0, 1),)
            opts["duration"] = 4
            resumed = advance_motion(cluster, retained, **opts)
            assert resumed.particles[-1].cell == "other"
            assert resumed.particles[-1].position == (w + 2, 4, 2.5)


@pytest.mark.parametrize("offset", [-2, 0, 2])
@pytest.mark.parametrize("extra", [0, 128])
def test_slide_companion_next_flight(trace, device, offset, extra):
    """Time a y transfer and its new wind on either side of a rounded hit."""
    w = 1e16
    face = w + offset
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, -w - 2, 0), (1, 2, 1)),
            "outlet": ((1, -w, 0), (2, 100, 1)),
            "other": ((-w, 0, 2), (256, face, 3)),
            "receiver": ((offset - 1, face, 2), (offset + 1, w + 10, 3)),
        },
    )
    p = Particle("p", "room", (1, -w - 2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(-w, 0, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    wind = (-1 if offset < 0 else 1) / 256
    end = advance_motion(
        cluster,
        MotionState(w, (p, q)),
        duration=w + extra,
        air_velocity={
            "room": (1, 2, slip),
            "outlet": (0, 1, slip),
            "other": (1, 1, slip),
            "receiver": (wind, 0, slip),
        },
        boundaries={("other", 1, 1): "open"},
        capacity=1,
        device=device,
    )
    (hit,) = [e for e in end.events if e.particle == "q"]
    assert hit.time == 2 * w and hit.destination == "receiver"
    assert hit.record.position == (offset, face, 2.5)
    x = offset + wind * max(0, extra - offset)
    assert end.particles[-1] == replace(
        q, cell="receiver", position=(x, face, 2.5)
    )


@pytest.mark.parametrize("slider", [False, True])
@pytest.mark.parametrize("exchange", [False, True])
@pytest.mark.parametrize("y", [-10, 10])
def test_slide_activation_after_transfer(trace, device, slider, exchange, y):
    """Tracking can start after an earlier batch launched the receiver wind."""
    w = 1e16
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, 0, 0), (2 * w, w - 8, 1)),
            "outlet": ((w + 100, w - 8, 0), (2 * w, w, 1)),
            "inlet": ((-w + 8, -20, 2), (0, 200, 3)),
            "other": ((0, -20, 2), (w + 2, 200, 3)),
            "receiver": ((w + 2, -20, 2), (w + 100, y + 132, 3)),
        },
    )
    p = Particle("p", "room", (0, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    u = replace(p, id="u", cell="inlet", position=(-w + 8, 50, 2.5))
    q = replace(p, id="q", cell="other", position=(0, y, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "inlet": (1, 0, slip),
            "other": (1, 0, slip),
            "receiver": (0, 1, slip),
        },
        capacity=1,
        device=device,
    )
    particles = (q,) + ((u,) if exchange else ()) + ((p,) if slider else ())
    start = MotionState(w, particles)
    end = advance_motion(cluster, start, duration=w + 128, **opts)
    # The tracked flight starts at 2w+2 even if the exchange was recorded
    # at 2w-8. The ordinary path groups the nearby retain at the endpoint.
    expected = y + (126 if slider else 132)
    occupant = next(s for s in end.particles if s.id == "q")
    assert occupant == replace(
        q, cell="receiver", position=(w + 2, expected, 2.5)
    )
    resumed = advance_motion(cluster, end, duration=8, **opts)
    assert ("q", 1, 1) in resumed.retained
    assert (
        next(s for s in resumed.particles if s.id == "q").position[1] == y + 132
    )


@pytest.mark.parametrize("epoch", [0.0, 1e16])
@pytest.mark.parametrize("speed", [1, 10])
@pytest.mark.parametrize("continuing", [False, True])
def test_slide_before_batch_clock(trace, device, epoch, speed, continuing):
    """A slide one second before the batch starts the new wind immediately."""
    w = 1e16
    p = Particle("p", "other", (0, -w + 4, 2.5), 1e-6, 1000, 1, (4e-15,), 0)
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    if continuing:
        boxes = {
            "other": ((-w + 2, 0, 2), (0, 10, 3)),
            "mid": ((0, 0, 2), (200, 10, 3)),
            "receiver": ((1, -200, 2), (2000, 0, 3)),
        }
        air = {
            "other": (1, -1, slip),
            "mid": (1, -1, slip),
            "receiver": (speed, 0, slip),
        }
        start = MotionState(
            epoch,
            (replace(p, position=(-w + 2, 0, 2.5)),),
            retained=(("p", 1, -1),),
        )
        entry = (1, 0, 2.5)
        expected = (1 + 129 * speed, 0, 2.5)
    else:
        boxes = {
            "other": ((0, -w, 2), (w - 2, 200, 3)),
            "receiver": ((w - 2, 3, 2), (w + 100, 2000, 3)),
        }
        air = {"other": (1, 1, slip), "receiver": (0, speed, slip)}
        start = MotionState(epoch, (p,))
        entry = (w - 2, 3, 2.5)
        expected = (w - 2, 3 + 129 * speed, 2.5)
    end = advance_motion(
        _custom_cluster(trace, boxes),
        start,
        duration=w + 128,
        air_velocity=air,
        capacity=1,
        device=device,
    )
    # The wall contact or transfer occurs after w-2 seconds. One second
    # of sliding leaves 129 seconds for motion in the receiving cell.
    assert end.events[-1].record.position == entry
    assert end.particles == (replace(p, cell="receiver", position=expected),)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("slider", [False, True])
def test_slide_companion_grouped_corner(trace, device, sign, wide, slider):
    """A grouped x hit meets the patch on the already reached y wall."""
    w = 1e16
    far = 10 if wide else 2
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, -w - 2, 0), (1, 2, 1)),
            "outlet": ((1, -w, 0), (2, 100, 1)),
            "other": (
                (0, -w if sign > 0 else -2, 2),
                (w + 4, 2 if sign > 0 else w, 3),
            ),
            "receiver": (
                (w + 4, 1 if sign > 0 else -far, 2),
                (w + 10, far if sign > 0 else -1, 3),
            ),
        },
    )
    p = Particle("p", "room", (1, -w - 2, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, -sign * w, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(w, (p, q) if slider else (q,)),
        duration=w + 128,
        air_velocity={
            "room": (1, 2, slip),
            "outlet": (0, 1, slip),
            "other": (1, sign, slip),
            "receiver": (0, 0, slip),
        },
        boundaries={("other", 0, 1): "open", ("outlet", 1, 1): "open"},
        capacity=1,
        device=device,
    )
    (hit,) = [e for e in end.events if e.particle == "q"]
    assert hit.kind == "cross" and hit.destination == "receiver"
    assert hit.record.position == (w + 4, sign * 2, 2.5)
    assert end.particles[-1] == replace(hit.record, cell="receiver")


@pytest.mark.parametrize("wind", [0.0, 1e-20])
def test_slide_activation_with_stationary_receiver(trace, device, wind):
    """Stopping transverse motion preserves the individual impact point."""
    w = 1e16
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, 0, 0), (w - 8, 2 * w, 1)),
            "outlet": ((w - 8, w + 100, 0), (w, 2 * w, 1)),
            "other": ((0, -w, 2), (w + 2, 200, 3)),
            "receiver": ((w + 2, -20, 2), (w + 100, 142, 3)),
        },
    )
    p = Particle("p", "room", (0, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, -w, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        p.radius, p.density, 288.15, 101325.0
    )
    end = advance_motion(
        cluster,
        MotionState(w, (p, q)),
        duration=w + 128,
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "other": (1, 1, slip),
            "receiver": (0, wind, slip),
        },
        capacity=1,
        device=device,
    )
    # The x batch starts at 2w-8, but q arrives at 2w+2 with y = 2.
    # Another 126 s at either speed leaves y unchanged in float64.
    assert end.particles[-1] == replace(
        q, cell="receiver", position=(w + 2, 2, 2.5)
    )


@pytest.mark.parametrize(
    "duration, wall, height", [(16, 22, 19), (20, 36, 26), (16, 22, 100)]
)
@pytest.mark.parametrize("sign, offset", [(1, 0), (-1, 0), (1, -10)])
@pytest.mark.parametrize("neighbor", [False, True])
@pytest.mark.parametrize("slider", [False, True])
def test_slide_activation_after_future_retain(
    trace, device, duration, wall, height, sign, offset, neighbor, slider
):
    """An ordinary grouped x retain cannot advance y past a tracked stop."""
    epoch = 2e16 - 16
    edge = offset + sign * height
    lo, hi = sorted((offset, edge))
    boxes = {
        "room": ((0, 0, 0), (8, 100, 1)),
        "outlet": ((8, 16, 0), (20, 100, 1)),
        "other": ((0, lo, 2), (wall, hi, 3)),
    }
    if neighbor:
        left, right = sorted((edge, edge + sign * 100))
        boxes["side"] = ((0, left, 2), (wall, right, 3))
    cluster = _custom_cluster(trace, boxes)
    p = Particle("p", "room", (0, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, offset, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "other": (1, sign, slip),
            "side": (0, 0, slip),
        },
        capacity=1,
        device=device,
    )
    start = MotionState(epoch, (p, q) if slider else (q,))
    end = advance_motion(cluster, start, duration=duration, **opts)
    assert end.time == epoch + duration
    # Without a slide, the original 64 s grouping window also accepts
    # the nearby transverse hit. Tracking admits only the x retain here.
    grouped = not slider and height < wall
    expected_y = edge if grouped else offset + sign * duration
    assert end.particles[-1] == replace(
        q,
        cell="side" if grouped and neighbor else "other",
        position=(wall, expected_y, 2.5),
    )
    if slider:
        assert end.particles[0] == replace(
            p, cell="outlet", position=(8, 16, 0.5)
        )
        assert end.retained == (("q", 0, 1),)
        assert [(e.particle, e.kind) for e in end.events] == [
            ("p", "retain"),
            ("q", "retain"),
            ("p", "cross"),
        ]
    resumed = advance_motion(cluster, end, duration=8, **opts)
    if height < wall:
        assert resumed.particles[-1].position == (wall, edge, 2.5)
        assert resumed.particles[-1].cell == ("side" if neighbor else "other")
        assert [
            (e.axis, e.kind) for e in resumed.events if e.particle == "q"
        ] == [(0, "retain"), (1, "cross" if neighbor else "retain")]
    else:
        assert resumed.particles[-1].position == (
            wall,
            offset + sign * (duration + 8),
            2.5,
        )


@pytest.mark.parametrize("stop", [-2e16, 16, 2e16])
@pytest.mark.parametrize("wall", [16.5, 17, 18, 19, 22])
@pytest.mark.parametrize("sign", [-1, 1])
def test_slide_does_not_replay_grouped_retain(trace, device, stop, wall, sign):
    """A slide at 16 s cannot replay another particle's 8 s retain."""
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, 0, 0), (8, 100, 1)),
            "outlet": ((8, 16, 0), (20, 100, 1)),
            "other": ((0, -100, 2), (wall, 100, 3)),
        },
    )
    p = Particle("p", "room", (0, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, 0, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "other": (1, sign, slip),
        },
        capacity=1,
        device=device,
    )
    start = MotionState(stop - 16, (p, q))
    mid = advance_motion(cluster, start, duration=16, **opts)
    direct = advance_motion(cluster, start, duration=24, **opts)
    resumed = advance_motion(cluster, mid, duration=8, **opts)
    assert mid.time == stop
    # The large clock groups the x retain with p at +8 s. The normal
    # coordinate stays on the wall, while y travels for exactly 16 s.
    x = 16 if stop == 16 else wall
    assert mid.particles[-1].position == (x, sign * 16, 2.5)
    assert direct.particles[-1].position == (wall, sign * 24, 2.5)
    assert resumed == direct
    if stop != 16:
        (hit,) = [e for e in mid.events if e.particle == "q"]
        assert (hit.kind, hit.time) == ("retain", stop - 8)
        assert hit.record.position == (wall, sign * 8, 2.5)
        assert mid.events == direct.events
        alone = advance_motion(
            cluster, MotionState(stop - 16, (q,)), duration=16, **opts
        )
        assert alone.particles == (mid.particles[-1],)


@pytest.mark.parametrize("stop", [-2e16, 2e16])
@pytest.mark.parametrize("wall", [16.5, 17, 18])
def test_slide_preserves_current_rounded_retain(trace, device, stop, wall):
    """Keep a real tracked hit beyond the patch that ends at y = 16."""
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, 0, 0), (8, 100, 1)),
            "outlet": ((8, 16, 0), (20, 100, 1)),
            "other": ((0, 0, 2), (wall, 100, 3)),
            "behind": ((wall, 15, 2), (30, 16, 3)),
        },
    )
    p = Particle("p", "room", (8, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, 0, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "other": (1, 1, slip),
            "behind": (0, 0, slip),
        },
        capacity=1,
        device=device,
    )
    # Here p is already sliding, so q is routed at its own impact.
    start = MotionState(stop - 16, (p, q), retained=(("p", 0, 1),))
    mid = advance_motion(cluster, start, duration=16, **opts)
    (hit,) = [e for e in mid.events if e.particle == "q"]
    assert (hit.kind, hit.time) == ("retain", stop)
    assert hit.record.position == (wall, wall, 2.5)
    assert mid.particles[-1] == hit.record
    resumed = advance_motion(cluster, mid, duration=8, **opts)
    assert resumed.events == mid.events
    assert resumed.particles[-1].cell == "other"


@pytest.mark.parametrize("stop", [-2e16, 16, 2e16])
@pytest.mark.parametrize("late_axis", [0, 1])
@pytest.mark.parametrize("patch", [False, True])
def test_slide_companion_rounded_corner(trace, device, stop, late_axis, patch):
    """Two retained axes keep the last physical contact through restart."""
    lengths = [16.5, 16.5]
    lengths[late_axis] = 17
    boxes = {
        "room": ((0, 0, 0), (8, 100, 1)),
        "outlet": ((8, 4, 0), (20, 100, 1)),
        "other": ((0, 0, 2), (*lengths, 100)),
    }
    p = Particle("p", "room", (8, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, 0, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    wind = {
        "room": (1, 1, slip),
        "outlet": (0, 0, slip),
        "other": (1, 1, 1 + slip),
    }
    if patch:
        # The later wall has no opening at z = 19.5. Rewinding to the
        # earlier impact at z = 19 would put q inside the patch.
        lower = [15, 15, 18.75]
        lower[late_axis] = 17
        boxes["behind"] = (tuple(lower), (30, 30, 19.25))
        wind["behind"] = (0, 0, slip)
    cluster = _custom_cluster(trace, boxes)
    opts = dict(air_velocity=wind, capacity=1, device=device)
    start = MotionState(stop - 16, (p, q), retained=(("p", 0, 1),))
    mid = advance_motion(cluster, start, duration=16, **opts)
    resumed = advance_motion(cluster, mid, duration=8, **opts)
    direct = advance_motion(cluster, start, duration=24, **opts)
    assert resumed.events == direct.events
    assert resumed.particles[-1].cell == direct.particles[-1].cell == "other"
    assert direct.particles[-1].position == (*lengths, 26.5)
    # At an ordinary clock, both contacts occur after the checkpoint.
    # At the large clocks, both round to the endpoint in axis order.
    axes = (1 - late_axis, late_axis) if stop == 16 else (0, 1)
    assert [
        (e.axis, e.kind, e.time, e.record.position[2])
        for e in direct.events
        if e.particle == "q"
    ] == [
        (a, "retain", start.time + lengths[a], 2.5 + lengths[a]) for a in axes
    ]
    if stop == 16:
        assert mid.particles[-1].position == (16, 16, 18.5)
        assert resumed == direct
    else:
        assert mid.events == direct.events
        assert mid.particles[-1].position == (*lengths, 19.5)
        assert mid.retained == (("q", 0, 1), ("q", 1, 1))
        # The public checkpoint holds the 17 s contact at a rounded 16 s.
        assert resumed.particles[-1].position == (*lengths, 27.5)


@pytest.mark.parametrize("stop", [-2e16, 2e16])
@pytest.mark.parametrize("end_x", [17, 100])
def test_slide_companion_rounded_corner_transfer(trace, device, stop, end_x):
    """A y transfer replaces the source contact even if its x wall continues."""
    cluster = _custom_cluster(
        trace,
        {
            "room": ((0, 0, 0), (8, 100, 1)),
            "outlet": ((8, 4, 0), (20, 100, 1)),
            "other": ((0, 0, 2), (17, 16.5, 100)),
            "next": ((0, 16.5, 2), (end_x, 100, 1000)),
        },
    )
    p = Particle("p", "room", (8, 0, 0.5), 1e-6, 1000, 1, (4e-15,), 0)
    q = replace(p, id="q", cell="other", position=(0, 0, 2.5))
    slip = parcel_motion.get_particle_settling_velocity_via_system_state(
        q.radius, q.density, 288.15, 101325.0
    )
    opts = dict(
        air_velocity={
            "room": (1, 1, slip),
            "outlet": (0, 0, slip),
            "other": (1, 1, 1 + slip),
            "next": (1, 1, 2 + slip),
        },
        capacity=1,
        device=device,
    )
    start = MotionState(stop - 16, (p, q), retained=(("p", 0, 1),))
    mid = advance_motion(cluster, start, duration=16, **opts)
    direct = advance_motion(cluster, start, duration=24, **opts)
    resumed = advance_motion(cluster, mid, duration=8, **opts)
    assert mid.events == resumed.events == direct.events
    assert [
        (e.axis, e.kind, e.time, e.record.position[2])
        for e in mid.events
        if e.particle == "q"
    ] == [(0, "retain", stop, 19.5), (1, "cross", stop, 19)]
    # The new wind starts at 16.5 s. Carrying the 17 s source hit into
    # this flight would add half a second of motion at the checkpoint.
    assert mid.particles[-1] == replace(q, cell="next", position=(17, 16.5, 19))
    assert mid.retained == ((("q", 0, 1),) if end_x == 17 else ())
    assert direct.particles[-1].position == (min(end_x, 24.5), 24, 34)
    assert resumed.particles[-1].position == (min(end_x, 25), 24.5, 35)
