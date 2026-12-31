"""Analytical geometry, trajectory and extensive-inventory checks for parcels."""

from collections import Counter
from dataclasses import replace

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
