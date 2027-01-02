"""Resolved Stokes settling with event-time migration in a translating mesh."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import warp as wp

from particula._citation_guard import unqualified
from particula.dynamics.parcel import RD
from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.gpu.kernels.parcel_motion import (
    _displace_flights,
    arrivals,
    displace,
)
from particula.particles.properties import settling_velocity
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_via_system_state,
)


@dataclass(frozen=True)
class Particle:
    """Stable ID, world position (m), radius (m), density (kg/m³) and inventory.

    Count is represented number, masses are kg per particle, and charge is
    elementary charges per particle. Cell IDs are independent of storage slots.
    """

    id: str
    cell: str
    position: tuple
    radius: float
    density: float
    count: float
    masses: tuple
    charge: float

    def __post_init__(self):
        """Validate the physical inputs and retain owned values."""
        object.__setattr__(self, "position", tuple(self.position))
        object.__setattr__(self, "masses", tuple(self.masses))
        if (
            not self.id
            or len(self.position) != 3
            or not self.masses
            or not np.isfinite(
                [
                    *self.position,
                    self.radius,
                    self.density,
                    self.count,
                    *self.masses,
                    self.charge,
                ]
            ).all()
            or min(self.radius, self.density, self.count) <= 0
            or min(self.masses) < 0
            or sum(self.masses) <= 0
        ):
            raise ValueError(
                "invalid particle identity, position or extensive inventory"
            )


@dataclass(frozen=True)
class Crossing:
    """Face event at absolute seconds with its represented inventory."""

    time: float
    particle: str
    source: str
    destination: str | None
    axis: int
    kind: str
    record: Particle


@dataclass(frozen=True)
class MotionState:
    """Restart boundary with world coordinates and cumulative events."""

    time: float
    particles: tuple[Particle, ...]
    events: tuple[Crossing, ...] = ()
    geometry: str = ""
    retained: tuple = ()  # (particle ID, axis, outward sign) in wall contact

    def save(self, path):
        """Write the completed checkpoint to JSON.

        NumPy longdouble fields are supported in memory only. Saving
        them raises TypeError to avoid losing precision.
        """
        Path(path).write_text(json.dumps(asdict(self), allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        """Read a checkpoint for validation at continuation."""
        fields = json.loads(Path(path).read_text())
        particles = tuple(Particle(**p) for p in fields["particles"])
        events = tuple(
            Crossing(**{**e, "record": Particle(**e["record"])})
            for e in fields["events"]
        )
        return cls(
            fields["time"],
            particles,
            events,
            fields["geometry"],
            tuple(map(tuple, fields.get("retained", ()))),
        )

    def rebind_geometry(
        self, cluster, *, mesh_velocity=(0.0, 0.0, 0.0), boundaries=None
    ):
        """Adopt explicitly updated bounds at a completed motion boundary.

        Each live particle must still lie in its declared cell at this time.
        Subsequent crossings use the new shared faces and boundary policies.
        """
        mesh = _vector(mesh_velocity)
        boxes = {k: np.asarray(v) for k, v in cluster.bounds.items()}
        _, digest = _boundary_rules(boxes, mesh, boundaries)
        for particle in self.particles:
            if particle.cell not in boxes:
                raise ValueError(
                    "rebound layout must contain every occupied cell"
                )
            lo, hi = boxes[particle.cell] + mesh * self.time
            x = np.asarray(particle.position)
            if np.any(x < lo) or np.any(x > hi):
                raise ValueError("updated geometry excludes a live particle")
        return replace(self, geometry=digest, retained=())


def _vector(v):
    v = np.asarray(v, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("require finite xyz velocity in m/s")
    return v


def _destination(
    cluster, cell, axis, sign, x, boxes, periodic=False, *, validate=True
):
    """Find an oriented face patch containing the trajectory intersection."""
    face = boxes[cell][int(sign > 0), axis]
    if periodic:
        face = (
            min(b[0, axis] for b in boxes.values())
            if sign > 0
            else max(b[1, axis] for b in boxes.values())
        )
    others = np.arange(3) != axis
    candidates = []
    for k, b in boxes.items():
        shared = (cell, k, axis) if sign > 0 else (k, cell, axis)
        if (not periodic and shared not in cluster.faces) or b[
            int(sign < 0), axis
        ] != face:
            continue
        lo, hi = b[:, others]
        if periodic:
            # Wrapped faces lack a cluster.faces entry. Exclude edges and
            # corners, but allow a sliding particle on a valid patch's rim.
            lo = np.maximum(lo, boxes[cell][0, others])
            hi = np.minimum(hi, boxes[cell][1, others])
            if np.any(lo >= hi):
                continue
        if np.all(x[others] >= lo) and np.all(x[others] <= hi):
            candidates.append(k)
    if periodic and validate and not candidates:
        raise ValueError("unpaired periodic face")
    return min(candidates) if candidates else None, face


def _local_positions(state, live, boxes, offset):
    """Recover mesh coordinates before checking cell ownership."""
    positions = {k: np.asarray(p.position) - offset for k, p in live.items()}
    for k, axis, sign in state.retained:
        if k not in live or axis not in range(3) or sign not in (-1, 1):
            raise ValueError("invalid retained contact in checkpoint")
        p = live[k]
        face = boxes[p.cell][int(sign > 0), axis]
        # Subtracting a large translation can lose the exact local face.
        # Match the checkpoint writer's rounded world coordinate instead.
        if p.position[axis] == face + offset[axis]:
            positions[k][axis] = face
    return positions


@unqualified
def _initial_motion(
    state, boxes, air_velocity, mesh, capacity, temperature, pressure
):
    velocity = {
        k: _vector(
            air_velocity[k] if isinstance(air_velocity, dict) else air_velocity
        )
        for k in boxes
    }
    limits = {
        k: capacity[k] if isinstance(capacity, dict) else capacity
        for k in boxes
    }
    if any(type(v) is not int or v < 0 for v in limits.values()):
        raise ValueError("capacity must be a nonnegative integer per cell")
    live = {p.id: p for p in state.particles}
    if len(live) != len(state.particles):
        raise ValueError("duplicate live particle ID")
    occupancy = Counter(p.cell for p in live.values())
    if any(k not in boxes or n > limits[k] for k, n in occupancy.items()):
        raise ValueError("initial cell or occupancy invalid")
    offset = mesh * state.time
    positions = _local_positions(state, live, boxes, offset)
    for k, x in positions.items():
        b = boxes[live[k].cell]
        tolerance = (
            32 * np.finfo(float).eps * np.maximum(1, np.max(np.abs(b), axis=0))
        )
        # Padding an outermost finite face can only extend its comparison
        # bound out to infinity. Clip against the original box below.
        with np.errstate(over="ignore"):
            outside = (x < b[0] - tolerance) | (x > b[1] + tolerance)
        if np.any(outside):
            # A crossing or a tangential flight can also round onto a
            # translated face. Check each suspect axis in the stored frame.
            world = np.asarray(live[k].position)
            lo, hi = b + offset
            if np.any(outside & ((world < lo) | (world > hi))):
                raise ValueError("particle lies outside its claimed cell")
        positions[k] = np.clip(x, *b)
    speed = {}
    viscosity = _unobserved_viscosity(temperature)
    for k, p in live.items():
        v = float(
            get_particle_settling_velocity_via_system_state(
                p.radius, p.density, temperature, pressure
            )
        )
        # The selected Stokes-Cunningham law requires creeping particle flow.
        if 2 * p.radius * v * (pressure / (RD * temperature)) / viscosity > 0.1:
            raise ValueError(
                "terminal settling exceeds the creeping-flow range"
            )
        speed[k] = v
    return velocity, limits, live, occupancy, positions, speed


def _wall_patches(cluster, boxes):
    """Index positive-area shared patches by cell and outward normal."""
    patches = {}
    for left, right, axis in cluster.faces:
        lo = np.maximum(boxes[left][0], boxes[right][0])
        hi = np.minimum(boxes[left][1], boxes[right][1])
        patches.setdefault((left, axis, 1), []).append((lo, hi, right))
        patches.setdefault((right, axis, -1), []).append((lo, hi, left))
    return patches


def _patch_interval(x, velocity, axis, lo, hi):
    """Intersect the time intervals inside both tangential bounds."""
    # A restored contact already on the patch enters at time zero.
    enter, leave = Fraction(0), np.inf
    for a in range(3):
        if a == axis:
            continue
        speed = velocity[a]
        if speed == 0:
            if not lo[a] <= x[a] <= hi[a]:
                return np.inf, -np.inf
            continue
        t0 = (lo[a] - x[a]) / speed
        t1 = (hi[a] - x[a]) / speed
        enter = max(enter, min(t0, t1))
        leave = min(leave, max(t0, t1))
    return enter, leave


def _first_opening(velocity, walls, finish, origin):
    """Find the first intersection of a slide with a positive-area patch."""
    # A rounded time comparison can both invent and lose corner contacts.
    # Keep the exact time through comparison with other arrivals. Round
    # the contact point only after selecting the time, axis and destination.
    epoch, initial = origin
    current = Fraction(max(epoch))
    drift = tuple(map(Fraction, velocity))
    # A perpendicular retain fixes a new coordinate on its wall but does
    # not restart the other components at rounded intermediate positions.
    start = tuple(
        Fraction(initial[a]) + drift[a] * (current - Fraction(epoch[a]))
        for a in range(3)
    )
    first = None
    for axis, patches in walls:
        for lo, hi, dst in patches:
            enter, leave = _patch_interval(
                start,
                drift,
                axis,
                tuple(map(Fraction, lo)),
                tuple(map(Fraction, hi)),
            )
            if enter <= leave:
                candidate = enter, axis, dst
                if first is None or candidate < first:
                    first = candidate
    if first is None:
        return None
    time, axis, dst = first
    arrival = current + time
    # Float64 checkpoints admit hits rounded onto the endpoint. A wider
    # clock can distinguish either side of that same recorded time. Keep
    # distant openings until we know which event needs a timestamp.
    if isinstance(finish, np.longdouble) and np.isfinite(finish):
        if arrival > Fraction(*finish.as_integer_ratio()):
            return None
    else:
        rounded = _float64_instant(arrival)
        if not math.isfinite(rounded) or rounded > finish:
            return None
    point = np.array([float(start[a] + drift[a] * time) for a in range(3)])
    return arrival, axis, dst, point


def _plan_slides(keys, live, v, blocked, patches, openings, finish, origins):
    """Keep each slide's hit or miss through other particles' events."""
    contacts = []
    for i, k in enumerate(keys):
        walls = []
        for axis in range(3):
            sign = blocked.get((k, axis))
            if sign is not None:
                v[i, axis] = 0
                wall = (live[k].cell, axis, sign)
                if wall in patches:
                    walls.append((axis, patches[wall]))
        if walls and k not in openings:
            openings[k] = _first_opening(v[i], walls, finish, origins[k])
        if openings.get(k) is not None:
            time, axis, dst, _ = openings[k]
            contacts.append((time, i, axis, dst))
    return contacts


def _flight_origins(positions, now):
    """Keep wider checkpoint coordinates exact when resuming a flight."""
    origins = {}
    for key, point in positions.items():
        # Fraction does not accept a NumPy longdouble directly. Convert
        # once, before timing, routing or continuing a retained slide.
        initial = (
            [Fraction(*x.as_integer_ratio()) for x in point]
            if point.dtype == np.longdouble
            else list(point)
        )
        origins[key] = [now] * 3, initial
    return origins


def _wide_starts(positions):
    """Identify local restart positions that lose precision on the device."""
    return {
        key
        for key, point in positions.items()
        if point.dtype == np.longdouble and any(x != float(x) for x in point)
    }


def _face_time(origin, axis, face, speed):
    """Time an ordinary hit from the private start of this axis."""
    epoch, point = origin
    distance = Fraction(face) - Fraction(point[axis])
    return Fraction(epoch[axis]) + distance / Fraction(speed)


def _float64_instant(instant):
    """Round for admission without changing the private flight time."""
    try:
        return float(instant)
    except OverflowError:
        return -np.inf if instant < 0 else np.inf


def _flight_batch(
    times,
    origins,
    keys,
    instant,
    finish,
    endpoint,
    bounds,
    velocity,
    *,
    rounded,
    blocked,
    grouped,
    wide_starts,
):
    """Select an absolute-time batch from the original flight coordinates."""
    if rounded or isinstance(finish, np.longdouble):
        # An admitted absolute time can be more than float64 seconds
        # from the current clock. Select it before narrowing the span.
        return _origin_batch(
            times,
            origins,
            keys,
            instant,
            endpoint,
            bounds,
            velocity,
            rounded=rounded,
            blocked=blocked,
        )
    # A slide needs the local allowance even when a position-only
    # hit rounds onto the endpoint of the absolute clock. Exclude it
    # before it can set the first arrival or join an earlier batch.
    blocked.update(
        (i, a)
        for (i, a), arrival in grouped.items()
        if arrival - endpoint > _slot_window(arrival, origins[keys[i]][0][a])
    )
    epochs = np.array([origins[k][0] for k in keys], dtype=float)
    with np.errstate(over="ignore"):
        arrivals = times + epochs
    endpoint_tol = 16 * math.ulp(max(abs(finish), 1.0))
    exact = np.inf
    for i, k in enumerate(keys):
        for a, x in enumerate(origins[k][1]):
            if (i, a) in blocked:
                arrivals[i, a] = np.inf
                continue
            speed = velocity[i, a]
            # A negative epoch and a positive duration can cancel even on
            # the first step. Rounding a coordinate before dividing by a
            # small speed can also hide the earliest hit. Recheck both
            # sides of the endpoint so a true tie still releases capacity.
            if speed and (
                epochs[i, a] < 0
                or not np.isfinite(arrivals[i, a])
                or abs(arrivals[i, a] - finish) <= endpoint_tol
                or (isinstance(x, Fraction) and x != float(x))
            ):
                face = bounds[i, int(speed > 0), a]
                arrival = _face_time(origins[k], a, face, speed)
                exact = min(exact, arrival)
                arrivals[i, a] = _float64_instant(arrival)
    first = float(arrivals.min())
    if first > finish + endpoint_tol or not np.isfinite(first):
        # An accepted hit can round down to the float64 endpoint.
        return max(instant, endpoint), []
    # Keep the selected instant through displacement. Never recover it by
    # adding a rounded remaining duration to the current clock.
    when = exact if _float64_instant(exact) == first else first
    tol = 16 * math.ulp(max(abs(first), abs(finish), 1.0))
    if first > finish:
        when = endpoint
    hits = np.argwhere(arrivals <= min(first + tol, finish)).tolist()
    # A slide requires exact impact coordinates but does not truncate
    # an ordinary periodic exchange. Keep locally eligible partners
    # inside this batch, even if they lie just beyond the checkpoint.
    for i, a in grouped:
        if (
            keys[i] not in wide_starts
            and finish < arrivals[i, a] <= first + tol
        ):
            hits.append([i, a])
    return max(instant, when), hits


def _recovered_coordinate(start, speed, elapsed, limits):
    """Bound overshoot on a candidate hit axis before converting to float64."""
    coordinate = Fraction(*start.as_integer_ratio()) + Fraction(speed) * elapsed
    # A rounded duration or a retained corner can put the extrapolated
    # point beyond even the largest finite face. A grouped or deferred
    # hit may still be inside. Leave all other axes unbounded.
    if limits is not None:
        lo, hi = limits
        return min(hi, max(lo, coordinate))
    return coordinate


def _recover_positions(
    moved,
    keys,
    origins,
    velocity,
    when,
    pending_impacts,
    faces,
    *,
    align_all=False,
    checkpoint=False,
):
    """Recover cancellation and account for starts offset from the batch."""
    if pending_impacts is None:
        pending_impacts = {}
    for i, k in enumerate(keys):
        epochs, initial = origins[k]
        # Full recovery uses each hit's own time. Retention resets only
        # the normal epoch, so keep the transverse motion up to that hit.
        # During a slide, earlier untracked batches may have rounded
        # origins. Only a recorded impact can advance those coordinates.
        impact = max(epochs) if align_all else pending_impacts.get(k)
        at = when
        if (
            impact is not None
            and impact > when
            and float(impact) == float(when)
        ):
            at = impact
        for a, x in enumerate(initial):
            speed = velocity[i, a]
            # Align every component of an offset flight, including one
            # stopped by the new wind. Later steps still need correction
            # where position and displacement can cancel. At the final
            # checkpoint recover all axes, without replaying an earlier
            # grouped contact that preceded slide tracking.
            if (
                align_all
                or checkpoint
                or k in pending_impacts
                or x < 0 < speed
                or speed < 0 < x
            ):
                elapsed = max(0, Fraction(at) - Fraction(epochs[a]))
                moved[i, a] = _recovered_coordinate(
                    x, speed, elapsed, faces.get((i, a))
                )
        # Once the global clock reaches this transfer, subsequent steps
        # start at the correct point for the new wind.
        if k in pending_impacts and max(epochs) <= when:
            del pending_impacts[k]


def _merge_arrivals(
    contacts, hits, next_time, keys, live, origins, bounds, v, deferred
):
    """Compare competing slides and outer faces before rounding their times."""
    candidates = [(time, i, axis) for time, i, axis, _ in contacts]
    first = min(candidates)[0]
    if hits:
        # The last hit in Warp's batch can round across a slide even when
        # the leading hit lies outside the comparison window. Check every
        # member of this batch without widening Warp's grouping tolerance.
        # Subtracting coordinates before dividing can round a simultaneous
        # exit past the slide. Recheck from the start of each unchanged
        # flight, including across intermediate events for other particles.
        # Protect each receiving cell, including when a different slide
        # happens to be the next event on the global clock.
        slides = {i: time for time, i, _, _ in contacts}
        entries = {}
        # Capacity belongs to the cell, regardless of the exit axis.
        for time, _, _, dst in contacts:
            entries[dst] = min(time, entries.get(dst, time))
        ordinary = []
        latest = -np.inf
        for i, axis in hits:
            key = keys[i]
            speed = v[i, axis]
            face = bounds[i, int(speed > 0), axis]
            arrival = _face_time(origins[key], axis, face, speed)
            latest = max(latest, arrival)
            entry = entries.get(live[key].cell, np.inf)
            candidates.append((arrival, i, axis))
            # Only an ordinary hit preceding both the next entry and its
            # own planned slide may supply a slot to another ordinary hit.
            if arrival < entry and arrival < slides.get(i, np.inf):
                ordinary.append((arrival, i, axis))
        # An exact time just above the float64 limit can still round
        # onto the batch clock. Resolve those ties before reserving slots.
        if latest < first and _float64_instant(next_time) < _float64_instant(
            first
        ):
            return None, hits
        first = min(candidates)[0]
        # Only a transfer actually reaching this cell can need its slot.
        # Rebuild this index after every accepted axis.
        for time, i, axis in ordinary:
            if time > first:
                cell = live[keys[i]].cell
                deferred.setdefault((cell, axis), []).append(i)
    return first, sorted(
        [i, axis] for time, i, axis in candidates if time == first
    )


def _remaining_flight_time(instant, endpoint):
    """Round elapsed seconds for Warp, allowing a wider clock span."""
    try:
        return float(endpoint - instant)
    except OverflowError:
        return np.inf


def _origin_batch(
    times,
    origins,
    keys,
    instant,
    endpoint,
    bounds,
    velocity,
    *,
    rounded,
    blocked,
):
    """Admit exact arrivals before grouping them at float64 resolution."""
    # Screen only flights safely beyond the first possible batch. A
    # rounded transfer coordinate or overflowing distance can still hide
    # a finite arrival. The screen never decides a tie.
    scale = max(1.0, float(min(abs(endpoint), np.finfo(float).max)))
    clock = float(min(abs(instant), np.finfo(float).max))
    window = 16 * math.ulp(max(clock, scale))
    precision = 16 * math.ulp(1.0)
    earliest = endpoint
    candidates = []
    for i, k in enumerate(keys):
        epochs, start = origins[k]
        for axis, x in enumerate(start):
            speed = velocity[i, axis]
            if not speed or (i, axis) in blocked:
                continue
            flight = float(times[i, axis])
            epoch = _float64_instant(epochs[axis])
            estimate = epoch + flight
            if math.isfinite(estimate) and not isinstance(x, Fraction):
                error = precision * max(flight, abs(epoch), 1.0)
                if estimate - window - error > earliest:
                    continue
            face = bounds[i, int(speed > 0), axis]
            arrival = _face_time(origins[k], axis, face, speed)
            admitted = _float64_instant(arrival) if rounded else arrival
            if admitted <= endpoint:
                earliest = min(earliest, arrival)
                candidates.append((arrival, i, axis))
    if not candidates:
        return endpoint, []
    # Rounding seconds since the last peer exit can change a gap. Compare
    # absolute instants before rounding either for the device or ledger.
    earliest = min(candidates)[0]
    # The screening window can be much wider than the batch near zero.
    # Only the first arrival and the endpoint determine the spacing.
    scale = max(scale, float(min(abs(earliest), np.finfo(float).max)))
    cutoff = earliest + Fraction(16 * math.ulp(scale))
    hits = [[i, axis] for time, i, axis in candidates if time <= cutoff]
    return max(instant, earliest), hits


def _ordinary_starts(keys, live, positions, flights, instant):
    """Keep each ordinary launch until the next contact of that particle."""
    # A transfer (including a retain) replaces the live record at the
    # batch clock. Keep these starts separate from the exact contact
    # coordinates used if a slide activates.
    clock = float(instant)
    # Split once per batch for bulk timing. Keep the instant for the
    # single final displacement of each completed flight.
    epoch = (clock, float(instant - Fraction(clock)), instant)
    starts = []
    for k in keys:
        if k not in flights or flights[k][0] is not live[k]:
            # The separate flight origins retain genuinely wider starts.
            flights[k] = live[k], epoch, positions[k].astype(float)
        starts.append(flights[k][2])
    launch = flights[keys[0]][1]
    common = launch if all(flights[k][1] is launch for k in keys) else None
    return np.stack(starts), epoch, common


def _subtract_travel(times, keys, flights, epoch, common):
    """Subtract elapsed travel once from each Warp flight duration."""
    # A shared, exactly representable interval needs just one subtraction.
    # Adding a nonzero remainder separately would round twice and could
    # move a crossing outside the 16-spacing window when a peer leaves.
    if common is not None:
        if common is epoch:
            return
        parts = (common[0], -epoch[0], common[1], -epoch[1])
        delta = math.fsum(parts)
        if math.fsum((*parts, -delta)) == 0.0:
            times += delta
            np.maximum(times, 0.0, out=times)
            return
    # Only finite durations compete for a crossing. Skip inactive axes
    # in bulk and retain the same compensated sum for each candidate.
    rows, axes = np.nonzero(np.isfinite(times))
    for i, axis in zip(rows.tolist(), axes.tolist(), strict=True):
        launch = flights[keys[i]][1]
        if launch is not epoch:
            times[i, axis] = max(
                0.0,
                math.fsum(
                    (launch[0], -epoch[0], launch[1], -epoch[1], times[i, axis])
                ),
            )


def _restore_durations(times, starts, bounds, velocity):
    """Recover a finite duration when subtracting opposite faces overflows."""
    # A distance beyond the float64 range can fit an ordinary step only
    # above unit speed. Scaling both operands and the speed by the same
    # power of two keeps the subtraction finite and the ratio unchanged.
    suspect = np.isinf(times) & (np.abs(velocity) > 1.0)
    if suspect.any():
        for i, axis in np.argwhere(suspect):
            speed = float(velocity[i, axis])
            face = float(bounds[i, int(speed > 0), axis])
            start = float(starts[i, axis])
            times[i, axis] = (face / 2 - start / 2) / (speed / 2)


def _ordinary_batch(times, remaining, tol):
    """Return the ordinary batch and the duration that sets its window."""
    first = float(times.min())
    if first > remaining + tol or not np.isfinite(first):
        return [], None
    cutoff = min(first + tol, float(np.finfo(float).max))
    return np.argwhere(times <= cutoff).tolist(), first


def _wide_arrivals(rows, bounds, velocity):
    """Time flights that need more than the device's starting precision."""
    arrivals = {}
    for i, origin in rows.items():
        for axis, speed in enumerate(velocity[i]):
            if speed:
                face = bounds[i, int(speed > 0), axis]
                arrivals[i, axis] = _face_time(origin, axis, face, speed)
    return arrivals


def _periodic_paths(cluster, policies, boxes, patches):
    """Index paths to seams and openings on potential self-wrap faces.

    Return upstream faces, entries, possible destinations, immediate
    receiving cells and onward links along periodic paths.
    None marks a transfer between cells.
    A sequence lists shared patches on a face that otherwise wraps
    back into the same cell.
    """
    paths = {
        face: None for face, mode in policies.items() if mode == "periodic"
    }
    if paths:
        # Only transfers between cells can participate in a simultaneous
        # slot exchange. A self-wrap has to travel to the seam even if
        # the published endpoint rounds onto it.
        lower = np.min([b[0] for b in boxes.values()], axis=0)
        upper = np.max([b[1] for b in boxes.values()], axis=0)
        destinations = {
            face: [dst for _, _, dst in openings]
            for face, openings in patches.items()
        }
        for cell, axis, sign in paths:
            side = int(sign < 0)
            if boxes[cell][side, axis] == (lower, upper)[side][axis]:
                face = cell, axis, sign
                paths[face] = patches.get(face, ())
                continue
            # A seam can lead across a gap. Index the same positive-area
            # overlaps as _destination, even without a shared face.
            for dst, box in boxes.items():
                if box[side, axis] == (lower, upper)[side][axis] and all(
                    max(box[0, a], boxes[cell][0, a])
                    < min(box[1, a], boxes[cell][1, a])
                    for a in range(3)
                    if a != axis
                ):
                    destinations.setdefault((cell, axis, sign), []).append(dst)
        upstream = {}
        for left, right, axis in cluster.faces:
            upstream.setdefault((right, axis, 1), []).append((left, axis, 1))
            upstream.setdefault((left, axis, -1), []).append((right, axis, -1))
        pending = list(paths)
        while pending:
            for face in upstream.get(pending.pop(), ()):
                if face not in paths:
                    paths[face] = None
                    pending.append(face)
        diagonal, residents, downstream = _diagonal_faces(paths, destinations)
        return paths, diagonal, destinations, residents, downstream
    return ()


def _periodic_routes(paths, destinations):
    """Follow each path face through successive cells in its direction."""
    # A wrap may land in an empty cell. Its next shared face still
    # leads to a slot that an earlier turn can need. Keep the last
    # cell for side outlets without treating its faces as seams.
    routes = set(paths)
    pending = list(routes)
    while pending:
        face = pending.pop()
        for cell in destinations.get(face, ()):
            onward = cell, face[1], face[2]
            if onward not in routes:
                routes.add(onward)
                pending.append(onward)
    return routes


def _diagonal_faces(paths, destinations):
    """Index turns into periodic paths and entries into receiving cells."""
    # The cell also needs a slot for an entrant moving against the
    # periodic direction, including upstream of a seam or a self-wrap.
    routes = _periodic_routes(paths, destinations)
    targets = {dst for face in routes for dst in destinations.get(face, ())}
    # A peer can turn onto the path later or disappear before
    # restart. Time residents of its first possible destinations
    # even when their own outlet has no neighboring cell.
    residents = set()
    downstream = {}
    path_cells = {cell for cell, _, _ in routes}
    for face, cells in destinations.items():
        if face[0] in path_cells:
            downstream.setdefault(face[0], {})[face] = face in routes
            residents.update(cells)
    # A resident can already be leaving a target before a turn
    # exposes the incoming wind, including across a periodic gap.
    diagonal = {
        face
        for face, cells in destinations.items()
        if face[0] in targets or any(dst in path_cells for dst in cells)
    }
    return diagonal, residents, downstream


def _extend_periodic_paths(periodic, live, velocity, mesh, speed, events):
    """Follow active slot dependencies through turns toward a periodic path."""
    if not periodic or not periodic[1]:
        return
    _, diagonal, destinations, residents, _ = periodic
    active = set()
    arrivals = set()
    for key, row in live.items():
        relative = _relative_velocity(velocity[row.cell], mesh, speed[key])
        for face in _moving_faces(row.cell, relative).values():
            active.add(face)
            for dst in destinations.get(face, ()):
                arrivals.add((dst, speed[key], face))
    # A resident may already have vacated the slot before a restart.
    # Match its directed transfer using the destination, even when the
    # saved position lies on a rim or the mesh has moved.
    crossed = {
        (e.source, e.destination)
        for e in events
        if e.kind in ("cross", "periodic")
    }
    incoming = {}
    outgoing = {}
    for face, cells in destinations.items():
        outgoing.setdefault(face[0], []).append(face)
        for dst in cells:
            incoming.setdefault(dst, []).append(face)
            if (face[0], dst) in crossed:
                active.add(face)
    # A particle heading toward a seam can also turn into
    # a transverse chain of occupied cells.
    # An occupied side cell can already be transferring into the
    # next slot before the turn that would expose this approach.
    path_cells = {cell for cell, _, _ in periodic[0]} | residents
    links = incoming, outgoing, destinations, residents, path_cells
    _upstream_approaches(periodic, arrivals, incoming, velocity, mesh)
    _activate_approaches(diagonal, links, active, active)
    return links, active


def _upstream_approaches(periodic, pending, incoming, velocity, mesh):
    """Time upstream links only when their winds lead to a periodic path."""
    _, diagonal, destinations, _, downstream = periodic
    parents = {}
    reached = []
    # A side wind can lead back to a periodic path across ordinary
    # cells. Continue past the first seam, once per cell and settling
    # speed. A disconnected wind cannot activate a vertical approach.
    while pending:
        cell, settling, face = pending.pop()
        link = cell, settling
        if link in parents:
            parents[link].add(face)
            continue
        parents[link] = {face}
        if cell in downstream:
            reached.append(link)
        relative = _relative_velocity(velocity[cell], mesh, settling)
        for onward in _moving_faces(cell, relative).values():
            for dst in destinations.get(onward, ()):
                pending.add((dst, settling, onward))
                if cell in downstream and not downstream[cell][onward]:
                    diagonal.update(
                        peer for peer in incoming[dst] if peer[0] != cell
                    )
    # Trace only the predecessors of a reachable landing, preserving
    # ordinary grouping elsewhere. The starting cell has no predecessor
    # but can still retain a particle before its first transfer.
    while reached:
        cell, settling = reached.pop()
        for face in parents.pop((cell, settling), ()):
            diagonal.add(face)
            downstream.setdefault(face[0], {})[face] = True
            reached.append((face[0], settling))


def _activate_approaches(diagonal, links, active, faces):
    """Include adjacent slots as receiving winds expose new turns."""
    incoming, outgoing, destinations, residents, path_cells = links
    pending = [
        face
        for face in faces
        if face in diagonal or (face[0] in path_cells and face in destinations)
    ]
    while pending:
        entry = pending.pop()
        # A slot can depend on the entry behind it and on a resident
        # leaving through another face. Expand each adjacency list once.
        neighbors = incoming.pop(entry[0], [])
        for dst in destinations[entry]:
            # Other entries can compete for this slot. Keep the
            # current transfer's transverse window unless a second
            # route also reaches this cell. Each list then has at
            # most one entry left for that next visit.
            peers = incoming.pop(dst, [])
            neighbors.extend(face for face in peers if face != entry)
            if entry in peers and entry not in diagonal:
                incoming[dst] = [entry]
            # An outlet on a different axis has no destination to
            # index. Its resident must still reach it before release.
            residents.add(dst)
            neighbors.extend(outgoing.pop(dst, ()))
        for face in neighbors:
            if face not in diagonal:
                diagonal.add(face)
                if face in active:
                    pending.append(face)


def _receiving_approaches(approaches, periodic, events, velocity, speed, mesh):
    """Activate adjacent approaches exposed by a receiving wind."""
    if not approaches:
        return
    links, active = approaches
    incoming, outgoing, _, _, _ = links
    if not incoming and not outgoing:
        return
    faces = set()
    for event in events:
        cell = event.destination
        if cell is not None and cell != event.source:
            relative = _relative_velocity(
                velocity[cell], mesh, speed[event.particle]
            )
            faces.update(_moving_faces(cell, relative).values())
    if not faces:
        return
    diagonal = periodic[1]
    faces.difference_update(active)
    active.update(faces)
    _activate_approaches(diagonal, links, active, faces)


def _moving_faces(cell, velocity):
    """Identify the directed faces of a moving particle."""
    return {
        a: (cell, a, 1 if speed > 0 else -1)
        for a, speed in enumerate(velocity)
        if speed
    }


def _restart_travel(events, live, periodic, velocity, mesh, speed, blocked):
    """Trace each live particle's shared transfers back to a periodic path."""
    travel = {}
    paths, diagonal, _, _, _ = periodic
    # Recover the approach before suppressing the saved wall normal.
    # Even a partial wall on the approach can start a timed slide.
    for key, axis in blocked:
        cell = live[key].cell
        relative = _relative_velocity(velocity[cell], mesh, speed[key])
        faces = _moving_faces(cell, relative)
        if _diagonal_approach(faces, diagonal) or faces.get(axis) in paths:
            travel[key] = None, (), False, None, None, False
    pending = {key: row.cell for key, row in live.items()}
    for event in reversed(events):
        key = event.particle
        if key not in pending or event.kind == "retain":
            continue
        cell = pending.pop(key)
        if event.destination != cell or event.source == event.destination:
            continue
        # A shared crossing can turn away from a periodic path before
        # or after a wrap. Match the directed approach used in flight.
        if event.kind == "cross" and event.source in velocity:
            relative = _relative_velocity(
                velocity[event.source], mesh, speed[key]
            )
            faces = _moving_faces(event.source, relative)
            turned = _diagonal_approach(faces, diagonal)
            if not turned and not any(face in paths for face in faces.values()):
                # This leg can itself have started on a receiving flight.
                pending[key] = event.source
                continue
        elif event.kind != "periodic":
            continue
        travel[key] = None, (), False, None, None, False
    return travel


def _device_flight(axes, flight, origin, times, endpoint):
    """Keep unshifted flights safely outside the grouping window on device."""
    _, launch, start = flight
    if any(origin[0][a] != launch[2] or origin[1][a] != start[a] for a in axes):
        return False
    remaining = _remaining_flight_time(launch[2], endpoint)
    # Even a single short flight can round below the endpoint when
    # the device subtracts coordinates before dividing by speed.
    # The first batch can fall one window beyond the endpoint and
    # include contacts another window later. Allow for device rounding.
    window = 16 * math.ulp(max(abs(launch[0]), abs(float(endpoint)), 1.0))
    return all(
        math.isfinite(times[a]) and times[a] > remaining + 3 * window
        for a in axes
    )


def _periodic_traversals(
    keys,
    live,
    origins,
    bounds,
    velocity,
    paths,
    endpoint,
    flights,
    times,
    corrected,
    travel,
):
    """Reuse each flight's limits until that particle changes course."""
    limits, partial, grouped, secondary = {}, {}, {}, {}
    if not paths:
        return limits, partial, grouped, secondary
    for i, key in enumerate(keys):
        checks, decisions = _flight_checks(
            key,
            live[key],
            origins[key],
            bounds[i],
            velocity[i],
            paths,
            endpoint,
            flights,
            times[i],
            travel,
        )
        for a, arrival, limit, patches, window in checks or ():
            if window:
                if a not in decisions:
                    secondary[i, a] = window
                elif decisions[a]:
                    grouped[i, a] = endpoint
                    continue
            if patches:
                partial[i, a] = arrival, limit, patches
            if limit is None or patches:
                # A peer may set the batch before this particle
                # reaches a rim, even with a shared launch time.
                grouped[i, a] = arrival
            else:
                corrected[i, a] = arrival
                limits[i, a] = limit
    return limits, partial, grouped, secondary


def _flight_checks(
    key,
    record,
    origin,
    bounds,
    velocity,
    paths,
    endpoint,
    flights,
    times,
    travel,
):
    """Reuse timing decisions only while the same flight continues."""
    # An unrelated batch changes neither the origin nor the wind.
    # A retain or transfer always replaces this particle's record.
    previous, checks, on_path, decisions, size, receiving = travel.get(
        key, (None, None, False, None, None, False)
    )
    # The approach set only grows. A new direction can change one
    # transverse window even if another axis was already checked.
    current = len(paths[1]), len(paths[3])
    refresh = previous is record and size != current
    if previous is not record or flights is None or refresh:
        flight = None if flights is None else flights[key]
        # A receiving wind can turn through further shared faces.
        # Keep timing each leg even if its impact and batch agree.
        # Refreshing an unchanged flight preserves its classification.
        if not refresh:
            receiving = checks is not None and (
                previous is None
                or not on_path
                or previous.cell != record.cell
                # Retaining on the solid part of a shared approach can
                # suppress its last active normal. Keep timing the slide.
                or not any(
                    face in paths[0]
                    for face in _moving_faces(record.cell, velocity).values()
                )
                or (flight is not None and max(origin[0]) > flight[1][2])
            )
        checks, on_path = _periodic_flight(
            record.cell,
            origin,
            bounds,
            velocity,
            paths,
            endpoint,
            flight,
            times,
            receiving,
        )
        if decisions and decisions[0] is not origin:
            decisions = None
        travel[key] = record, checks, on_path, decisions, current, receiving
    return checks, decisions[1] if decisions else {}


def _periodic_flight(
    cell, origin, bounds, velocity, paths, endpoint, flight, times, receiving
):
    """Check a periodic approach or its receiving flight.

    None marks an unrelated path. An empty sequence keeps a periodic
    flight on the device while retaining its identity for the next launch.
    """
    faces = _moving_faces(cell, velocity)
    paths, diagonal, _, residents, _ = paths
    periodic = {a for a in faces if faces[a] in paths}
    on_path = bool(periodic)
    # A direct seam or a previous turn does not exclude an independent
    # approach on another axis of this flight.
    periodic.update(_diagonal_approach(faces, diagonal))
    if not periodic and not receiving and cell not in residents:
        return None, False
    axes = list(faces)
    if not axes or (
        flight is not None
        and _device_flight(axes, flight, origin, times, endpoint)
    ):
        return (), on_path
    # The receiving flight starts at the particle's own impact, even
    # when a grouped transfer stops its motion normal to the seam.
    arrivals = {
        a: _face_time(origin, a, bounds[int(velocity[a] > 0), a], velocity[a])
        for a in axes
    }
    limit = min(endpoint, min(arrivals.values()))
    reachable = receiving or any(arrivals[a] <= endpoint for a in periodic)
    checks = []
    for a, arrival in arrivals.items():
        at, window = limit, None
        if a not in periodic and arrival > endpoint:
            # A late transverse transfer can still affect capacity
            # if the checkpoint rounds onto a shared face.
            at = endpoint
            window = _transverse_window(
                flight, origin[0][a], arrival, endpoint, reachable
            )
            if window is None:
                continue
        patches = None
        if arrival > at:
            grouped, patches = _grouped_contact(
                origin,
                a,
                arrival,
                at,
                velocity,
                bounds,
                paths.get(faces[a]),
                flight is None,
            )
            if grouped:
                # A competing earlier contact can change a deferred
                # patch. Preserve its ordinary batch until it commits.
                if _keep_grouped_hit(
                    flight,
                    origin,
                    a,
                    limit,
                    endpoint,
                    a in periodic and paths.get(faces[a]) != (),
                ):
                    checks.append((a, arrival, None, None, None))
                elif flight is None and arrival > endpoint:
                    # A slide gives only exchanges a local allowance.
                    # The raw absolute clock can round a late outlet
                    # onto the cut before the flight batch is selected.
                    checks.append((a, arrival, endpoint, None, None))
                continue
        checks.append((a, arrival, limit, patches, window))
    return checks, on_path


def _keep_grouped_hit(flight, origin, axis, limit, endpoint, exchange):
    """Keep an ordinary grouped hit or a potential slot partner on a slide."""
    if flight is None:
        return exchange
    return origin[0][axis] != flight[1][2] or (
        limit == endpoint and origin[1][axis] == flight[2][axis]
    )


def _transverse_window(flight, epoch, arrival, endpoint, reachable):
    """Limit a late transverse hit to the local grouping window.

    None keeps ordinary grouping. Zero disables a second window.
    """
    if flight is None:
        return 0
    duration = _float64_instant(arrival - epoch)
    local = 16 * math.ulp(max(duration, 1.0))
    clock = 16 * math.ulp(max(abs(flight[1][0]), abs(float(endpoint)), 1.0))
    # Record possible second contacts even at ordinary precision.
    # The first contact can disappear when a lower axis commits.
    if local < duration and arrival - endpoint <= 2 * local:
        # Inside the first window, keep the turn's own position even
        # when a peer sets an earlier batch time. A short relaunch
        # still uses the ordinary device estimate below.
        return local if arrival - endpoint > local else 0
    if not reachable and clock <= local:
        return None
    return 0


def _diagonal_approach(faces, diagonal):
    """Find entries into cells with a transverse periodic path."""
    return [a for a, face in faces.items() if face in diagonal]


def _grouped_contact(
    origin, axis, arrival, limit, velocity, bounds, patches, tracked
):
    """Admit a near tie or return shared patches for a device routing check."""
    epoch = origin[0][axis]
    duration = _float64_instant(arrival - epoch)
    window = 16 * math.ulp(max(duration, 1.0))
    # The 1 s floor cannot supply an entire short flight.
    if (
        window < duration
        and duration - _float64_instant(limit - epoch) <= window
    ):
        return True, None
    if patches == ():
        return False, None
    speed = velocity[axis]
    elapsed = max(0, limit - epoch)
    point = _recovered_coordinate(origin[1][axis], speed, elapsed, None)
    if float(point) != bounds[int(speed > 0), axis]:
        return False, None
    if patches is None:
        return True, None
    # Tracked routing uses the individual impact. Ordinary routing
    # checks the position reached by the checkpoint before wrapping.
    if not tracked:
        return False, patches
    impact = _transfer_position(
        origin[1], axis, velocity, origin, arrival, bounds
    )
    return _on_patch(impact, axis, patches), None


def _on_patch(point, axis, patches):
    """Check the shared patches before considering a periodic fallback."""
    return any(
        all(lo[a] <= point[a] <= hi[a] for a in range(3) if a != axis)
        for lo, hi, _ in patches
    )


def _reject_self_wraps(partial, hits, trial, keys, corrected, traversals):
    """Retry without late contacts that would wrap back into the same cell."""
    retry = False
    for i, axis in hits:
        if (i, axis) in partial:
            arrival, limit, patches = partial[i, axis]
            if not _on_patch(trial[keys[i]], axis, patches):
                corrected[i, axis] = arrival
                traversals[i, axis] = limit
                retry = True
    return retry


def _departure_time(index, arrival, traversals):
    """Use the same clock to withhold a departure and reserve its slot."""
    return arrival if index in traversals else _float64_instant(arrival)


def _group_secondary(left, secondary, arrivals, instant, endpoint):
    """Allow a second window only after a qualifying first arrival."""
    first = float(left.min())
    if not math.isfinite(first):
        return
    anchor = instant + Fraction(first)
    if anchor <= endpoint:
        return
    for index, window in secondary.items():
        arrival = arrivals[index]
        if anchor - endpoint <= window and arrival - anchor <= window:
            left[index] = _remaining_flight_time(instant, arrival)


@dataclass
class _EndpointWindow:
    """Keep the ordinary batch candidates until its first axis commits."""

    secondary: dict | None = None
    reaches_endpoint: dict | None = None


def _keep_secondary(hits, keys, travel, origins, committed, window):
    """Keep the first window through the rest of the endpoint batch."""
    reaches_endpoint = window.reaches_endpoint
    if not reaches_endpoint or not window.secondary:
        return
    # A retain preserves the transverse flight. After an exit or a
    # transfer, even a self-wrap, its other hits can no longer set the
    # next window. Use committed events to avoid routing unreached hits.
    changed = {event.particle for event in committed if event.kind != "retain"}
    accepted = {(i, a) for i, a in hits if keys[i] not in changed}
    endpoint_hits = accepted & reaches_endpoint.keys()
    axis = committed[0].axis
    if any(a > axis and reaches_endpoint[i, a] for i, a in endpoint_hits):
        endpoint_hits = accepted
    participants = {i for i, _ in endpoint_hits}
    for i, a in window.secondary:
        if i not in participants:
            continue
        key = keys[i]
        record, checks, on_path, decisions, size, receiving = travel[key]
        if decisions is None:
            decisions = origins[key], {}
            travel[key] = record, checks, on_path, decisions, size, receiving
        decisions[1][a] = (i, a) in accepted


def _ordinary_step(
    times,
    keys,
    flights,
    epoch,
    common,
    instant,
    endpoint,
    arrivals,
    traversals,
    grouped,
    secondary,
):
    """Select the ordinary batch and its displacement from a shared start."""
    # Keep the original durations. Rounding the time left after a peer
    # exit and adding it back can move an exact impact across a patch rim.
    left = times if common is epoch else times.copy()
    _subtract_travel(left, keys, flights, epoch, common)
    for index, arrival in grouped.items():
        if math.isfinite(left[index]):
            left[index] = max(0.0, _remaining_flight_time(instant, arrival))
    # Correct the affected rows before applying the same timing window
    # to everyone. Keep absolute instants for the selected batch below.
    for index, arrival in arrivals.items():
        # An entire periodic transit can round to the same absolute
        # time. Keep its own instant for admission as well as relaunch.
        admitted = _departure_time(index, arrival, traversals)
        left[index] = (
            max(0.0, _remaining_flight_time(instant, arrival))
            if admitted <= traversals.get(index, endpoint)
            else np.inf
        )
    tol = 16 * math.ulp(max(abs(epoch[0]), abs(float(endpoint)), 1.0))
    remaining = _remaining_flight_time(instant, endpoint)
    if secondary:
        _group_secondary(left, secondary, arrivals, instant, endpoint)
    hits, first = _ordinary_batch(left, remaining, tol)
    next_time = endpoint
    reaches_endpoint = {}
    for i, axis in hits:
        arrival = arrivals.get((i, axis), grouped.get((i, axis)))
        if arrival is None:
            launch = flights[keys[i]][1]
            arrival = launch[2] + Fraction(times[i, axis])
        next_time = min(next_time, arrival)
        if arrival >= endpoint:
            reaches_endpoint[i, axis] = arrival > endpoint
    # A grouped launch can put the estimate before the endpoint even
    # when the impact is late. For slot dependencies only, measure the
    # same window from at least the endpoint. Compare absolute clocks
    # because a nearby exit may be over float64 seconds from the start.
    excluded = {}
    if arrivals and first is not None:
        limit = float(max(endpoint, instant + Fraction(first)) + Fraction(tol))
        excluded = {
            index: arrival
            for index, arrival in arrivals.items()
            if not math.isfinite(left[index])
            and endpoint < _departure_time(index, arrival, traversals) <= limit
        }
    next_time = max(instant, next_time)
    h = float(next_time - (common[2] if common is not None else instant))
    return next_time, hits, h, excluded, reaches_endpoint


def _late_hits(hits, keys, origins, bounds, velocity, endpoint):
    """Check endpoint admission using the impact time from _cross_faces."""
    # The device rounds the distance before dividing by speed. Near
    # the endpoint that can move the arrival across it in either direction.
    late = set()
    for i, axis in hits:
        speed = velocity[i, axis]
        face = bounds[i, int(speed > 0), axis]
        impact = _face_time(origins[keys[i]], axis, face, speed)
        if _float64_instant(impact) > endpoint:
            late.add((i, axis))
    return late


def _mixed_steps(keys, positions, hits, flights, when, h, opts):
    """Replay completed flights on the same device as a shared launch."""
    # Only contacts and checkpoint survivors need the full flight.
    # Keep the remaining rows on their current step until they finish.
    points = np.stack([positions[k] for k in keys])
    durations = np.full(len(keys), h)
    rows = {i for i, _ in hits} if hits else range(len(keys))
    for i in rows:
        _, launch, point = flights[keys[i]]
        points[i] = point
        durations[i] = float(when - launch[2])
    return wp.array(points, **opts), wp.array(durations, **opts)


def _ordinary_positions(
    moved,
    keys,
    hits,
    flights,
    velocity,
    when,
    bounds,
    wide_rows,
    checkpoint,
    traversals,
    origins,
    grouped,
    partial,
    endpoint,
):
    """Recover periodic travel, wider coordinates and overflow."""
    # Recover overflowing displacements and round wider survivors only
    # at the checkpoint. _impact_position handles their earlier contacts.
    recover = ~np.isfinite(moved)
    if wide_rows and checkpoint:
        recover[list(wide_rows)] = True
    # A grouped transfer can precede the particle's own arrival.
    # Its transverse travel must agree with the next face estimate
    # at intermediate patches as well as at the checkpoint.
    # The device replays the complete flight at its next contact or
    # checkpoint. Intermediate positions of other rows are temporary.
    rows = None if checkpoint else {i for i, _ in hits}
    impacts = _row_impacts(hits, traversals, grouped, partial, endpoint)
    shifted = {i for i, _ in grouped if rows is None or i in rows}
    for i, a in traversals:
        if rows is not None and i not in rows:
            continue
        recover[i, a] = True
        if (
            impacts.get(i, when) != when
            or origins[keys[i]][0][a] != flights[keys[i]][1][2]
        ):
            shifted.add(i)
    for i in shifted:
        recover[i] = True
    if recover.any():
        faces = {(i, a): bounds[i, :, a] for i, a in hits}
        for i, axis in np.argwhere(recover):
            if i in wide_rows or i in shifted or (i, axis) in traversals:
                epochs, point = origins[keys[i]]
                elapsed = max(0, impacts.get(i, when) - epochs[axis])
            else:
                _, launch, point = flights[keys[i]]
                elapsed = when - launch[2]
            moved[i, axis] = _recovered_coordinate(
                point[axis], velocity[i, axis], elapsed, faces.get((i, axis))
            )


def _row_impacts(hits, traversals, grouped, partial, endpoint):
    """Locate each particle at its first contact before axis ordering."""
    impacts = {}
    for i, a in hits:
        index = i, a
        if index in partial:
            at = partial[index][1]
        elif index in traversals:
            at = traversals[index]
        elif index in grouped:
            at = grouped[index]
        else:
            continue
        impacts[i] = min(impacts.get(i, endpoint), at)
    return impacts


def _blocked_entries(entries, waiting, live):
    """Follow occupied slots back to the entries that must wait."""
    # Removing each cell's entries once also bounds cyclic exchanges.
    blocked = {}
    while waiting:
        cell = waiting.pop()
        for k in entries.pop(cell, ()):
            blocked[k] = cell
            waiting.add(live[k].cell)
    return blocked


@dataclass
class _DeferredEntry:
    """A blocked transfer and the faces waiting on that same slot."""

    record: Particle
    destination: str
    first_axis: int
    waiting_axes: set[int]


def _resident_cells(residents, first=None, entries=None):
    """Keep excluded departures until a real transfer can free the slot."""
    # Transfers on one axis can exchange slots. A different exit on
    # a higher axis still has to commit before a lower axis can enter.
    if not residents:
        return set()
    incoming = {
        cell: min(first[key] for key in keys)
        for cell, keys in (entries or {}).items()
    }
    return {
        row.cell
        for (key, _), (row, departs) in residents.items()
        if departs
        and (
            not first
            or key not in first
            or first[key] > incoming.get(row.cell, -1)
        )
    }


def _release_routes(live, routes, residents):
    """Release pending transfers starting at cells that lost a blocker."""
    if not routes:
        return
    # A reroute can close a cycle of already deferred transfers. Each
    # still occupies its source. Propagate actual vacancies backwards
    # instead of assuming a cycle can release itself on the next batch.
    occupied = Counter(_resident_cells(residents))
    entries = {}
    for k, route in list(routes.items()):
        if k not in live or live[k].cell != route.record.cell:
            del routes[k]
            continue
        occupied[live[k].cell] += 1
        entries.setdefault(route.destination, []).append(k)
    free = [cell for cell in entries if not occupied[cell]]
    while free:
        for k in entries.get(free.pop(), ()):
            del routes[k]
            source = live[k].cell
            occupied[source] -= 1
            if not occupied[source]:
                free.append(source)


def _pending_face(
    cluster, cell, axis, velocity, origin, boxes, policies, arrival=None
):
    """Locate a prospective face from the current flight, before grouping."""
    speed = velocity[axis]
    sign = 1 if speed > 0 else -1
    source = boxes[cell]
    if arrival is None:
        arrival = _face_time(origin, axis, source[int(speed > 0), axis], speed)
    point = _impact_position(
        origin[1], axis, velocity, origin, arrival, source, True
    )
    # Validate periodic pairing only if the crossing actually commits.
    return _face_rule(
        cluster, cell, axis, sign, point, boxes, policies, validate=False
    )


def _withheld_axes(
    keys,
    live,
    held,
    origins,
    v,
    cluster,
    boxes,
    policies,
    corrected,
    traversals,
    endpoint,
):
    """Recheck receiving patches and keep only pending dependencies."""
    routes, residents = held
    if not routes and not residents:
        return []
    indices = {k: i for i, k in enumerate(keys)}
    # A wrap can expose or remove a receiving patch on either side of
    # a pending exchange. Refresh both before propagating vacancies,
    # even if the window has since shrunk past the excluded face.
    refresh = {}
    for (k, axis), (record, _) in list(residents.items()):
        if k in live and live[k] is record:
            continue
        del residents[k, axis]
        if k in live and live[k].cell == record.cell:
            index = indices[k], axis
            if (
                index in corrected
                and _departure_time(index, corrected[index], traversals)
                > endpoint
            ):
                refresh[index] = corrected[index]
    _excluded_departures(
        cluster, keys, live, boxes, policies, origins, v, refresh, residents
    )
    for k, route in list(routes.items()):
        if (
            k not in live
            or route.record is live[k]
            or route.record.cell != live[k].cell
        ):
            continue
        i, axis = indices[k], route.first_axis
        dst, _, _ = _pending_face(
            cluster, live[k].cell, axis, v[i], origins[k], boxes, policies
        )
        if dst is None or dst == live[k].cell:
            del routes[k]
        else:
            route.record = live[k]
            route.destination = dst
    _release_routes(live, routes, residents)
    withheld = []
    for k, route in routes.items():
        # A same-cell contact preserves travel along the pending axis.
        # Its rounded device start can land on a different patch, or
        # even on the wall. Only the projected impact above can reroute
        # that transfer. Keep every axis of a still-blocked entry out
        # of the ordinary batch.
        withheld.extend((indices[k], axis) for axis in route.waiting_axes)
    return withheld


def _ordinary_displacement(
    start,
    vel,
    h,
    opts,
    device,
    common,
    keys,
    positions,
    hits,
    flights,
    next_time,
):
    """Displace a candidate batch without committing speculative positions."""
    # Host multiplication and addition can round differently from a
    # fused device operation and select another patch at a rim.
    kernel = displace
    if common is None:
        kernel = _displace_flights
        start, h = _mixed_steps(
            keys, positions, hits, flights, next_time, h, opts
        )
    out = wp.empty(vel.shape, **opts)
    wp.launch(kernel, vel.shape, [start, vel, h], [out], device=device)
    return out.numpy()


def _advance_to_face(
    keys,
    live,
    positions,
    boxes,
    v,
    now,
    finish,
    opts,
    device,
    contacts=(),
    origins=None,
    deferred=None,
    pending_impacts=None,
    near_limit=False,
    flights=None,
    wide_starts=(),
    cluster=None,
    policies=None,
    held=None,
    periodic=(),
    projection=None,
    travel=None,
    timed_slots=None,
    window=None,
):
    # Keep both clocks exact across ordinary flights and slide tracking.
    # Use the original finish precision for spacing and device comparisons.
    instant = Fraction(now)
    endpoint = (
        Fraction(*finish.as_integer_ratio()) if np.isfinite(finish) else np.inf
    )
    # Rounding an intermediate position at a large coordinate can shift a
    # competing exit outside the tie window. Time both flights from their
    # own origins, then subtract the time already spent travelling.
    wide = isinstance(finish, np.longdouble)
    tracked = pending_impacts is not None or wide or near_limit
    if tracked:
        start = wp.array(
            np.array([origins[k][1] for k in keys], dtype=float), **opts
        )
        pos = wp.array(np.stack([positions[k] for k in keys]), **opts)
    else:
        flights = {} if flights is None else flights
        starts, epoch, common = _ordinary_starts(
            keys, live, positions, flights, instant
        )
        start = wp.array(starts, **opts)
    vel = wp.array(v, **opts)
    bounds = np.stack([boxes[live[k].cell] for k in keys])
    times = wp.empty(v.shape, **opts)
    wp.launch(
        arrivals,
        v.shape,
        [
            start,
            vel,
            wp.array(bounds[:, 0], **opts),
            wp.array(bounds[:, 1], **opts),
            float("inf"),
        ],
        [times],
        device=device,
    )
    arrivals_host = times.numpy()
    corrected = {}
    # The largest exponent range retains rounded endpoint admission.
    # Competing periodic axes still need ordering within that interval.
    traversals, partial, grouped, secondary = _periodic_traversals(
        keys,
        live,
        origins,
        bounds,
        v,
        periodic,
        np.inf if near_limit else endpoint,
        None if tracked else flights,
        arrivals_host,
        corrected,
        travel,
    )
    if not tracked:
        _restore_durations(arrivals_host, starts, bounds, v)
        wide_rows = (
            {i: origins[k] for i, k in enumerate(keys) if k in wide_starts}
            if wide_starts
            else {}
        )
        corrected.update(_wide_arrivals(wide_rows, bounds, v))
        held = ({}, {}) if held is None else held
        routes, residents = held
        withheld = _withheld_axes(
            keys,
            live,
            held,
            origins,
            v,
            cluster,
            boxes,
            policies,
            corrected,
            traversals,
            endpoint,
        )
        while True:
            for index in withheld:
                secondary.pop(index, None)
                arrivals_host[index] = np.inf
            next_time, hits, h, excluded, reaches_endpoint = _ordinary_step(
                arrivals_host,
                keys,
                flights,
                epoch,
                common,
                instant,
                endpoint,
                corrected,
                traversals,
                grouped,
                secondary,
            )
            late = (
                _late_hits(hits, keys, origins, bounds, v, endpoint)
                if excluded or routes or residents
                else ()
            )
            moved = _ordinary_displacement(
                start,
                vel,
                h,
                opts,
                device,
                common,
                keys,
                positions,
                hits,
                flights,
                next_time,
            )
            outer_hits = hits + withheld if withheld else hits
            # A contact before a deferred cycle can change its patch.
            # Save the pre-contact coordinate on that axis.
            provisional = {
                keys[i]: (i, moved[i].copy())
                for i, a in late
                if (i, a) not in traversals and (i, a) not in grouped
            }
            _ordinary_positions(
                moved,
                keys,
                outer_hits,
                flights,
                v,
                next_time,
                bounds,
                wide_rows,
                not hits,
                traversals,
                origins,
                grouped,
                partial,
                endpoint,
            )
            trial = dict(zip(keys, moved, strict=True))
            _bound_hits(outer_hits, trial, keys, bounds, v, ())
            if _reject_self_wraps(
                partial, hits, trial, keys, corrected, traversals
            ):
                continue
            # An early exit can narrow the clock spacing before any
            # batch reaches the endpoint. Keep the excluded occupants
            # found with the wider spacing until their flights change.
            if excluded:
                _excluded_departures(
                    cluster,
                    keys,
                    live,
                    boxes,
                    policies,
                    origins,
                    v,
                    excluded,
                    residents,
                )
            waiting = _pending_slots(
                cluster,
                keys,
                live,
                trial,
                provisional,
                boxes,
                policies,
                v,
                hits,
                late,
                held,
            )
            if not waiting:
                positions.update(trial)
                admitted = _dependent_entries(
                    hits,
                    keys,
                    live,
                    positions,
                    origins,
                    v,
                    cluster,
                    boxes,
                    policies,
                    corrected,
                    traversals,
                    endpoint,
                    timed_slots,
                    wide_starts,
                    travel=travel,
                    anchors=reaches_endpoint if secondary else None,
                    receivers=(periodic[4], projection)
                    if periodic
                    else ({}, None),
                )
                window = _EndpointWindow() if window is None else window
                window.secondary = secondary
                window.reaches_endpoint = reaches_endpoint
                return next_time, admitted
            # Discard the trial displacement. Each retry removes at least
            # one axis and can admit hits beyond the previous batch.
            withheld.extend(waiting)
    next_time, hits = _flight_batch(
        arrivals_host,
        origins,
        keys,
        instant,
        finish,
        endpoint,
        bounds,
        v,
        rounded=near_limit,
        grouped=grouped,
        wide_starts=wide_starts,
        blocked={
            index
            for index, limit in traversals.items()
            if corrected[index] > limit
        },
    )
    grouped = {} if wide or near_limit else grouped
    candidates = hits
    hits = _slide_partners(
        hits,
        grouped,
        endpoint,
        keys,
        live,
        origins,
        v,
        cluster,
        boxes,
        policies,
        periodic,
    )
    outer_hits = hits
    exact_hits: set[tuple[int, int]] = set()
    when, hits = (
        _merge_arrivals(
            contacts,
            hits,
            next_time,
            keys,
            live,
            origins,
            bounds,
            v,
            deferred,
        )
        if contacts
        else (None, hits)
    )
    if when is not None:
        exact_hits = {(i, axis) for i, axis in hits}
        next_time = max(instant, when)
    align_all = not hits and (near_limit or wide)
    # A hit can round down to the endpoint. Keep its exact time for
    # ordering, but never advance other particles past the checkpoint.
    until = min(next_time, endpoint)
    h = _remaining_flight_time(min(instant, endpoint), Fraction(until))
    # Finite absolute times can span more than float64 seconds. In
    # that case recover every axis from its origin after the launch.
    align_all = align_all or not np.isfinite(h)
    h = h if np.isfinite(h) else 0.0
    out = wp.empty(v.shape, **opts)
    wp.launch(displace, v.shape, [pos, vel, h], [out], device=device)
    moved = out.numpy()
    # Round tracked survivors once from the origins used for timing.
    if pending_impacts is not None or align_all:
        _recover_positions(
            moved,
            keys,
            origins,
            v,
            min(next_time, endpoint),
            pending_impacts,
            {(i, a): bounds[i, :, a] for i, a in outer_hits},
            align_all=align_all,
            checkpoint=not hits,
        )
    positions.update(zip(keys, moved, strict=True))
    _bound_hits(outer_hits, positions, keys, bounds, v, exact_hits)
    return next_time, _slide_batch_slots(
        hits,
        candidates if when is None else None,
        grouped,
        keys,
        live,
        positions,
        origins,
        v,
        cluster,
        boxes,
        policies,
        corrected,
        traversals,
        endpoint,
        timed_slots,
        None if wide or near_limit else wide_starts,
        deferred,
        travel,
        periodic,
        projection,
    )


def _slide_batch_slots(
    hits,
    candidates,
    grouped,
    keys,
    live,
    positions,
    origins,
    velocity,
    cluster,
    boxes,
    policies,
    corrected,
    traversals,
    endpoint,
    timed_slots,
    wide_starts,
    deferred,
    travel,
    periodic,
    projection,
):
    """Recheck late partners when a slot decision changes the route."""
    # A slide selected by exact time has already separated later
    # contacts. Only an ordinary batch can expose more late partners.
    while True:
        eligible = hits
        hits = _slide_entries(
            hits,
            grouped,
            keys,
            live,
            positions,
            origins,
            velocity,
            cluster,
            boxes,
            policies,
            corrected,
            endpoint,
        )
        admitted = _dependent_entries(
            hits,
            keys,
            live,
            positions,
            origins,
            velocity,
            cluster,
            boxes,
            policies,
            corrected,
            traversals,
            endpoint,
            timed_slots,
            wide_starts,
            deferred=deferred,
            travel=travel,
            receivers=(periodic[4], projection) if periodic else ({}, None),
        )
        if (
            candidates is None
            or len(admitted) == len(eligible)
            or not any(at > endpoint for at in grouped.values())
        ):
            return admitted
        # An earlier departure or a pending slot may expose another
        # route. Recheck conditional releases against the surviving
        # entries, including those in the new destination. Each retry
        # removes at least one rejected axis from the original batch.
        # A rejected arrival cannot give way to an even later
        # release hidden behind it. Keep earlier alternatives.
        kept = {(i, a) for i, a in admitted}
        dropped = {(i, a) for i, a in eligible} - kept
        cutoffs = {}
        for i, a in dropped:
            at = grouped.get((i, a), endpoint)
            cutoffs[i] = min(at, cutoffs.get(i, at))
        candidates = [
            (i, a)
            for i, a in candidates
            if (i, a) in kept
            or i not in cutoffs
            or grouped.get((i, a), endpoint) < cutoffs[i]
        ]
        hits = _slide_partners(
            candidates,
            grouped,
            endpoint,
            keys,
            live,
            origins,
            velocity,
            cluster,
            boxes,
            policies,
            periodic,
        )
        if hits == admitted:
            return admitted


def _slide_partners(
    hits,
    grouped,
    endpoint,
    keys,
    live,
    origins,
    velocity,
    cluster,
    boxes,
    policies,
    periodic,
):
    """Keep late slide contacts only on an actual exchange route."""
    late = {(i, a) for i, a in hits if grouped.get((i, a), endpoint) > endpoint}
    if not late:
        return hits
    # Record the first choice with and without a late lateral
    # release. All such releases need an entrant in the same cell.
    entries = {}
    releases = {}
    for i, a in sorted(hits):
        key = keys[i]
        cell = live[key].cell
        dst, _, kind = _pending_face(
            cluster, cell, a, velocity[i], origins[key], boxes, policies
        )
        # Retention leaves the other axes of this flight intact.
        # A committed outlet, wrap or transfer replaces the flight.
        if (i, a) in late:
            if dst is None or dst == cell:
                continue
            face = cell, a, 1 if velocity[i, a] > 0 else -1
            if face in periodic[0]:
                late.remove((i, a))
            else:
                if i not in entries:
                    releases[i, a] = dst
                continue
        if kind != "retain":
            entries.setdefault(i, (a, dst if dst != cell else None))
    late.difference_update(_slide_releases(entries, releases, live, keys))
    return [(i, a) for i, a in hits if (i, a) not in late]


def _slide_releases(entries, releases, live, keys):
    """Keep late releases with partners still present at their axis."""
    # Each particle's first eligible transfer replaces the flight.
    # If the first late release lacks a partner, later releases from
    # that same cell also lack one. The next choice is its first
    # ordinary entry, which can still support another slot.
    lateral = {}
    for (i, a), dst in releases.items():
        lateral.setdefault(i, (a, dst))
    incoming = Counter()
    for i, entry in entries.items():
        if i not in lateral:
            incoming.update(_slide_destinations(entry))
    dependents = {}
    for i, entry in lateral.items():
        slots = _slide_destinations(entry)
        incoming.update(slots)
        source = live[keys[i]].cell, entry[0]
        other = _slide_destinations(entries.get(i))
        dependents.setdefault(source, []).append((slots, other))
    # Trace the loss of a conditional entry and the alternatives
    # exposed by it before dropping other releases in the chain.
    while missing := dependents.keys() - incoming.keys():
        for source in _slide_drops(incoming, dependents, missing):
            for slots, other in dependents.pop(source):
                for slot in slots:
                    incoming[slot] -= 1
                    if not incoming[slot]:
                        del incoming[slot]
                incoming.update(other)
    # Only the first choice supplies a slot. Keep a supported later
    # axis available in case a pending departure defers that choice.
    return {
        (i, a): dst
        for (i, a), dst in releases.items()
        if (live[keys[i]].cell, lateral[i][0]) in dependents
        and (live[keys[i]].cell, a) in incoming
    }


def _slide_destinations(entry):
    """An entrant can support releases only through its own axis pass."""
    if entry is None or entry[1] is None:
        return ()
    axis, dst = entry
    return tuple((dst, a) for a in range(axis + 1))


def _slide_drops(incoming, dependents, missing):
    """Find releases that no surviving alternative can support."""
    # Trace the cells that could lose their last entrant. Only their
    # alternative routes can affect another release. Confirmed chains
    # and closed exchanges keep their first route.
    remaining = incoming.copy()
    pending = list(missing)
    upstream = {}
    while pending:
        cell = pending.pop()
        for slots, other in dependents.get(cell, ()):
            for slot in other:
                upstream.setdefault(slot, set()).add(cell)
            for slot in slots:
                upstream.setdefault(slot, set()).add(cell)
                remaining[slot] -= 1
                if not remaining[slot]:
                    pending.append(slot)
    return missing - upstream.keys() or _independent_groups(upstream, missing)


def _independent_groups(links, candidates):
    """Find candidate groups with no dependency outside their own cycle."""
    # A candidate can be resolved now if every other candidate
    # it depends on also depends on it. Intermediate nodes need
    # not be candidates, e.g. a flight with only one route.
    dependencies = {}
    for node in candidates:
        seen = {node}
        pending = [node]
        while pending:
            for src in links.get(pending.pop(), ()):
                if src not in seen:
                    seen.add(src)
                    pending.append(src)
        dependencies[node] = seen & candidates
    return {
        node
        for node in candidates
        if all(node in dependencies[src] for src in dependencies[node])
    }


def _slide_entries(
    hits,
    grouped,
    keys,
    live,
    positions,
    origins,
    velocity,
    cluster,
    boxes,
    policies,
    corrected,
    endpoint,
):
    """Apply ordinary pending-slot checks to late hits during slide tracking."""
    # _flight_batch already checked the exact local allowance. An
    # eligible partner that rounds onto the cut still needs a slot
    # there, just as it does in _late_hits without a slide.
    late = {
        (i, a)
        for i, a in hits
        if (i, a) in grouped and _float64_instant(grouped[i, a]) > endpoint
    }
    if not late:
        return hits
    # When the first arrival is itself late, the batch can also cover
    # a departure outside its local window. That resident still holds
    # its slot, just as in the ordinary launch.
    first = min(_float64_instant(grouped[index]) for index in late)
    tol = 16 * math.ulp(max(abs(first), abs(float(endpoint)), 1.0))
    limit = (first if len(late) == len(hits) else float(endpoint)) + tol
    excluded = {
        index: at for index, at in corrected.items() if endpoint < at <= limit
    }
    # A wider restart coordinate or an ordinary outlet can miss the
    # slide cutoff without a periodic traversal correction. Those
    # residents still occupy their cells when a late partner arrives.
    active = {(i, a) for i, a in hits}
    for i, key in enumerate(keys):
        bounds = boxes[live[key].cell]
        for a, speed in enumerate(velocity[i]):
            if speed and (i, a) not in active:
                at = _face_time(
                    origins[key], a, bounds[int(speed > 0), a], speed
                )
                if endpoint < at <= limit:
                    excluded[i, a] = at
    residents = {}
    _excluded_departures(
        cluster,
        keys,
        live,
        boxes,
        policies,
        origins,
        velocity,
        excluded,
        residents,
    )
    waiting = _pending_slots(
        cluster,
        keys,
        live,
        positions,
        {},
        boxes,
        policies,
        velocity,
        # The batch appends late partners after on-time hits. Check
        # each particle's first change in the order _cross_faces uses.
        sorted(hits),
        late,
        ({}, residents),
    )
    return [(i, a) for i, a in hits if (i, a) not in waiting]


def _pending_releases(
    traversals,
    corrected,
    periodic_rows,
    endpoint,
    keys,
    live,
    velocity,
    origins,
    cluster,
    boxes,
    policies,
):
    """Collect cell changes hidden behind an earlier contact of this flight."""
    releases = []
    for index, limit in traversals.items():
        i, a = index
        arrival = corrected[index]
        if i not in periodic_rows or not limit < arrival <= endpoint:
            continue
        key = keys[i]
        cell = live[key].cell
        dst, _, kind = _pending_face(
            cluster,
            cell,
            a,
            velocity[i],
            origins[key],
            boxes,
            policies,
            arrival,
        )
        if kind in ("open", "deposit") or (dst is not None and dst != cell):
            releases.append((arrival, False, cell))
    return releases


def _dependent_entries(
    hits,
    keys,
    live,
    positions,
    origins,
    velocity,
    cluster,
    boxes,
    policies,
    corrected,
    traversals,
    endpoint,
    timed_slots,
    wide_starts=None,
    *,
    deferred=None,
    travel=None,
    anchors=None,
    receivers,
):
    """Let an earlier contact resolve before an entry needs its slot."""
    # A slide can reserve a later same-axis departure for a slot
    # requested by an earlier hit. Apply the same ordering to those
    # candidates before _cross_faces follows the actual destinations.
    if not (travel or timed_slots) or (len(hits) < 2 and not deferred):
        return hits
    candidates = hits + [
        (i, a) for (_, a), rows in (deferred or {}).items() for i in rows
    ]
    # The resident's next contact may be on a higher axis than the
    # entry. A periodic departure behind that contact cannot release
    # its slot until we know the new trajectory.
    # A contact can join through ordinary rounding without a traversal
    # limit, including when every member is just beyond the endpoint.
    periodic_rows = {
        i
        for i, _ in candidates
        if keys[i] in travel and travel[keys[i]][1] is not None
    }
    releases = _pending_releases(
        traversals,
        corrected,
        periodic_rows,
        endpoint,
        keys,
        live,
        velocity,
        origins,
        cluster,
        boxes,
        policies,
    )
    downstream, projection = receivers
    routes = {}
    transfers = {}
    changes = set()
    times = {}
    windows = {}
    for i, a in sorted(candidates, key=lambda hit: hit[1]):
        key = keys[i]
        cell = live[key].cell
        speed = velocity[i, a]
        if not speed:
            continue
        face = boxes[cell][int(speed > 0), a]
        entry = _face_time(origins[key], a, face, speed)
        times[i, a] = entry
        tracked = wide_starts is None or key in wide_starts
        window = (
            _slot_window(entry, origins[key][0][a])
            if wide_starts is not None
            else 0
        )
        windows[entry, i] = None if tracked else window
        point = _impact_position(
            positions[key],
            a,
            velocity[i],
            origins[key],
            entry,
            boxes[cell],
            deferred is not None or tracked,
        )
        dst, landing, kind = _face_rule(
            cluster,
            cell,
            a,
            1 if speed > 0 else -1,
            point,
            boxes,
            policies,
            validate=False,
        )
        if anchors and kind != "retain":
            changes.add((i, a))
        if dst != cell:
            timed = (
                i in periodic_rows
                or timed_slots.get(key, (None, None))[0] is origins[key]
            )
            normal = tracked or entry - endpoint <= window
            transfers[i, a] = cell, dst, entry, timed, normal
            if dst not in downstream:
                continue
            start = _transfer_position(
                point,
                a,
                velocity[i],
                origins[key],
                entry,
                boxes[cell],
                boxes[dst],
            )
            start[a] = landing
            axis = a
            origin = [entry] * 3, start
            relative = None
        elif cell in downstream and i in periodic_rows and entry <= endpoint:
            # Retaining or wrapping into the same cell does not free
            # its slot. Keep the original flight through that contact
            # so the next receiver still sees the competing arrival.
            axis = None
            if (i, axis) in routes:
                # Candidates are in axis order. Either contact may
                # set the earliest time of the continuing flight.
                first, at, route = routes[i, axis]
                routes[i, axis] = first, min(at, entry), route
                continue
            origin = origins[key]
            relative = velocity[i]
        else:
            continue
        routes[i, axis] = (
            a,
            entry,
            _turn_targets(
                key,
                dst,
                origin,
                relative,
                endpoint,
                downstream,
                projection,
                cluster,
                boxes,
                policies,
                retained=(entry, (cell, a, 1 if speed > 0 else -1))
                if kind == "retain"
                else None,
            ),
        )
    waiting = _slot_deferrals(
        transfers,
        releases,
        windows,
        timed_slots,
        keys,
        origins,
        endpoint,
        routes,
    )
    return _admitted_slots(hits, deferred, times, waiting, changes, anchors)


def _turn_targets(
    key,
    cell,
    origin,
    relative,
    endpoint,
    downstream,
    projection,
    cluster,
    boxes,
    policies,
    retained=None,
):
    """Find arrival times along the directed approach to a competing slot."""
    air, mesh, settling, patches, blocked = projection
    # A topological link alone cannot displace a competing hit.
    # Follow this landing's wind and private impact time. Include
    # the first side receiver and stop on a repeated destination.
    # A continuing flight may already be pinned to a wall. It can
    # still enter an opening there after a transverse wrap, even
    # though its normal speed is zero during slide tracking.
    held = []
    if retained and retained[1] in patches:
        held.append(retained)
    if relative is not None:
        for axis in range(3):
            face = cell, axis, blocked.get((key, axis))
            if face in patches:
                held.append((max(origin[0]), face))
    reached = {}
    while cell in downstream:
        if relative is None:
            relative = _relative_velocity(air[cell], mesh, settling[key])
        move = _next_turn(
            cluster,
            policies,
            boxes,
            cell,
            relative,
            origin,
            endpoint,
            patches,
            held,
        )
        if move is None:
            break
        face, dst, entry, start = move
        if dst is None or dst == cell or dst in reached:
            break
        reached[dst] = entry
        if not downstream[cell].get(face):
            break
        cell = dst
        relative = None
        held = []
        origin = [entry] * 3, start
    return reached


def _next_turn(
    cluster, policies, boxes, cell, relative, origin, endpoint, patches, held=()
):
    """Locate the first change of cell from a proposed landing."""
    contacts = []
    for axis, face in _moving_faces(cell, relative).items():
        side = int(face[2] > 0)
        hit = _face_time(origin, axis, boxes[cell][side, axis], relative[axis])
        if hit <= endpoint:
            contacts.append((hit, axis, face))
    # A retained normal or a self-wrap leaves the tangential flight
    # intact. Until the first actual change of cell, either can still
    # reach an opening on a later slide or return to the same face.
    wraps = {}
    walls = []
    transfer = None
    for hit, axis, face in sorted(contacts):
        start = _turn_point(origin, relative, hit, axis, boxes[cell], wraps)
        dst, landing, kind = _face_rule(
            cluster, cell, axis, face[2], start, boxes, policies, validate=False
        )
        if dst != cell:
            start[axis] = landing
            transfer = face, dst, hit, start
            endpoint = hit
            break
        if kind == "periodic":
            edge = boxes[cell][int(face[2] > 0), axis]
            period = (Fraction(edge) - Fraction(landing)) / Fraction(
                relative[axis]
            )
            wraps[axis] = hit, period, landing
        if face in patches:
            walls.append((hit, face))
    # A grouped lower-axis retain commits before a transverse wrap
    # even when the wrap has the earlier physical time. That wrap
    # resets every axis origin and can expose an opening immediately.
    for first, face in held:
        for hit, _, _ in wraps.values():
            first = min(first, hit)
        walls.append((first, face))
    if not walls:
        return transfer
    return _turn_opening(
        walls, patches, endpoint, origin, relative, boxes[cell], wraps, transfer
    )


def _turn_opening(
    walls, patches, endpoint, origin, relative, box, wraps, transfer
):
    """Choose the first reachable shared patch in time and axis order."""
    best = None
    if transfer:
        axis = transfer[0][1]
        best = endpoint, axis, axis, transfer[1] or ""
    for first, face in walls:
        axis = face[1]
        for patch in patches[face]:
            lo, hi, dst = patch
            for hit in _turn_patch_times(
                first, endpoint, axis, origin, relative, box, wraps, lo, hi
            ):
                start = _turn_point(origin, relative, hit, axis, box, wraps)
                order = _turn_patch_order(start, axis, hit, wraps, patch)
                if order is None:
                    continue
                rank = hit, order, axis, dst
                if best is None or rank < best:
                    start[axis] = box[int(face[2] > 0), axis]
                    best = rank
                    transfer = face, dst, hit, start
                    endpoint = hit
                break
    return transfer


def _turn_patch_order(point, axis, hit, wraps, patch):
    """Check which side of a simultaneous seam reaches the opening."""
    if _on_patch(point, axis, (patch,)):
        return axis
    # A periodic return has only one chance to cross. A retained
    # normal stays on the wall and can slide into the opening as
    # soon as another axis wraps, before the next axis is launched.
    if axis not in wraps:
        for a in sorted(wraps):
            first, period, landing = wraps[a]
            if a > axis and hit >= first and (hit - first) % period == 0:
                point[a] = landing
                if _on_patch(point, axis, (patch,)):
                    return a + 1
    return None


def _turn_point(origin, relative, hit, axis, box, wraps):
    """Locate a projected contact after any number of full self-wraps."""
    point = np.array(
        _transfer_position(origin[1], axis, relative, origin, hit, box),
        dtype=object,
    )
    for a, (first, period, landing) in wraps.items():
        if a == axis or hit < first:
            continue
        phase = (hit - first) % period
        # At a tie only the lower axes have wrapped.
        if not phase and a > axis:
            phase = period
        point[a] = Fraction(landing) + phase * Fraction(relative[a])
    return point


def _turn_patch_times(
    first, endpoint, axis, origin, relative, box, wraps, lo, hi
):
    """Bound possible patch contacts by the two tangential flights."""
    cycles = []
    if axis in wraps:
        # The first contact already missed the shared part.
        first += wraps[axis][1]
        cycles.append((first, first, wraps[axis][1]))
    for a, speed in enumerate(relative):
        if a == axis:
            continue
        if not speed:
            if not lo[a] <= origin[1][a] <= hi[a]:
                return
            continue
        enter, leave = sorted(
            (
                _face_time(origin, a, lo[a], speed),
                _face_time(origin, a, hi[a], speed),
            )
        )
        if a in wraps:
            cycles.append((enter, leave, wraps[a][1]))
        else:
            first = max(first, enter)
            # A retained wall can keep the particle on the rim.
            if (hi[a] if speed > 0 else lo[a]) != box[int(speed > 0), a]:
                endpoint = min(endpoint, leave)
    yield from _turn_overlap(
        first, endpoint, cycles, wraps[axis][1] if axis in wraps else None
    )


def _turn_overlap(first, endpoint, cycles, step):
    """Intersect repeating patch intervals in at most one joint period."""
    if cycles:
        # After this interval all wrapping axes repeat the same
        # phases. Non-repeating bounds already restrict the search.
        duration = Fraction(
            math.lcm(*(p.numerator for _, _, p in cycles)),
            math.gcd(*(p.denominator for _, _, p in cycles)),
        )
        endpoint = min(endpoint, first + duration)
    while first <= endpoint:
        for enter, leave, period in cycles:
            if first > leave:
                enter += math.ceil((first - leave) / period) * period
            if enter > first:
                first = enter
                break
        else:
            yield first
            # A rejected rim can still enter on a later pass.
            if step is not None:
                first += step
            elif cycles:
                first = min(
                    enter + ((first - enter) // period + 1) * period
                    for enter, _, period in cycles
                )
            else:
                return


def _slot_deferrals(
    transfers,
    releases,
    windows,
    timed_slots,
    keys,
    origins,
    endpoint,
    routes,
):
    """Recheck the first transfer when deferral exposes another axis."""
    waiting = {}
    # If a blocked transfer exposed an earlier contact, that contact
    # still comes first after an intervening release on another axis.
    # A change of flight invalidates the choice.
    for (i, _), (_, _, at, _, _) in transfers.items():
        key = keys[i]
        flight, chosen = timed_slots.get(key, (None, None))
        if (
            flight is origins[key]
            and (i, chosen) in transfers
            and at > transfers[i, chosen][2]
        ):
            waiting[i] = min(at, waiting.get(i, at))
    while True:
        # Only the first cell change releases a slot. A later axis
        # stays in this cell if it precedes a deferred lower axis.
        active = {}
        for (i, a), (cell, dst, at, timed, normal) in transfers.items():
            if i not in waiting or at < waiting[i]:
                active.setdefault(i, (a, cell, dst, at, timed, normal))
        blocked, direct, provisional = _order_transfers(
            active,
            releases.copy(),
            windows,
            timed_slots,
            keys,
            origins,
            endpoint,
            routes,
        )
        # Remember a route exposed by an actual slot dependency.
        # If the new axis is also waiting on a projected turn, it
        # has not displaced the original choice on the next launch.
        for i in (waiting.keys() & active.keys()) - provisional:
            key = keys[i]
            timed_slots[key] = origins[key], active[i][0]
        # A switch can free the slot needed by another blocked entry.
        # Each retry drops at least one transfer. Recompute the other
        # waits and releases using the new destinations.
        switches = (
            {
                i: blocked[i]
                for (i, _), (_, _, at, _, _) in transfers.items()
                if i in blocked and at < blocked[i]
            }
            if blocked and len(active) < len(transfers)
            else {}
        )
        if not switches:
            waiting.update(blocked)
            return waiting
        # A downstream change can free an upstream slot, even
        # through a transfer with no alternative. Resolve cycles
        # before changing routes that depend on those cycles.
        first = _downstream_switches(active, switches, direct)
        waiting.update({i: switches[i] for i in first})


def _downstream_switches(active, switches, direct):
    """Follow upstream dependencies through transfers with only one route."""
    upstream = {}
    for _, cell, dst, *_ in active.values():
        upstream.setdefault(dst, []).append(cell)
    sources = {active[i][1] for i in switches}
    pending = list(sources)
    while pending:
        for cell in upstream.get(pending.pop(), ()):
            if cell not in sources:
                sources.add(cell)
                pending.append(cell)
    first = {i for i in switches if active[i][2] not in sources}
    if first:
        return first
    # All remaining routes lead into cycles. Link each cell name
    # through the particle index to distinguish separate transfers
    # from the same cell. Prefer direct blockers within these groups.
    downstream = {}
    for i, (_, cell, dst, *_) in active.items():
        downstream.setdefault(cell, []).append(i)
        downstream[i] = [dst]
    groups = _independent_groups(downstream, switches.keys())
    return groups & direct or groups


def _order_transfers(
    transfers,
    releases,
    windows,
    timed_slots,
    keys,
    origins,
    endpoint,
    routes,
):
    """Order the first remaining cell change of each participant."""
    departures = {}
    rounded = {}
    incoming_axes = set()
    late = set()
    entries = {}
    # A resident can leave through an outlet without moving toward
    # the seam. Its release still orders an incoming periodic flight.
    targets = {dst for _, _, dst, _, timed, _ in transfers.values() if timed}
    for i, (a, cell, dst, entry, timed, normal) in transfers.items():
        if timed or cell in targets:
            slots = departures if normal else rounded
            slots.setdefault(cell if normal else (cell, a), []).append(
                (entry, i)
            )
        if dst is not None:
            incoming_axes.add((dst, a))
            if not normal:
                late.add(dst)
            entries.setdefault(dst, []).append((entry, cell, i))
    _rounded_departures(departures, incoming_axes, rounded, late)
    # Two entries can compete for the same slot before the first
    # particle becomes a resident. Include the empty receiver in
    # the exchange so the later arrival cannot take that slot first.
    for dst in targets:
        if dst is not None and len(entries[dst]) > 1:
            departures.setdefault(dst, [])
    # Include every incoming hit. A coordinate can round onto a
    # shared face even if its flight exceeds the local time allowance.
    _upstream_slots(departures, entries, timed_slots, keys, origins)
    waiting, starts = _ordered_slots(departures, entries, releases, windows)
    _earlier_releases(
        transfers, entries, departures, waiting, endpoint, releases, starts
    )
    turns = _downstream_turns(routes, transfers)
    provisional = set()
    if turns:
        before = set(waiting)
        _turn_releases(departures, entries, turns, windows, waiting)
        provisional = waiting.keys() - before
    # A competing landing can set an earlier time to reconsider this
    # flight. Only the transfer itself can release its source slot.
    for i in waiting:
        _, source, _, at, _, _ = transfers[i]
        releases.append((at, False, source))
    direct = set(waiting)
    _waiting_entries(releases, entries, waiting, windows)
    return waiting, direct, provisional


def _turn_releases(departures, entries, turns, windows, waiting):
    """Resolve a turn before a future receiver gives up its slot."""
    # A turn can lead through several cells before the next slot
    # is needed. Only an arrival that can reach the slot in time
    # can delay a competing entry, even when ordinary rounding
    # admits that entry just beyond the checkpoint.
    for cell, (arrival, turn) in turns.items():
        for at, i in departures.get(cell, ()):
            if at - turn > (windows[at, i] or 0):
                waiting.setdefault(i, at)
        for at, _, i in entries.get(cell, ()):
            if arrival <= at and at - turn > (windows[at, i] or 0):
                waiting.setdefault(i, at)


def _downstream_turns(routes, transfers):
    """Keep the earliest unresolved turn and the first reachable arrival."""
    # Recompute from the selected axes when a blocked transfer
    # exposes a different route. An unused alternative cannot compete.
    turns = {}
    for (i, axis), (_, turn, route) in routes.items():
        # Commit the lowest axis first. A wall or wrap on that
        # axis may reach an opening before a higher-axis outlet.
        chosen = transfers[i][0] if i in transfers else None
        if (
            chosen is not None
            and (i, None) in routes
            and routes[i, None][0] < chosen
        ):
            # Retention leaves the other axes in flight, including
            # any earlier transfer grouped with that wall contact.
            turn = min(turn, transfers[i][3])
            chosen = None
        if axis != chosen:
            continue
        for cell, arrival in route.items():
            # A later turn can arrive sooner. The resident still
            # has to wait for the first turn to be resolved.
            earliest, first = turns.get(cell, (arrival, turn))
            turns[cell] = min(arrival, earliest), min(turn, first)
    return turns


def _earlier_releases(
    transfers, entries, departures, waiting, endpoint, releases, starts
):
    """Let an earlier departure on a higher axis commit before entry."""
    # Different axes cannot exchange slots in a single commit. Exact
    # ties retain ordinary axis order.
    for cell in entries.keys() & departures.keys():
        prior = [np.inf] * 3
        for at, i in departures[cell]:
            # Two hits admitted only by grouping after the cutoff
            # retain axis order. Neither freed its slot during the step.
            if at > endpoint:
                continue
            for axis in range(transfers[i][0]):
                prior[axis] = min(prior[axis], at)
        for at, _, i in entries[cell]:
            release = prior[transfers[i][0]]
            if release < at and i not in waiting:
                waiting[i] = at
                # An upstream entry can precede this transfer and
                # even precede the outlet. Hold the pair from the
                # first change in the original exchange window.
                releases.append((starts[cell], False, transfers[i][1]))


def _rounded_departures(departures, incoming_axes, rounded, late):
    """Check a rounded pair even when the two faces are perpendicular."""
    # An on-time perpendicular hit still sees the usual axis order.
    for cell, axis in rounded:
        if cell in late or (cell, axis) in incoming_axes:
            departures.setdefault(cell, []).extend(rounded[cell, axis])


def _admitted_slots(hits, deferred, times, waiting, changes, anchors):
    """Apply the same slot decision to immediate and reserved transfers."""
    if deferred:
        for key, rows in deferred.items():
            axis = key[1]
            deferred[key] = [
                i
                for i in rows
                if i not in waiting or times[i, axis] < waiting[i]
            ]
    # A deferred transfer can change the wind or remove a wall. Only
    # earlier contacts in this cell may proceed while the entry waits.
    admitted = [
        (i, a)
        for i, a in hits
        if i not in waiting or times.get((i, a), -np.inf) < waiting[i]
    ]
    # A pending exit or transfer can set the next batch time itself,
    # but no later axis of that flight can do so. A retain keeps it.
    if anchors and changes:
        for i, a in admitted:
            if (i, a) in changes:
                for axis in range(a + 1, 3):
                    anchors.pop((i, axis), None)
    return admitted


def _upstream_slots(departures, entries, timed_slots, keys, origins):
    """Follow the slots needed by a periodic exchange across axis commits."""
    pending = list(departures)
    while pending:
        for at, cell, i in entries.get(pending.pop(), ()):
            # This entrant still occupies its source until its own hit,
            # even after the downstream resident has already crossed.
            key = keys[i]
            if timed_slots.get(key, (None, None))[0] is not origins[key]:
                timed_slots[key] = origins[key], None
            if cell not in departures:
                pending.append(cell)
                departures[cell] = []
            departures[cell].append((at, i))


def _slot_window(entry, epoch):
    """Use the local contact tolerance without admitting a whole flight."""
    duration = _float64_instant(entry - epoch)
    window = 16 * math.ulp(max(duration, 1.0))
    return window if window < duration else 0


def _exchange_starts(departures, entries):
    """Anchor connected exchanges at one first hit so ties cannot chain."""
    cells = departures.keys() & entries.keys()
    links = {cell: set() for cell in cells}
    starts = {}
    for cell in cells:
        first = min(departures[cell], default=(np.inf,))[0]
        for at, source, _ in entries[cell]:
            first = min(first, at)
            if source in cells:
                links[cell].add(source)
                links[source].add(cell)
        starts[cell] = first
    while cells:
        pending = [cells.pop()]
        group = set(pending)
        while pending:
            for cell in links[pending.pop()] & cells:
                cells.remove(cell)
                group.add(cell)
                pending.append(cell)
        yield group, min(starts[cell] for cell in group)


def _ordered_slots(departures, entries, releases, windows):
    """Keep a grouped transfer from borrowing a later departure."""
    waiting = {}
    starts = {}
    for group, first in _exchange_starts(departures, entries):
        starts.update(dict.fromkeys(group, first))
        landings = {
            cell: min(entries[cell])[0]
            for cell in group
            if not departures[cell]
        }
        incoming = [
            (at, source, i, cell)
            for cell in group
            for at, source, i in entries[cell]
        ]
        changes = {(at, i) for at, _, i, _ in incoming}
        for cell in group:
            changes.update(departures[cell])
        # A wider coordinate can set the first instant. Apply its exact
        # ordering to the whole exchange, whichever particle arrives first.
        if any(windows[change] is None for change in changes):
            for change in changes:
                windows[change] = 0
        for at, i in changes:
            if at - first > windows[at, i]:
                waiting[i] = min(at, waiting.get(i, at))
        # A deferred entry keeps its source slot through this exchange.
        for at, source, i, cell in incoming:
            if at - first > windows[at, i]:
                releases.append((first, True, source))
                # An earlier entrant has yet to land in this cell.
                # Resolve it before reconsidering later flights. A
                # competing entry alone cannot promote a different
                # axis due after that landing. An upstream hit can
                # set the group window before this cell sees anyone.
                if cell in landings:
                    waiting[i] = landings[cell]
    return waiting, starts


def _waiting_entries(releases, entries, waiting, windows):
    """Follow occupied slots back through a batch of timed transfers."""
    # A waiting entrant still occupies its source. Visit the earliest
    # release first so an earlier entry cannot borrow a later slot.
    # A later strict dependency can still block an entrant spared by
    # an earlier tie. Visit each cell once per rule, even in a cycle.
    visited = set()
    heapq.heapify(releases)
    while releases:
        at, allow_tie, dst = heapq.heappop(releases)
        if (dst, allow_tie) in visited:
            continue
        visited.add((dst, allow_tie))
        for entry, cell, i in entries.get(dst, ()):
            if entry >= at and (
                not allow_tie or entry - at > (windows[entry, i] or 0)
            ):
                waiting[i] = min(waiting.get(i, entry), entry)
                heapq.heappush(releases, (at, allow_tie, cell))


def _pending_slots(
    cluster,
    keys,
    live,
    trial,
    provisional,
    boxes,
    policies,
    v,
    hits,
    late,
    held,
):
    """Use physical destinations for late entries and check deferred cycles."""
    if not late:
        return ()
    # A retain or self-wrap keeps its source occupied even if admitted
    # by grouping. Look past it for a blocked transfer before committing
    # other particles' entries on the same axis.
    routes, residents = held
    first = {}
    entries = {}
    contacts = set()
    candidates = {keys[i] for i, _ in late}
    # A resident missing one departure can have another face in
    # this batch. Check its actual route before reserving the slot.
    candidates.update(key for key, _ in residents)
    for i, axis in hits:
        key = keys[i]
        if key not in candidates or key in first:
            continue
        cell = live[key].cell
        sign = 1 if v[i, axis] > 0 else -1
        # A lower axis can change the window before this face is reached.
        # Validate periodic pairing only on an actual crossing.
        dst, _, _ = _face_rule(
            cluster,
            cell,
            axis,
            sign,
            trial[key],
            boxes,
            policies,
            validate=False,
        )
        if dst == cell and (
            key not in routes or axis <= routes[key].first_axis
        ):
            contacts.add((i, axis))
            continue
        first[key] = axis
        if key in routes and routes[key].first_axis != axis:
            continue
        if (i, axis) in late and dst is not None and dst != cell:
            entries.setdefault(dst, []).append(key)
    _pending_cycles(
        entries,
        first,
        live,
        provisional,
        cluster,
        boxes,
        policies,
        v,
        trial,
        hits,
        late,
        keys,
    )
    # Preserve the occupied slot even if rounding puts the new launch
    # outside this window. Only its first face can change the route.
    prior = {
        k: route.destination
        for k, route in routes.items()
        if first.get(k) != route.first_axis
    }
    # A resident leaving through an admitted face cannot still block
    # that slot through a later, excluded face of its old flight.
    waiting = _resident_cells(residents, first, entries)
    waiting.update(live[k].cell for k in routes)
    blocked = _blocked_entries(entries, waiting, live)
    # A later window can expose another late face of a waiting particle.
    # Earlier same-cell contacts can commit. Subsequent faces still
    # depend on the first transfer, even if they would be contacts.
    blocked.update(prior)
    for key, dst in blocked.items():
        if key not in prior:
            routes[key] = _DeferredEntry(live[key], dst, first[key], set())
    pending = [
        (i, axis)
        for i, axis in late
        if keys[i] in blocked and (i, axis) not in contacts
    ]
    for i, axis in pending:
        routes[keys[i]].waiting_axes.add(axis)
    return pending


def _before_contact(provisional, trial, hits, late, keys):
    """Restore axes that reach another face before a provisional cycle."""
    # A retain changes the patch. A transfer or an outlet changes
    # occupancy. Keep the physical position on every unaffected axis.
    prior = {}
    for i, axis in hits:
        key = keys[i]
        if key in provisional and (i, axis) not in late:
            point = prior.setdefault(key, trial[key].copy())
            point[axis] = provisional[key][1][axis]
    return prior


def _pending_cycles(
    entries,
    first,
    live,
    provisional,
    cluster,
    boxes,
    policies,
    v,
    trial,
    hits,
    late,
    keys,
):
    """Keep a deferred cycle blocked if an earlier hit changes its patch."""
    if not provisional or len(entries) < 2:
        return
    prior = _before_contact(provisional, trial, hits, late, keys)
    additional = []
    for target, entrants in entries.items():
        for key in entrants:
            cell = live[key].cell
            if cell not in entries or key not in prior:
                continue
            i, point = provisional[key][0], prior[key]
            axis = first[key]
            sign = 1 if v[i, axis] > 0 else -1
            dst, _, _ = _face_rule(
                cluster,
                cell,
                axis,
                sign,
                point,
                boxes,
                policies,
                validate=False,
            )
            if dst not in (None, cell, target) and key in _blocked_entries(
                entries.copy(), {cell}, live
            ):
                additional.append((dst, key))
    for dst, key in additional:
        entries.setdefault(dst, []).append(key)


def _excluded_departures(
    cluster,
    keys,
    live,
    boxes,
    policies,
    origins,
    v,
    excluded,
    residents,
):
    """Remember excluded faces and whether each could release its slot."""
    for (i, axis), arrival in excluded.items():
        key = keys[i]
        if (key, axis) in residents:
            continue
        cell = live[key].cell
        dst, _, kind = _pending_face(
            cluster, cell, axis, v[i], origins[key], boxes, policies, arrival
        )
        departs = kind in ("open", "deposit") or (
            dst is not None and dst != cell
        )
        residents[key, axis] = live[key], departs


def _bound_hits(outer_hits, positions, keys, bounds, v, exact_hits):
    """Bound roundoff at a face without moving a nearby interior point."""
    # Speed * rounded duration can fall one float short of a corner.
    # Place confirmed ties on their faces before changing cells. For
    # nearby hits bound only overshoot, leaving interior points inside.
    for i, axis in outer_hits:
        x = positions[keys[i]]
        if (i, axis) in exact_hits:
            x[axis] = bounds[i, int(v[i, axis] > 0), axis]
        elif v[i, axis] > 0:
            x[axis] = min(x[axis], bounds[i, 1, axis])
        else:
            x[axis] = max(x[axis], bounds[i, 0, axis])


def _face_rule(
    cluster, cell, a, sign, x, boxes, policies, opening=None, *, validate=True
):
    if opening is not None and opening[1] == a:
        # Preserve the destination selected before rounding the contact
        # point to float64. A nearby patch may contain the rounded point.
        _, _, dst, point = opening
        x[:] = point
        x[a] = boxes[cell][int(sign > 0), a]
        return dst, x[a], "cross"
    dst, face = _destination(cluster, cell, a, sign, x, boxes)
    kind = "cross"
    if dst is None:
        kind = policies.get((cell, a, sign), "retain")
        if kind == "periodic":
            dst, face = _destination(
                cluster, cell, a, sign, x, boxes, True, validate=validate
            )
        elif kind == "retain":
            dst = cell
    return dst, face, kind


def _update_wall_contacts(
    blocked,
    record,
    dst,
    relative,
    position,
    boxes,
    policies,
    origin,
    now,
):
    """Keep a sliding contact where the destination continues its wall."""
    for axis in range(3):
        key = (record.id, axis)
        sign = blocked.get(key)
        if sign is None:
            continue
        side = int(sign > 0)
        same_wall = boxes[record.cell][side, axis] == boxes[dst][side, axis]
        # Let the next slide calculation test the exact position against
        # the new patches. A rounded record can already appear on a rim.
        if (
            same_wall
            and sign * relative[axis] > 0
            and policies.get((dst, axis, sign), "retain") == "retain"
        ):
            continue
        del blocked[key]
        # Motion along this axis resumes at release. Preserve the original
        # flight of every component that continued through the contact.
        if origin is not None:
            epoch, initial = origin
            epoch[axis] = now
            initial[axis] = position[axis]


def _transfer_position(x, axis, velocity, origin, instant, source, target=None):
    """Locate the transverse coordinates at the particle's own transfer."""
    epoch, initial = origin
    point = list(x)
    for a in range(3):
        if a != axis:
            coordinate = Fraction(initial[a]) + Fraction(velocity[a]) * (
                instant - Fraction(epoch[a])
            )
            # At a grouped corner the trajectory can reach a transverse
            # wall before this axis is processed. Use that wall for both
            # patch selection and the start in a possibly wider neighbor.
            coordinate = min(source[1, a], max(source[0, a], coordinate))
            # Preserve the patch already chosen by an untracked batch.
            if target is None or target[0, a] <= coordinate <= target[1, a]:
                point[a] = coordinate
    return point


def _impact_position(x, axis, velocity, origin, instant, source, tracked):
    """Locate a tracked ordinary impact for routing and its event record."""
    # A slide supplies its own point when the face rule consumes the plan.
    if not tracked or not velocity[axis]:
        return x
    # Keep exact transverse coordinates through patch selection. Only
    # the public record and the device position need float64 coordinates.
    return np.array(
        _transfer_position(x, axis, velocity, origin, instant, source),
        dtype=object,
    )


def _record_impact(pending_impacts, routes, event, instant):
    """Resolve the committed face and track the latest flight contact."""
    key = event.particle
    # A wrap can expose a wall where a transfer was pending. A contact
    # on another axis leaves the route in place until this face commits.
    if routes and key in routes and routes[key].first_axis == event.axis:
        del routes[key]
    if pending_impacts is None:
        return
    previous = pending_impacts.pop(key, None)
    if event.destination is None:
        return
    # Axis order can process the later corner contact first. A transfer
    # (including a periodic wrap) starts a new flight at its own instant.
    if event.kind == "retain" and previous is not None:
        instant = max(previous, instant)
    pending_impacts[key] = instant


def _cross_faces(
    cluster,
    hits,
    keys,
    live,
    v,
    positions,
    boxes,
    policies,
    blocked,
    occupancy,
    mesh,
    now,
    limits,
    events,
    velocity,
    speed,
    openings=None,
    origins=None,
    deferred=None,
    pending_impacts=None,
    extended=False,
    near_limit=False,
    wide_starts=(),
    routes=None,
    finish=np.inf,
):
    # Process one axis at a time. Re-locate corner hits in the new cell.
    batch = now
    now = _event_time(batch, finish)
    axis = min(a for _, a in hits)
    pending = []
    origins = _flight_origins(positions, now) if origins is None else origins
    next_occupancy = occupancy.copy()
    deferred = {} if deferred is None else deferred
    work = [(i, a) for i, a in hits if a == axis]
    while work:
        i, a = work.pop()
        k = keys[i]
        p = live[k]
        sign = blocked.pop((k, a), 1 if v[i, a] > 0 else -1)
        # Only this particle's own event invalidates its planned slide.
        opening = openings.pop(k, None) if openings is not None else None
        x = positions[k]
        x[a] = boxes[p.cell][int(sign > 0), a]
        # Keep each hit's own time even before a slide becomes active.
        instant = (
            _face_time(origins[k], a, x[a], v[i, a]) if v[i, a] else opening[0]
        )
        # A representable batch clock can hide a later crossing. Check
        # each actual hit, including departures added to release a slot.
        _check_event_time(instant, extended)
        # A rounded transverse displacement can select the wrong patch
        # before the final checkpoint has a chance to correct it.
        tracked = (
            pending_impacts is not None
            or extended
            or near_limit
            or k in wide_starts
        )
        impact = _impact_position(
            x, a, v[i], origins[k], instant, boxes[p.cell], tracked
        )
        dst, face, kind = _face_rule(
            cluster, p.cell, a, sign, impact, boxes, policies, opening
        )
        x[:] = impact
        if dst != p.cell:
            next_occupancy[p.cell] -= 1
            if dst is not None:
                next_occupancy[dst] += 1
                # Follow actual shared or periodic destinations. Popping
                # each list once bounds the work even for cyclic exchanges.
                work.extend((j, a) for j in deferred.pop((dst, a), ()))
        record = replace(p, position=tuple(x + mesh * now))
        pending.append((k, a, dst, face, kind, record, sign, i, instant))
    if any(n > limits[k] for k, n in next_occupancy.items()):
        raise ValueError("destination capacity exhausted before crossing")
    occupancy = next_occupancy
    for k, a, dst, face, kind, record, sign, i, instant in sorted(pending):
        event = Crossing(now, k, record.cell, dst, a, kind, record)
        events.append(event)
        _record_impact(pending_impacts, routes, event, instant)
        if dst is None:
            del live[k]
        else:
            live[k] = replace(record, cell=dst)
            if kind == "periodic":
                positions[k][a] = face
            # Retention suppresses only the normal speed. The other axes
            # continue from their original coordinates in the same cell.
            if kind == "retain":
                blocked[k, a] = sign
                epoch, initial = origins[k]
                # Ordinary grouping can admit a retain whose unrounded
                # impact lies beyond the step. The committed wall must
                # be active for openings between this batch and finish.
                epoch[a] = (
                    batch
                    if not extended and _float64_instant(instant) > finish
                    else instant
                )
                initial[a] = positions[k][a]
            else:
                point = _transfer_position(
                    positions[k],
                    a,
                    v[i],
                    origins[k],
                    instant,
                    boxes[record.cell],
                    boxes[dst],
                )
                origins[k] = [instant] * 3, point
            relative = _relative_velocity(velocity[dst], mesh, speed[k])
            if sign * relative[a] < 0:
                raise ValueError(
                    "discontinuous air velocities reverse at shared face"
                )
            _update_wall_contacts(
                blocked,
                record,
                dst,
                relative,
                positions[k],
                boxes,
                policies,
                origins.get(k),
                instant,
            )
    return occupancy


def _boundary_rules(boxes, mesh, boundaries):
    policies = dict(boundaries or {})
    for (k, a, sign), mode in policies.items():
        if (
            k not in boxes
            or a not in range(3)
            or sign not in (-1, 1)
            or mode not in ("retain", "periodic", "open", "deposit")
        ):
            raise ValueError("invalid face boundary")
    config = json.dumps(
        [
            sorted((k, b.tolist()) for k, b in boxes.items()),
            mesh.tolist(),
            sorted((list(k), v) for k, v in policies.items()),
        ]
    )
    digest = hashlib.sha256(config.encode()).hexdigest()
    return policies, digest


def _relative_velocity(air, mesh, settling):
    return air - mesh - [0, 0, settling]


def _retained_contacts(retained, live, velocity, mesh, speed):
    blocked = {}
    for k, a, sign in retained:
        rel = _relative_velocity(velocity[live[k].cell], mesh, speed[k])[a]
        if sign * rel > 0:
            blocked[k, a] = sign
    return blocked


_SETTLING = get_particle_settling_velocity_via_system_state
_SETTLING_HELPERS = {
    name: vars(settling_velocity).get(name)
    for name in (
        "_unobserved_viscosity",
        "_unobserved_path",
        "get_knudsen_number",
        "get_cunningham_slip_correction",
        "get_particle_settling_velocity",
        "_stokes_method",
        "_shape_factor",
        "_bin_factor",
        "_scale_stokes",
    )
}
_INITIAL_MOTION = _initial_motion
_RELATIVE_VELOCITY = _relative_velocity


def _native_motion():
    """Check direct and delegated Stokes dispatch before and after use."""
    from particula._citation_guard import seen_marks

    return (
        seen_marks() is not None
        and _initial_motion is _INITIAL_MOTION
        and _relative_velocity is _RELATIVE_VELOCITY
        and get_particle_settling_velocity_via_system_state is _SETTLING
        and all(
            vars(settling_velocity).get(key) is original
            for key, original in _SETTLING_HELPERS.items()
        )
    )


def _record_motion(speed, start, finish):
    """Only credit terminal slip once the entire migration succeeds."""
    if (
        not _native_motion()
        or not speed
        or not np.isfinite(finish)
        or finish <= start
        or not all(0 < value < float("inf") for value in speed.values())
    ):
        return
    from particula.dynamics._parcel_citations import record
    from particula.gas.properties.dynamic_viscosity import (
        _DEFAULT_USES as VISCOSITY,
    )
    from particula.gas.properties.mean_free_path import _DEFAULT_USES as PATH

    record(
        "parcel.motion",
        "particle.transport.knudsen.numpy",
        "particle.transport.slip.numpy",
        *VISCOSITY,
        *PATH,
    )


def _check_event_time(instant, extended):
    """Validate the ledger range without rounding an impact or origin."""
    if abs(instant) > np.finfo(float).max and (
        extended or not math.isfinite(_float64_instant(instant))
    ):
        raise ValueError("event time exceeds float64 range")


def _event_time(instant, finish):
    """Round an admitted instant to a float64 timestamp inside the call."""
    _check_event_time(instant, isinstance(finish, np.longdouble))
    recorded = float(instant)
    if recorded > finish:
        return float(np.nextafter(recorded, -np.inf))
    return recorded


def advance_motion(
    cluster,
    state,
    *,
    duration,
    air_velocity,
    capacity,
    device="cpu",
    mesh_velocity=(0.0, 0.0, 0.0),
    boundaries=None,
    temperature=288.15,
    pressure=101325.0,
    gradient=False,
):
    """Move particles in a uniformly translating mesh with steady wind per cell.

    In free flight a particle immediately takes the local air velocity plus
    a downward Stokes–Cunningham terminal slip under standard Earth gravity.
    Motion relative to the cells also subtracts the mesh velocity. The model
    omits particle inertia and acceleration due to electric forces.

    The Reynolds number check tests for creeping flow. For release from rest
    or a change in wind, compare the flight or flow timescale with the
    particle response time (approximately the terminal slip speed divided
    by gravitational acceleration). A shorter step cannot recover the
    initial acceleration.

    Bounds are at time zero. Checkpoints store world positions in metres.
    On restart, a retained particle recovers the exact local face coordinate
    when its stored coordinate equals the translated face in float64.
    For other axes, a stored position inside the translated bounds can
    round outside the local cell on subtraction. The solver clips that
    coordinate to the face. A flight rounded onto a wall may therefore
    register contact at restart.

    Within a call, ordinary flight durations accumulate without rounding
    the absolute time at each crossing. Unrelated departures do not reset
    a flight. Ordinary arrivals and reported positions use the total
    travel since the particle's own last batch. Ordinary displacement
    uses the selected device even when flights started at different
    times. If every candidate waits, the solver still advances each
    survivor to the checkpoint from its own flight start.
    On paths through shared faces to a periodic boundary, the host
    checks travel from the individual flight origin up to the endpoint
    or the next competing face of the same particle on any axis.
    Ordinary grouping can reconcile a gap within 16 float64 spacings
    of the flight duration (minimum scale 1 s), provided the allowance
    is shorter than the flight. A position rounded onto a face can also
    participate in an ordinary slot exchange. Shared patches take
    precedence over periodic fallback on the same face. For a wrap
    back into the same cell, coordinate rounding alone cannot supply
    missing travel. Within a call, the receiving wind starts at the
    particle's own impact time even when a batch groups the transfer
    early or motion normal to the seam stops. The same origin determines
    later contacts and the position at the checkpoint. On a periodic path,
    transverse contacts still need enough travel when the next seam
    lies beyond the endpoint, including on restart. In that case an
    ordinary batch can start up to one local window late and include
    a transverse contact up to one further window later. A retain
    preserves the decision for unchanged motion at the endpoint. A
    later grouped contact cannot open another window. A peer exiting
    on the same axis as an earlier wall leaves this particle's later
    contacts undecided. Only later axes of a continuing flight can
    set the next grouping window.
    When choosing a patch, all coordinates use the first contact
    of this particle or the checkpoint, whichever comes first.
    On restart, the shared transfers and current relative wind identify
    receiving flights through successive turns and retaining contacts.
    Upstream entries follow directed shared faces toward a periodic
    path, including turns indicated by active flights and saved transfers.
    The same travel check applies to entries into a periodic receiving
    cell across a gap, including entries opposite the wrap direction.
    A new turn can add an approach even when this flight already
    follows a periodic path or started at a receiving face.
    Restart uses the published position and time.
    If a coordinate rounded onto a face, the remaining distance and
    exact impact time cannot in general be recovered from the checkpoint.
    A slide elsewhere preserves the local time allowance for an
    ordinary periodic exchange. Slide tracking checks the unrounded
    flight time even when both the position and the absolute clock
    round onto the endpoint.
    In the largest float64 exponent range, endpoint admission still
    uses rounded times as described below.
    Fused multiply-add can round differently across devices at
    a shared patch rim.

    A face distance or displacement can exceed float64 range even when
    the arrival time and final position are finite. The host bounds any
    overshoot on candidate face axes before rounding a recovered coordinate,
    including when a slide is active. A grouped hit still inside the
    cell keeps its interior coordinate.

    The endpoint uses float64 unless the duration is a NumPy longdouble
    or the starting longdouble time cannot be represented in float64.
    Those extended checkpoints are for in-memory use. An ordinary step
    from an exactly representable start returns to the float64 clock.
    If a local restart coordinate needs more precision, the host uses
    its full value for that particle's arrival times and patch selection.
    On a float64 clock a wider starting coordinate requires the
    corrected arrival to round to or before the endpoint. The periodic
    travel check above also applies before absolute clock rounding.
    If a departure misses either cutoff, entries into that cell in the
    same batch wait when their impact times from the flight origins
    also round past the endpoint. These entries keep their source
    slots occupied until they leave. After each committed axis the
    solver rechecks dependent entries against the remaining occupants.
    Deferring a transfer can expose an earlier contact on another
    axis. That contact stays first while its destination waits for
    a prior release. A resident can leave on a different axis during
    the step even when its velocity toward the seam is zero. Contacts
    grouped only beyond the cutoff keep ordinary axis order, as do
    eligible exchanges on an unchanged receiving patch.
    A narrower window does not release a slot, even if an entry first
    targets that cell after the window shrinks. If already deferred
    transfers form a cycle, each waits until a route changes or a
    participant leaves.
    Retention and periodic wraps into the same cell keep the slot
    occupied even when they come first in axis order and rounding
    delays the next face estimate. The new flight can still reach
    a different receiving patch. After relaunch the solver projects
    the pending face from the unrounded flight origin. If the transfer
    remains blocked, rounding the device position onto a wall or a
    different patch cannot replace it with an earlier contact.
    A wrap back into the same cell does not count as a departure.
    If the ordinary batch accepts a retain whose impact would round
    past the endpoint, the slide starts at the accepted batch time
    so it can reach openings before the checkpoint.
    At a corner, later axes that miss the endpoint wait with the
    deferred transfer. The remaining flights set the batch time and
    displacement using the ordinary window.
    A nonfinite endpoint raises ValueError before motion begins.
    Recorded event times and individual displacements remain subject to
    float64 rounding.
    At a wider endpoint or in the largest float64 exponent range,
    flights and slides use their own starting positions to decide when
    and where a crossing occurs. Admitted ordinary arrivals share a
    window of 16 float64 spacings from the first unrounded arrival.
    The first arrival and endpoint set the scale (minimum 1 s), even
    when an unrelated slide is active.
    Event times round to the nearest float64 second inside the interval.
    If either endpoint lies in the largest float64 exponent range,
    the host uses flight origins for both timing and routing and
    reconstructs survivors at the checkpoint. In this range a float64
    arrival can join a batch only if its rounded time is at or before
    the endpoint. Its unrounded time still determines slide order,
    routing and the start of its next flight. An extended step that
    reaches a crossing beyond the float64 limit raises ValueError before
    publishing the batch.

    Boundary keys are (cell, axis, sign), with
    axis 0/1/2 and sign −1/+1. Modes are retain, periodic, open and deposit.
    Coincident arrivals are resolved by axis then stable ID. An entry
    that depends on a periodic departure waits for the resident's earlier
    contact and a new check of that departure. On a periodic path,
    upstream entrants keep their slots until they transfer. A later
    departure cannot free a slot for an earlier entry outside the
    simultaneous exchange window. Transfers committed together on
    one axis can exchange slots. Within that batch, ordinary float64
    exchanges allow 16 spacings of each flight duration (minimum scale
    1 s) from the first connected change, including an entry into a
    free slot. The allowance must be shorter than the flight. Restart
    starts a new flight and can narrow the window even at an exact cut.
    A wider starting coordinate requires exact ordering in its connected
    exchange. Independent exchanges keep their own windows, including
    during slide tracking. Wider and largest-exponent clocks use exact
    slot ordering, even for two late arrivals grouped at the cut.
    Two ordinary transfers admitted by position rounding still need
    to satisfy the exchange window. If they fall outside it, the earlier
    entry needs a free slot. A full destination raises ValueError.
    Deferral for a missed cutoff applies only when the resident's
    departure was excluded. Capacity is per destination cell. A
    rejected call leaves its input checkpoint intact.
    CPU or native CUDA computes outer face arrivals and displacements. The
    host checks for openings along retaining walls, reserves slots and
    records events at each crossing boundary.
    """
    if gradient:
        raise ValueError("gradients require smooth physics without migration")
    if (
        not cluster.bounds
        or not np.isfinite([state.time, duration, temperature, pressure]).all()
        or duration <= 0
        or min(temperature, pressure) <= 0
    ):
        raise ValueError(
            "require geometry, positive duration, pressure and temperature"
        )
    now = (
        state.time
        if isinstance(state.time, np.longdouble)
        and state.time != float(state.time)
        else float(state.time)
    )
    # NumPy can otherwise narrow the absolute clock to the duration's
    # dtype. item() keeps extended precision when a Python float cannot.
    if isinstance(duration, (np.floating, np.ndarray)):
        duration = duration.item()
    with np.errstate(over="ignore"):
        finish = now + duration
    if not np.isfinite(finish):
        raise ValueError("require a finite motion endpoint")
    mesh = _vector(mesh_velocity)
    boxes = {k: np.asarray(v) for k, v in cluster.bounds.items()}
    policies, digest = _boundary_rules(boxes, mesh, boundaries)
    if state.geometry and state.geometry != digest:
        raise ValueError("restart geometry or face rules have changed")
    native = _native_motion()
    velocity, limits, live, occupancy, positions, speed = _initial_motion(
        state, boxes, air_velocity, mesh, capacity, temperature, pressure
    )
    events = list(state.events)
    opts = dict(dtype=wp.float64, device=device)
    blocked = _retained_contacts(state.retained, live, velocity, mesh, speed)
    patches = _wall_patches(cluster, boxes)
    periodic = _periodic_paths(cluster, policies, boxes, patches)
    approaches = _extend_periodic_paths(
        periodic, live, velocity, mesh, speed, events
    )
    travel = (
        _restart_travel(events, live, periodic, velocity, mesh, speed, blocked)
        if periodic
        else {}
    )
    openings = {}
    # Keep only the current start per axis. Changing crossing axes can
    # increase the bit length of the ratios with each transfer. They
    # stay private to this call and never enter the float64 checkpoint.
    now = Fraction(*now.as_integer_ratio())
    origins = _flight_origins(positions, now)
    # Use the same flight origins for timing and routing throughout an
    # interval that crosses into or out of the largest float64 exponent.
    wide = isinstance(finish, np.longdouble)
    near_limit = (
        not wide and max(abs(now), abs(finish)) > np.finfo(float).max / 2
    )
    # A wider coordinate needs an accurate origin, but it must not
    # activate slide timing for the rest of the ordinary batch.
    wide_starts = _wide_starts(positions) if not (wide or near_limit) else set()
    pending_impacts = None
    # Flight origin and any earlier axis exposed by a slot dependency.
    timed_slots = {}
    flights = {}
    # Remember the pending routes and their blocking residents.
    routes: dict[str, _DeferredEntry] = {}
    held = routes, {}
    # Accepted right-endpoint crossings update cell membership before restart.
    while live:
        keys = sorted(live)
        v = np.stack(
            [
                _relative_velocity(velocity[live[k].cell], mesh, speed[k])
                for k in keys
            ]
        )
        contacts = _plan_slides(
            keys,
            live,
            v,
            blocked,
            patches,
            openings,
            finish,
            origins,
        )
        deferred = {}
        if contacts and pending_impacts is None:
            # Earlier batches may already have transferred particles.
            # Align displacement with the same origins used for arrival
            # comparisons when switching to tracked motion.
            # None marks an earlier flight to align without replaying a hit.
            pending_impacts = dict.fromkeys(keys)
        window = _EndpointWindow()
        now, hits = _advance_to_face(
            keys,
            live,
            positions,
            boxes,
            v,
            now,
            finish,
            opts,
            device,
            contacts,
            origins,
            deferred,
            pending_impacts,
            near_limit=near_limit,
            flights=flights,
            wide_starts=wide_starts,
            cluster=cluster,
            policies=policies,
            held=held,
            periodic=periodic,
            projection=(velocity, mesh, speed, patches, blocked),
            travel=travel,
            timed_slots=timed_slots,
            window=window,
        )
        if not hits:
            break
        previous = len(events)
        occupancy = _cross_faces(
            cluster,
            hits,
            keys,
            live,
            v,
            positions,
            boxes,
            policies,
            blocked,
            occupancy,
            mesh,
            now,
            limits,
            events,
            velocity,
            speed,
            openings,
            origins,
            deferred,
            pending_impacts,
            extended=wide,
            near_limit=near_limit,
            wide_starts=wide_starts,
            routes=routes,
            finish=finish,
        )
        committed = events[previous:]
        _keep_secondary(hits, keys, travel, origins, committed, window)
        _receiving_approaches(
            approaches,
            periodic,
            committed,
            velocity,
            speed,
            mesh,
        )
    result = MotionState(
        finish,
        tuple(
            replace(p, position=tuple(positions[k] + mesh * finish))
            for k, p in sorted(live.items())
        ),
        tuple(events),
        digest,
        tuple(
            (k, a, sign)
            for (k, a), sign in sorted(blocked.items())
            if k in live
        ),
    )
    if native:
        _record_motion(speed, state.time, finish)
    return result
