# particula.dynamics.parcel_motion

*module*

Resolved Stokes settling with event-time migration in a translating mesh.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1-L1)

## particula.dynamics.parcel_motion._INITIAL_MOTION

*attribute* · *module attribute*

```python
_INITIAL_MOTION = _initial_motion
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1595-L1595)

## particula.dynamics.parcel_motion._RELATIVE_VELOCITY

*attribute* · *module attribute*

```python
_RELATIVE_VELOCITY = _relative_velocity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1596-L1596)

## particula.dynamics.parcel_motion._SETTLING

*attribute* · *module attribute*

```python
_SETTLING = get_particle_settling_velocity_via_system_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1580-L1580)

## particula.dynamics.parcel_motion._SETTLING_HELPERS

*attribute* · *module attribute*

```python
_SETTLING_HELPERS = {name: vars(settling_velocity).get(name) for name in ('_unobserved_viscosity', '_unobserved_path', 'get_knudsen_number', 'get_cunningham_slip_correction', 'get_particle_settling_velocity', '_stokes_method', '_shape_factor', '_bin_factor', '_scale_stokes')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1581-L1594)

## particula.dynamics.parcel_motion.Crossing

*class* · *dataclass*

```python
class Crossing
```

Face event at absolute seconds with its represented inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L74-L84)

### particula.dynamics.parcel_motion.Crossing.axis

*attribute* · *instance attribute*

```python
axis: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L82-L82)

### particula.dynamics.parcel_motion.Crossing.destination

*attribute* · *instance attribute*

```python
destination: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L81-L81)

### particula.dynamics.parcel_motion.Crossing.kind

*attribute* · *instance attribute*

```python
kind: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L83-L83)

### particula.dynamics.parcel_motion.Crossing.particle

*attribute* · *instance attribute*

```python
particle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L79-L79)

### particula.dynamics.parcel_motion.Crossing.record

*attribute* · *instance attribute*

```python
record: Particle
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L84-L84)

### particula.dynamics.parcel_motion.Crossing.source

*attribute* · *instance attribute*

```python
source: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L80-L80)

### particula.dynamics.parcel_motion.Crossing.time

*attribute* · *instance attribute*

```python
time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L78-L78)

### particula.dynamics.parcel_motion.Crossing.__init__

*method*

```python
def __init__(time: float, particle: str, source: str, destination: str | None, axis: int, kind: str, record: Particle) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L0-L0)

## particula.dynamics.parcel_motion.MotionState

*class* · *dataclass*

```python
class MotionState
```

Restart boundary with world coordinates and cumulative events.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L87-L142)

### particula.dynamics.parcel_motion.MotionState.events

*attribute* · *class attribute* · *instance attribute*

```python
events: tuple[Crossing, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L93-L93)

### particula.dynamics.parcel_motion.MotionState.geometry

*attribute* · *class attribute* · *instance attribute*

```python
geometry: str = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L94-L94)

### particula.dynamics.parcel_motion.MotionState.particles

*attribute* · *instance attribute*

```python
particles: tuple[Particle, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L92-L92)

### particula.dynamics.parcel_motion.MotionState.retained

*attribute* · *class attribute* · *instance attribute*

```python
retained: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L95-L95)

### particula.dynamics.parcel_motion.MotionState.time

*attribute* · *instance attribute*

```python
time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L91-L91)

### particula.dynamics.parcel_motion.MotionState.__init__

*method*

```python
def __init__(time: float, particles: tuple[Particle, ...], events: tuple[Crossing, ...] = (), geometry: str = '', retained: tuple = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L0-L0)

### particula.dynamics.parcel_motion.MotionState.load

*method* · *classmethod*

```python
def load(path)
```

Read a checkpoint for validation at continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L105-L120)

### particula.dynamics.parcel_motion.MotionState.rebind_geometry

*method*

```python
def rebind_geometry(cluster, *, mesh_velocity=(0.0, 0.0, 0.0), boundaries=None)
```

Adopt explicitly updated bounds at a completed motion boundary.

Each live particle must still lie in its declared cell at this time.
Subsequent crossings use the new shared faces and boundary policies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L122-L142)

### particula.dynamics.parcel_motion.MotionState.save

*method*

```python
def save(path)
```

Write the completed checkpoint to JSON.

NumPy longdouble fields are supported in memory only. Saving
them raises TypeError to avoid losing precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L97-L103)

## particula.dynamics.parcel_motion.Particle

*class* · *dataclass*

```python
class Particle
```

Stable ID, world position (m), radius (m), density (kg/m³) and inventory.

Count is represented number, masses are kg per particle, and charge is
elementary charges per particle. Cell IDs are independent of storage slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L30-L71)

### particula.dynamics.parcel_motion.Particle.cell

*attribute* · *instance attribute*

```python
cell: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L39-L39)

### particula.dynamics.parcel_motion.Particle.charge

*attribute* · *instance attribute*

```python
charge: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L45-L45)

### particula.dynamics.parcel_motion.Particle.count

*attribute* · *instance attribute*

```python
count: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L43-L43)

### particula.dynamics.parcel_motion.Particle.density

*attribute* · *instance attribute*

```python
density: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L42-L42)

### particula.dynamics.parcel_motion.Particle.id

*attribute* · *instance attribute*

```python
id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L38-L38)

### particula.dynamics.parcel_motion.Particle.masses

*attribute* · *instance attribute*

```python
masses: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L44-L44)

### particula.dynamics.parcel_motion.Particle.position

*attribute* · *instance attribute*

```python
position: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L40-L40)

### particula.dynamics.parcel_motion.Particle.radius

*attribute* · *instance attribute*

```python
radius: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L41-L41)

### particula.dynamics.parcel_motion.Particle.__init__

*method*

```python
def __init__(id: str, cell: str, position: tuple, radius: float, density: float, count: float, masses: tuple, charge: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L0-L0)

### particula.dynamics.parcel_motion.Particle.__post_init__

*method*

```python
def __post_init__()
```

Validate the physical inputs and retain owned values.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L47-L71)

## particula.dynamics.parcel_motion._DeferredEntry

*class* · *dataclass*

```python
class _DeferredEntry
```

A blocked transfer and the faces waiting on that same slot.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L814-L821)

### particula.dynamics.parcel_motion._DeferredEntry.destination

*attribute* · *instance attribute*

```python
destination: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L819-L819)

### particula.dynamics.parcel_motion._DeferredEntry.first_axis

*attribute* · *instance attribute*

```python
first_axis: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L820-L820)

### particula.dynamics.parcel_motion._DeferredEntry.record

*attribute* · *instance attribute*

```python
record: Particle
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L818-L818)

### particula.dynamics.parcel_motion._DeferredEntry.waiting_axes

*attribute* · *instance attribute*

```python
waiting_axes: set[int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L821-L821)

### particula.dynamics.parcel_motion._DeferredEntry.__init__

*method*

```python
def __init__(record: Particle, destination: str, first_axis: int, waiting_axes: set[int]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L0-L0)

## particula.dynamics.parcel_motion._advance_to_face

*function*

```python
def _advance_to_face(keys, live, positions, boxes, v, now, finish, opts, device, contacts=(), origins=None, deferred=None, pending_impacts=None, near_limit=False, flights=None, wide_starts=(), cluster=None, policies=None, held=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L962-L1183)

## particula.dynamics.parcel_motion._blocked_entries

*function*

```python
def _blocked_entries(entries, waiting, live)
```

Follow occupied slots back to the entries that must wait.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L802-L811)

## particula.dynamics.parcel_motion._bound_hits

*function*

```python
def _bound_hits(outer_hits, positions, keys, bounds, v, exact_hits)
```

Bound roundoff at a face without moving a nearby interior point.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1288-L1300)

## particula.dynamics.parcel_motion._boundary_rules

*function*

```python
def _boundary_rules(boxes, mesh, boundaries)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1546-L1564)

## particula.dynamics.parcel_motion._check_event_time

*function*

```python
def _check_event_time(instant, extended)
```

Validate the ledger range without rounding an impact or origin.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1640-L1645)

## particula.dynamics.parcel_motion._cross_faces

*function*

```python
def _cross_faces(cluster, hits, keys, live, v, positions, boxes, policies, blocked, occupancy, mesh, now, limits, events, velocity, speed, openings=None, origins=None, deferred=None, pending_impacts=None, extended=False, near_limit=False, wide_starts=(), routes=None, finish=np.inf)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1413-L1543)

## particula.dynamics.parcel_motion._destination

*function*

```python
def _destination(cluster, cell, axis, sign, x, boxes, periodic=False, *, validate=True)
```

Find an oriented face patch containing the trajectory intersection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L152-L183)

## particula.dynamics.parcel_motion._endpoint_entries

*function*

```python
def _endpoint_entries(cluster, keys, live, positions, boxes, policies, v, hits, late, held)
```

Record the dependencies of late entries on corrected departures.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1186-L1259)

## particula.dynamics.parcel_motion._event_time

*function*

```python
def _event_time(instant, finish)
```

Round an admitted instant to a float64 timestamp inside the call.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1648-L1654)

## particula.dynamics.parcel_motion._excluded_departures

*function*

```python
def _excluded_departures(cluster, keys, live, boxes, policies, origins, v, excluded, residents)
```

Remember excluded faces and whether each could release its slot.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1262-L1285)

## particula.dynamics.parcel_motion._face_rule

*function*

```python
def _face_rule(cluster, cell, a, sign, x, boxes, policies, opening=None, *, validate=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1303-L1323)

## particula.dynamics.parcel_motion._face_time

*function*

```python
def _face_time(origin, axis, face, speed)
```

Time an ordinary hit from the private start of this axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L379-L383)

## particula.dynamics.parcel_motion._first_opening

*function*

```python
def _first_opening(velocity, walls, finish, origin)
```

Find the first intersection of a slide with a positive-area patch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L289-L332)

## particula.dynamics.parcel_motion._flight_batch

*function*

```python
def _flight_batch(times, origins, keys, instant, finish, endpoint, bounds, velocity, *, rounded)
```

Select an absolute-time batch from the original flight coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L394-L451)

## particula.dynamics.parcel_motion._flight_origins

*function*

```python
def _flight_origins(positions, now)
```

Keep wider checkpoint coordinates exact when resuming a flight.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L355-L367)

## particula.dynamics.parcel_motion._float64_instant

*function*

```python
def _float64_instant(instant)
```

Round for admission without changing the private flight time.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L386-L391)

## particula.dynamics.parcel_motion._impact_position

*function*

```python
def _impact_position(x, axis, velocity, origin, instant, source, tracked)
```

Locate a tracked ordinary impact for routing and its event record.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1381-L1391)

## particula.dynamics.parcel_motion._initial_motion

*function*

```python
def _initial_motion(state, boxes, air_velocity, mesh, capacity, temperature, pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L201-L256)

## particula.dynamics.parcel_motion._late_hits

*function*

```python
def _late_hits(hits, keys, origins, bounds, velocity, endpoint)
```

Check endpoint admission using the impact time from _cross_faces.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L751-L762)

## particula.dynamics.parcel_motion._local_positions

*function*

```python
def _local_positions(state, live, boxes, offset)
```

Recover mesh coordinates before checking cell ownership.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L186-L198)

## particula.dynamics.parcel_motion._merge_arrivals

*function*

```python
def _merge_arrivals(contacts, hits, next_time, keys, live, origins, bounds, v, deferred)
```

Compare competing slides and outer faces before rounding their times.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L519-L568)

## particula.dynamics.parcel_motion._mixed_steps

*function*

```python
def _mixed_steps(keys, positions, hits, flights, when, h, opts)
```

Replay completed flights on the same device as a shared launch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L765-L776)

## particula.dynamics.parcel_motion._native_motion

*function*

```python
def _native_motion()
```

Check direct and delegated Stokes dispatch before and after use.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1599-L1612)

## particula.dynamics.parcel_motion._ordinary_batch

*function*

```python
def _ordinary_batch(times, remaining, tol)
```

Return the ordinary batch and the duration that sets its window.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L686-L692)

## particula.dynamics.parcel_motion._ordinary_displacement

*function*

```python
def _ordinary_displacement(start, vel, h, opts, device, common, keys, positions, hits, flights, next_time)
```

Displace a candidate batch without committing speculative positions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L935-L959)

## particula.dynamics.parcel_motion._ordinary_positions

*function*

```python
def _ordinary_positions(moved, keys, hits, flights, velocity, when, bounds, wide_rows, checkpoint)
```

Recover wider coordinates and overflowing displacements.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L779-L799)

## particula.dynamics.parcel_motion._ordinary_starts

*function*

```python
def _ordinary_starts(keys, live, positions, flights, instant)
```

Keep each ordinary launch until the next contact of that particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L624-L641)

## particula.dynamics.parcel_motion._ordinary_step

*function*

```python
def _ordinary_step(times, keys, flights, epoch, common, instant, endpoint, arrivals)
```

Select the ordinary batch and its displacement from a shared start.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L706-L748)

## particula.dynamics.parcel_motion._origin_batch

*function*

```python
def _origin_batch(times, origins, keys, instant, endpoint, bounds, velocity, *, rounded)
```

Admit exact arrivals before grouping them at float64 resolution.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L579-L621)

## particula.dynamics.parcel_motion._patch_interval

*function*

```python
def _patch_interval(x, velocity, axis, lo, hi)
```

Intersect the time intervals inside both tangential bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L270-L286)

## particula.dynamics.parcel_motion._pending_face

*function*

```python
def _pending_face(cluster, cell, axis, velocity, origin, boxes, policies, arrival=None)
```

Locate a prospective face from the current flight, before grouping.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L854-L869)

## particula.dynamics.parcel_motion._plan_slides

*function*

```python
def _plan_slides(keys, live, v, blocked, patches, openings, finish, origins)
```

Keep each slide's hit or miss through other particles' events.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L335-L352)

## particula.dynamics.parcel_motion._record_impact

*function*

```python
def _record_impact(pending_impacts, routes, event, instant)
```

Resolve the committed face and track the latest flight contact.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1394-L1410)

## particula.dynamics.parcel_motion._record_motion

*function*

```python
def _record_motion(speed, start, finish)
```

Only credit terminal slip once the entire migration succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1615-L1637)

## particula.dynamics.parcel_motion._recover_positions

*function*

```python
def _recover_positions(moved, keys, origins, velocity, when, pending_impacts, faces, *, align_all=False, checkpoint=False)
```

Recover cancellation and account for starts offset from the batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L466-L516)

## particula.dynamics.parcel_motion._recovered_coordinate

*function*

```python
def _recovered_coordinate(start, speed, elapsed, limits)
```

Bound overshoot on a candidate hit axis before converting to float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L454-L463)

## particula.dynamics.parcel_motion._relative_velocity

*function*

```python
def _relative_velocity(air, mesh, settling)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1567-L1568)

## particula.dynamics.parcel_motion._release_routes

*function*

```python
def _release_routes(live, routes, residents)
```

Release pending transfers starting at cells that lost a blocker.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L829-L851)

## particula.dynamics.parcel_motion._remaining_flight_time

*function*

```python
def _remaining_flight_time(instant, endpoint)
```

Round elapsed seconds for Warp, allowing a wider clock span.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L571-L576)

## particula.dynamics.parcel_motion._resident_cells

*function*

```python
def _resident_cells(residents)
```

Return cells with at least one excluded departure.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L824-L826)

## particula.dynamics.parcel_motion._restore_durations

*function*

```python
def _restore_durations(times, starts, bounds, velocity)
```

Recover a finite duration when subtracting opposite faces overflows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L672-L683)

## particula.dynamics.parcel_motion._retained_contacts

*function*

```python
def _retained_contacts(retained, live, velocity, mesh, speed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1571-L1577)

## particula.dynamics.parcel_motion._subtract_travel

*function*

```python
def _subtract_travel(times, keys, flights, epoch, common)
```

Subtract elapsed travel once from each Warp flight duration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L644-L669)

## particula.dynamics.parcel_motion._transfer_position

*function*

```python
def _transfer_position(x, axis, velocity, origin, instant, source, target=None)
```

Locate the transverse coordinates at the particle's own transfer.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1362-L1378)

## particula.dynamics.parcel_motion._update_wall_contacts

*function*

```python
def _update_wall_contacts(blocked, record, dst, relative, position, boxes, policies, origin, now)
```

Keep a sliding contact where the destination continues its wall.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1326-L1359)

## particula.dynamics.parcel_motion._vector

*function*

```python
def _vector(v)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L145-L149)

## particula.dynamics.parcel_motion._wall_patches

*function*

```python
def _wall_patches(cluster, boxes)
```

Index positive-area shared patches by cell and outward normal.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L259-L267)

## particula.dynamics.parcel_motion._wide_arrivals

*function*

```python
def _wide_arrivals(rows, bounds, velocity)
```

Time flights that need more than the device's starting precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L695-L703)

## particula.dynamics.parcel_motion._wide_starts

*function*

```python
def _wide_starts(positions)
```

Identify local restart positions that lose precision on the device.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L370-L376)

## particula.dynamics.parcel_motion._withheld_axes

*function*

```python
def _withheld_axes(keys, live, held, origins, v, cluster, boxes, policies, corrected, endpoint)
```

Recheck receiving patches and keep only pending dependencies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L872-L932)

## particula.dynamics.parcel_motion.advance_motion

*function*

```python
def advance_motion(cluster, state, *, duration, air_velocity, capacity, device='cpu', mesh_velocity=(0.0, 0.0, 0.0), boundaries=None, temperature=288.15, pressure=101325.0, gradient=False)
```

Move particles in a uniformly translating mesh with steady wind per cell.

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
On a float64 clock these corrected arrivals can join a batch only
when their rounded times are at or before the endpoint.
If a departure misses this cutoff, entries into that cell in the
same batch wait when their impact times from the flight origins
also round past the endpoint. These entries keep their source
slots occupied until they leave. After each committed axis the
solver rechecks dependent entries against the remaining occupants.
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
Coincident arrivals are resolved by axis then stable ID. Capacity is per
destination cell. A rejected call leaves its input checkpoint intact.
CPU or native CUDA computes outer face arrivals and displacements. The
host checks for openings along retaining walls, reserves slots and
records events at each crossing boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1657-L1916)
