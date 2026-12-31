# particula.dynamics.parcel_motion

*module*

Resolved Stokes settling with event-time migration in a translating mesh.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L1-L1)

## particula.dynamics.parcel_motion._INITIAL_MOTION

*attribute* · *module attribute*

```python
_INITIAL_MOTION = _initial_motion
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L419-L419)

## particula.dynamics.parcel_motion._RELATIVE_VELOCITY

*attribute* · *module attribute*

```python
_RELATIVE_VELOCITY = _relative_velocity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L420-L420)

## particula.dynamics.parcel_motion._SETTLING

*attribute* · *module attribute*

```python
_SETTLING = get_particle_settling_velocity_via_system_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L404-L404)

## particula.dynamics.parcel_motion._SETTLING_HELPERS

*attribute* · *module attribute*

```python
_SETTLING_HELPERS = {name: vars(settling_velocity).get(name) for name in ('_unobserved_viscosity', '_unobserved_path', 'get_knudsen_number', 'get_cunningham_slip_correction', 'get_particle_settling_velocity', '_stokes_method', '_shape_factor', '_bin_factor', '_scale_stokes')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L405-L418)

## particula.dynamics.parcel_motion.Crossing

*class* · *dataclass*

```python
class Crossing
```

Face event at absolute seconds with its represented inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L68-L78)

### particula.dynamics.parcel_motion.Crossing.axis

*attribute* · *instance attribute*

```python
axis: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L76-L76)

### particula.dynamics.parcel_motion.Crossing.destination

*attribute* · *instance attribute*

```python
destination: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L75-L75)

### particula.dynamics.parcel_motion.Crossing.kind

*attribute* · *instance attribute*

```python
kind: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L77-L77)

### particula.dynamics.parcel_motion.Crossing.particle

*attribute* · *instance attribute*

```python
particle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L73-L73)

### particula.dynamics.parcel_motion.Crossing.record

*attribute* · *instance attribute*

```python
record: Particle
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L78-L78)

### particula.dynamics.parcel_motion.Crossing.source

*attribute* · *instance attribute*

```python
source: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L74-L74)

### particula.dynamics.parcel_motion.Crossing.time

*attribute* · *instance attribute*

```python
time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L72-L72)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L81-L132)

### particula.dynamics.parcel_motion.MotionState.events

*attribute* · *class attribute* · *instance attribute*

```python
events: tuple[Crossing, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L87-L87)

### particula.dynamics.parcel_motion.MotionState.geometry

*attribute* · *class attribute* · *instance attribute*

```python
geometry: str = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L88-L88)

### particula.dynamics.parcel_motion.MotionState.particles

*attribute* · *instance attribute*

```python
particles: tuple[Particle, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L86-L86)

### particula.dynamics.parcel_motion.MotionState.retained

*attribute* · *class attribute* · *instance attribute*

```python
retained: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L89-L89)

### particula.dynamics.parcel_motion.MotionState.time

*attribute* · *instance attribute*

```python
time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L85-L85)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L95-L110)

### particula.dynamics.parcel_motion.MotionState.rebind_geometry

*method*

```python
def rebind_geometry(cluster, *, mesh_velocity=(0.0, 0.0, 0.0), boundaries=None)
```

Adopt explicitly updated bounds at a completed motion boundary.

Each live particle must still lie in its declared cell at this time.
Subsequent crossings use the new shared faces and boundary policies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L112-L132)

### particula.dynamics.parcel_motion.MotionState.save

*method*

```python
def save(path)
```

Write the completed checkpoint to JSON.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L91-L93)

## particula.dynamics.parcel_motion.Particle

*class* · *dataclass*

```python
class Particle
```

Stable ID, world position (m), radius (m), density (kg/m³) and inventory.

Count is represented number, masses are kg per particle, and charge is
elementary charges per particle. Cell IDs are independent of storage slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L24-L65)

### particula.dynamics.parcel_motion.Particle.cell

*attribute* · *instance attribute*

```python
cell: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L33-L33)

### particula.dynamics.parcel_motion.Particle.charge

*attribute* · *instance attribute*

```python
charge: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L39-L39)

### particula.dynamics.parcel_motion.Particle.count

*attribute* · *instance attribute*

```python
count: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L37-L37)

### particula.dynamics.parcel_motion.Particle.density

*attribute* · *instance attribute*

```python
density: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L36-L36)

### particula.dynamics.parcel_motion.Particle.id

*attribute* · *instance attribute*

```python
id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L32-L32)

### particula.dynamics.parcel_motion.Particle.masses

*attribute* · *instance attribute*

```python
masses: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L38-L38)

### particula.dynamics.parcel_motion.Particle.position

*attribute* · *instance attribute*

```python
position: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L34-L34)

### particula.dynamics.parcel_motion.Particle.radius

*attribute* · *instance attribute*

```python
radius: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L35-L35)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L41-L65)

## particula.dynamics.parcel_motion._advance_to_face

*function*

```python
def _advance_to_face(keys, live, positions, boxes, v, now, finish, opts, device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L224-L265)

## particula.dynamics.parcel_motion._boundary_rules

*function*

```python
def _boundary_rules(boxes, mesh, boundaries)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L368-L386)

## particula.dynamics.parcel_motion._cross_faces

*function*

```python
def _cross_faces(cluster, hits, keys, live, v, positions, boxes, policies, blocked, occupancy, mesh, now, limits, events, velocity, speed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L300-L365)

## particula.dynamics.parcel_motion._destination

*function*

```python
def _destination(cluster, cell, axis, sign, x, boxes, periodic=False)
```

Find an oriented face patch containing the trajectory intersection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L142-L171)

## particula.dynamics.parcel_motion._face_rule

*function*

```python
def _face_rule(cluster, cell, a, sign, x, boxes, policies)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L268-L277)

## particula.dynamics.parcel_motion._initial_motion

*function*

```python
def _initial_motion(state, boxes, air_velocity, mesh, capacity, temperature, pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L174-L221)

## particula.dynamics.parcel_motion._native_motion

*function*

```python
def _native_motion()
```

Check direct and delegated Stokes dispatch before and after use.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L423-L436)

## particula.dynamics.parcel_motion._record_motion

*function*

```python
def _record_motion(speed, start, finish)
```

Only credit terminal slip once the entire migration succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L439-L461)

## particula.dynamics.parcel_motion._relative_velocity

*function*

```python
def _relative_velocity(air, mesh, settling)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L389-L390)

## particula.dynamics.parcel_motion._retained_contacts

*function*

```python
def _retained_contacts(retained, live, velocity, mesh, speed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L393-L401)

## particula.dynamics.parcel_motion._update_wall_contacts

*function*

```python
def _update_wall_contacts(blocked, record, dst, relative, position, cluster, boxes, policies)
```

Keep a sliding contact where the destination continues its wall.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L280-L297)

## particula.dynamics.parcel_motion._vector

*function*

```python
def _vector(v)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L135-L139)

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

Bounds are at time zero. Boundary keys are (cell, axis, sign), with
axis 0/1/2 and sign −1/+1. Modes are retain, periodic, open and deposit.
Coincident arrivals are resolved by axis then stable ID. Capacity is per
destination cell. A rejected call leaves its input checkpoint intact.
CPU or native CUDA computes arrival times and displacements; the host
reserves slots and records events at each crossing boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/parcel_motion.py#L464-L575)
