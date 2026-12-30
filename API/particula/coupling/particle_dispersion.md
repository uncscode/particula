# particula.coupling.particle_dispersion

*module*

Resolved particle transport using prescribed eddy diffusivity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L1-L1)

## particula.coupling.particle_dispersion.ParticleDispersion

*class* · *dataclass*

```python
class ParticleDispersion
```

Configure seeded particle dispersion on the accepted forcing sequence.

**Parameters**

- `seed` (`int`) — Unsigned 64-bit integer selecting an independent ensemble.
- `max_step` (`float`) — Maximum particle substep in seconds. Decrease this when resolving first contact with an open or depositing boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L61-L171)

### particula.coupling.particle_dispersion.ParticleDispersion.algorithm

*attribute* · *class attribute*

```python
algorithm: str = 'prescribed-dispersion-v1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L73-L73)

### particula.coupling.particle_dispersion.ParticleDispersion.max_step

*attribute* · *instance attribute*

```python
max_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L72-L72)

### particula.coupling.particle_dispersion.ParticleDispersion.seed

*attribute* · *instance attribute*

```python
seed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L71-L71)

### particula.coupling.particle_dispersion.ParticleDispersion.__init__

*method*

```python
def __init__(seed: int, max_step: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L0-L0)

### particula.coupling.particle_dispersion.ParticleDispersion.__post_init__

*method*

```python
def __post_init__()
```

Validate the seed and duration before allocating particle arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L75-L82)

### particula.coupling.particle_dispersion.ParticleDispersion._uniform_cartesian

*method* · *staticmethod*

```python
def _uniform_cartesian(grid, frame, k, active)
```

Check both cell samples and face conductances against constant K.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L148-L171)

### particula.coupling.particle_dispersion.ParticleDispersion.coefficients

*method*

```python
def coefficients(grid, frame)
```

Return constant Cartesian K or full-interval jump fractions.

Each shared face moves an equal fraction of the same physical volume
in either direction. An absorbing exterior uses the distance from
the cell center to the face; reflecting faces transfer zero mass.

Inside `citations.collect()`, nonzero coefficients identify the
selected walk. A grid run can calculate these before any particle
launches, so this observation alone cannot establish a random draw.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L106-L146)

### particula.coupling.particle_dispersion.ParticleDispersion.configuration

*method*

```python
def configuration()
```

Return the restart contract for counter-based particle draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L84-L88)

### particula.coupling.particle_dispersion.ParticleDispersion.keys

*method*

```python
def keys(particle_ids)
```

Derive one stable key per identity, independent of storage order.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L90-L104)

## particula.coupling.particle_dispersion._coefficients

*function*

```python
def _coefficients(owner, frame, k, jumps=None)
```

Observe nonzero walk coefficients before any device transfer.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L40-L58)

## particula.coupling.particle_dispersion._eligible_walk

*function*

```python
def _eligible_walk(owner, frame)
```

Require forward time and the native rule for selecting the walk.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L28-L37)

## particula.coupling.particle_dispersion._forward_interval

*function*

```python
def _forward_interval(start, end)
```

Check the duration in the supplied arithmetic without changing it.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/particle_dispersion.py#L13-L25)
