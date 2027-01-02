# particula.dynamics.coagulation.particle_resolved_step.sequential

*module*

Direct stochastic simulation of equal-count resolved collisions.

Gillespie (1977), doi:10.1021/j100540a008, direct method. Each unordered
pair has propensity K w/V per second. Rebuild every propensity after each
merge, including the new product. Gas properties stay fixed over the call.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step.sequential._DEFAULT_CONFIG

*attribute* · *module attribute*

```python
_DEFAULT_CONFIG = SequentialResolvedConfig()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L68-L68)

## particula.dynamics.coagulation.particle_resolved_step.sequential.ResolvedEvents

*class* · *dataclass*

```python
class ResolvedEvents
```

Host event log. Only the first counts[b] entries per box are valid.

**Attributes**

- `counts` (`NDArray[np.int32]`) — Merges per box.
- `times` (`NDArray[np.float64]`) — Seconds from step start, indexed by box and event.
- `pairs` (`NDArray[np.int32]`) — Donor and survivor slot indices, indexed by box and event.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L53-L65)

### particula.dynamics.coagulation.particle_resolved_step.sequential.ResolvedEvents.counts

*attribute* · *instance attribute*

```python
counts: NDArray[np.int32]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L63-L63)

### particula.dynamics.coagulation.particle_resolved_step.sequential.ResolvedEvents.pairs

*attribute* · *instance attribute*

```python
pairs: NDArray[np.int32]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L65-L65)

### particula.dynamics.coagulation.particle_resolved_step.sequential.ResolvedEvents.times

*attribute* · *instance attribute*

```python
times: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L64-L64)

### particula.dynamics.coagulation.particle_resolved_step.sequential.ResolvedEvents.__init__

*method*

```python
def __init__(counts: NDArray[np.int32], times: NDArray[np.float64], pairs: NDArray[np.int32]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step.sequential.SequentialResolvedConfig

*class* · *dataclass*

```python
class SequentialResolvedConfig
```

Physical law and per-box work limits for a direct resolved step.

**Attributes**

- `constant_kernel` (`float | None`) — Constant K (m³/s), or None for unit-efficiency differential settling (Seinfeld and Pandis 2016, Eq. 13A.4).
- `temperature` (`float`) — Fixed air temperature (K) shared by all boxes.
- `pressure` (`float`) — Fixed air pressure (Pa).
- `max_slots` (`int`) — Capacity limit including inactive slots.
- `max_events` (`int`) — Maximum accepted merges. A further event inside the interval rejects the entire call, without truncating the law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L32-L50)

### particula.dynamics.coagulation.particle_resolved_step.sequential.SequentialResolvedConfig.constant_kernel

*attribute* · *class attribute* · *instance attribute*

```python
constant_kernel: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L46-L46)

### particula.dynamics.coagulation.particle_resolved_step.sequential.SequentialResolvedConfig.max_events

*attribute* · *class attribute* · *instance attribute*

```python
max_events: int = 127
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L50-L50)

### particula.dynamics.coagulation.particle_resolved_step.sequential.SequentialResolvedConfig.max_slots

*attribute* · *class attribute* · *instance attribute*

```python
max_slots: int = 128
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L49-L49)

### particula.dynamics.coagulation.particle_resolved_step.sequential.SequentialResolvedConfig.pressure

*attribute* · *class attribute* · *instance attribute*

```python
pressure: float = 101325.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L48-L48)

### particula.dynamics.coagulation.particle_resolved_step.sequential.SequentialResolvedConfig.temperature

*attribute* · *class attribute* · *instance attribute*

```python
temperature: float = 298.15
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L47-L47)

### particula.dynamics.coagulation.particle_resolved_step.sequential.SequentialResolvedConfig.__init__

*method*

```python
def __init__(constant_kernel: float | None = None, temperature: float = 298.15, pressure: float = 101325.0, max_slots: int = 128, max_events: int = 127) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step.sequential._advance_box

*function*

```python
def _advance_box(p, b, dt, constant, viscosity, path, draws, log)
```

Sample the next event from a fresh upper triangle after every jump.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L172-L206)

## particula.dynamics.coagulation.particle_resolved_step.sequential._check

*function*

```python
def _check(particles)
```

Check the raw representation and the physical quantities it implies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L121-L139)

## particula.dynamics.coagulation.particle_resolved_step.sequential._prepare

*function*

```python
def _prepare(shape, time_step, rng, config)
```

Stage a fixed draw schedule so a rejected call never spends RNG.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L71-L118)

## particula.dynamics.coagulation.particle_resolved_step.sequential._propensities

*function*

```python
def _propensities(p, b, live, i, j, constant, viscosity, path)
```

Return live unordered pair rates (s⁻¹) for the current box state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L142-L169)

## particula.dynamics.coagulation.particle_resolved_step.sequential.sequential_resolved_step

*function*

```python
def sequential_resolved_step(particles: ParticleData, time_step: float, *, rng: np.random.Generator, config: SequentialResolvedConfig = _DEFAULT_CONFIG) -> ResolvedEvents
```

Advance resolved particles in place, allowing products to compete again.

**Parameters**

- `particles` (`ParticleData`) — Native resolved data with equal active counts per box. Include liquid water as a mass species.
- `time_step` (`float`) — Nonnegative duration in seconds.
- `rng` (`np.random.Generator`) — Caller-owned generator advanced on successful positive steps with capacity for at least two slots.
- `config` (`SequentialResolvedConfig`) (default: `_DEFAULT_CONFIG`) — Kernel, gas conditions and work limits.

**Returns**

- (`ResolvedEvents`) — Chronological host event log per box.

**Raises**

- `ValueError` — Invalid state, controls or exhausted work budget.
- `FloatingPointError` — Unrepresentable arithmetic. Validation and
simulation failures leave particles and RNG unchanged.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/sequential.py#L209-L264)
