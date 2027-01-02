# particula.dynamics.surface_particle_exchange

*module*

Deposition and resuspension in fixed size bins (Theory §5.4.3).

With the primary source off, Equation 5.4.3.1 acts on whole-box counts
x = V N in air and y = A B on the surface. Deposition k and return r
exchange grains, while clean-air ventilation removes only airborne grains.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L1-L1)

## particula.dynamics.surface_particle_exchange.SurfaceParticleExchange

*class*

```python
class SurfaceParticleExchange(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Exchange discrete particles with a surface in a well-mixed CPU box.

Use one instance per simulation. The initial deposit has the same
per-grain material masses and charge as the corresponding airborne
bin. The first positive step fixes these properties and material
densities for subsequent calls. Only airborne counts and the process's
surface stock change. No primary source or gas dilution is applied.

**Parameters**

- `surface_area` (`float`) — Positive area in m², the same for each box.
- `initial_stock` (`ArrayLike`) — Grains per m², shape (boxes, bins) or (bins,) for one box. Each row represents a separate surface.
- `deposition_rate` (`ArrayLike`) — First-order coefficients in s⁻¹, shape (bins,). For settling at speed w use w times area divided by air volume.
- `return_rate` (`ArrayLike`) — Fractional rates of return in s⁻¹, shape (bins,).
- `ventilation_rate` (`float`) (default: `0.0`) — Clean-air removal rate in s⁻¹, shared by all boxes and bins. Zero gives closed exchange.

All inputs must be finite and nonnegative. Rate vectors are shared
across boxes. Inherited ``rate`` reports the net airborne tendency in
grains m⁻³ s⁻¹ with shape (boxes, bins). Read ``surface_stock`` after
each ``execute`` call. Each substep commits both stocks together.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L61-L188)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._area

*attribute* · *instance attribute*

```python
_area = float(area)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L102-L102)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._bins

*attribute* · *instance attribute*

```python
_bins: tuple | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L113-L113)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._deposition

*attribute* · *instance attribute*

```python
_deposition = _values('deposition_rate', deposition_rate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L108-L108)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._lift

*attribute* · *instance attribute*

```python
_lift = _values('return_rate', return_rate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L109-L109)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._stock

*attribute* · *instance attribute*

```python
_stock = np.atleast_2d(stock)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L107-L107)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._ventilation

*attribute* · *instance attribute*

```python
_ventilation = float(ventilation)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L103-L103)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange.surface_stock

*property*

```python
surface_stock: NDArray[np.float64]
```

Return a detached (boxes, bins) array in grains per m².

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L116-L118)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange.__init__

*method*

```python
def __init__(surface_area: float, initial_stock: ArrayLike, deposition_rate: ArrayLike, return_rate: ArrayLike, ventilation_rate: float = 0.0) -> None
```

Copy the initial stock and constant exchange coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L86-L113)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L139-L142)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L153-L173)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L175-L188)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._rate_box

*method*

```python
def _rate_box(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L144-L151)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L123-L137)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L120-L121)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange.__or__

*method*

```python
def __or__(other: RunnableABC) -> RunnableSequence
```

Inherited from: `particula.runnable.RunnableABC`

Chain this Runnable with another using the '|' operator.

This method enables an easy way to sequence processes, so they
can be executed in a defined order.

**Parameters**

- `other` (`RunnableABC`) — Another Runnable to append after this one.

**Returns**

- (`RunnableSequence`) — A sequence containing both processes.

**Examples**

```py title="Chaining two processes"
combined_process = process1 | process2
final_aerosol = combined_process.execute(aerosol, time_step=1.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Inherited from: `particula.runnable.RunnableABC`

Advance every box, committing atomically after each process substep.

Contexts own independent logical-box random streams. Completed substeps
remain committed if a later one fails. Custom subclasses overriding
this method retain responsibility for their own execution semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L178-L231)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, statistical_coupling=None, statistical_capacity=None, time: float = 0.0) -> PreparedOwner
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Seed for persistent random streams. In a coupled statistical cycle, collisions, binomial loss and ion events share one counter per logical box. Fresh preparation resets counters, so choose a new seed for an independent segment.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `statistical_coupling` (default: `None`) — Optional end-of-cycle ions and exchange.
- `statistical_capacity` (default: `None`) — Fixed flank slots per statistical box, including vacant slots for births, daughters and transfers.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedOwner`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedOwner`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L268-L334)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate detached box hooks and retain a leading box axis.

A bulk hook returns an ordered mapping of scalar tendencies per
second. Each key yields a detached float64 vector of shape (B,).
Other hooks retain their stacked array result.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L165-L176)

### particula.dynamics.surface_particle_exchange.SurfaceParticleExchange.resume

*method*

```python
def resume(checkpoint: PreparedCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedOwner
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`PreparedCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedOwner`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedOwner`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L336-L374)

## particula.dynamics.surface_particle_exchange._advance

*function*

```python
def _advance(air, surface, deposition, lift, ventilation, dt)
```

Apply the exact two-state exponential to each bin's pair of counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L24-L58)

## particula.dynamics.surface_particle_exchange._properties

*function*

```python
def _properties(particles)
```

Identify the fixed grain in every bin on the staged CPU state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L191-L193)

## particula.dynamics.surface_particle_exchange._values

*function*

```python
def _values(name: str, value: ArrayLike) -> NDArray[np.float64]
```

Own finite, nonnegative real inputs without discarding a mask.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/surface_particle_exchange.py#L14-L21)
