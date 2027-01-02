# particula.execution.crossings

*module*

Observe product formation at a volume-equivalent diameter threshold.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L1-L1)

## particula.execution.crossings.CrossingInterval

*class* · *dataclass*

```python
class CrossingInterval
```

Per-box counts and rates for growth (column 0) and merger (column 1).

Counts and rates have shape (boxes, 2). Per-box and pooled rates use
m⁻³ s⁻¹. Each pooled channel uses the combined volume-time exposure.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L47-L57)

### particula.execution.crossings.CrossingInterval.counts

*attribute* · *instance attribute*

```python
counts: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L55-L55)

### particula.execution.crossings.CrossingInterval.pooled_rates

*attribute* · *instance attribute*

```python
pooled_rates: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L57-L57)

### particula.execution.crossings.CrossingInterval.rates

*attribute* · *instance attribute*

```python
rates: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L56-L56)

### particula.execution.crossings.CrossingInterval.__init__

*method*

```python
def __init__(counts: NDArray[np.int64], rates: NDArray[np.float64], pooled_rates: NDArray[np.float64]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L0-L0)

## particula.execution.crossings.CrossingObservation

*class* · *dataclass*

```python
class CrossingObservation
```

Detached cumulative counts at a completed prepared-runner boundary.

**Attributes**

- `time` (`float`) — Absolute simulation time [s].
- `box_ids` (`tuple[str, ...]`) — Stable logical identifiers in box order.
- `volumes` (`NDArray[np.float64]`) — Represented air volume in each box [m³].
- `counts` (`NDArray[np.int64]`) — Integer product counts (boxes, 2), growth then merger.
- `run_id` (`bytes`) — Opaque identity preserved by exact checkpoint continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L60-L106)

### particula.execution.crossings.CrossingObservation.box_ids

*attribute* · *instance attribute*

```python
box_ids: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L73-L73)

### particula.execution.crossings.CrossingObservation.counts

*attribute* · *instance attribute*

```python
counts: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L75-L75)

### particula.execution.crossings.CrossingObservation.run_id

*attribute* · *instance attribute*

```python
run_id: bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L76-L76)

### particula.execution.crossings.CrossingObservation.time

*attribute* · *instance attribute*

```python
time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L72-L72)

### particula.execution.crossings.CrossingObservation.volumes

*attribute* · *instance attribute*

```python
volumes: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L74-L74)

### particula.execution.crossings.CrossingObservation.__init__

*method*

```python
def __init__(time: float, box_ids: tuple[str, ...], volumes: NDArray[np.float64], counts: NDArray[np.int64], run_id: bytes) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L0-L0)

### particula.execution.crossings.CrossingObservation.interval_since

*method*

```python
def interval_since(start: CrossingObservation) -> CrossingInterval
```

Calculate interval counts and rates from two cumulative readings.

**Parameters**

- `start` (`CrossingObservation`) — Earlier observation on the same trajectory, including one retained before restarting that trajectory from a checkpoint.

**Raises**

- `ValueError` — Time does not increase, box exposures or run identity
differ, or a cumulative count decreases.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L78-L106)

## particula.execution.crossings.DiameterCrossings

*class* · *dataclass*

```python
class DiameterCrossings(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Count upward crossings by condensation and by applied binary mergers.

Compose with fixed-step prepared Warp CPU processes. Active resolved slots
must each represent one particle. Condensation must preserve or increase
each particle's material volume at every substep. Wall loss may remove a
product after it has crossed. Initial particles contribute zero events.

**Parameters**

- `target_diameter` (`float`) (default: `5e-09`) — Positive volume-equivalent spherical diameter [m]. Equality after an update counts when all parents began below it.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L12-L44)

### particula.execution.crossings.DiameterCrossings.target_diameter

*attribute* · *class attribute* · *instance attribute*

```python
target_diameter: float = 5e-09
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L26-L26)

### particula.execution.crossings.DiameterCrossings._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.execution.crossings.DiameterCrossings.__init__

*method*

```python
def __init__(target_diameter: float = 5e-09) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L0-L0)

### particula.execution.crossings.DiameterCrossings._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L28-L40)

### particula.execution.crossings.DiameterCrossings.execute

*method*

```python
def execute(*args, **kwargs)
```

Use prepared execution to observe accepted physical updates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/crossings.py#L42-L44)

### particula.execution.crossings.DiameterCrossings.__or__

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

### particula.execution.crossings.DiameterCrossings._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.execution.crossings.DiameterCrossings._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.execution.crossings.DiameterCrossings._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.execution.crossings.DiameterCrossings._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.execution.crossings.DiameterCrossings._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.execution.crossings.DiameterCrossings._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.execution.crossings.DiameterCrossings._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.execution.crossings.DiameterCrossings._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.execution.crossings.DiameterCrossings.prepare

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

### particula.execution.crossings.DiameterCrossings.rate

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

### particula.execution.crossings.DiameterCrossings.resume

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
