# particula.execution.cpu_simulation

*module*

Native NumPy fixed-step ownership, observation and exact CPU continuation.

This owner executes native CPU runnables with CPUExecutionContext, never Warp
CPU. Each complete cycle stages state, process diagnostics and RNG together.
Restart compares signatures of explicitly supported native configurations.
It does not infer custom code identity or impose GPU capability restrictions.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L1-L1)

## particula.execution.cpu_simulation._claim_restart

*attribute* · *module attribute*

```python
_claim_restart: ContextVar[Callable | None] = ContextVar('cpu_statistical_restart', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L96-L98)

## particula.execution.cpu_simulation.CPUCheckpoint

*class* · *dataclass*

```python
class CPUCheckpoint
```

Retain native carriers and canonical CPU random continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L80-L93)

### particula.execution.cpu_simulation.CPUCheckpoint.auxiliary

*attribute* · *instance attribute*

```python
auxiliary: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L93-L93)

### particula.execution.cpu_simulation.CPUCheckpoint.box_ids

*attribute* · *instance attribute*

```python
box_ids: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L91-L91)

### particula.execution.cpu_simulation.CPUCheckpoint.completed_steps

*attribute* · *instance attribute*

```python
completed_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L89-L89)

### particula.execution.cpu_simulation.CPUCheckpoint.processes

*attribute* · *instance attribute*

```python
processes: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L86-L86)

### particula.execution.cpu_simulation.CPUCheckpoint.rng

*attribute* · *instance attribute*

```python
rng: bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L92-L92)

### particula.execution.cpu_simulation.CPUCheckpoint.root_seed

*attribute* · *instance attribute*

```python
root_seed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L90-L90)

### particula.execution.cpu_simulation.CPUCheckpoint.schema_version

*attribute* · *instance attribute*

```python
schema_version: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L84-L84)

### particula.execution.cpu_simulation.CPUCheckpoint.state

*attribute* · *instance attribute*

```python
state: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L85-L85)

### particula.execution.cpu_simulation.CPUCheckpoint.time

*attribute* · *instance attribute*

```python
time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L87-L87)

### particula.execution.cpu_simulation.CPUCheckpoint.time_step

*attribute* · *instance attribute*

```python
time_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L88-L88)

### particula.execution.cpu_simulation.CPUCheckpoint.__init__

*method*

```python
def __init__(schema_version: int, state: tuple, processes: tuple, time: float, time_step: float, completed_steps: int, root_seed: int, box_ids: tuple[str, ...], rng: bytes, auxiliary: tuple) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L0-L0)

## particula.execution.cpu_simulation.CPUSimulation

*class*

```python
class CPUSimulation
```

Own a detached CPU simulation with explicit duration and RNG identity.

Supported built-in configuration is compiled for identity only; numerical
execution always calls native CPU runnables. snapshot() is detached. Output
times may shorten cycles; exact continuation assumes the same subsequent
schedule and forcing. Native arrays/configuration supplied by the caller
may subsequently change without mutating this owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L162-L606)

### particula.execution.cpu_simulation.CPUSimulation._citations

*attribute* · *instance attribute*

```python
_citations = AcceptedEvidence() if capture_citations else None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L264-L264)

### particula.execution.cpu_simulation.CPUSimulation._context

*attribute* · *instance attribute*

```python
_context = CPUExecutionContext(root_seed, ids)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L261-L261)

### particula.execution.cpu_simulation.CPUSimulation._coupling

*attribute* · *instance attribute*

```python
_coupling = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L208-L208)

### particula.execution.cpu_simulation.CPUSimulation._plans

*attribute* · *instance attribute*

```python
_plans = tuple((cpu_process_identity(p, particles=aerosol.particles) for p in leaves))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L235-L237)

### particula.execution.cpu_simulation.CPUSimulation._processes

*attribute* · *instance attribute*

```python
_processes = deepcopy(leaves)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L251-L251)

### particula.execution.cpu_simulation.CPUSimulation._state

*attribute* · *instance attribute*

```python
_state = _cpu_batch.detached(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L252-L252)

### particula.execution.cpu_simulation.CPUSimulation._time

*attribute* · *instance attribute*

```python
_time = _cpu_batch.duration(time, 1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L242-L242)

### particula.execution.cpu_simulation.CPUSimulation.completed_steps

*attribute* · *instance attribute*

```python
completed_steps = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L263-L263)

### particula.execution.cpu_simulation.CPUSimulation.time_step

*attribute* · *instance attribute*

```python
time_step = _cpu_batch.duration(time_step, 1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L253-L253)

### particula.execution.cpu_simulation.CPUSimulation.ion_inventory

*property*

```python
ion_inventory
```

Return detached free and neutral counts, or None without pools.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L471-L477)

### particula.execution.cpu_simulation.CPUSimulation.time

*property*

```python
time
```

Return accepted absolute time [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L267-L269)

### particula.execution.cpu_simulation.CPUSimulation.__init__

*method*

```python
def __init__(aerosol, process, *, time_step, time=0.0, root_seed=0, box_ids=None, statistical_coupling=None, capture_citations=False)
```

Validate built-in processes and detach state/configuration.

**Parameters**

- `capture_citations` (default: `False`) — Track accepted cycles for offline reports.
- `aerosol` — Native CPU aerosol at the initial boundary.
- `process` — Native runnable or ordered sequence.
- `time_step` — Maximum duration per accepted cycle in seconds.
- `time` (default: `0.0`) — Initial absolute time in seconds.
- `root_seed` (default: `0`) — Root of the CPU execution context streams. Statistical particle samplers retain their own checkpointed counters.
- `box_ids` (default: `None`) — Context stream names in storage order. Statistical boxes default to the string forms of their physical IDs.
- `statistical_coupling` (default: `None`) — Optional StatisticalCoupling for a fitted population. Ion kinetics precede end-of-cycle exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L180-L264)

### particula.execution.cpu_simulation.CPUSimulation.__init_subclass__

*method*

```python
def __init_subclass__(**kwargs)
```

Recognize the receiving owner even with a custom allocator.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L172-L178)

### particula.execution.cpu_simulation.CPUSimulation._advance_native

*method*

```python
def _advance_native(candidate, context, processes, duration, stop, stage)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L352-L391)

### particula.execution.cpu_simulation.CPUSimulation._auxiliary

*method*

```python
def _auxiliary()
```

Detach last-step latent energy as a diagnostic.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L500-L514)

### particula.execution.cpu_simulation.CPUSimulation._restore_auxiliary

*method*

```python
def _restore_auxiliary(auxiliary)
```

Validate per-process diagnostic state before restore.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L516-L546)

### particula.execution.cpu_simulation.CPUSimulation._step

*method*

```python
def _step(bound)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L314-L350)

### particula.execution.cpu_simulation.CPUSimulation.checkpoint

*method*

```python
def checkpoint()
```

Detach native state and RNG bytes between accepted cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L483-L498)

### particula.execution.cpu_simulation.CPUSimulation.cite

*method*

```python
def cite(mode: str = 'configured') -> Report
```

Return a frozen bibliography for this native CPU simulation.

**Parameters**

- `mode` (`str`) (default: `'configured'`) — "configured" inspects the retained process configuration, including conditional candidates and coverage gaps. "observed" reports the accepted history collected with capture_citations.

**Returns**

- (`Report`) — A configuration-derived candidate bibliography or observed report.

**Raises**

- `RuntimeError` — Observed capture was disabled on this owner.
- `ValueError` — The requested mode is unknown.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L289-L312)

### particula.execution.cpu_simulation.CPUSimulation.resume

*method* · *classmethod*

```python
def resume(checkpoint, process, *, capture_citations=False)
```

Restore identical declared process configurations and CPU RNG.

A subclass factory must initialize and return a single owner for
the checkpoint arguments. Replaying the same constructor call
before returning a different instance is unsupported. The first
identical invocation cannot be distinguished from the intended
restart. Use the owner only after resume returns successfully.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L548-L606)

### particula.execution.cpu_simulation.CPUSimulation.snapshot

*method*

```python
def snapshot()
```

Return detached native accepted state with auxiliary fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L479-L481)

### particula.execution.cpu_simulation.CPUSimulation.step

*method*

```python
def step(bound)
```

Accept a complete CPU cycle; retain state/RNG/clock on failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L271-L287)

### particula.execution.cpu_simulation.CPUSimulation.update_statistical_forcing

*method*

```python
def update_statistical_forcing(temperature=None, pressure=None, saturation_ratio=None, concentration=None)
```

Replace statistical box forcing atomically between CPU cycles.

After an accepted cycle, omit concentration to retain the gas.
As on restart, a source checks its precursor interval at evaluation
if an earlier process can change that gas. An explicit concentration
is checked immediately, even if it matches the accepted value.

**Parameters**

- `temperature` (default: `None`) — Scalar or per-box absolute temperature in K.
- `pressure` (default: `None`) — Scalar or per-box pressure in Pa.
- `saturation_ratio` (default: `None`) — Values broadcast to (boxes, gas species).
- `concentration` (default: `None`) — Full-gas concentrations in kg/m³ in native order.

**Raises**

- `ValueError` — Missing, invalid or unsupported forcing. No fields
are published when a coupled process rejects the update.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L393-L468)

## particula.execution.cpu_simulation._bind_restart

*function*

```python
def _bind_restart(initialize)
```

Bind at the outer initializer, before it can create nested owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L101-L114)

## particula.execution.cpu_simulation._resume_statistical

*function*

```python
def _resume_statistical(state, process, options)
```

Restore exactly one owner through the normal constructor.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L117-L159)

## particula.execution.cpu_simulation.pack_native

*function*

```python
def pack_native(state)
```

Detach native carriers, auxiliary field schemas, values and budgets.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L35-L50)

## particula.execution.cpu_simulation.unpack_native

*function*

```python
def unpack_native(saved)
```

Validate and reconstruct native fields with explicit names and shapes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/cpu_simulation.py#L53-L77)
