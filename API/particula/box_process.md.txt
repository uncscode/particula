# particula.box_process

*module*

Public, staged single-box Python process extensions.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L1-L1)

## particula.box_process._WRITABLE

*attribute* · *module attribute*

```python
_WRITABLE = frozenset({'particles.masses', 'particles.population', 'particles.charge', 'particles.volume', 'gas.concentration', 'environment.temperature', 'environment.pressure'})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L17-L27)

## particula.box_process.BoxContext

*class* · *dataclass*

```python
class BoxContext
```

Logical box, staged RNG and exact scheduler endpoint in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L41-L47)

### particula.box_process.BoxContext.box_id

*attribute* · *instance attribute*

```python
box_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L45-L45)

### particula.box_process.BoxContext.end_time

*attribute* · *class attribute* · *instance attribute*

```python
end_time: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L47-L47)

### particula.box_process.BoxContext.rng

*attribute* · *class attribute* · *instance attribute*

```python
rng: np.random.Generator | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L46-L46)

### particula.box_process.BoxContext.__init__

*method*

```python
def __init__(box_id: str, rng: np.random.Generator | None = None, end_time: float | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L0-L0)

## particula.box_process.BoxProcess

*class*

```python
class BoxProcess(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Implement validate and advance to compose a custom Python process.

Advances receive ordinary native containers with a leading box axis.
Only declared writes are published after the complete batch succeeds.
External side effects and hidden callback state cannot be rolled back.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L50-L215)

### particula.box_process.BoxProcess.extension_id

*attribute* · *instance attribute*

```python
extension_id = extension_id or name
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L105-L105)

### particula.box_process.BoxProcess.name

*attribute* · *instance attribute*

```python
name = name
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L100-L100)

### particula.box_process.BoxProcess.parameters

*attribute* · *instance attribute*

```python
parameters = parameters
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L110-L110)

### particula.box_process.BoxProcess.reads

*attribute* · *instance attribute*

```python
reads = tuple(reads)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L101-L101)

### particula.box_process.BoxProcess.representations

*attribute* · *instance attribute*

```python
representations = tuple(representations)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L104-L104)

### particula.box_process.BoxProcess.stochastic

*attribute* · *instance attribute*

```python
stochastic = stochastic
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L103-L103)

### particula.box_process.BoxProcess.version

*attribute* · *instance attribute*

```python
version = version
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L111-L111)

### particula.box_process.BoxProcess.writes

*attribute* · *instance attribute*

```python
writes = tuple(writes)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L102-L102)

### particula.box_process.BoxProcess._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.box_process.BoxProcess.__init__

*method*

```python
def __init__(name, reads=(), writes=(), stochastic=False, representations=('discrete', 'continuous_pdf', 'particle_resolved'), extension_id=None, version='1', parameters=())
```

Declare instance identity, field access and scientific support.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L58-L111)

### particula.box_process.BoxProcess._box_substep_observations

*method*

```python
def _box_substep_observations(validating=False)
```

Mask provisional callback results unless a native owner opts in.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L120-L126)

### particula.box_process.BoxProcess.advance

*method*

```python
def advance(aerosol, *, time, time_step, context)
```

Modify declared arrays in one box over the supplied interval [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L116-L118)

### particula.box_process.BoxProcess.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0, _end_time=None)
```

Publish a successful process substep atomically across boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L128-L215)

### particula.box_process.BoxProcess.validate

*method*

```python
def validate(aerosol)
```

Check process requirements without modifying the supplied state.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L113-L114)

### particula.box_process.BoxProcess.__or__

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

### particula.box_process.BoxProcess._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.box_process.BoxProcess._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.box_process.BoxProcess._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.box_process.BoxProcess._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.box_process.BoxProcess._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.box_process.BoxProcess._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.box_process.BoxProcess._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.box_process.BoxProcess._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.box_process.BoxProcess._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.box_process.BoxProcess.prepare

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

### particula.box_process.BoxProcess.rate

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

### particula.box_process.BoxProcess.resume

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

## particula.box_process.FunctionProcess

*class*

```python
class FunctionProcess(BoxProcess)
```

Bases: `particula.box_process.BoxProcess`

Adapt a Python function to the public box-process contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L273-L295)

### particula.box_process.FunctionProcess.function

*attribute* · *instance attribute*

```python
function = function
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L283-L283)

### particula.box_process.FunctionProcess.validator

*attribute* · *instance attribute*

```python
validator = validate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L284-L284)

### particula.box_process.FunctionProcess.extension_id

*attribute* · *instance attribute*

```python
extension_id = extension_id or name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L105-L105)

### particula.box_process.FunctionProcess.name

*attribute* · *instance attribute*

```python
name = name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L100-L100)

### particula.box_process.FunctionProcess.parameters

*attribute* · *instance attribute*

```python
parameters = parameters
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L110-L110)

### particula.box_process.FunctionProcess.reads

*attribute* · *instance attribute*

```python
reads = tuple(reads)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L101-L101)

### particula.box_process.FunctionProcess.representations

*attribute* · *instance attribute*

```python
representations = tuple(representations)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L104-L104)

### particula.box_process.FunctionProcess.stochastic

*attribute* · *instance attribute*

```python
stochastic = stochastic
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L103-L103)

### particula.box_process.FunctionProcess.version

*attribute* · *instance attribute*

```python
version = version
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L111-L111)

### particula.box_process.FunctionProcess.writes

*attribute* · *instance attribute*

```python
writes = tuple(writes)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L102-L102)

### particula.box_process.FunctionProcess._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.box_process.FunctionProcess.__init__

*method*

```python
def __init__(function, *, validate=None, **kwargs)
```

Retain advancement and optional validation callables.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L276-L284)

### particula.box_process.FunctionProcess.advance

*method*

```python
def advance(aerosol, *, time, time_step, context)
```

Delegate one box update without hiding callback exceptions.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L291-L295)

### particula.box_process.FunctionProcess.validate

*method*

```python
def validate(aerosol)
```

Invoke the optional requirement validator.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L286-L289)

### particula.box_process.FunctionProcess._box_substep_observations

*method*

```python
def _box_substep_observations(validating=False)
```

Inherited from: `particula.box_process.BoxProcess`

Mask provisional callback results unless a native owner opts in.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L120-L126)

### particula.box_process.FunctionProcess.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0, _end_time=None)
```

Inherited from: `particula.box_process.BoxProcess`

Publish a successful process substep atomically across boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L128-L215)

### particula.box_process.FunctionProcess.__or__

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

### particula.box_process.FunctionProcess._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.box_process.FunctionProcess._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.box_process.FunctionProcess._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.box_process.FunctionProcess._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.box_process.FunctionProcess._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.box_process.FunctionProcess._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.box_process.FunctionProcess._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.box_process.FunctionProcess._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.box_process.FunctionProcess._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.box_process.FunctionProcess.prepare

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

### particula.box_process.FunctionProcess.rate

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

### particula.box_process.FunctionProcess.resume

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

## particula.box_process._check_candidate

*function*

```python
def _check_candidate(candidate, before, retained, writes, containers)
```

Reject replacement, undeclared writes and invalid native state.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L218-L270)

## particula.box_process.validate_time

*function*

```python
def validate_time(time)
```

Validate absolute simulation time in seconds without advancing it.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L30-L38)
