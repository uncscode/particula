# particula.runnable

*module*

Runnable process utilities for modifying Aerosol instances.

This module provides abstract and concrete classes for processes
that can modify or transform an Aerosol object over a simulation
time step.

**Classes**

- `- Runnable` — Abstract base class requiring 'rate' and 'execute' methods.
- `- RunnableSequence` — Manages a sequence of Runnable processes.

**Examples**

```py title="Chaining processes"
process1 = SomeRunnableProcess()
process2 = AnotherRunnableProcess()
chained = process1 | process2
final_aerosol = chained.execute(aerosol, time_step=1.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L1-L1)

## particula.runnable.AVAILABLE_TQDM

*attribute* · *module attribute*

```python
AVAILABLE_TQDM = True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L35-L35)

## particula.runnable.PreparedCheckpoint

*attribute* · *module attribute*

```python
PreparedCheckpoint: TypeAlias = SimulationCheckpoint | StatisticalCoagulationCheckpoint | StatisticalPipelineCheckpoint | StatisticalSourceLossCheckpoint
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L68-L73)

## particula.runnable.PreparedOwner

*attribute* · *module attribute*

```python
PreparedOwner: TypeAlias = PreparedSimulation | PreparedStatisticalCoagulation | PreparedStatisticalSourceLoss
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L63-L67)

## particula.runnable.RunnableABC

*class*

```python
class RunnableABC
```

Abstract base class for processes modifying an Aerosol instance.

The default drivers stage and execute single-box hooks across a batch.
Implement ``_rate_box``, ``_execute_box``, and ``_writer_fields`` to use
this transaction boundary. Existing subclasses overriding public methods
retain their own execution and validation responsibilities.

**Functions**

- `- rate` — Calculate and return the rate of the process.
- `- execute` — Apply the process logic to the Aerosol over a specified
time.
- `- __or__` — Chain two processes using the '|' operator.

**Examples**

```py title="Defining a Custom Process"
class CustomProcess(Runnable):
    def rate(self, aerosol):
        return 42

    def execute(self, aerosol, time_step, sub_steps=1):
        # Modify aerosol here
        return aerosol
```

> **References**
>
> - No references available yet.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L133-L397)

### particula.runnable.RunnableABC._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.runnable.RunnableABC.__or__

*method*

```python
def __or__(other: RunnableABC) -> RunnableSequence
```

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

### particula.runnable.RunnableABC._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.runnable.RunnableABC._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.runnable.RunnableABC._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.runnable.RunnableABC._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.runnable.RunnableABC._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.runnable.RunnableABC._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.runnable.RunnableABC._rate_box

*method*

```python
def _rate_box(aerosol)
```

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.runnable.RunnableABC._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.runnable.RunnableABC._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.runnable.RunnableABC.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Advance every box, committing atomically after each process substep.

Contexts own independent logical-box random streams. Completed substeps
remain committed if a later one fails. Custom subclasses overriding
this method retain responsibility for their own execution semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L178-L231)

### particula.runnable.RunnableABC.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, statistical_coupling=None, statistical_capacity=None, time: float = 0.0) -> PreparedOwner
```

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

### particula.runnable.RunnableABC.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Evaluate detached box hooks and retain a leading box axis.

A bulk hook returns an ordered mapping of scalar tendencies per
second. Each key yields a detached float64 vector of shape (B,).
Other hooks retain their stacked array result.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L165-L176)

### particula.runnable.RunnableABC.resume

*method*

```python
def resume(checkpoint: PreparedCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedOwner
```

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

## particula.runnable.RunnableSequence

*class*

```python
class RunnableSequence
```

A sequence of Runnable processes executed in order.

This class maintains a list of processes to be applied sequentially
to an Aerosol. Each process modifies the Aerosol and passes it along
to the next in the sequence.

**Attributes**

- `-` (`processes`) — A list of Runnable objects forming the sequence.

**Functions**

- `- add_process` — Add a Runnable to the sequence.
- `- execute` — Apply each Runnable in the sequence to an Aerosol.
- `- __or__` — Chain a new Runnable into this sequence.

**Examples**

```py title="Building and running a RunnableSequence"
sequence = RunnableSequence()
sequence.add_process(CustomProcess())
sequence.add_process(AnotherProcess())
final_aerosol = sequence.execute(aerosol, time_step=2.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L725-L1021)

### particula.runnable.RunnableSequence.processes

*attribute* · *instance attribute*

```python
processes: list[RunnableABC] = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L754-L754)

### particula.runnable.RunnableSequence.__init__

*method*

```python
def __init__() -> None
```

Initialize the RunnableSequence.

Sets up an empty list to hold the sequence of Runnable processes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L749-L754)

### particula.runnable.RunnableSequence.__or__

*method*

```python
def __or__(process: RunnableABC) -> RunnableSequence
```

Chain another Runnable into this sequence using the '|' operator.

**Parameters**

- `process` (`RunnableABC`) — The Runnable to add.

**Returns**

- (`RunnableSequence`) — This sequence with the new Runnable appended.

**Examples**

```py
sequence = RunnableSequence()
sequence |= CustomProcess()
# or
sequence = sequence | AnotherProcess()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L1003-L1021)

### particula.runnable.RunnableSequence._leaf_processes

*method*

```python
def _leaf_processes()
```

Yield grouped process leaves in execution order.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L770-L776)

### particula.runnable.RunnableSequence.add_process

*method*

```python
def add_process(process: RunnableABC) -> None
```

Add a Runnable to the sequence.

**Parameters**

- `process` (`RunnableABC`) — The Runnable to add.

**Examples**

```py
sequence = RunnableSequence()
sequence.add_process(CustomProcess())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L756-L768)

### particula.runnable.RunnableSequence.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Execute all processes in the sequence on the given Aerosol.

Each Runnable in the sequence modifies the Aerosol and passes
it to the next Runnable until all have been executed. A full cycle is
performed over each sub-step of the time step. In a sequence with
multiple processes, native statistical particle steps share one
clock advance per box per sub-step. A positive interval must advance
the clock before the first particle update can commit. Later steps
preserve the accepted clock unless a process resets it to a new
value. Gas-only chemistry leaves particle clocks alone. Input
validators, custom execute methods and callbacks reading the
supplied aerosol see the preceding committed clocks.
If a process fails, earlier processes retain their committed state
and elapsed time.

**Parameters**

- `aerosol` (`Aerosol`) — The Aerosol instance to be updated.
- `time_step` (`float`) — Total duration in seconds shared by all processes.
- `sub_steps` (`int`) (default: `1`) — Number of sub-steps to subdivide the time step, default 1.
- `context` (`CPUExecutionContext | None`) (default: `None`) — Optional random streams for the logical boxes.
- `time` (`float`) (default: `0.0`) — Initial scheduler time in seconds. Each statistical box retains its own elapsed time across calls.

**Returns**

- (`Aerosol`) — - Aerosol : The resulting Aerosol after all processes run.

**Examples**

```py title="Executing a RunnableSequence"
sequence = RunnableSequence()
final_aerosol = sequence.execute(
    aerosol, time_step=1.0, sub_steps=4
)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L778-L893)

### particula.runnable.RunnableSequence.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, statistical_coupling=None, statistical_capacity=None, time: float = 0.0) -> PreparedOwner
```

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L895-L961)

### particula.runnable.RunnableSequence.resume

*method*

```python
def resume(checkpoint: PreparedCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedOwner
```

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L963-L1001)

## particula.runnable._CycleAerosol

*class*

```python
class _CycleAerosol(Aerosol[StatisticalParticleData])
```

Bases: ``

Snapshot caller clocks before native layout copies can change dtype.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L563-L601)

### particula.runnable._CycleAerosol._environment

*attribute* · *instance attribute*

```python
_environment = state.environment
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L571-L571)

### particula.runnable._CycleAerosol._fields

*attribute* · *instance attribute*

```python
_fields = state.fields
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L572-L572)

### particula.runnable._CycleAerosol._gas

*attribute* · *instance attribute*

```python
_gas = state.gas
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L570-L570)

### particula.runnable._CycleAerosol._particles

*attribute* · *instance attribute*

```python
_particles = state.particles
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L569-L569)

### particula.runnable._CycleAerosol.accepted

*attribute* · *instance attribute*

```python
accepted = accepted
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L573-L573)

### particula.runnable._CycleAerosol.clocks

*attribute* · *instance attribute*

```python
clocks = tuple((_clock_snapshot(getattr(box, 'clock', None)) for box in () if boxes is None else boxes))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L576-L579)

### particula.runnable._CycleAerosol.__init__

*method*

```python
def __init__(state, accepted)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L566-L579)

### particula.runnable._CycleAerosol.execute_leaf

*method*

```python
def execute_leaf(execute, provider, process, interval, options)
```

Keep the current leaf's publication inside its rollback boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L581-L601)

## particula.runnable._accepts_end_time

*function*

```python
def _accepts_end_time(process)
```

Only send the private endpoint through explicitly supporting methods.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L429-L447)

## particula.runnable._bind_cycle_clocks

*function*

```python
def _bind_cycle_clocks(aerosol, layout, process)
```

Bind caller clocks to a validated layout and report split ownership.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L604-L633)

## particula.runnable._box_slots

*function*

```python
def _box_slots(particles, accepted)
```

Find initialized Python slots directly holding the accepted tuple.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L516-L528)

## particula.runnable._clock_snapshot

*function*

```python
def _clock_snapshot(clock)
```

Detach mutable zero-dimensional times without invoking copy hooks.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L509-L513)

## particula.runnable._collect_bulk_rate

*function*

```python
def _collect_bulk_rate(columns, rate, box, boxes)
```

Copy one mapping immediately, even if a worker reuses its scratch.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L76-L96)

## particula.runnable._compare_clocks

*function*

```python
def _compare_clocks(left, right, relation)
```

Compare represented times without rounding either into the other.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L494-L506)

## particula.runnable._cycle_clock

*function*

```python
def _cycle_clock(layout, index, elapsed, *, in_place=False)
```

Return a split endpoint, or None for native standalone arithmetic.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L636-L658)

## particula.runnable._cycle_options

*function*

```python
def _cycle_options(process, owner, start, stop)
```

Pass the scheduler's exact bounds without changing untimed APIs.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L481-L491)

## particula.runnable._gas_budget

*function*

```python
def _gas_budget(processes, aerosol, time)
```

Admit one timed gas ledger on the native CPU state.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L450-L478)

## particula.runnable._preflight_batch

*function*

```python
def _preflight_batch(process, aerosol, context)
```

Admit the layout, writers and context without drawing random numbers.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L400-L416)

## particula.runnable._preflight_bulk_sequence

*function*

```python
def _preflight_bulk_sequence(processes, aerosol, context)
```

Check every bulk leaf before the first one can publish.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L419-L426)

## particula.runnable._publication_rollback

*function*

```python
def _publication_rollback(particles, gas)
```

Save gas and the accepted tuple before a custom box publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L531-L560)

## particula.runnable._rate_boxes

*function*

```python
def _rate_boxes(aerosol, observe=None)
```

Evaluate prepared boxes, optionally observing only their rate calls.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L99-L130)

## particula.runnable._stage_cycle_randomness

*function*

```python
def _stage_cycle_randomness(process, options)
```

Keep staggered draws private until the statistical boxes commit.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L661-L694)

## particula.runnable._statistical_cycle_executor

*function*

```python
def _statistical_cycle_executor(execute_leaf)
```

Share one interval per physical box across native particle steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L697-L722)
