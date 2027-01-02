# particula.dynamics.chemistry.statistical

*module*

Gas-coupled bulk chemistry on weighted statistical particle endpoints.

Each distinct endpoint carries its own member composition. Counts convert
per-member uptake (mol/s) to a shared gas tendency (mol/m³ air/s) through
the native resolved chemistry equations. No diagnostic redraw is involved.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L1-L1)

## particula.dynamics.chemistry.statistical.StatisticalBinding

*class* · *dataclass*

```python
class StatisticalBinding
```

Reaction tables and stable dry material identities in solver order.

**Attributes**

- `reactions` (`ResolvedBinding`) — Shared reaction tables with liquid water in the last lane.
- `species` (`tuple[str, ...]`) — Ordered dry species names.
- `registry` (`tuple[int, ...]`) — Stable dry material identifiers in the same order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L49-L103)

### particula.dynamics.chemistry.statistical.StatisticalBinding.reactions

*attribute* · *instance attribute*

```python
reactions: ResolvedBinding
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L59-L59)

### particula.dynamics.chemistry.statistical.StatisticalBinding.registry

*attribute* · *instance attribute*

```python
registry: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L61-L61)

### particula.dynamics.chemistry.statistical.StatisticalBinding.species

*attribute* · *instance attribute*

```python
species: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L60-L60)

### particula.dynamics.chemistry.statistical.StatisticalBinding.__init__

*method*

```python
def __init__(reactions: ResolvedBinding, species: tuple[str, ...], registry: tuple[int, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L0-L0)

### particula.dynamics.chemistry.statistical.StatisticalBinding.create

*method* · *classmethod*

```python
def create(mechanism, aerosol, particle_columns, gas_overrides)
```

Bind reaction metadata independently of row occupancy.

**Parameters**

- `mechanism` — Version-two reaction mechanism.
- `aerosol` — Initial statistical aerosol with gas in kg/m³.
- `particle_columns` — Mechanism material IDs mapped into wet columns.
- `gas_overrides` — Optional gas IDs mapped to simulation names.

**Returns**

- Immutable binding reusable after particle admission or regrouping.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L63-L89)

### particula.dynamics.chemistry.statistical.StatisticalBinding.validate_materials

*method*

```python
def validate_materials(particles)
```

Require the dry material order used when the mechanism was bound.

**Parameters**

- `particles` — Validated statistical population, including its registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L91-L103)

## particula.dynamics.chemistry.statistical.StatisticalChemistry

*class*

```python
class StatisticalChemistry(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Integrate bulk reactions and reactive uptake on distinct shape nodes.

NumPy and coupled mechanisms share one RK23 controller per box.
Prepared bulk-only mechanisms integrate endpoints independently.
Storage grows linearly with the distinct positive endpoints. All fitted
ranks participate, including ranks with identical size but different
reactant concentrations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L106-L203)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'statistical_chemistry'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L116-L116)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._process

*attribute* · *instance attribute*

```python
_process = ResolvedChemistry(bound.reactions, solver, algorithm_mode=algorithm_mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L144-L146)

### particula.dynamics.chemistry.statistical.StatisticalChemistry.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L143-L143)

### particula.dynamics.chemistry.statistical.StatisticalChemistry.bound

*attribute* · *instance attribute*

```python
bound = bound
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L142-L142)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.chemistry.statistical.StatisticalChemistry.__init__

*method*

```python
def __init__(bound: StatisticalBinding, solver=_DEFAULT_SOLVER, *, algorithm_mode='optimized')
```

Configure weighted chemistry with prescribed parcel temperature.

**Parameters**

- `bound` (`StatisticalBinding`) — Material mapping from ReactionMechanism.bind_statistical.
- `solver` (default: `_DEFAULT_SOLVER`) — RK23 controls with a scalar molar absolute tolerance.
- `algorithm_mode` (default: `'optimized'`) — ``"optimized"`` (default, block-cooperative FSAL RK23 on GPU) or ``"reference"`` (single-thread-per-box RK23).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L118-L148)

### particula.dynamics.chemistry.statistical.StatisticalChemistry.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0)
```

Advance the gas and particle inventories together across all boxes.

**Parameters**

- `aerosol` — Native statistical aerosol, updated in place.
- `time_step` — Total duration in seconds.
- `sub_steps` (default: `1`) — Number of equal sequential intervals.
- `context` (default: `None`) — Optional native CPU execution context.
- `time` (default: `0.0`) — Initial physical time in seconds.

**Returns**

- Original aerosol with all successful substeps committed. A failed
- substep leaves every box at the previous accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L150-L203)

### particula.dynamics.chemistry.statistical.StatisticalChemistry.__or__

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

### particula.dynamics.chemistry.statistical.StatisticalChemistry._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.dynamics.chemistry.statistical.StatisticalChemistry._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.dynamics.chemistry.statistical.StatisticalChemistry.prepare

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

### particula.dynamics.chemistry.statistical.StatisticalChemistry.rate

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

### particula.dynamics.chemistry.statistical.StatisticalChemistry.resume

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

## particula.dynamics.chemistry.statistical._validate_state

*function*

```python
def _validate_state(aerosol)
```

Check statistical geometry, shared box dimensions and gas precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical.py#L29-L46)
