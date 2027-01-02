# particula.dynamics.chemistry.process

*module*

Adaptive native gas chemistry over a prescribed-temperature interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L1-L1)

## particula.dynamics.chemistry.process._DEFAULT_SOLVER

*attribute* · *module attribute*

```python
_DEFAULT_SOLVER = ChemistrySolver()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L98-L98)

## particula.dynamics.chemistry.process._NATIVE_ADAPTIVE

*attribute* · *module attribute*

```python
_NATIVE_ADAPTIVE = AdaptiveSolver
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L292-L292)

## particula.dynamics.chemistry.process._NATIVE_ADVANCE

*attribute* · *module attribute*

```python
_NATIVE_ADVANCE = _advance
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L290-L290)

## particula.dynamics.chemistry.process._NATIVE_BASE

*attribute* · *module attribute*

```python
_NATIVE_BASE = {name: vars(AdaptiveSolver)[name] for name in ('step', '_trial', '_rate')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L294-L296)

## particula.dynamics.chemistry.process._NATIVE_BOX_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_BOX_EXECUTE = BoxProcess.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L705-L705)

## particula.dynamics.chemistry.process._NATIVE_BOX_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_BOX_HOOKS = {'_box_substep_observations': BoxProcess._box_substep_observations}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L706-L708)

## particula.dynamics.chemistry.process._NATIVE_BUDGET_SOLVERS

*attribute* · *module attribute*

```python
_NATIVE_BUDGET_SOLVERS = {cls.__name__: (cls, {name: vars(cls).get(name) for name in ('step', '_trial', '_rate', '_rk23', '_rk23_candidate')}) for cls in (_GasBoxSolver, _NetworkSolver, _FirstOrderSolver)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L302-L311)

## particula.dynamics.chemistry.process._NATIVE_CLOSED_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_CLOSED_HOOKS = {name: vars(GasChemistry)[name] for name in ('_advance_gas_row', 'integrate')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L714-L716)

## particula.dynamics.chemistry.process._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = GasChemistry.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L709-L709)

## particula.dynamics.chemistry.process._NATIVE_EXTENTS

*attribute* · *module attribute*

```python
_NATIVE_EXTENTS = _integrate_gas_extents
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L287-L287)

## particula.dynamics.chemistry.process._NATIVE_EXTENT_PROBLEM

*attribute* · *module attribute*

```python
_NATIVE_EXTENT_PROBLEM = _extent_problem
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L288-L288)

## particula.dynamics.chemistry.process._NATIVE_GAS_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_GAS_HOOKS = {name: vars(GasChemistry)[name] for name in ('execute', '_execute_gas', 'validate', 'advance', 'bound')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L710-L713)

## particula.dynamics.chemistry.process._NATIVE_ODE

*attribute* · *module attribute*

```python
_NATIVE_ODE = ODEProblem
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L291-L291)

## particula.dynamics.chemistry.process._NATIVE_PROBLEM

*attribute* · *module attribute*

```python
_NATIVE_PROBLEM = _integrate_problem
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L286-L286)

## particula.dynamics.chemistry.process._NATIVE_RK

*attribute* · *module attribute*

```python
_NATIVE_RK = {'_rk23': AdaptiveSolver._rk23}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L297-L297)

## particula.dynamics.chemistry.process._NATIVE_ROS

*attribute* · *module attribute*

```python
_NATIVE_ROS = {'_ros3': AdaptiveSolver._ros3, '_linearize': AdaptiveSolver._linearize}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L298-L301)

## particula.dynamics.chemistry.process._NATIVE_SOLVER

*attribute* · *module attribute*

```python
_NATIVE_SOLVER = _solver
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L289-L289)

## particula.dynamics.chemistry.process._NATIVE_STAGE

*attribute* · *module attribute*

```python
_NATIVE_STAGE = _ode._rk23_stages
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L293-L293)

## particula.dynamics.chemistry.process.ChemistrySolver

*class* · *dataclass*

```python
class ChemistrySolver
```

Per-interval adaptive controls shared by NumPy and resident execution.

Absolute tolerance is in mol/m³ of air. A tuple follows normalized
mechanism species order. The trial budget counts all accepted and
rejected trials in one box during one process interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L49-L95)

### particula.dynamics.chemistry.process.ChemistrySolver.atol

*attribute* · *class attribute* · *instance attribute*

```python
atol: float | tuple[float, ...] = 1e-14
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L60-L60)

### particula.dynamics.chemistry.process.ChemistrySolver.first_step

*attribute* · *class attribute* · *instance attribute*

```python
first_step: float = 0.001
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L61-L61)

### particula.dynamics.chemistry.process.ChemistrySolver.max_step

*attribute* · *class attribute* · *instance attribute*

```python
max_step: float = 1.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L63-L63)

### particula.dynamics.chemistry.process.ChemistrySolver.max_trials

*attribute* · *class attribute* · *instance attribute*

```python
max_trials: int = 100000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L64-L64)

### particula.dynamics.chemistry.process.ChemistrySolver.method

*attribute* · *class attribute* · *instance attribute*

```python
method: str = 'rk23'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L58-L58)

### particula.dynamics.chemistry.process.ChemistrySolver.min_step

*attribute* · *class attribute* · *instance attribute*

```python
min_step: float = 1e-14
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L62-L62)

### particula.dynamics.chemistry.process.ChemistrySolver.rtol

*attribute* · *class attribute* · *instance attribute*

```python
rtol: float = 1e-07
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L59-L59)

### particula.dynamics.chemistry.process.ChemistrySolver.__init__

*method*

```python
def __init__(method: str = 'rk23', rtol: float = 1e-07, atol: float | tuple[float, ...] = 1e-14, first_step: float = 0.001, min_step: float = 1e-14, max_step: float = 1.0, max_trials: int = 100000) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L0-L0)

### particula.dynamics.chemistry.process.ChemistrySolver.__post_init__

*method*

```python
def __post_init__()
```

Validate tolerances and positive finite timestep limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L66-L95)

## particula.dynamics.chemistry.process.GasChemistry

*class*

```python
class GasChemistry(BoxProcess)
```

Bases: `particula.box_process.BoxProcess`

Advance bound gas concentrations in kg/m³ with staged box updates.

Temperature is prescribed and constant within each process interval.
E3SM host rates use total pressure (Pa) at each interval and require
freely evolving gases. Falloff, supplied photolysis and prescribed gases
enable the closed budget fields automatically. All budget modes use
scalar-atol CPU RK23. Photolysis requires freely evolving gases and
one supplied branch per custom network or an isolated catalog lock.
Locked species corrections require an isolated CPU budget.
Locked excess O2 channels require an isolated CPU budget with all
other gases evolving freely. Only O2 may be prescribed in these cases.
Call initialize_budget once on the native aerosol for those modes. Its
fields carry accepted extents and roundoff across calls and checkpoints.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L314-L702)

### particula.dynamics.chemistry.process.GasChemistry._bound

*attribute* · *instance attribute*

```python
_bound: BoundMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L331-L331)

### particula.dynamics.chemistry.process.GasChemistry._budget

*attribute* · *instance attribute*

```python
_budget = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L372-L372)

### particula.dynamics.chemistry.process.GasChemistry._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'gas_chemistry'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L330-L330)

### particula.dynamics.chemistry.process.GasChemistry.solver

*attribute* · *instance attribute*

```python
solver = solver
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L371-L371)

### particula.dynamics.chemistry.process.GasChemistry.extension_id

*attribute* · *instance attribute*

```python
extension_id = extension_id or name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L105-L105)

### particula.dynamics.chemistry.process.GasChemistry.name

*attribute* · *instance attribute*

```python
name = name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L100-L100)

### particula.dynamics.chemistry.process.GasChemistry.parameters

*attribute* · *instance attribute*

```python
parameters = parameters
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L110-L110)

### particula.dynamics.chemistry.process.GasChemistry.reads

*attribute* · *instance attribute*

```python
reads = tuple(reads)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L101-L101)

### particula.dynamics.chemistry.process.GasChemistry.representations

*attribute* · *instance attribute*

```python
representations = tuple(representations)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L104-L104)

### particula.dynamics.chemistry.process.GasChemistry.stochastic

*attribute* · *instance attribute*

```python
stochastic = stochastic
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L103-L103)

### particula.dynamics.chemistry.process.GasChemistry.version

*attribute* · *instance attribute*

```python
version = version
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L111-L111)

### particula.dynamics.chemistry.process.GasChemistry.writes

*attribute* · *instance attribute*

```python
writes = tuple(writes)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L102-L102)

### particula.dynamics.chemistry.process.GasChemistry._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.chemistry.process.GasChemistry.bound

*property* · *writable*

```python
bound
```

Return the binding used to compile the process and its schedules.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L420-L422)

### particula.dynamics.chemistry.process.GasChemistry.__init__

*method*

```python
def __init__(bound: BoundMechanism, solver: ChemistrySolver = _DEFAULT_SOLVER, *, name='chemistry', prescribed=(), forcing=None, photolysis=None, track_budget=False)
```

Bind a gas process without retaining any evolving box state.

**Parameters**

- `bound` (`BoundMechanism`) — Mechanism bound to the ordered native gas columns.
- `solver` (`ChemistrySolver`) (default: `_DEFAULT_SOLVER`) — Adaptive interval controls.
- `name` (default: `'chemistry'`) — Unique process name in the sequence.
- `prescribed` (default: `()`) — List or tuple of bound gas column names to maintain at their concentrations when the budget is initialized.
- `forcing` (default: `None`) — Absolute concentrations as a particula.gas-targets/1 mapping or JSON path. Targets use elapsed simulation seconds. Optional origin_utc labels time zero and must match on resume.
- `photolysis` (default: `None`) — A particula.photolysis/1 mapping for one custom network reaction, keyed by its exact channel ID. Frequencies include branching and use elapsed simulation seconds.
- `track_budget` (default: `False`) — Track closed chemistry too. Prescribed gases, falloff and supplied photolysis require complete elemental compositions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L333-L417)

### particula.dynamics.chemistry.process.GasChemistry._advance_gas_row

*method*

```python
def _advance_gas_row(gas, temperature, time_step)
```

Update one staged concentration vector (kg/m³) at fixed temperature.

**Parameters**

- `gas` — Writable full gas concentration row in simulation order.
- `temperature` — Box temperature in K.
- `time_step` — Duration in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L591-L609)

### particula.dynamics.chemistry.process.GasChemistry._execute_gas

*method*

```python
def _execute_gas(aerosol, time_step, sub_steps, context, time, _end_time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L639-L702)

### particula.dynamics.chemistry.process.GasChemistry._require_closed

*method*

```python
def _require_closed()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L524-L526)

### particula.dynamics.chemistry.process.GasChemistry.advance

*method*

```python
def advance(aerosol, *, time, time_step, context)
```

Convert bound columns to molar units and publish accepted mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L570-L589)

### particula.dynamics.chemistry.process.GasChemistry.configuration

*method*

```python
def configuration()
```

Return native mechanism, binding and solver identity for restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L451-L463)

### particula.dynamics.chemistry.process.GasChemistry.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0, _end_time=None)
```

Run gas kinetics without projecting a statistical particle packet.

**Parameters**

- `aerosol` — Native state with gas concentrations in kg/m³.
- `time_step` — Total physical duration in seconds.
- `sub_steps` (default: `1`) — Number of equal intervals.
- `context` (default: `None`) — Optional native CPU execution context.
- `time` (default: `0.0`) — Starting physical time in seconds.

**Returns**

- The original aerosol with successful gas substeps published.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L611-L637)

### particula.dynamics.chemistry.process.GasChemistry.initialize_budget

*method*

```python
def initialize_budget(aerosol, *, time=0.0)
```

Register transactional fields on a fresh native aerosol.

**Parameters**

- `aerosol` — State with finite nonnegative gas densities in kg/m³ and constant positive represented volumes in m³. At time zero, every box using a catalog binding must match the bound gas densities, temperature (K) and pressure (Pa) at this call.
- `time` (default: `0.0`) — Accepted starting time in seconds. A supplied history must already match the gas at this instant. No past dose is added.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L465-L485)

### particula.dynamics.chemistry.process.GasChemistry.integrate

*method*

```python
def integrate(state, temperature, duration)
```

Advance mol/m³ for one interval and return solver statistics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L552-L568)

### particula.dynamics.chemistry.process.GasChemistry.report

*method*

```python
def report(aerosol, *, box=0)
```

Return a detached JSON-compatible budget for one native box.

**Parameters**

- `aerosol` — Accepted state or simulation snapshot with budget fields.
- `box` (default: `0`) — Zero-based index in storage order.

**Returns**

- Cumulative extents, signed replacement, target change and other
- writers' contributions in mol and kg per m³ air and per box.
- Positive exchange enters the gas. Exposure uses mol s/m³. Work
- statistics describe only the last accepted process substep.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L487-L522)

### particula.dynamics.chemistry.process.GasChemistry.validate

*method*

```python
def validate(aerosol)
```

Check bound layout, temperature and all reported gas densities.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L528-L550)

### particula.dynamics.chemistry.process.GasChemistry._box_substep_observations

*method*

```python
def _box_substep_observations(validating=False)
```

Inherited from: `particula.box_process.BoxProcess`

Mask provisional callback results unless a native owner opts in.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L120-L126)

### particula.dynamics.chemistry.process.GasChemistry.__or__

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

### particula.dynamics.chemistry.process.GasChemistry._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.dynamics.chemistry.process.GasChemistry._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.dynamics.chemistry.process.GasChemistry._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.dynamics.chemistry.process.GasChemistry._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.dynamics.chemistry.process.GasChemistry._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.dynamics.chemistry.process.GasChemistry._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.chemistry.process.GasChemistry._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.dynamics.chemistry.process.GasChemistry._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.dynamics.chemistry.process.GasChemistry._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.dynamics.chemistry.process.GasChemistry.prepare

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

### particula.dynamics.chemistry.process.GasChemistry.rate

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

### particula.dynamics.chemistry.process.GasChemistry.resume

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

## particula.dynamics.chemistry.process._FirstOrderSolver

*class*

```python
class _FirstOrderSolver(_GasBoxSolver)
```

Bases: `particula.dynamics.chemistry.process._GasBoxSolver`

Check RK23 against the local dose on each isolated first-order trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L192-L214)

### particula.dynamics.chemistry.process._FirstOrderSolver.frequency

*attribute* · *instance attribute*

```python
frequency: Callable[[float], float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L195-L195)

### particula.dynamics.chemistry.process._FirstOrderSolver.reactant

*attribute* · *instance attribute*

```python
reactant: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L196-L196)

### particula.dynamics.chemistry.process._FirstOrderSolver._carry

*attribute* · *class attribute* · *instance attribute*

```python
_carry: float | np.ndarray = 0.0
```

Inherited from: `particula.dynamics.chemistry.process._GasBoxSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L149-L149)

### particula.dynamics.chemistry.process._FirstOrderSolver._carry_start

*attribute* · *class attribute* · *instance attribute*

```python
_carry_start = 0
```

Inherited from: `particula.dynamics.chemistry.process._GasBoxSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L150-L150)

### particula.dynamics.chemistry.process._FirstOrderSolver._fsal

*attribute* · *instance attribute*

```python
_fsal = bool(fsal)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L188-L188)

### particula.dynamics.chemistry.process._FirstOrderSolver._fsal_k1

*attribute* · *instance attribute*

```python
_fsal_k1: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L189-L189)

### particula.dynamics.chemistry.process._FirstOrderSolver._guard_midpoint

*attribute* · *class attribute* · *instance attribute*

```python
_guard_midpoint = False
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L134-L134)

### particula.dynamics.chemistry.process._FirstOrderSolver._state

*attribute* · *instance attribute*

```python
_state = value
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L169-L169)

### particula.dynamics.chemistry.process._FirstOrderSolver._time

*attribute* · *instance attribute*

```python
_time = self._scalar(time, 'time', positive=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L170-L170)

### particula.dynamics.chemistry.process._FirstOrderSolver._trial_k4

*attribute* · *instance attribute*

```python
_trial_k4: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L190-L190)

### particula.dynamics.chemistry.process._FirstOrderSolver.atol

*attribute* · *instance attribute*

```python
atol = self._tolerance(atol, value.shape, 'atol', True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L184-L184)

### particula.dynamics.chemistry.process._FirstOrderSolver.last_error

*attribute* · *instance attribute*

```python
last_error = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L187-L187)

### particula.dynamics.chemistry.process._FirstOrderSolver.max_step

*attribute* · *instance attribute*

```python
max_step = self._scalar(max_step, 'max_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L172-L172)

### particula.dynamics.chemistry.process._FirstOrderSolver.max_trials

*attribute* · *instance attribute*

```python
max_trials = max_trials
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L182-L182)

### particula.dynamics.chemistry.process._FirstOrderSolver.method

*attribute* · *instance attribute*

```python
method = method
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L167-L167)

### particula.dynamics.chemistry.process._FirstOrderSolver.min_step

*attribute* · *instance attribute*

```python
min_step = self._scalar(min_step, 'min_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L171-L171)

### particula.dynamics.chemistry.process._FirstOrderSolver.next_step

*attribute* · *instance attribute*

```python
next_step = first_step
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L185-L185)

### particula.dynamics.chemistry.process._FirstOrderSolver.problem

*attribute* · *instance attribute*

```python
problem = problem
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L166-L166)

### particula.dynamics.chemistry.process._FirstOrderSolver.rtol

*attribute* · *instance attribute*

```python
rtol = self._tolerance(rtol, value.shape, 'rtol', False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L183-L183)

### particula.dynamics.chemistry.process._FirstOrderSolver.statistics

*attribute* · *instance attribute*

```python
statistics = StepStatistics()
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L186-L186)

### particula.dynamics.chemistry.process._FirstOrderSolver.state

*property*

```python
state
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return detached accepted state in the caller's declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L216-L218)

### particula.dynamics.chemistry.process._FirstOrderSolver.time

*property*

```python
time
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return accepted absolute time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L221-L223)

### particula.dynamics.chemistry.process._FirstOrderSolver._rk23

*method*

```python
def _rk23(t, y, h, *, end=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L203-L214)

### particula.dynamics.chemistry.process._FirstOrderSolver._rk23_candidate

*method*

```python
def _rk23_candidate(y, increment)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L198-L201)

### particula.dynamics.chemistry.process._FirstOrderSolver.step

*method*

```python
def step(bound)
```

Inherited from: `particula.dynamics.chemistry.process._GasBoxSolver`

Commit roundoff only for a successful, nonempty RK23 step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L164-L170)

### particula.dynamics.chemistry.process._FirstOrderSolver.__init__

*method*

```python
def __init__(problem, state, *, time=0.0, method='rk23', rtol=1e-05, atol=1e-12, first_step=0.001, min_step=1e-14, max_step=1.0, max_trials=100, fsal=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Validate configuration and detach initial state before any rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L136-L190)

### particula.dynamics.chemistry.process._FirstOrderSolver._check

*method*

```python
def _check(state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L225-L229)

### particula.dynamics.chemistry.process._FirstOrderSolver._linearize

*method*

```python
def _linearize(t, y, h, gamma)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Factor the Rosenbrock matrix once for all stages of one trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L266-L350)

### particula.dynamics.chemistry.process._FirstOrderSolver._rate

*method*

```python
def _rate(time, state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L231-L241)

### particula.dynamics.chemistry.process._FirstOrderSolver._ros2

*method*

```python
def _ros2(t, y, h, *, end=None)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L352-L360)

### particula.dynamics.chemistry.process._FirstOrderSolver._ros3

*method*

```python
def _ros3(t, y, h)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Take a KPP ROS-3 trial with an embedded second-order estimate.

Three stage solves share one factorization and two rate evaluations.
Each stage includes two residual-correction solves, counted in stats.
Coefficients: KineticPreProcessor/KPP int/rosenbrock.f90, Ros3,
Git blob baf1ef64538a5128db5e1154ac7fd1b39c41f665. The Jacobian
convention here is df_i/dy_j, without KPP's storage transpose.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L362-L401)

### particula.dynamics.chemistry.process._FirstOrderSolver._scalar

*method* · *staticmethod*

```python
def _scalar(value, name, positive=True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L192-L202)

### particula.dynamics.chemistry.process._FirstOrderSolver._tolerance

*method* · *staticmethod*

```python
def _tolerance(value, shape, name, positive)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L204-L213)

### particula.dynamics.chemistry.process._FirstOrderSolver._trial

*method*

```python
def _trial(h, end)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L405-L415)

## particula.dynamics.chemistry.process._GasBoxSolver

*class*

```python
class _GasBoxSolver(AdaptiveSolver)
```

Bases: `particula.execution.ode.AdaptiveSolver`

Keep sub-ulp changes in coupled RK23 inventories and extents.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L146-L170)

### particula.dynamics.chemistry.process._GasBoxSolver._carry

*attribute* · *class attribute* · *instance attribute*

```python
_carry: float | np.ndarray = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L149-L149)

### particula.dynamics.chemistry.process._GasBoxSolver._carry_start

*attribute* · *class attribute* · *instance attribute*

```python
_carry_start = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L150-L150)

### particula.dynamics.chemistry.process._GasBoxSolver._fsal

*attribute* · *instance attribute*

```python
_fsal = bool(fsal)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L188-L188)

### particula.dynamics.chemistry.process._GasBoxSolver._fsal_k1

*attribute* · *instance attribute*

```python
_fsal_k1: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L189-L189)

### particula.dynamics.chemistry.process._GasBoxSolver._guard_midpoint

*attribute* · *class attribute* · *instance attribute*

```python
_guard_midpoint = False
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L134-L134)

### particula.dynamics.chemistry.process._GasBoxSolver._state

*attribute* · *instance attribute*

```python
_state = value
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L169-L169)

### particula.dynamics.chemistry.process._GasBoxSolver._time

*attribute* · *instance attribute*

```python
_time = self._scalar(time, 'time', positive=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L170-L170)

### particula.dynamics.chemistry.process._GasBoxSolver._trial_k4

*attribute* · *instance attribute*

```python
_trial_k4: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L190-L190)

### particula.dynamics.chemistry.process._GasBoxSolver.atol

*attribute* · *instance attribute*

```python
atol = self._tolerance(atol, value.shape, 'atol', True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L184-L184)

### particula.dynamics.chemistry.process._GasBoxSolver.last_error

*attribute* · *instance attribute*

```python
last_error = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L187-L187)

### particula.dynamics.chemistry.process._GasBoxSolver.max_step

*attribute* · *instance attribute*

```python
max_step = self._scalar(max_step, 'max_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L172-L172)

### particula.dynamics.chemistry.process._GasBoxSolver.max_trials

*attribute* · *instance attribute*

```python
max_trials = max_trials
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L182-L182)

### particula.dynamics.chemistry.process._GasBoxSolver.method

*attribute* · *instance attribute*

```python
method = method
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L167-L167)

### particula.dynamics.chemistry.process._GasBoxSolver.min_step

*attribute* · *instance attribute*

```python
min_step = self._scalar(min_step, 'min_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L171-L171)

### particula.dynamics.chemistry.process._GasBoxSolver.next_step

*attribute* · *instance attribute*

```python
next_step = first_step
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L185-L185)

### particula.dynamics.chemistry.process._GasBoxSolver.problem

*attribute* · *instance attribute*

```python
problem = problem
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L166-L166)

### particula.dynamics.chemistry.process._GasBoxSolver.rtol

*attribute* · *instance attribute*

```python
rtol = self._tolerance(rtol, value.shape, 'rtol', False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L183-L183)

### particula.dynamics.chemistry.process._GasBoxSolver.statistics

*attribute* · *instance attribute*

```python
statistics = StepStatistics()
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L186-L186)

### particula.dynamics.chemistry.process._GasBoxSolver.state

*property*

```python
state
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return detached accepted state in the caller's declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L216-L218)

### particula.dynamics.chemistry.process._GasBoxSolver.time

*property*

```python
time
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return accepted absolute time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L221-L223)

### particula.dynamics.chemistry.process._GasBoxSolver._rk23_candidate

*method*

```python
def _rk23_candidate(y, increment)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L152-L162)

### particula.dynamics.chemistry.process._GasBoxSolver.step

*method*

```python
def step(bound)
```

Commit roundoff only for a successful, nonempty RK23 step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L164-L170)

### particula.dynamics.chemistry.process._GasBoxSolver.__init__

*method*

```python
def __init__(problem, state, *, time=0.0, method='rk23', rtol=1e-05, atol=1e-12, first_step=0.001, min_step=1e-14, max_step=1.0, max_trials=100, fsal=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Validate configuration and detach initial state before any rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L136-L190)

### particula.dynamics.chemistry.process._GasBoxSolver._check

*method*

```python
def _check(state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L225-L229)

### particula.dynamics.chemistry.process._GasBoxSolver._linearize

*method*

```python
def _linearize(t, y, h, gamma)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Factor the Rosenbrock matrix once for all stages of one trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L266-L350)

### particula.dynamics.chemistry.process._GasBoxSolver._rate

*method*

```python
def _rate(time, state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L231-L241)

### particula.dynamics.chemistry.process._GasBoxSolver._rk23

*method*

```python
def _rk23(t, y, h, *, end=None)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L247-L264)

### particula.dynamics.chemistry.process._GasBoxSolver._ros2

*method*

```python
def _ros2(t, y, h, *, end=None)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L352-L360)

### particula.dynamics.chemistry.process._GasBoxSolver._ros3

*method*

```python
def _ros3(t, y, h)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Take a KPP ROS-3 trial with an embedded second-order estimate.

Three stage solves share one factorization and two rate evaluations.
Each stage includes two residual-correction solves, counted in stats.
Coefficients: KineticPreProcessor/KPP int/rosenbrock.f90, Ros3,
Git blob baf1ef64538a5128db5e1154ac7fd1b39c41f665. The Jacobian
convention here is df_i/dy_j, without KPP's storage transpose.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L362-L401)

### particula.dynamics.chemistry.process._GasBoxSolver._scalar

*method* · *staticmethod*

```python
def _scalar(value, name, positive=True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L192-L202)

### particula.dynamics.chemistry.process._GasBoxSolver._tolerance

*method* · *staticmethod*

```python
def _tolerance(value, shape, name, positive)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L204-L213)

### particula.dynamics.chemistry.process._GasBoxSolver._trial

*method*

```python
def _trial(h, end)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L405-L415)

## particula.dynamics.chemistry.process._NetworkSolver

*class*

```python
class _NetworkSolver(_GasBoxSolver)
```

Bases: `particula.dynamics.chemistry.process._GasBoxSolver`

Check the coupled RK23 increment against the explicit midpoint rule.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L173-L189)

### particula.dynamics.chemistry.process._NetworkSolver._carry

*attribute* · *class attribute* · *instance attribute*

```python
_carry: float | np.ndarray = 0.0
```

Inherited from: `particula.dynamics.chemistry.process._GasBoxSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L149-L149)

### particula.dynamics.chemistry.process._NetworkSolver._carry_start

*attribute* · *class attribute* · *instance attribute*

```python
_carry_start = 0
```

Inherited from: `particula.dynamics.chemistry.process._GasBoxSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L150-L150)

### particula.dynamics.chemistry.process._NetworkSolver._fsal

*attribute* · *instance attribute*

```python
_fsal = bool(fsal)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L188-L188)

### particula.dynamics.chemistry.process._NetworkSolver._fsal_k1

*attribute* · *instance attribute*

```python
_fsal_k1: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L189-L189)

### particula.dynamics.chemistry.process._NetworkSolver._guard_midpoint

*attribute* · *class attribute* · *instance attribute*

```python
_guard_midpoint = False
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L134-L134)

### particula.dynamics.chemistry.process._NetworkSolver._state

*attribute* · *instance attribute*

```python
_state = value
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L169-L169)

### particula.dynamics.chemistry.process._NetworkSolver._time

*attribute* · *instance attribute*

```python
_time = self._scalar(time, 'time', positive=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L170-L170)

### particula.dynamics.chemistry.process._NetworkSolver._trial_k4

*attribute* · *instance attribute*

```python
_trial_k4: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L190-L190)

### particula.dynamics.chemistry.process._NetworkSolver.atol

*attribute* · *instance attribute*

```python
atol = self._tolerance(atol, value.shape, 'atol', True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L184-L184)

### particula.dynamics.chemistry.process._NetworkSolver.last_error

*attribute* · *instance attribute*

```python
last_error = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L187-L187)

### particula.dynamics.chemistry.process._NetworkSolver.max_step

*attribute* · *instance attribute*

```python
max_step = self._scalar(max_step, 'max_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L172-L172)

### particula.dynamics.chemistry.process._NetworkSolver.max_trials

*attribute* · *instance attribute*

```python
max_trials = max_trials
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L182-L182)

### particula.dynamics.chemistry.process._NetworkSolver.method

*attribute* · *instance attribute*

```python
method = method
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L167-L167)

### particula.dynamics.chemistry.process._NetworkSolver.min_step

*attribute* · *instance attribute*

```python
min_step = self._scalar(min_step, 'min_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L171-L171)

### particula.dynamics.chemistry.process._NetworkSolver.next_step

*attribute* · *instance attribute*

```python
next_step = first_step
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L185-L185)

### particula.dynamics.chemistry.process._NetworkSolver.problem

*attribute* · *instance attribute*

```python
problem = problem
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L166-L166)

### particula.dynamics.chemistry.process._NetworkSolver.rtol

*attribute* · *instance attribute*

```python
rtol = self._tolerance(rtol, value.shape, 'rtol', False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L183-L183)

### particula.dynamics.chemistry.process._NetworkSolver.statistics

*attribute* · *instance attribute*

```python
statistics = StepStatistics()
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L186-L186)

### particula.dynamics.chemistry.process._NetworkSolver.state

*property*

```python
state
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return detached accepted state in the caller's declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L216-L218)

### particula.dynamics.chemistry.process._NetworkSolver.time

*property*

```python
time
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return accepted absolute time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L221-L223)

### particula.dynamics.chemistry.process._NetworkSolver._rk23

*method*

```python
def _rk23(t, y, h, *, end=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L181-L189)

### particula.dynamics.chemistry.process._NetworkSolver._rk23_candidate

*method*

```python
def _rk23_candidate(y, increment)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L176-L179)

### particula.dynamics.chemistry.process._NetworkSolver.step

*method*

```python
def step(bound)
```

Inherited from: `particula.dynamics.chemistry.process._GasBoxSolver`

Commit roundoff only for a successful, nonempty RK23 step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L164-L170)

### particula.dynamics.chemistry.process._NetworkSolver.__init__

*method*

```python
def __init__(problem, state, *, time=0.0, method='rk23', rtol=1e-05, atol=1e-12, first_step=0.001, min_step=1e-14, max_step=1.0, max_trials=100, fsal=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Validate configuration and detach initial state before any rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L136-L190)

### particula.dynamics.chemistry.process._NetworkSolver._check

*method*

```python
def _check(state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L225-L229)

### particula.dynamics.chemistry.process._NetworkSolver._linearize

*method*

```python
def _linearize(t, y, h, gamma)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Factor the Rosenbrock matrix once for all stages of one trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L266-L350)

### particula.dynamics.chemistry.process._NetworkSolver._rate

*method*

```python
def _rate(time, state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L231-L241)

### particula.dynamics.chemistry.process._NetworkSolver._ros2

*method*

```python
def _ros2(t, y, h, *, end=None)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L352-L360)

### particula.dynamics.chemistry.process._NetworkSolver._ros3

*method*

```python
def _ros3(t, y, h)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Take a KPP ROS-3 trial with an embedded second-order estimate.

Three stage solves share one factorization and two rate evaluations.
Each stage includes two residual-correction solves, counted in stats.
Coefficients: KineticPreProcessor/KPP int/rosenbrock.f90, Ros3,
Git blob baf1ef64538a5128db5e1154ac7fd1b39c41f665. The Jacobian
convention here is df_i/dy_j, without KPP's storage transpose.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L362-L401)

### particula.dynamics.chemistry.process._NetworkSolver._scalar

*method* · *staticmethod*

```python
def _scalar(value, name, positive=True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L192-L202)

### particula.dynamics.chemistry.process._NetworkSolver._tolerance

*method* · *staticmethod*

```python
def _tolerance(value, shape, name, positive)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L204-L213)

### particula.dynamics.chemistry.process._NetworkSolver._trial

*method*

```python
def _trial(h, end)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L405-L415)

## particula.dynamics.chemistry.process._advance

*function*

```python
def _advance(ode, duration, settings, label)
```

Count rejected and accepted trials across all segment boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L132-L143)

## particula.dynamics.chemistry.process._control

*function*

```python
def _control(value, name)
```

Reject nonnumeric controls and nonzero inputs lost to rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L22-L46)

## particula.dynamics.chemistry.process._extent_problem

*function*

```python
def _extent_problem(kinetics, net, width, targets, frequency)
```

Evaluate the rate at the RK stage, keeping targets off the inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L267-L281)

## particula.dynamics.chemistry.process._integrate_gas_extents

*function*

```python
def _integrate_gas_extents(kinetics, initial, fixed, duration, solver, *, segments, extents, carry, decay)
```

Co-integrate gas and extents in mol/m³ with optional stage targets.

Each segment starts a fresh controller. Cumulative extents and the
accepted rounding errors survive knots and checkpoint continuation.
Targets affect the rate only, never the trial inventory or its carry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L217-L264)

## particula.dynamics.chemistry.process._integrate_problem

*function*

```python
def _integrate_problem(problem, state, duration, settings, label, *, compensate_from=None)
```

Apply one trial budget across the full interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L116-L129)

## particula.dynamics.chemistry.process._solver

*function*

```python
def _solver(solver_type, problem, state, settings)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L101-L112)
