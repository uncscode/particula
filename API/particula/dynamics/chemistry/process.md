# particula.dynamics.chemistry.process

*module*

Adaptive native gas chemistry over a prescribed-temperature interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L1-L1)

## particula.dynamics.chemistry.process._DEFAULT_SOLVER

*attribute* · *module attribute*

```python
_DEFAULT_SOLVER = ChemistrySolver()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L91-L91)

## particula.dynamics.chemistry.process.ChemistrySolver

*class* · *dataclass*

```python
class ChemistrySolver
```

Per-interval adaptive controls shared by NumPy and resident execution.

Absolute tolerance is in mol/m³ of air. A tuple follows normalized
mechanism species order. The trial budget counts all accepted and
rejected trials in one box during one process interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L42-L88)

### particula.dynamics.chemistry.process.ChemistrySolver.atol

*attribute* · *class attribute* · *instance attribute*

```python
atol: float | tuple[float, ...] = 1e-14
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L53-L53)

### particula.dynamics.chemistry.process.ChemistrySolver.first_step

*attribute* · *class attribute* · *instance attribute*

```python
first_step: float = 0.001
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L54-L54)

### particula.dynamics.chemistry.process.ChemistrySolver.max_step

*attribute* · *class attribute* · *instance attribute*

```python
max_step: float = 1.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L56-L56)

### particula.dynamics.chemistry.process.ChemistrySolver.max_trials

*attribute* · *class attribute* · *instance attribute*

```python
max_trials: int = 100000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L57-L57)

### particula.dynamics.chemistry.process.ChemistrySolver.method

*attribute* · *class attribute* · *instance attribute*

```python
method: str = 'rk23'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L51-L51)

### particula.dynamics.chemistry.process.ChemistrySolver.min_step

*attribute* · *class attribute* · *instance attribute*

```python
min_step: float = 1e-14
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L55-L55)

### particula.dynamics.chemistry.process.ChemistrySolver.rtol

*attribute* · *class attribute* · *instance attribute*

```python
rtol: float = 1e-07
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L52-L52)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L59-L88)

## particula.dynamics.chemistry.process.GasChemistry

*class*

```python
class GasChemistry(BoxProcess)
```

Bases: `particula.box_process.BoxProcess`

Advance bound gas concentrations in kg/m³ with staged box updates.

Temperature is prescribed and constant within each process interval.
Each interval starts a fresh controller, so only accepted concentrations
and the simulation clock carry forward to the next process boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L198-L359)

### particula.dynamics.chemistry.process.GasChemistry._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'gas_chemistry'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L206-L206)

### particula.dynamics.chemistry.process.GasChemistry.bound

*attribute* · *instance attribute*

```python
bound = bound
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L224-L224)

### particula.dynamics.chemistry.process.GasChemistry.solver

*attribute* · *instance attribute*

```python
solver = solver
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L225-L225)

### particula.dynamics.chemistry.process.GasChemistry.extension_id

*attribute* · *instance attribute*

```python
extension_id = extension_id or name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L100-L100)

### particula.dynamics.chemistry.process.GasChemistry.name

*attribute* · *instance attribute*

```python
name = name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L95-L95)

### particula.dynamics.chemistry.process.GasChemistry.parameters

*attribute* · *instance attribute*

```python
parameters = parameters
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L105-L105)

### particula.dynamics.chemistry.process.GasChemistry.reads

*attribute* · *instance attribute*

```python
reads = tuple(reads)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L96-L96)

### particula.dynamics.chemistry.process.GasChemistry.representations

*attribute* · *instance attribute*

```python
representations = tuple(representations)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L99-L99)

### particula.dynamics.chemistry.process.GasChemistry.stochastic

*attribute* · *instance attribute*

```python
stochastic = stochastic
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L98-L98)

### particula.dynamics.chemistry.process.GasChemistry.version

*attribute* · *instance attribute*

```python
version = version
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L106-L106)

### particula.dynamics.chemistry.process.GasChemistry.writes

*attribute* · *instance attribute*

```python
writes = tuple(writes)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L97-L97)

### particula.dynamics.chemistry.process.GasChemistry.__init__

*method*

```python
def __init__(bound: BoundMechanism, solver: ChemistrySolver = _DEFAULT_SOLVER, *, name='chemistry')
```

Retain the immutable mechanism, gas layout and solver controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L208-L232)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L282-L300)

### particula.dynamics.chemistry.process.GasChemistry.advance

*method*

```python
def advance(aerosol, *, time, time_step, context)
```

Convert bound columns to molar units and publish accepted mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L274-L280)

### particula.dynamics.chemistry.process.GasChemistry.configuration

*method*

```python
def configuration()
```

Return native mechanism, binding and solver identity for restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L234-L246)

### particula.dynamics.chemistry.process.GasChemistry.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0)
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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L302-L359)

### particula.dynamics.chemistry.process.GasChemistry.integrate

*method*

```python
def integrate(state, temperature, duration)
```

Advance mol/m³ for one interval and return solver statistics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L260-L272)

### particula.dynamics.chemistry.process.GasChemistry.validate

*method*

```python
def validate(aerosol)
```

Check bound layout, temperature and participating gas inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L248-L258)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L309-L330)

### particula.dynamics.chemistry.process.GasChemistry._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L194-L196)

### particula.dynamics.chemistry.process.GasChemistry._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L182-L184)

### particula.dynamics.chemistry.process.GasChemistry._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L198-L200)

### particula.dynamics.chemistry.process.GasChemistry._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L178-L180)

### particula.dynamics.chemistry.process.GasChemistry._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L186-L188)

### particula.dynamics.chemistry.process.GasChemistry._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L190-L192)

### particula.dynamics.chemistry.process.GasChemistry._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L171-L172)

### particula.dynamics.chemistry.process.GasChemistry._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L174-L176)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L202-L267)

### particula.dynamics.chemistry.process.GasChemistry.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate detached box hooks and retain a leading box axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L95-L110)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L269-L307)

## particula.dynamics.chemistry.process._GasBoxSolver

*class*

```python
class _GasBoxSolver(AdaptiveSolver)
```

Bases: `particula.execution.ode.AdaptiveSolver`

Keep sub-ulp changes in both gas inventories and reaction extents.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L129-L149)

### particula.dynamics.chemistry.process._GasBoxSolver._carry

*attribute* · *class attribute* · *instance attribute*

```python
_carry: float | np.ndarray = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L132-L132)

### particula.dynamics.chemistry.process._GasBoxSolver._fsal

*attribute* · *instance attribute*

```python
_fsal = bool(fsal)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L136-L136)

### particula.dynamics.chemistry.process._GasBoxSolver._fsal_k1

*attribute* · *instance attribute*

```python
_fsal_k1: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L137-L137)

### particula.dynamics.chemistry.process._GasBoxSolver._state

*attribute* · *instance attribute*

```python
_state = value
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L117-L117)

### particula.dynamics.chemistry.process._GasBoxSolver._time

*attribute* · *instance attribute*

```python
_time = self._scalar(time, 'time', positive=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L118-L118)

### particula.dynamics.chemistry.process._GasBoxSolver._trial_k4

*attribute* · *instance attribute*

```python
_trial_k4: Array | None = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L138-L138)

### particula.dynamics.chemistry.process._GasBoxSolver.atol

*attribute* · *instance attribute*

```python
atol = self._tolerance(atol, value.shape, 'atol', True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L132-L132)

### particula.dynamics.chemistry.process._GasBoxSolver.last_error

*attribute* · *instance attribute*

```python
last_error = None
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L135-L135)

### particula.dynamics.chemistry.process._GasBoxSolver.max_step

*attribute* · *instance attribute*

```python
max_step = self._scalar(max_step, 'max_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L120-L120)

### particula.dynamics.chemistry.process._GasBoxSolver.max_trials

*attribute* · *instance attribute*

```python
max_trials = max_trials
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L130-L130)

### particula.dynamics.chemistry.process._GasBoxSolver.method

*attribute* · *instance attribute*

```python
method = method
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L115-L115)

### particula.dynamics.chemistry.process._GasBoxSolver.min_step

*attribute* · *instance attribute*

```python
min_step = self._scalar(min_step, 'min_step')
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L119-L119)

### particula.dynamics.chemistry.process._GasBoxSolver.next_step

*attribute* · *instance attribute*

```python
next_step = first_step
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L133-L133)

### particula.dynamics.chemistry.process._GasBoxSolver.problem

*attribute* · *instance attribute*

```python
problem = problem
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L114-L114)

### particula.dynamics.chemistry.process._GasBoxSolver.rtol

*attribute* · *instance attribute*

```python
rtol = self._tolerance(rtol, value.shape, 'rtol', False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L131-L131)

### particula.dynamics.chemistry.process._GasBoxSolver.statistics

*attribute* · *instance attribute*

```python
statistics = StepStatistics()
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L134-L134)

### particula.dynamics.chemistry.process._GasBoxSolver.state

*property*

```python
state
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return detached accepted state in the caller's declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L161-L163)

### particula.dynamics.chemistry.process._GasBoxSolver.time

*property*

```python
time
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Return accepted absolute time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L166-L168)

### particula.dynamics.chemistry.process._GasBoxSolver._rk23_candidate

*method*

```python
def _rk23_candidate(y, increment)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L134-L141)

### particula.dynamics.chemistry.process._GasBoxSolver.step

*method*

```python
def step(bound)
```

Commit roundoff only for a successful, nonempty RK23 step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L143-L149)

### particula.dynamics.chemistry.process._GasBoxSolver.__init__

*method*

```python
def __init__(problem, state, *, time=0.0, method='rk23', rtol=1e-05, atol=1e-12, first_step=0.001, min_step=1e-14, max_step=1.0, max_trials=100, fsal=False)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Validate configuration and detach initial state before any rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L85-L138)

### particula.dynamics.chemistry.process._GasBoxSolver._check

*method*

```python
def _check(state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L170-L174)

### particula.dynamics.chemistry.process._GasBoxSolver._linearize

*method*

```python
def _linearize(t, y, h, gamma)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

Factor the Rosenbrock matrix once for all stages of one trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L209-L293)

### particula.dynamics.chemistry.process._GasBoxSolver._rate

*method*

```python
def _rate(time, state)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L176-L186)

### particula.dynamics.chemistry.process._GasBoxSolver._rk23

*method*

```python
def _rk23(t, y, h, *, end=None)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L192-L207)

### particula.dynamics.chemistry.process._GasBoxSolver._ros2

*method*

```python
def _ros2(t, y, h)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L295-L303)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L305-L344)

### particula.dynamics.chemistry.process._GasBoxSolver._scalar

*method* · *staticmethod*

```python
def _scalar(value, name, positive=True)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L140-L147)

### particula.dynamics.chemistry.process._GasBoxSolver._tolerance

*method* · *staticmethod*

```python
def _tolerance(value, shape, name, positive)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L149-L158)

### particula.dynamics.chemistry.process._GasBoxSolver._trial

*method*

```python
def _trial(h, end)
```

Inherited from: `particula.execution.ode.AdaptiveSolver`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L346-L353)

## particula.dynamics.chemistry.process._advance

*function*

```python
def _advance(ode, duration, settings, label)
```

Count rejected and accepted trials across all segment boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L115-L126)

## particula.dynamics.chemistry.process._control

*function*

```python
def _control(value, name)
```

Reject nonnumeric controls and nonzero inputs lost to rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L15-L39)

## particula.dynamics.chemistry.process._extent_problem

*function*

```python
def _extent_problem(kinetics, net, width, targets)
```

Apply prescribed concentrations to a private stage copy only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L184-L195)

## particula.dynamics.chemistry.process._integrate_gas_extents

*function*

```python
def _integrate_gas_extents(kinetics, initial, fixed, duration, solver, *, segments=None, restart=None)
```

Co-integrate gas and extents in mol/m³ with optional stage targets.

Each segment starts a fresh controller. Cumulative extents and the
accepted rounding errors survive knots and checkpoint continuation.
Targets affect the rate only, never the trial inventory or its carry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L152-L181)

## particula.dynamics.chemistry.process._integrate_problem

*function*

```python
def _integrate_problem(problem, state, duration, settings, label)
```

Apply one trial budget across the full interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L108-L112)

## particula.dynamics.chemistry.process._solver

*function*

```python
def _solver(solver_type, problem, state, settings)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/process.py#L94-L105)
