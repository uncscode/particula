# particula.dynamics.particle_process

*module*

Runnable particle-centric aerosol processes.

Includes condensation and evaporation, coagulation, wall loss, dilution, and
the CPU-only nucleation process.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1-L1)

## particula.dynamics.particle_process._MAX_NUCLEATION_SUB_STEPS

*attribute* · *module attribute*

```python
_MAX_NUCLEATION_SUB_STEPS = 10000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L66-L66)

## particula.dynamics.particle_process.Coagulation

*class*

```python
class Coagulation(_NativeBatchRunnable)
```

Bases: `particula.dynamics.particle_process._NativeBatchRunnable`

Implements a coagulation process for aerosol particles.

Apply a strategy to the held single-box native particle population.
Each equal substep reads the current environment and retains the particle
container. Non-native aggregates reject before strategy dispatch.

**Attributes**

- `coagulation_strategy` — The coagulation strategy used for particle collision calculations.

Methods:
- execute : Perform the coagulation step over a given time interval.
- rate : Calculate the coagulation rate for each particle.

**Examples**

```py title="Example Usage"
import particula as par
coagulation = par.dynamics.Coagulation(
    coagulation_strategy=my_strategy
)
updated_aerosol = coagulation.execute(aerosol, time_step=0.5)
# updated_aerosol now reflects coalesced or aggregated particles
```

> **References**
>
> - [Aerosol Wikipedia](https://en.wikipedia.org/wiki/Aerosol)
> - Seinfeld, J. H. and Pandis, S. N., "Atmospheric Chemistry and
>   Physics: From Air Pollution to Climate Change," Wiley, 2016.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L683-L886)

### particula.dynamics.particle_process.Coagulation._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'coagulation'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L715-L715)

### particula.dynamics.particle_process.Coagulation._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'coagulation_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L714-L714)

### particula.dynamics.particle_process.Coagulation.coagulation_strategy

*attribute* · *instance attribute*

```python
coagulation_strategy = coagulation_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L742-L742)

### particula.dynamics.particle_process.Coagulation.statistical_flank_intervals

*attribute* · *instance attribute*

```python
statistical_flank_intervals = statistical_flank_intervals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L743-L743)

### particula.dynamics.particle_process.Coagulation.statistical_max_events

*attribute* · *instance attribute*

```python
statistical_max_events = statistical_max_events
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L745-L745)

### particula.dynamics.particle_process.Coagulation.statistical_max_pair_evaluations

*attribute* · *instance attribute*

```python
statistical_max_pair_evaluations = statistical_max_pair_evaluations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L746-L746)

### particula.dynamics.particle_process.Coagulation.statistical_sampler

*attribute* · *instance attribute*

```python
statistical_sampler = statistical_sampler
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L744-L744)

### particula.dynamics.particle_process.Coagulation.__init__

*method*

```python
def __init__(coagulation_strategy: CoagulationStrategyABC, *, statistical_flank_intervals=1, statistical_sampler='full_pairs', statistical_max_events=DEFAULT_MAX_EVENTS, statistical_max_pair_evaluations=DEFAULT_MAX_PAIR_EVALUATIONS)
```

Bind the physical kernel and statistical collision work limits.

**Parameters**

- `coagulation_strategy` (`CoagulationStrategyABC`) — Native coagulation mechanism or combination.
- `statistical_flank_intervals` (default: `1`) — Minimum equal-number subdivisions of each original statistical mass flank.
- `statistical_sampler` (default: `'full_pairs'`) — "full_pairs" evaluates all active pairs. "size_first" thins proposals using Brownian size bounds; it supports the native Brownian strategy only.
- `statistical_max_events` (default: `DEFAULT_MAX_EVENTS`) — Maximum accepted collision events per box and substep, including daughter collisions.
- `statistical_max_pair_evaluations` (default: `DEFAULT_MAX_PAIR_EVALUATIONS`) — Maximum number of unordered active cohort pairs in any full-pair calculation or exact rate diagnostic. For size_first execution, it bounds proposed collisions per box per substep, including rejections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L717-L746)

### particula.dynamics.particle_process.Coagulation._execute_box

*method*

```python
def _execute_box(aerosol: Aerosol, time_step: float, sub_steps: int = 1) -> Aerosol
```

Perform the coagulation process over a given time step.

**Parameters**

- `aerosol` (`Aerosol`) — The Aerosol instance to modify.
- `time_step` (`float`) — The total time interval for coagulation.
- `sub_steps` (`int`) (default: `1`) — Number of internal subdivisions for iterative calculation.

**Returns**

- `Aerosol` (`Aerosol`) — The updated aerosol object after the coagulation step.

**Examples**

```py title="Example Coagulation Execution"
updated_aerosol = coagulation.execute(
    aerosol, time_step=0.5, sub_steps=2
)
# The aerosol now reflects changes from particle collisions
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L807-L861)

### particula.dynamics.particle_process.Coagulation._rate_box

*method*

```python
def _rate_box(aerosol: Aerosol) -> Any
```

Compute the coagulation rate for each particle in the aerosol.

**Parameters**

- `aerosol` (`Aerosol`) — The Aerosol instance containing particles.

**Returns**

- (`Any`) — np.ndarray: An array of coagulation rates for each particle, in units related to particle collisions per unit time.

**Examples**

```py title="Coagulation Rate Calculation Example"
rates = coagulation.rate(aerosol)
# rates might look like array([0.1, 0.05, ...])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L863-L886)

### particula.dynamics.particle_process.Coagulation.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0)
```

Advance coagulation on native or weighted statistical particles.

**Parameters**

- `aerosol` — Native particles, gases and box environment.
- `time_step` — Total duration (s).
- `sub_steps` (default: `1`) — Number of equal stochastic substeps.
- `context` (default: `None`) — Optional context for native streams. Statistical particles retain their box-local continuation in the particle checkpoint.
- `time` (default: `0.0`) — Initial physical time (s).

**Returns**

- The input aerosol with completed substeps committed.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L748-L780)

### particula.dynamics.particle_process.Coagulation.rate

*method*

```python
def rate(aerosol)
```

Evaluate the native net rate or the statistical population loss rate.

**Parameters**

- `aerosol` — Current native particles and box environment.

**Returns**

- For statistical particles, signed total number change per box
- (m⁻³ s⁻¹), without consuming random tickets. Other representations
- use their existing per-particle or sectional rate conventions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L782-L805)

### particula.dynamics.particle_process.Coagulation._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L182-L203)

### particula.dynamics.particle_process.Coagulation._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L264-L292)

### particula.dynamics.particle_process.Coagulation._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L254-L262)

### particula.dynamics.particle_process.Coagulation._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L294-L337)

### particula.dynamics.particle_process.Coagulation._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L205-L233)

### particula.dynamics.particle_process.Coagulation._validate_gas_schema

*method*

```python
def _validate_gas_schema(gas)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Reject raw replacements before GasData copying can normalize them.

Only gas-coupled processes require these schemas. Condensation uses
float64 throughout; nucleation allows real numeric molar-mass metadata
but its writable gas inventory must remain float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L235-L252)

### particula.dynamics.particle_process.Coagulation._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L154-L180)

### particula.dynamics.particle_process.Coagulation.__or__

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L282-L303)

### particula.dynamics.particle_process.Coagulation.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, time: float = 0.0) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Root seed for persistent independent process/box streams.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L185-L240)

### particula.dynamics.particle_process.Coagulation.resume

*method*

```python
def resume(checkpoint: SimulationCheckpoint | StatisticalCoagulationCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`SimulationCheckpoint | StatisticalCoagulationCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L242-L280)

## particula.dynamics.particle_process.Dilution

*class*

```python
class Dilution(_NativeBatchRunnable)
```

Bases: `particula.dynamics.particle_process._NativeBatchRunnable`

Apply a dilution strategy over one or more equal substeps.

Each substep delegates aerosol mutation to the configured strategy. The
runnable preserves the input aerosol identity and ignores a strategy's
return value. When configured with the public ``DilutionStrategy``, it
validates concrete aerosol state before its first delegated substep, so
malformed state cannot permit a partial multi-substep update. Compatible
custom strategies retain generic equal-substep delegation and own their
validation and atomicity.

**Parameters**

- `dilution_strategy` (`DilutionStrategyProtocol`) — Public ``DilutionStrategy`` or a compatible custom strategy that reports particle-number rates and applies aerosol dilution steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L985-L1088)

### particula.dynamics.particle_process.Dilution._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'dilution'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1003-L1003)

### particula.dynamics.particle_process.Dilution._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'dilution_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1002-L1002)

### particula.dynamics.particle_process.Dilution.dilution_strategy

*attribute* · *instance attribute*

```python
dilution_strategy = dilution_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1028-L1028)

### particula.dynamics.particle_process.Dilution.__init__

*method*

```python
def __init__(dilution_strategy: DilutionStrategyProtocol)
```

Initialize the dilution runnable.

dilution_strategy: Public ``DilutionStrategy`` or compatible custom
    strategy that applies dilution to an aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1021-L1028)

### particula.dynamics.particle_process.Dilution._execute_box

*method*

```python
def _execute_box(aerosol: Aerosol, time_step: float | np.number, sub_steps: int | np.integer = 1) -> Aerosol
```

Apply dilution as equal, sequential substeps over a total duration.

The runnable validates the total duration and substep count before
calling the strategy. A ``DilutionStrategy`` validates and executes one
preflight before the first equal native substep. Each substep is atomic;
prior successful steps persist if a later step fails.
Custom strategies are not inspected and retain equal-substep delegation
with responsibility for aerosol validation, mutation, and atomicity.

**Parameters**

- `aerosol` (`Aerosol`) — Aerosol to mutate in place.
- `time_step` (`float | np.number`) — Total elapsed time [s], finite and nonnegative.
- `sub_steps` (`int | np.integer`) (default: `1`) — Positive count of equal internal dilution steps.

**Returns**

- (`Aerosol`) — The identical, mutated aerosol instance.

**Raises**

- `ValueError` — If ``sub_steps`` is not a positive integer,
``time_step`` is nonfinite, negative, or nonscalar, or
supported concrete aerosol state is invalid.
- `TypeError` — If ``time_step`` is not numeric or a required supported
concrete aerosol value is not numeric.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1042-L1088)

### particula.dynamics.particle_process.Dilution._rate_box

*method*

```python
def _rate_box(aerosol: Aerosol) -> float | NDArray[np.float64]
```

Delegate particle-number dilution-rate evaluation to the strategy.

**Parameters**

- `aerosol` (`Aerosol`) — Aerosol whose particle concentration is evaluated.

**Returns**

- (`float | NDArray[np.float64]`) — Particle-number concentration rate [1/(m³ s)] with the scalar or
- (`float | NDArray[np.float64]`) — array shape returned by the strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1030-L1040)

### particula.dynamics.particle_process.Dilution.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None)
```

Batch native dilution; retain legacy custom strategy delegation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1005-L1013)

### particula.dynamics.particle_process.Dilution.rate

*method*

```python
def rate(aerosol)
```

Return native batched rates or the custom strategy's own result.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1015-L1019)

### particula.dynamics.particle_process.Dilution._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L182-L203)

### particula.dynamics.particle_process.Dilution._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L264-L292)

### particula.dynamics.particle_process.Dilution._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L254-L262)

### particula.dynamics.particle_process.Dilution._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L294-L337)

### particula.dynamics.particle_process.Dilution._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L205-L233)

### particula.dynamics.particle_process.Dilution._validate_gas_schema

*method*

```python
def _validate_gas_schema(gas)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Reject raw replacements before GasData copying can normalize them.

Only gas-coupled processes require these schemas. Condensation uses
float64 throughout; nucleation allows real numeric molar-mass metadata
but its writable gas inventory must remain float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L235-L252)

### particula.dynamics.particle_process.Dilution._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L154-L180)

### particula.dynamics.particle_process.Dilution.__or__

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L282-L303)

### particula.dynamics.particle_process.Dilution.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, time: float = 0.0) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Root seed for persistent independent process/box streams.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L185-L240)

### particula.dynamics.particle_process.Dilution.resume

*method*

```python
def resume(checkpoint: SimulationCheckpoint | StatisticalCoagulationCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`SimulationCheckpoint | StatisticalCoagulationCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L242-L280)

## particula.dynamics.particle_process.DilutionStrategyProtocol

*class*

```python
class DilutionStrategyProtocol(Protocol)
```

Bases: `Protocol`

Structural contract for strategies compatible with ``Dilution``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L108-L115)

### particula.dynamics.particle_process.DilutionStrategyProtocol.rate

*method*

```python
def rate(aerosol: Aerosol) -> float | NDArray[np.float64]
```

Return the particle-number concentration rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L111-L112)

### particula.dynamics.particle_process.DilutionStrategyProtocol.step

*method*

```python
def step(aerosol: Aerosol, time_step: float) -> Aerosol
```

Apply one dilution step to an aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L114-L115)

## particula.dynamics.particle_process.MassCondensation

*class*

```python
class MassCondensation(_NativeBatchRunnable)
```

Bases: `particula.dynamics.particle_process._NativeBatchRunnable`

Handles the mass condensation process for aerosols.

Apply a strategy to the currently held native particle and gas containers.
Each equal substep reads the current environment and preserves container
identity. Process-owned physics and species maps define the mass transfer;
non-native aggregates reject before strategy dispatch.

**Attributes**

- `condensation_strategy` — The condensation strategy used for mass transfer calculations.

Methods:
- execute : Perform the mass condensation over a specified time step.
- rate : Calculate the mass condensation rate for each particle.

**Examples**

```py title="Example Mass Condensation"
import particula as par
condensation = par.dynamics.MassCondensation(
    condensation_strategy=my_strategy
)
updated_aerosol = condensation.execute(aerosol, time_step=1.0)
# updated_aerosol now reflects condensed mass
```

References:
- [Aerosol Wikipedia](https://en.wikipedia.org/wiki/Aerosol)
- Seinfeld, J. H. and Pandis, S. N., "Atmospheric Chemistry and Physics:
  From Air Pollution to Climate Change," Wiley, 2016.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L482-L680)

### particula.dynamics.particle_process.MassCondensation._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'condensation'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L515-L515)

### particula.dynamics.particle_process.MassCondensation._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'condensation_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L514-L514)

### particula.dynamics.particle_process.MassCondensation.condensation_strategy

*attribute* · *instance attribute*

```python
condensation_strategy = condensation_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L543-L543)

### particula.dynamics.particle_process.MassCondensation.statistical_flank_intervals

*attribute* · *instance attribute*

```python
statistical_flank_intervals = statistical_flank_intervals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L550-L550)

### particula.dynamics.particle_process.MassCondensation.statistical_gpu_rate_mode

*attribute* · *instance attribute*

```python
statistical_gpu_rate_mode = statistical_gpu_rate_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L548-L548)

### particula.dynamics.particle_process.MassCondensation.statistical_water_index

*attribute* · *instance attribute*

```python
statistical_water_index = statistical_water_index
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L549-L549)

### particula.dynamics.particle_process.MassCondensation.__init__

*method*

```python
def __init__(condensation_strategy: CondensationStrategy, *, statistical_water_index=None, statistical_flank_intervals=1, statistical_gpu_rate_mode='full')
```

Initialize the MassCondensation process.

**Parameters**

- `condensation_strategy` (`CondensationStrategy`) — The condensation strategy to use, responsible for calculating mass transfer.
- `statistical_water_index` (default: `None`) — Optional material lane for liquid water in statistical condensation. By default water follows the dry species. All solver material parameters use this order.
- `statistical_flank_intervals` (default: `1`) — Positive number of integration intervals per fitted triangle flank. Refinement increases spatial resolution at a partial evaporation front.
- `statistical_gpu_rate_mode` (default: `'full'`) — GPU proposal evaluation for statistical particles. Use "full" (default) or "interpolated" for guarded single-vapor isothermal evaluation. CPU rates are always full.

**Returns**

- `result` (`None`) — No return value.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L517-L550)

### particula.dynamics.particle_process.MassCondensation._execute_box

*method*

```python
def _execute_box(aerosol: Aerosol, time_step: float, sub_steps: int = 1) -> Aerosol
```

Perform the mass condensation process over a given time step.

**Parameters**

- `aerosol` (`Aerosol`) — The Aerosol instance to modify.
- `time_step` (`float`) — The total time interval for condensation.
- `sub_steps` (`int`) (default: `1`) — Number of subdivisions for iterative calculation.

**Returns**

- (`Aerosol`) — The updated aerosol object after condensation.

**Examples**

```py title="Example Condensation Execution"
updated_aerosol = condensation.execute(
    aerosol, time_step=1.0, sub_steps=2
)
# The aerosol now has reduced/increased particle/gas mass
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L612-L654)

### particula.dynamics.particle_process.MassCondensation._rate_box

*method*

```python
def _rate_box(aerosol: Aerosol) -> Any
```

Compute mass condensation rates for each particle.

**Parameters**

- `aerosol` (`Aerosol`) — The Aerosol instance containing particles and gases.

**Returns**

- (`Any`) — An array of condensation rates for each particle, in units of mass per unit time.

**Examples**

```py title="Rate Calculation Example"
rates = condensation.rate(aerosol)
# rates may look like array([1.2e-12, 4.5e-12, ...])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L656-L680)

### particula.dynamics.particle_process.MassCondensation.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0)
```

Advance fixed-step condensation on ordinary or statistical storage.

**Parameters**

- `aerosol` — Native aggregate, held by identity.
- `time_step` — Total duration (s).
- `sub_steps` (default: `1`) — Number of equal subdivisions.
- `context` (default: `None`) — Optional CPU execution context for logical box streams.
- `time` (default: `0.0`) — Start time (s).

**Returns**

- The original aggregate after the successful substeps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L552-L583)

### particula.dynamics.particle_process.MassCondensation.rate

*method*

```python
def rate(aerosol)
```

Get material mass-rate contributions by box and particle row.

**Parameters**

- `aerosol` — Native aggregate holding the current gas and particles.

**Returns**

- Condensation rates (kg m⁻³ s⁻¹). Statistical columns follow
- the solver material order. Empty rows contribute zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L585-L610)

### particula.dynamics.particle_process.MassCondensation._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L182-L203)

### particula.dynamics.particle_process.MassCondensation._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L264-L292)

### particula.dynamics.particle_process.MassCondensation._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L254-L262)

### particula.dynamics.particle_process.MassCondensation._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L294-L337)

### particula.dynamics.particle_process.MassCondensation._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L205-L233)

### particula.dynamics.particle_process.MassCondensation._validate_gas_schema

*method*

```python
def _validate_gas_schema(gas)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Reject raw replacements before GasData copying can normalize them.

Only gas-coupled processes require these schemas. Condensation uses
float64 throughout; nucleation allows real numeric molar-mass metadata
but its writable gas inventory must remain float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L235-L252)

### particula.dynamics.particle_process.MassCondensation._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L154-L180)

### particula.dynamics.particle_process.MassCondensation.__or__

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L282-L303)

### particula.dynamics.particle_process.MassCondensation.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, time: float = 0.0) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Root seed for persistent independent process/box streams.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L185-L240)

### particula.dynamics.particle_process.MassCondensation.resume

*method*

```python
def resume(checkpoint: SimulationCheckpoint | StatisticalCoagulationCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`SimulationCheckpoint | StatisticalCoagulationCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L242-L280)

## particula.dynamics.particle_process.Nucleation

*class*

```python
class Nucleation(_NativeBatchRunnable)
```

Bases: `particula.dynamics.particle_process._NativeBatchRunnable`

Apply mapped nucleation independently to native resolved boxes.

Source rates and demand planning finalization use densities. The commit
converts event
density to represented counts using the current physical volume. Each
attempted substep is atomic; earlier successful substeps remain applied.
Gas and environment are read from the currently held aerosol every time.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L340-L479)

### particula.dynamics.particle_process.Nucleation._maximum_sub_steps

*attribute* · *class attribute* · *instance attribute*

```python
_maximum_sub_steps = _MAX_NUCLEATION_SUB_STEPS
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L352-L352)

### particula.dynamics.particle_process.Nucleation._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'nucleation'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L351-L351)

### particula.dynamics.particle_process.Nucleation._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L350-L350)

### particula.dynamics.particle_process.Nucleation.commit_config

*attribute* · *instance attribute*

```python
commit_config = commit_config
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L367-L367)

### particula.dynamics.particle_process.Nucleation.source_config

*attribute* · *instance attribute*

```python
source_config = source_config
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L366-L366)

### particula.dynamics.particle_process.Nucleation.__init__

*method*

```python
def __init__(source_config: NucleationSourceConfig, commit_config: NucleationCommitConfig) -> None
```

Bind immutable source selection and count-based commit controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L354-L367)

### particula.dynamics.particle_process.Nucleation._execute_box

*method*

```python
def _execute_box(aerosol: Aerosol, time_step: float | np.number, sub_steps: int | np.integer = 1) -> Aerosol
```

Commit equal sequential source substeps and retain all identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L432-L479)

### particula.dynamics.particle_process.Nucleation._rate

*method*

```python
def _rate(gas: GasData, environment: EnvironmentData) -> float
```

Evaluate the current precursor and optional saturation gate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L410-L425)

### particula.dynamics.particle_process.Nucleation._rate_box

*method*

```python
def _rate_box(aerosol: Aerosol) -> float
```

Return the current potential event density rate [m^-3 s^-1].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L427-L430)

### particula.dynamics.particle_process.Nucleation._state

*method*

```python
def _state(aerosol: Aerosol) -> tuple[ParticleData, GasData, EnvironmentData]
```

Validate current topology and configured injection alignment.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L369-L408)

### particula.dynamics.particle_process.Nucleation._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L182-L203)

### particula.dynamics.particle_process.Nucleation._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L264-L292)

### particula.dynamics.particle_process.Nucleation._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L254-L262)

### particula.dynamics.particle_process.Nucleation._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L294-L337)

### particula.dynamics.particle_process.Nucleation._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L205-L233)

### particula.dynamics.particle_process.Nucleation._validate_gas_schema

*method*

```python
def _validate_gas_schema(gas)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Reject raw replacements before GasData copying can normalize them.

Only gas-coupled processes require these schemas. Condensation uses
float64 throughout; nucleation allows real numeric molar-mass metadata
but its writable gas inventory must remain float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L235-L252)

### particula.dynamics.particle_process.Nucleation._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L154-L180)

### particula.dynamics.particle_process.Nucleation.__or__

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L282-L303)

### particula.dynamics.particle_process.Nucleation.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Inherited from: `particula.runnable.RunnableABC`

Advance every box, committing atomically after each process substep.

Contexts own independent logical-box random streams. Completed substeps
remain committed if a later one fails. Custom subclasses overriding
this method retain responsibility for their own execution semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L95-L152)

### particula.dynamics.particle_process.Nucleation.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, time: float = 0.0) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Root seed for persistent independent process/box streams.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L185-L240)

### particula.dynamics.particle_process.Nucleation.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate detached box hooks and retain a leading box axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L78-L93)

### particula.dynamics.particle_process.Nucleation.resume

*method*

```python
def resume(checkpoint: SimulationCheckpoint | StatisticalCoagulationCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`SimulationCheckpoint | StatisticalCoagulationCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L242-L280)

## particula.dynamics.particle_process.NucleationCommitConfig

*class* · *dataclass*

```python
class NucleationCommitConfig(_SourceCommitControls)
```

Bases: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

Immutable per-box controls for CPU nucleation source commits.

The record owns read-only float64 copies of its rank-one sidecars.
The runnable checks their batch length and commits each substep
through the particle-source transaction.

**Parameters**

- `maximum_slot_weight` (`float`) — Positive maximum represented events per slot: represented counts for native Nucleation.
- `source_charge` (`float`) — Finite dimensionless elementary-charge count assigned to activated source slots.
- `exhaustion_controls` (`ExhaustionControls`) — Immutable fixed-capacity policy controls.
- `requested_scale` (`NDArray[np.float64]`) — Requested representative-volume scale per box.
- `minimum_scale` (`NDArray[np.float64]`) — Minimum allowed representative-volume scale per box.
- `minimum_volume` (`NDArray[np.float64]`) — Minimum representative volume per box [m³].
- `radius_cubed_relative_error` (`float`) (default: `1.0`) — Allowed resampling radius-cubed error.
- `mean_radius_relative_error` (`float`) (default: `1.0`) — Allowed resampling mean-radius error.
- `surface_relative_error` (`float`) (default: `1.0`) — Allowed resampling surface-area error.
- `diversity_absolute_error` (`float`) (default: `1.0`) — Allowed resampling diversity error.

**Raises**

- `TypeError` — If a scalar control, tolerance, exhaustion control, or
sidecar type is invalid.
- `ValueError` — If a scalar or tolerance is outside its allowed domain, or
a sidecar is not rank one.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L118-L145)

### particula.dynamics.particle_process.NucleationCommitConfig.diversity_absolute_error

*attribute* · *class attribute* · *instance attribute*

```python
diversity_absolute_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L443-L443)

### particula.dynamics.particle_process.NucleationCommitConfig.exhaustion_controls

*attribute* · *instance attribute*

```python
exhaustion_controls: ExhaustionControls
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L436-L436)

### particula.dynamics.particle_process.NucleationCommitConfig.maximum_slot_weight

*attribute* · *instance attribute*

```python
maximum_slot_weight: float
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L434-L434)

### particula.dynamics.particle_process.NucleationCommitConfig.mean_radius_relative_error

*attribute* · *class attribute* · *instance attribute*

```python
mean_radius_relative_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L441-L441)

### particula.dynamics.particle_process.NucleationCommitConfig.minimum_scale

*attribute* · *instance attribute*

```python
minimum_scale: NDArray[np.float64]
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L438-L438)

### particula.dynamics.particle_process.NucleationCommitConfig.minimum_volume

*attribute* · *instance attribute*

```python
minimum_volume: NDArray[np.float64]
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L439-L439)

### particula.dynamics.particle_process.NucleationCommitConfig.radius_cubed_relative_error

*attribute* · *class attribute* · *instance attribute*

```python
radius_cubed_relative_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L440-L440)

### particula.dynamics.particle_process.NucleationCommitConfig.requested_scale

*attribute* · *instance attribute*

```python
requested_scale: NDArray[np.float64]
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L437-L437)

### particula.dynamics.particle_process.NucleationCommitConfig.source_charge

*attribute* · *instance attribute*

```python
source_charge: float
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L435-L435)

### particula.dynamics.particle_process.NucleationCommitConfig.surface_relative_error

*attribute* · *class attribute* · *instance attribute*

```python
surface_relative_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L442-L442)

### particula.dynamics.particle_process.NucleationCommitConfig.__init__

*method*

```python
def __init__(maximum_slot_weight: float, source_charge: float, exhaustion_controls: ExhaustionControls, requested_scale: NDArray[np.float64], minimum_scale: NDArray[np.float64], minimum_volume: NDArray[np.float64], radius_cubed_relative_error: float = 1.0, mean_radius_relative_error: float = 1.0, surface_relative_error: float = 1.0, diversity_absolute_error: float = 1.0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L0-L0)

### particula.dynamics.particle_process.NucleationCommitConfig.__post_init__

*method*

```python
def __post_init__() -> None
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

Validate commit controls and copy per-box arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L445-L477)

## particula.dynamics.particle_process.WallLoss

*class*

```python
class WallLoss(_NativeBatchRunnable)
```

Bases: `particula.dynamics.particle_process._NativeBatchRunnable`

Apply wall loss strategy to aerosol particles.

Supports discrete, continuous PDF, and particle-resolved distributions via
the configured wall loss strategy. The total ``time_step`` is split across
``sub_steps``. Native strategies reject oversized steps before writing;
the runnable clamps concentrations after successful strategy delegation.

> **Example**
>
> >>> import particula as par
> >>> strategy = par.dynamics.SphericalWallLossStrategy(
> ...     wall_eddy_diffusivity=0.001,
> ...     chamber_radius=0.5,
> ...     distribution_type="discrete",
> ... )
> >>> wall_loss = par.dynamics.WallLoss(
> ...     wall_loss_strategy=strategy,
> ... )
> >>> _ = wall_loss.execute(aerosol, time_step=1.0, sub_steps=2)

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L889-L982)

### particula.dynamics.particle_process.WallLoss._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'wall_loss'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L911-L911)

### particula.dynamics.particle_process.WallLoss._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'wall_loss_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L910-L910)

### particula.dynamics.particle_process.WallLoss.wall_loss_strategy

*attribute* · *instance attribute*

```python
wall_loss_strategy = wall_loss_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L921-L921)

### particula.dynamics.particle_process.WallLoss.__init__

*method*

```python
def __init__(wall_loss_strategy: WallLossStrategy)
```

Create a wall loss runnable.

**Parameters**

- `wall_loss_strategy` (`WallLossStrategy`) — Strategy that provides wall loss rates and updates particle concentrations for the configured distribution type.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L913-L921)

### particula.dynamics.particle_process.WallLoss._clamp_non_negative

*method*

```python
def _clamp_non_negative(particle: ParticleData) -> None
```

Clamp particle concentrations to non-negative values.

**Parameters**

- `particle` (`ParticleData`) — Particle object whose concentration is clipped in place.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L923-L929)

### particula.dynamics.particle_process.WallLoss._execute_box

*method*

```python
def _execute_box(aerosol: Aerosol, time_step: float, sub_steps: int = 1) -> Aerosol
```

Apply wall loss over the provided time step.

Concentrations are clamped to remain non-negative after each
sub-step.

**Parameters**

- `aerosol` (`Aerosol`) — Aerosol instance to update.
- `time_step` (`float`) — Total simulation interval in seconds.
- `sub_steps` (`int`) (default: `1`) — Number of internal steps used to split ``time_step``.

**Returns**

- (`Aerosol`) — Aerosol with updated particle concentrations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L931-L964)

### particula.dynamics.particle_process.WallLoss._rate_box

*method*

```python
def _rate_box(aerosol: Aerosol) -> Any
```

Return the wall loss rate for the aerosol particles.

**Parameters**

- `aerosol` (`Aerosol`) — Aerosol instance containing particles to evaluate.

**Returns**

- (`Any`) — Array of wall loss rates matching the particle representation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L966-L982)

### particula.dynamics.particle_process.WallLoss._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L182-L203)

### particula.dynamics.particle_process.WallLoss._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L264-L292)

### particula.dynamics.particle_process.WallLoss._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L254-L262)

### particula.dynamics.particle_process.WallLoss._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L294-L337)

### particula.dynamics.particle_process.WallLoss._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L205-L233)

### particula.dynamics.particle_process.WallLoss._validate_gas_schema

*method*

```python
def _validate_gas_schema(gas)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Reject raw replacements before GasData copying can normalize them.

Only gas-coupled processes require these schemas. Condensation uses
float64 throughout; nucleation allows real numeric molar-mass metadata
but its writable gas inventory must remain float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L235-L252)

### particula.dynamics.particle_process.WallLoss._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L154-L180)

### particula.dynamics.particle_process.WallLoss.__or__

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L282-L303)

### particula.dynamics.particle_process.WallLoss.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Inherited from: `particula.runnable.RunnableABC`

Advance every box, committing atomically after each process substep.

Contexts own independent logical-box random streams. Completed substeps
remain committed if a later one fails. Custom subclasses overriding
this method retain responsibility for their own execution semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L95-L152)

### particula.dynamics.particle_process.WallLoss.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, time: float = 0.0) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Root seed for persistent independent process/box streams.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L185-L240)

### particula.dynamics.particle_process.WallLoss.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate detached box hooks and retain a leading box axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L78-L93)

### particula.dynamics.particle_process.WallLoss.resume

*method*

```python
def resume(checkpoint: SimulationCheckpoint | StatisticalCoagulationCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`SimulationCheckpoint | StatisticalCoagulationCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L242-L280)

## particula.dynamics.particle_process._NativeBatchRunnable

*class*

```python
class _NativeBatchRunnable(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Bind native single-box strategies to the shared batch transaction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L148-L337)

### particula.dynamics.particle_process._NativeBatchRunnable._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L152-L152)

### particula.dynamics.particle_process._NativeBatchRunnable._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L151-L151)

### particula.dynamics.particle_process._NativeBatchRunnable._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L182-L203)

### particula.dynamics.particle_process._NativeBatchRunnable._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L264-L292)

### particula.dynamics.particle_process._NativeBatchRunnable._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L254-L262)

### particula.dynamics.particle_process._NativeBatchRunnable._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L294-L337)

### particula.dynamics.particle_process._NativeBatchRunnable._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L205-L233)

### particula.dynamics.particle_process._NativeBatchRunnable._validate_gas_schema

*method*

```python
def _validate_gas_schema(gas)
```

Reject raw replacements before GasData copying can normalize them.

Only gas-coupled processes require these schemas. Condensation uses
float64 throughout; nucleation allows real numeric molar-mass metadata
but its writable gas inventory must remain float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L235-L252)

### particula.dynamics.particle_process._NativeBatchRunnable._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L154-L180)

### particula.dynamics.particle_process._NativeBatchRunnable.__or__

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L282-L303)

### particula.dynamics.particle_process._NativeBatchRunnable._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L181-L183)

### particula.dynamics.particle_process._NativeBatchRunnable._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L173-L175)

### particula.dynamics.particle_process._NativeBatchRunnable.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Inherited from: `particula.runnable.RunnableABC`

Advance every box, committing atomically after each process substep.

Contexts own independent logical-box random streams. Completed substeps
remain committed if a later one fails. Custom subclasses overriding
this method retain responsibility for their own execution semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L95-L152)

### particula.dynamics.particle_process._NativeBatchRunnable.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, time: float = 0.0) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Root seed for persistent independent process/box streams.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L185-L240)

### particula.dynamics.particle_process._NativeBatchRunnable.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate detached box hooks and retain a leading box axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L78-L93)

### particula.dynamics.particle_process._NativeBatchRunnable.resume

*method*

```python
def resume(checkpoint: SimulationCheckpoint | StatisticalCoagulationCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedSimulation | PreparedStatisticalCoagulation
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`SimulationCheckpoint | StatisticalCoagulationCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedSimulation | PreparedStatisticalCoagulation`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedSimulation | PreparedStatisticalCoagulation`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L242-L280)

## particula.dynamics.particle_process._native_duration

*function*

```python
def _native_duration(time_step: object, sub_steps: object) -> float
```

Validate equal-substep controls before any native process mutation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L97-L105)

## particula.dynamics.particle_process._native_process_state

*function*

```python
def _native_process_state(aerosol: Aerosol) -> tuple[ParticleData, GasData, float, float]
```

Read and validate the currently held single-box native process state.

This boundary never creates a facade or caches aggregate references.
Scientific strategies additionally validate their own physical inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L69-L94)
