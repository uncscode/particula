# particula.dynamics.particle_process

*module*

Runnable particle-centric aerosol processes.

Includes condensation and evaporation, coagulation, wall loss, dilution, and
the CPU-only nucleation process.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1-L1)

## particula.dynamics.particle_process._ALGORITHM_MODES

*attribute* · *module attribute*

```python
_ALGORITHM_MODES = ('optimized', 'reference')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L81-L81)

## particula.dynamics.particle_process._CONDENSATION_ALGORITHM_MODES

*attribute* · *module attribute*

```python
_CONDENSATION_ALGORITHM_MODES = ('optimized', 'reference', 'mixed_precision')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L93-L93)

## particula.dynamics.particle_process._CONDENSATION_METHODS

*attribute* · *module attribute*

```python
_CONDENSATION_METHODS = growth._bindings((MassCondensation), 'execute', 'rate', '_execute_steps', '_use_fast_cpu_rates', '_execute_box', '_rate_box', '_advance_box', '_box_worker', '_prepare_commit')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1068-L1079)

## particula.dynamics.particle_process._FIXED_CONDENSATION_LAWS

*attribute* · *module attribute*

```python
_FIXED_CONDENSATION_LAWS = (CondensationIsothermal, CondensationIsothermalStaggered, CondensationLatentHeat)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L645-L649)

## particula.dynamics.particle_process._MAX_NUCLEATION_SUB_STEPS

*attribute* · *module attribute*

```python
_MAX_NUCLEATION_SUB_STEPS = 10000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L80-L80)

## particula.dynamics.particle_process._NATIVE_COAGULATION_RATE_HOOKS

*attribute* · *module attribute*

```python
_NATIVE_COAGULATION_RATE_HOOKS = {name: getattr(Coagulation, name) for name in ('rate', '_rate_box', '_box_worker', '_validate_batch', '_validate_gas_schema')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1362-L1371)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1082-L1350)

### particula.dynamics.particle_process.Coagulation._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'coagulation'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1114-L1114)

### particula.dynamics.particle_process.Coagulation._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'coagulation_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1113-L1113)

### particula.dynamics.particle_process.Coagulation.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1165-L1165)

### particula.dynamics.particle_process.Coagulation.coagulation_strategy

*attribute* · *instance attribute*

```python
coagulation_strategy = coagulation_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1164-L1164)

### particula.dynamics.particle_process.Coagulation.statistical_flank_intervals

*attribute* · *instance attribute*

```python
statistical_flank_intervals = statistical_flank_intervals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1166-L1166)

### particula.dynamics.particle_process.Coagulation.statistical_max_batch_size

*attribute* · *class attribute* · *instance attribute*

```python
statistical_max_batch_size = statistical_max_batch_size
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1168-L1168)

### particula.dynamics.particle_process.Coagulation.statistical_max_events

*attribute* · *instance attribute*

```python
statistical_max_events = statistical_max_events
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1169-L1169)

### particula.dynamics.particle_process.Coagulation.statistical_max_pair_evaluations

*attribute* · *instance attribute*

```python
statistical_max_pair_evaluations = statistical_max_pair_evaluations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1170-L1170)

### particula.dynamics.particle_process.Coagulation.statistical_sampler

*attribute* · *instance attribute*

```python
statistical_sampler = statistical_sampler
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1167-L1167)

### particula.dynamics.particle_process.Coagulation._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.particle_process.Coagulation.__init__

*method*

```python
def __init__(coagulation_strategy: CoagulationStrategyABC, *, algorithm_mode: str = 'optimized', statistical_flank_intervals=1, statistical_sampler='full_pairs', statistical_max_batch_size: int = 1, statistical_max_events=DEFAULT_MAX_EVENTS, statistical_max_pair_evaluations=DEFAULT_MAX_PAIR_EVALUATIONS)
```

Bind the physical kernel, algorithm mode, and statistical limits.

**Parameters**

- `coagulation_strategy` (`CoagulationStrategyABC`) — Native coagulation mechanism or combination.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode for native NumPy CPU and device-resident GPU evaluation: ``"optimized"`` (default, algebraically equivalent fast path with per-particle transport reuse, exact zero-charge-product limits, and symmetric tiled evaluation) or ``"reference"`` (textbook implementation for readability, auditing, and exact pre-optimization comparison).
- `statistical_flank_intervals` (default: `1`) — Minimum equal-number subdivisions of each original statistical mass flank.
- `statistical_sampler` (default: `'full_pairs'`) — "full_pairs" evaluates all active pairs. "size_first" thins proposals using Brownian size bounds; it supports the native Brownian strategy only.
- `statistical_max_batch_size` (`int`) (default: `1`) — Maximum physical pairs per event (1 to 2**53). Values above one opt into approximate grouped full_pairs jumps on NumPy and Warp. They preserve instantaneous mean loss but change fluctuations and can shift later means. Check convergence as the cap decreases to one.
- `statistical_max_events` (default: `DEFAULT_MAX_EVENTS`) — Maximum accepted collision events per box and substep, including daughter collisions.
- `statistical_max_pair_evaluations` (default: `DEFAULT_MAX_PAIR_EVALUATIONS`) — Maximum number of unordered active cohort pairs in any full-pair calculation or exact rate diagnostic. For size_first execution, it bounds proposed collisions per box per substep, including rejections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1118-L1170)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1242-L1306)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1308-L1350)

### particula.dynamics.particle_process.Coagulation._validate_statistical_batch_size

*method*

```python
def _validate_statistical_batch_size(statistical=False)
```

Reject unsupported grouping before dispatch or prepared planning.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1172-L1189)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1191-L1219)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1221-L1240)

### particula.dynamics.particle_process.Coagulation._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L222-L249)

### particula.dynamics.particle_process.Coagulation._box_worker

*method*

```python
def _box_worker(box, boxes, transaction, *, clone=copy)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L310-L338)

### particula.dynamics.particle_process.Coagulation._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L300-L308)

### particula.dynamics.particle_process.Coagulation._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L347-L390)

### particula.dynamics.particle_process.Coagulation._record_latent_heat

*method*

```python
def _record_latent_heat(energies)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Stage heat on private runners and publish only on live owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L340-L345)

### particula.dynamics.particle_process.Coagulation._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L251-L279)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L281-L298)

### particula.dynamics.particle_process.Coagulation._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L194-L220)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.particle_process.Coagulation._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.particle_process.Coagulation.prepare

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

### particula.dynamics.particle_process.Coagulation.resume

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1521-L1696)

### particula.dynamics.particle_process.Dilution._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'dilution'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1539-L1539)

### particula.dynamics.particle_process.Dilution._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'dilution_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1538-L1538)

### particula.dynamics.particle_process.Dilution.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = _validate_algorithm_mode(algorithm_mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1634-L1634)

### particula.dynamics.particle_process.Dilution.dilution_strategy

*attribute* · *instance attribute*

```python
dilution_strategy = dilution_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1633-L1633)

### particula.dynamics.particle_process.Dilution.last_statistical_sink

*attribute* · *instance attribute*

```python
last_statistical_sink = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1636-L1636)

### particula.dynamics.particle_process.Dilution.statistical_survival

*attribute* · *instance attribute*

```python
statistical_survival = validate_survival(statistical_survival)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1635-L1635)

### particula.dynamics.particle_process.Dilution._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.particle_process.Dilution.__init__

*method*

```python
def __init__(dilution_strategy: DilutionStrategyProtocol, *, algorithm_mode: str = 'optimized', statistical_survival='expected')
```

Initialize the dilution runnable.

**Parameters**

- `dilution_strategy` (`DilutionStrategyProtocol`) — Public dilution strategy or compatible custom strategy for native aerosol data.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, fused expected survival and block-cooperative sink reduction) or ``"reference"`` (textbook implementation).
- `statistical_survival` (default: `'expected'`) — "expected" for fractional survival or "binomial" for independent physical-member survival.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1613-L1636)

### particula.dynamics.particle_process.Dilution._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Account once for net loss, including overridden strategy steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1550-L1558)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1650-L1696)

### particula.dynamics.particle_process.Dilution._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Derive retired slots from net loss across the staged boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1541-L1548)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1638-L1648)

### particula.dynamics.particle_process.Dilution.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None)
```

Batch native dilution or delegate to a custom strategy.

A nested native runnable cannot take over an active box's additive
removal ledger. Delegate to a strategy step inside an override.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1560-L1593)

### particula.dynamics.particle_process.Dilution.rate

*method*

```python
def rate(aerosol)
```

Return native batched rates or the custom strategy's own result.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1595-L1611)

### particula.dynamics.particle_process.Dilution._box_worker

*method*

```python
def _box_worker(box, boxes, transaction, *, clone=copy)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L310-L338)

### particula.dynamics.particle_process.Dilution._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L300-L308)

### particula.dynamics.particle_process.Dilution._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L347-L390)

### particula.dynamics.particle_process.Dilution._record_latent_heat

*method*

```python
def _record_latent_heat(energies)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Stage heat on private runners and publish only on live owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L340-L345)

### particula.dynamics.particle_process.Dilution._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L251-L279)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L281-L298)

### particula.dynamics.particle_process.Dilution._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L194-L220)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.particle_process.Dilution.prepare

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

### particula.dynamics.particle_process.Dilution.resume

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

## particula.dynamics.particle_process.DilutionStrategyProtocol

*class*

```python
class DilutionStrategyProtocol(Protocol)
```

Bases: `Protocol`

Structural contract for strategies compatible with ``Dilution``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L148-L155)

### particula.dynamics.particle_process.DilutionStrategyProtocol.rate

*method*

```python
def rate(aerosol: Aerosol) -> float | NDArray[np.float64]
```

Return the particle-number concentration rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L151-L152)

### particula.dynamics.particle_process.DilutionStrategyProtocol.step

*method*

```python
def step(aerosol: Aerosol, time_step: float) -> Aerosol
```

Apply one dilution step to an aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L154-L155)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L738-L1065)

### particula.dynamics.particle_process.MassCondensation._gas_roundoff

*attribute* · *class attribute* · *instance attribute*

```python
_gas_roundoff: NDArray[np.float64] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L772-L772)

### particula.dynamics.particle_process.MassCondensation._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'condensation'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L771-L771)

### particula.dynamics.particle_process.MassCondensation._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'condensation_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L770-L770)

### particula.dynamics.particle_process.MassCondensation._underflow_carry

*attribute* · *class attribute* · *instance attribute*

```python
_underflow_carry: list[UnderflowCarry] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L773-L773)

### particula.dynamics.particle_process.MassCondensation.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = _validate_condensation_algorithm_mode(algorithm_mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L806-L808)

### particula.dynamics.particle_process.MassCondensation.condensation_strategy

*attribute* · *instance attribute*

```python
condensation_strategy = condensation_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L805-L805)

### particula.dynamics.particle_process.MassCondensation.statistical_flank_intervals

*attribute* · *instance attribute*

```python
statistical_flank_intervals = statistical_flank_intervals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L810-L810)

### particula.dynamics.particle_process.MassCondensation.statistical_water_index

*attribute* · *instance attribute*

```python
statistical_water_index = statistical_water_index
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L809-L809)

### particula.dynamics.particle_process.MassCondensation._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.particle_process.MassCondensation.__init__

*method*

```python
def __init__(condensation_strategy: CondensationStrategy, *, algorithm_mode: str = 'optimized', statistical_water_index=None, statistical_flank_intervals=1)
```

Initialize the MassCondensation process.

**Parameters**

- `condensation_strategy` (`CondensationStrategy`) — The condensation strategy to use, responsible for calculating mass transfer.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode for CPU and device-resident GPU evaluation: ``"optimized"`` (default, algebraically equivalent FP64 fast path), ``"reference"`` (textbook multi-stage implementation for auditing and A/B benchmarking), or ``"mixed_precision"`` (opt-in FP32 geometry/transport/Kelvin with exact FP64 composition, pressure difference, and conservative inventory updates).
- `statistical_water_index` (default: `None`) — Optional material lane for liquid water in statistical condensation. By default water follows the dry species. All solver material parameters use this order.
- `statistical_flank_intervals` (default: `1`) — Positive number of integration intervals per fitted triangle flank. Refinement increases spatial resolution at a partial evaporation front.

**Returns**

- `result` (`None`) — No return value.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L775-L810)

### particula.dynamics.particle_process.MassCondensation._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Share only this box's carry with its staged worker.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L895-L911)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L981-L1039)

### particula.dynamics.particle_process.MassCondensation._execute_steps

*method*

```python
def _execute_steps(aerosol, time_step, sub_steps, context, time)
```

Dispatch ordinary or statistical steps with call-local scratch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L862-L893)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1041-L1065)

### particula.dynamics.particle_process.MassCondensation._use_fast_cpu_rates

*method*

```python
def _use_fast_cpu_rates(aerosol: Aerosol) -> bool
```

Apply the same physics and precision checks to rate and execute.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L913-L945)

### particula.dynamics.particle_process.MassCondensation.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0)
```

Advance fixed-step condensation on ordinary or statistical storage.

With gas updates enabled, built-in fixed steps carry gas rounding
errors between substeps and staggered batches of this call. This
includes subclasses that inherit the execution and copy hooks.
Each new call starts from the supplied concentrations.

**Parameters**

- `aerosol` — Native aggregate, held by identity.
- `time_step` — Total duration (s).
- `sub_steps` (default: `1`) — Number of equal subdivisions.
- `context` (default: `None`) — Optional CPU execution context for logical box streams.
- `time` (default: `0.0`) — Start time (s).

**Returns**

- The original aggregate after the successful substeps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L812-L860)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L947-L979)

### particula.dynamics.particle_process.MassCondensation._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L222-L249)

### particula.dynamics.particle_process.MassCondensation._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L300-L308)

### particula.dynamics.particle_process.MassCondensation._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L347-L390)

### particula.dynamics.particle_process.MassCondensation._record_latent_heat

*method*

```python
def _record_latent_heat(energies)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Stage heat on private runners and publish only on live owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L340-L345)

### particula.dynamics.particle_process.MassCondensation._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L251-L279)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L281-L298)

### particula.dynamics.particle_process.MassCondensation._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L194-L220)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.particle_process.MassCondensation._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.particle_process.MassCondensation.prepare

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

### particula.dynamics.particle_process.MassCondensation.resume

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

## particula.dynamics.particle_process.Nucleation

*class*

```python
class Nucleation(_NativeBatchRunnable)
```

Bases: `particula.dynamics.particle_process._NativeBatchRunnable`

Apply mapped nucleation to resolved or statistical parcels.

Source rates and demand planning finalization use densities. The commit
converts event
density to represented counts using the current physical volume. Each
attempted substep is atomic; earlier successful substeps remain applied.
Gas and environment are read from the currently held aerosol every time.

**Attributes**

- `last_statistical_source` — Admitted physical number, dry species kg, liquid water kg and elementary charge by box, summed over the committed substeps of the latest statistical call. Zero-duration calls record a zero ledger. A first-substep failure retains the previous ledger; a later failure retains this call's committed sum.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L393-L642)

### particula.dynamics.particle_process.Nucleation._gas_carry

*attribute* · *class attribute* · *instance attribute*

```python
_gas_carry: list[_GasCarry] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L413-L413)

### particula.dynamics.particle_process.Nucleation._maximum_sub_steps

*attribute* · *class attribute* · *instance attribute*

```python
_maximum_sub_steps = _MAX_NUCLEATION_SUB_STEPS
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L412-L412)

### particula.dynamics.particle_process.Nucleation._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'nucleation'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L411-L411)

### particula.dynamics.particle_process.Nucleation._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L410-L410)

### particula.dynamics.particle_process.Nucleation.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = _validate_algorithm_mode(algorithm_mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L445-L445)

### particula.dynamics.particle_process.Nucleation.commit_config

*attribute* · *instance attribute*

```python
commit_config = commit_config
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L444-L444)

### particula.dynamics.particle_process.Nucleation.last_statistical_source

*attribute* · *instance attribute*

```python
last_statistical_source = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L446-L446)

### particula.dynamics.particle_process.Nucleation.prescribed_saturation

*attribute* · *instance attribute*

```python
prescribed_saturation = prescribed_saturation
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L436-L436)

### particula.dynamics.particle_process.Nucleation.source_config

*attribute* · *instance attribute*

```python
source_config = source_config
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L443-L443)

### particula.dynamics.particle_process.Nucleation._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.particle_process.Nucleation.__init__

*method*

```python
def __init__(source_config: NucleationSourceConfig, commit_config: NucleationCommitConfig, *, algorithm_mode: str = 'optimized', prescribed_saturation: bool = False) -> None
```

Bind source selection, mode and commit controls.

**Parameters**

- `source_config` (`NucleationSourceConfig`) — Potential rate, precursor and gas mapping.
- `commit_config` (`NucleationCommitConfig`) — Slot and volume controls for source admission.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Prepared source implementation.
- `prescribed_saturation` (`bool`) (default: `False`) — Use the supplied environment ratio even across gas changes in a cycle. Otherwise a saturation gate requires a condensation vapor law in managed cycles. Direct rate and execute calls always use the supplied environment.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L415-L446)

### particula.dynamics.particle_process.Nucleation._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Reuse only this box's rounding errors across detached substeps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L495-L500)

### particula.dynamics.particle_process.Nucleation._execute_box

*method*

```python
def _execute_box(aerosol: Aerosol, time_step: float | np.number, sub_steps: int | np.integer = 1) -> Aerosol
```

Commit equal sequential source substeps and retain all identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L589-L642)

### particula.dynamics.particle_process.Nucleation._rate

*method*

```python
def _rate(gas: GasData, environment: EnvironmentData) -> float
```

Evaluate the current precursor and optional saturation gate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L566-L582)

### particula.dynamics.particle_process.Nucleation._rate_box

*method*

```python
def _rate_box(aerosol: Aerosol) -> float
```

Return the current potential event density rate [m^-3 s^-1].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L584-L587)

### particula.dynamics.particle_process.Nucleation._state

*method*

```python
def _state(aerosol: Aerosol) -> tuple[ParticleData, GasData, EnvironmentData]
```

Validate current topology and configured injection alignment.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L525-L564)

### particula.dynamics.particle_process.Nucleation.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0)
```

Advance gas-backed birth on resolved or statistical particles.

Resolved substeps carry gas rounding errors within this call.
Each new call starts from the supplied gas concentrations.

**Parameters**

- `aerosol` — Native particle, gas and environment state.
- `time_step` — Full interval in seconds.
- `sub_steps` (default: `1`) — Equal subdivisions, each committed atomically.
- `context` (default: `None`) — Optional native CPU context.
- `time` (default: `0.0`) — Absolute starting time (s).

**Returns**

- The aerosol after the committed substeps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L448-L493)

### particula.dynamics.particle_process.Nucleation.rate

*method*

```python
def rate(aerosol)
```

Return potential formation rate per box (particles m⁻³ s⁻¹).

**Parameters**

- `aerosol` — Current native aerosol and full gas mixture.

**Returns**

- The potential rate before gas scarcity or slot admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L502-L523)

### particula.dynamics.particle_process.Nucleation._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L222-L249)

### particula.dynamics.particle_process.Nucleation._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L300-L308)

### particula.dynamics.particle_process.Nucleation._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L347-L390)

### particula.dynamics.particle_process.Nucleation._record_latent_heat

*method*

```python
def _record_latent_heat(energies)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Stage heat on private runners and publish only on live owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L340-L345)

### particula.dynamics.particle_process.Nucleation._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L251-L279)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L281-L298)

### particula.dynamics.particle_process.Nucleation._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L194-L220)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.particle_process.Nucleation._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.particle_process.Nucleation.prepare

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

### particula.dynamics.particle_process.Nucleation.resume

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L158-L185)

### particula.dynamics.particle_process.NucleationCommitConfig.diversity_absolute_error

*attribute* · *class attribute* · *instance attribute*

```python
diversity_absolute_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L490-L490)

### particula.dynamics.particle_process.NucleationCommitConfig.exhaustion_controls

*attribute* · *instance attribute*

```python
exhaustion_controls: ExhaustionControls
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L483-L483)

### particula.dynamics.particle_process.NucleationCommitConfig.maximum_slot_weight

*attribute* · *instance attribute*

```python
maximum_slot_weight: float
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L481-L481)

### particula.dynamics.particle_process.NucleationCommitConfig.mean_radius_relative_error

*attribute* · *class attribute* · *instance attribute*

```python
mean_radius_relative_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L488-L488)

### particula.dynamics.particle_process.NucleationCommitConfig.minimum_scale

*attribute* · *instance attribute*

```python
minimum_scale: NDArray[np.float64]
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L485-L485)

### particula.dynamics.particle_process.NucleationCommitConfig.minimum_volume

*attribute* · *instance attribute*

```python
minimum_volume: NDArray[np.float64]
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L486-L486)

### particula.dynamics.particle_process.NucleationCommitConfig.radius_cubed_relative_error

*attribute* · *class attribute* · *instance attribute*

```python
radius_cubed_relative_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L487-L487)

### particula.dynamics.particle_process.NucleationCommitConfig.requested_scale

*attribute* · *instance attribute*

```python
requested_scale: NDArray[np.float64]
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L484-L484)

### particula.dynamics.particle_process.NucleationCommitConfig.source_charge

*attribute* · *instance attribute*

```python
source_charge: float
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L482-L482)

### particula.dynamics.particle_process.NucleationCommitConfig.surface_relative_error

*attribute* · *class attribute* · *instance attribute*

```python
surface_relative_error: float = 1.0
```

Inherited from: `particula.dynamics.nucleation.particle_source._SourceCommitControls`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L489-L489)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/nucleation/particle_source.py#L492-L524)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1374-L1518)

### particula.dynamics.particle_process.WallLoss._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'wall_loss'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1396-L1396)

### particula.dynamics.particle_process.WallLoss._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute = 'wall_loss_strategy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1395-L1395)

### particula.dynamics.particle_process.WallLoss.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = _validate_algorithm_mode(algorithm_mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1419-L1419)

### particula.dynamics.particle_process.WallLoss.last_statistical_sink

*attribute* · *instance attribute*

```python
last_statistical_sink = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1421-L1421)

### particula.dynamics.particle_process.WallLoss.statistical_survival

*attribute* · *instance attribute*

```python
statistical_survival = validate_survival(statistical_survival)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1420-L1420)

### particula.dynamics.particle_process.WallLoss.wall_loss_strategy

*attribute* · *instance attribute*

```python
wall_loss_strategy = wall_loss_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1418-L1418)

### particula.dynamics.particle_process.WallLoss._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.particle_process.WallLoss.__init__

*method*

```python
def __init__(wall_loss_strategy: WallLossStrategy, *, algorithm_mode: str = 'optimized', statistical_survival='expected')
```

Bind the chamber strategy, algorithm mode, and survival law.

**Parameters**

- `wall_loss_strategy` (`WallLossStrategy`) — Chamber geometry and effective loss coefficient.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, per-box gas transport reuse, fused expected survival, and block-cooperative sink reduction) or ``"reference"`` (textbook per-slot implementation for auditing and A/B benchmarking).
- `statistical_survival` (default: `'expected'`) — "expected" for continuous physical weights or "binomial" for independent survival of integral flank counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1398-L1421)

### particula.dynamics.particle_process.WallLoss._clamp_non_negative

*method*

```python
def _clamp_non_negative(particle: ParticleData) -> None
```

Clamp particle concentrations to non-negative values.

**Parameters**

- `particle` (`ParticleData`) — Particle object whose concentration is clipped in place.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1459-L1465)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1467-L1500)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1502-L1518)

### particula.dynamics.particle_process.WallLoss.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0)
```

Advance chamber survival and publish statistical sink totals.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1423-L1442)

### particula.dynamics.particle_process.WallLoss.rate

*method*

```python
def rate(aerosol)
```

Return native slot rates or statistical number loss per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1444-L1457)

### particula.dynamics.particle_process.WallLoss._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L222-L249)

### particula.dynamics.particle_process.WallLoss._box_worker

*method*

```python
def _box_worker(box, boxes, transaction, *, clone=copy)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L310-L338)

### particula.dynamics.particle_process.WallLoss._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L300-L308)

### particula.dynamics.particle_process.WallLoss._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L347-L390)

### particula.dynamics.particle_process.WallLoss._record_latent_heat

*method*

```python
def _record_latent_heat(energies)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

Stage heat on private runners and publish only on live owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L340-L345)

### particula.dynamics.particle_process.WallLoss._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L251-L279)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L281-L298)

### particula.dynamics.particle_process.WallLoss._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.dynamics.particle_process._NativeBatchRunnable`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L194-L220)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.particle_process.WallLoss._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.particle_process.WallLoss.prepare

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

### particula.dynamics.particle_process.WallLoss.resume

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

## particula.dynamics.particle_process._NativeBatchRunnable

*class*

```python
class _NativeBatchRunnable(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Bind native single-box strategies to the shared batch transaction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L188-L390)

### particula.dynamics.particle_process._NativeBatchRunnable._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = ''
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L192-L192)

### particula.dynamics.particle_process._NativeBatchRunnable._strategy_attribute

*attribute* · *class attribute* · *instance attribute*

```python
_strategy_attribute: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L191-L191)

### particula.dynamics.particle_process._NativeBatchRunnable._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.particle_process._NativeBatchRunnable._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Update field sinks using the exact native count change.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L222-L249)

### particula.dynamics.particle_process._NativeBatchRunnable._box_worker

*method*

```python
def _box_worker(box, boxes, transaction, *, clone=copy)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L310-L338)

### particula.dynamics.particle_process._NativeBatchRunnable._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L300-L308)

### particula.dynamics.particle_process._NativeBatchRunnable._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L347-L390)

### particula.dynamics.particle_process._NativeBatchRunnable._record_latent_heat

*method*

```python
def _record_latent_heat(energies)
```

Stage heat on private runners and publish only on live owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L340-L345)

### particula.dynamics.particle_process._NativeBatchRunnable._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L251-L279)

### particula.dynamics.particle_process._NativeBatchRunnable._validate_gas_schema

*method*

```python
def _validate_gas_schema(gas)
```

Reject raw replacements before GasData copying can normalize them.

Only gas-coupled processes require these schemas. Condensation uses
float64 throughout; nucleation allows real numeric molar-mass metadata
but its writable gas inventory must remain float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L281-L298)

### particula.dynamics.particle_process._NativeBatchRunnable._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L194-L220)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.particle_process._NativeBatchRunnable._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.dynamics.particle_process._NativeBatchRunnable._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.particle_process._NativeBatchRunnable._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L178-L231)

### particula.dynamics.particle_process._NativeBatchRunnable.prepare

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

### particula.dynamics.particle_process._NativeBatchRunnable.rate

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

### particula.dynamics.particle_process._NativeBatchRunnable.resume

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

## particula.dynamics.particle_process._condensation_snapshot

*function*

```python
def _condensation_snapshot(owner)
```

Give a private runner independent attribute bindings, including slots.

An execution snapshot needs the live runtime law even when serialization
omits it. Keep referenced physics and random streams shared until the
normal box worker stages them.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L652-L667)

## particula.dynamics.particle_process._condensation_stage

*function*

```python
def _condensation_stage(owner)
```

Keep the original copy source through nested diagnostic stages.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L670-L674)

## particula.dynamics.particle_process._condensation_worker_copy

*function*

```python
def _condensation_worker_copy(owner)
```

Run the copy protocol on the original owner and isolate its result.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L677-L682)

## particula.dynamics.particle_process._inherits_condensation_hooks

*function*

```python
def _inherits_condensation_hooks(owner, base, *hooks)
```

Check inherited execution without invoking custom descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L685-L703)

## particula.dynamics.particle_process._is_statistical_coagulation

*function*

```python
def _is_statistical_coagulation(aerosol)
```

Mask particle-property access during population-type dispatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L1353-L1358)

## particula.dynamics.particle_process._native_duration

*function*

```python
def _native_duration(time_step: object, sub_steps: object) -> float
```

Validate equal-substep controls before any native process mutation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L137-L145)

## particula.dynamics.particle_process._native_process_state

*function*

```python
def _native_process_state(aerosol: Aerosol) -> tuple[ParticleData, GasData, float, float]
```

Read and validate the currently held single-box native process state.

This boundary never creates a facade or caches aggregate references.
Scientific strategies additionally validate their own physical inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L109-L134)

## particula.dynamics.particle_process._uses_condensation_carry

*function*

```python
def _uses_condensation_carry(process)
```

Keep custom execution and copy hooks on their original owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L706-L735)

## particula.dynamics.particle_process._validate_algorithm_mode

*function*

```python
def _validate_algorithm_mode(algorithm_mode: object) -> str
```

Validate an implementation mode selector for CPU/GPU execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L84-L90)

## particula.dynamics.particle_process._validate_condensation_algorithm_mode

*function*

```python
def _validate_condensation_algorithm_mode(algorithm_mode: object) -> str
```

Validate an implementation mode selector for fixed-step condensation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/particle_process.py#L96-L106)
