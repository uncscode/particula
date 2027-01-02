# particula.equilibria

*module*

Thermodynamic and chemical equilibria utilities.

This module exposes the equilibria Strategy–Builder–Factory–Runnable
surface plus legacy helper functions for backward compatibility.
Recommended usage is via the strategy or factory interfaces; legacy
function shortcuts remain available but emit deprecation warnings.

**Classes**

- `EquilibriaStrategy` — Abstract base class for equilibria strategies.
- `LiquidVaporPartitioningStrategy` — Liquid-vapor partitioning strategy.
- `EquilibriumResult` — Result dataclass for equilibrium calculations.
- `PhaseConcentrations` — Dataclass for phase concentration data.
- `LiquidVaporPartitioningBuilder` — Builder for partitioning strategies.
- `EquilibriaFactory` — Factory for equilibria strategies.
- `Equilibria` — Runnable wrapper for equilibria strategies.

Functions (legacy):
    liquid_vapor_partitioning: Direct partitioning calculation (legacy).
    get_properties_for_liquid_vapor_partitioning: Legacy property helper.
    liquid_vapor_obj_function: Objective function for partitioning (legacy).

> **References**
>
> Gorkowski, K., Preston, T. C., & Zuend, A. (2019).
> Relative-humidity-dependent organic aerosol thermodynamics via an
> efficient reduced-complexity model. Atmospheric Chemistry and
> Physics, 19(19), 13383-13407.
> https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/__init__.py#L1-L1)

## particula.equilibria.Equilibria

*class*

```python
class Equilibria(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Re-exported from: `particula.equilibria.equilibria`

Execute an equilibria strategy within the runnable interface.

**Parameters**

- `strategy` (`EquilibriaStrategy`) — Concrete ``EquilibriaStrategy`` used to solve equilibrium.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L66-L291)

### particula.equilibria.Equilibria.species_layout

*attribute* · *instance attribute*

```python
species_layout = species_layout
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L92-L92)

### particula.equilibria.Equilibria.species_options

*attribute* · *instance attribute*

```python
species_options = dict(species_options or {})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L93-L93)

### particula.equilibria.Equilibria.strategy

*attribute* · *instance attribute*

```python
strategy = strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L91-L91)

### particula.equilibria.Equilibria._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.equilibria.Equilibria.__init__

*method*

```python
def __init__(strategy: EquilibriaStrategy, *, species_layout=None, species_options=None) -> None
```

Initialize with the provided equilibria strategy.

**Parameters**

- `strategy` (`EquilibriaStrategy`) — Concrete ``EquilibriaStrategy`` used during execution.
- `species_layout` (default: `None`) — Optional mapping of physical species to native particle lanes for one equilibrating population per box.
- `species_options` (default: `None`) — Gas reactions, solids, surface parameters and execution settings for the closed physical species solver.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L73-L93)

### particula.equilibria.Equilibria._apply_attribute_result

*method* · *staticmethod*

```python
def _apply_attribute_result(aerosol: Aerosol, result: Any) -> Aerosol
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L276-L283)

### particula.equilibria.Equilibria._apply_equilibrium_result

*method*

```python
def _apply_equilibrium_result(aerosol: Aerosol, result: Any) -> Aerosol
```

Apply strategy results to the aerosol or attach for downstream use.

Accepts either an updated ``Aerosol`` instance, a mapping/struct with
recognizable concentration fields, or raises when ``None`` is returned.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L217-L256)

### particula.equilibria.Equilibria._apply_mapping_result

*method* · *staticmethod*

```python
def _apply_mapping_result(aerosol: Aerosol, result: Mapping[str, Any]) -> Aerosol
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L265-L274)

### particula.equilibria.Equilibria._attach_equilibrium_result_dataclass

*method* · *staticmethod*

```python
def _attach_equilibrium_result_dataclass(aerosol: Aerosol, result: EquilibriumResult) -> Aerosol
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L258-L263)

### particula.equilibria.Equilibria._attach_phase_concentrations

*method* · *staticmethod*

```python
def _attach_phase_concentrations(aerosol: Aerosol, result: PhaseConcentrations) -> Aerosol
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L285-L291)

### particula.equilibria.Equilibria._extract_partitioning_inputs

*method*

```python
def _extract_partitioning_inputs(aerosol: Aerosol) -> dict[str, Any]
```

Extract required inputs for partitioning strategies.

Looks for a ``partitioning_inputs`` mapping on the aerosol first. If
absent, falls back to attributes of the aerosol itself. Raises with a
clear message when a required field is unavailable to keep failures
explicit during testing.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L167-L215)

### particula.equilibria.Equilibria.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Run equilibria over the provided time step.

**Parameters**

- `aerosol` (`Aerosol`) — Aerosol state passed to the strategy and updated in place.
- `time_step` (`float`) — Simulation interval in seconds.
- `sub_steps` (`int`) (default: `1`) — Number of sub-divisions of ``time_step``. Must be > 0.
- `context` (default: `None`) — Unsupported; must be None.
- `time` (`float`) (default: `0.0`) — Finite simulation start time in seconds. Equilibrium is time independent; this argument supports timed composition.

**Returns**

- (`Aerosol`) — The updated aerosol after equilibrium application.

**Raises**

- `ValueError` — If ``sub_steps`` is not positive.
- `AttributeError` — When required partitioning inputs are missing.
- `TypeError` — If the strategy returns ``None``.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L100-L165)

### particula.equilibria.Equilibria.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Return the strategy identifier for non-rate processes.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria.py#L95-L98)

### particula.equilibria.Equilibria.__or__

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

### particula.equilibria.Equilibria._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.equilibria.Equilibria._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.equilibria.Equilibria._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.equilibria.Equilibria._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.equilibria.Equilibria._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.equilibria.Equilibria._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.equilibria.Equilibria._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.equilibria.Equilibria._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.equilibria.Equilibria._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.equilibria.Equilibria.prepare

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

### particula.equilibria.Equilibria.resume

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

## particula.equilibria.EquilibriaFactory

*class*

```python
class EquilibriaFactory(StrategyFactoryABC[BuilderType, EquilibriaStrategy])
```

Bases: ``

Re-exported from: `particula.equilibria.equilibria_factories`

Factory for equilibria strategies.

Builds equilibria strategies using registered builders and the
:class:`StrategyFactoryABC` workflow.

> **Supported strategy types**
>
> - "liquid_vapor": ``LiquidVaporPartitioningStrategy`` for BAT or a
>   configured mixture activity model.

**Examples**

```pycon
>>> factory = EquilibriaFactory()
>>> strategy = factory.get_strategy("liquid_vapor")
>>> strategy.water_activity
0.5
```

```pycon
>>> strategy = factory.get_strategy(
...     "liquid_vapor", parameters={"water_activity": 0.75}
... )
>>> strategy.water_activity
0.75
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_factories.py#L36-L110)

### particula.equilibria.EquilibriaFactory.get_builders

*method*

```python
def get_builders() -> Dict[str, BuilderType]
```

Return available equilibria builders keyed by strategy name.

**Returns**

- (`Dict[str, BuilderType]`) — Dict[str, BuilderType]: Mapping of strategy type to builder.

**Examples**

```pycon
>>> factory = EquilibriaFactory()
>>> builders = factory.get_builders()
>>> "liquid_vapor" in builders
True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_factories.py#L59-L73)

### particula.equilibria.EquilibriaFactory.get_strategy

*method*

```python
def get_strategy(strategy_type: str, parameters: Optional[Dict[str, Any]] = None) -> LiquidVaporPartitioningStrategy
```

Create an equilibria strategy using its corresponding builder.

**Parameters**

- `strategy_type` (`str`) — Name of the strategy to build. Case-insensitive. Supported: "liquid_vapor".
- `parameters` (`Optional[Dict[str, Any]]`) (default: `None`) — Optional parameter mapping for the builder. Optional keys are water_activity and activity_model. With a mixture model, omitting water_activity closes the water budget.

**Returns**

- (`LiquidVaporPartitioningStrategy`) — Built equilibria strategy instance.

**Raises**

- `ValueError` — If ``strategy_type`` is unknown or parameters are
invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_factories.py#L75-L110)

## particula.equilibria.EquilibriaStrategy

*class*

```python
class EquilibriaStrategy(ABC)
```

Bases: `ABC`

Re-exported from: `particula.equilibria.equilibria_strategies`

Abstract base class for equilibria strategies.

Equilibria strategies compute thermodynamic equilibrium states given
system conditions. Concrete implementations may solve liquid-vapor,
solid-liquid, or other phase equilibria problems.

**Examples**

```pycon
>>> import numpy as np
>>> class CustomEquilibria(EquilibriaStrategy):
...     def solve(self, *args, **kwargs):
...         return kwargs["equilibrium_result"]
>>> strategy = CustomEquilibria()
>>> strategy.get_name()
'CustomEquilibria'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L96-L119)

### particula.equilibria.EquilibriaStrategy.get_name

*method*

```python
def get_name() -> str
```

Return a stable strategy identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L117-L119)

### particula.equilibria.EquilibriaStrategy.solve

*method* · *abstract*

```python
def solve(*args, **kwargs) -> Any
```

Solve for equilibrium with the inputs of the configured model.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L113-L115)

## particula.equilibria.EquilibriumResult

*class* · *dataclass*

```python
class EquilibriumResult
```

Re-exported from: `particula.equilibria.equilibria_strategies`

Result of an equilibria calculation.

**Attributes**

- `alpha_phase` (`PhaseConcentrations`) — Concentrations in the alpha (water-rich) phase.
- `beta_phase` (`Optional[PhaseConcentrations]`) — Concentrations in the beta (organic-rich) phase. ``None`` when no beta phase is present.
- `partition_coefficients` (`NDArray[np.float64]`) — Species partition coefficients [-].
- `water_content` (`tuple[float, float]`) — Water content for (alpha, beta) phases [µg/m³].
- `error` (`float`) — Squared residual of a partition coefficient update.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L57-L74)

### particula.equilibria.EquilibriumResult.alpha_phase

*attribute* · *instance attribute*

```python
alpha_phase: PhaseConcentrations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L70-L70)

### particula.equilibria.EquilibriumResult.beta_phase

*attribute* · *instance attribute*

```python
beta_phase: Optional[PhaseConcentrations]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L71-L71)

### particula.equilibria.EquilibriumResult.error

*attribute* · *instance attribute*

```python
error: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L74-L74)

### particula.equilibria.EquilibriumResult.partition_coefficients

*attribute* · *instance attribute*

```python
partition_coefficients: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L72-L72)

### particula.equilibria.EquilibriumResult.water_content

*attribute* · *instance attribute*

```python
water_content: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L73-L73)

### particula.equilibria.EquilibriumResult.__init__

*method*

```python
def __init__(alpha_phase: PhaseConcentrations, beta_phase: Optional[PhaseConcentrations], partition_coefficients: NDArray[np.float64], water_content: tuple[float, float], error: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L0-L0)

## particula.equilibria.LiquidVaporPartitioningBuilder

*class*

```python
class LiquidVaporPartitioningBuilder(BuilderABC)
```

Bases: `particula.abc_builder.BuilderABC`

Re-exported from: `particula.equilibria.equilibria_builders`

Builder for :class:`LiquidVaporPartitioningStrategy`.

Supports fluent configuration with validation for water activity and
deterministic parameter handling for factory usage.

**Examples**

```pycon
>>> builder = LiquidVaporPartitioningBuilder()
>>> strategy = builder.set_water_activity(0.8).build()
>>> strategy.water_activity
0.8
```

```pycon
>>> builder = LiquidVaporPartitioningBuilder()
>>> strategy = builder.set_parameters({"water_activity": 0.65}).build()
>>> strategy.water_activity
0.65
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L17-L114)

### particula.equilibria.LiquidVaporPartitioningBuilder._activity_model

*attribute* · *instance attribute*

```python
_activity_model = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L38-L38)

### particula.equilibria.LiquidVaporPartitioningBuilder._explicit_water

*attribute* · *instance attribute*

```python
_explicit_water = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L39-L39)

### particula.equilibria.LiquidVaporPartitioningBuilder._water_activity

*attribute* · *instance attribute*

```python
_water_activity: float | None = 0.5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L40-L40)

### particula.equilibria.LiquidVaporPartitioningBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.equilibria.LiquidVaporPartitioningBuilder.__init__

*method*

```python
def __init__() -> None
```

Initialize builder with default water activity.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L35-L40)

### particula.equilibria.LiquidVaporPartitioningBuilder.build

*method*

```python
def build() -> LiquidVaporPartitioningStrategy
```

Build the configured :class:`LiquidVaporPartitioningStrategy`.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L104-L114)

### particula.equilibria.LiquidVaporPartitioningBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Ensure builder is ready to build a strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L98-L102)

### particula.equilibria.LiquidVaporPartitioningBuilder.set_activity_model

*method*

```python
def set_activity_model(model) -> Self
```

Use a mixture activity provider for gas/liquid partitioning.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L61-L64)

### particula.equilibria.LiquidVaporPartitioningBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict[str, Any]) -> Self
```

Set parameters from a dictionary with strict key validation.

Accept a BAT water activity or a configured activity model.
Unknown keys, including
unit-suffixed variants, raise ``ValueError`` to keep behavior
deterministic for factories.

**Parameters**

- `parameters` (`dict[str, Any]`) — Parameter dictionary.

**Returns**

- (`Self`) — Self for method chaining.

**Raises**

- `ValueError` — If an unknown key is provided or value is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L66-L96)

### particula.equilibria.LiquidVaporPartitioningBuilder.set_water_activity

*method*

```python
def set_water_activity(value: float) -> Self
```

Set the target water activity.

**Parameters**

- `value` (`float`) — Water activity in range [0, 1].

**Returns**

- (`Self`) — Self for method chaining.

**Raises**

- `ValueError` — If ``value`` is outside the inclusive [0, 1] range.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_builders.py#L42-L59)

### particula.equilibria.LiquidVaporPartitioningBuilder.check_keys

*method*

```python
def check_keys(parameters: dict[str, Any]) -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if the keys are present and valid.

**Parameters**

- `parameters` (`dict[str, Any]`) — The parameters dictionary to check.

**Raises**

- `ValueError` — If any required key is missing or if trying to set
an invalid parameter.

**Examples**

```py
builder = Builder()
builder.check_keys({
    "parameter1": 1,
    "parameter2": 2,
})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L53-L94)

## particula.equilibria.LiquidVaporPartitioningStrategy

*class*

```python
class LiquidVaporPartitioningStrategy(EquilibriaStrategy)
```

Bases: `particula.equilibria.equilibria_strategies.EquilibriaStrategy`

Re-exported from: `particula.equilibria.equilibria_strategies`

Liquid-vapor partitioning equilibrium strategy.

The built-in BAT model divides each condensed organic between alpha
and beta using its own binary mixture with water. Crossing a miscibility
limit can put a semivolatile and its seed in separate liquids even
when dry. The solver balances mass for that allocation without testing
whether a single liquid is more stable or averaging the two predictions.

**Parameters**

- `water_activity` (`float | None`) (default: `None`) — Target water activity in [0, 1]. BAT defaults to 0.5.
- `activity_model` (`object | None`) (default: `None`) — Mixture model with its own partitioning rules. Omit to use BAT.

**Examples**

Lower only the semivolatile's O:C across the limit. Each row gives
water activity, O:C and condensed organic mass excluding water
(µg/m³). The seed stays in alpha as the semivolatile moves to beta.

```pycon
>>> import numpy as np
>>> from particula.equilibria import LiquidVaporPartitioningStrategy
>>> inventory = np.array([2.0, 6.0])  # seed and semivolatile, µg/m³
>>> for aw in (0.0, 0.3):
...     for oc in (0.335294, 0.335292):
...         result = LiquidVaporPartitioningStrategy(aw).solve(
...             c_star_j_dry=np.array([0.0, 5.0]),  # µg/m³
...             concentration_organic_matter=inventory,
...             molar_mass=np.full(2, 200.0),  # g/mol
...             oxygen2carbon=np.array([0.8, oc]),
...             density=np.full(2, 1400.0),  # kg/m³
...         )
...         organic = inventory * result.partition_coefficients
...         print(aw, oc, f"{organic.sum():.4f}")
0.0 0.335294 5.0000
0.0 0.335292 3.0000
0.3 0.335294 5.8084
0.3 0.335292 4.1277
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L128-L460)

### particula.equilibria.LiquidVaporPartitioningStrategy.activity_model

*attribute* · *instance attribute*

```python
activity_model = activity_model
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L184-L184)

### particula.equilibria.LiquidVaporPartitioningStrategy.mixture_water_activity

*attribute* · *instance attribute*

```python
mixture_water_activity = water_activity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L172-L172)

### particula.equilibria.LiquidVaporPartitioningStrategy.water_activity

*attribute* · *instance attribute*

```python
water_activity = float(water_activity)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L179-L179)

### particula.equilibria.LiquidVaporPartitioningStrategy.__init__

*method*

```python
def __init__(water_activity: float | None = None, *, activity_model=None) -> None
```

Initialize the strategy with the requested water activity.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L167-L184)

### particula.equilibria.LiquidVaporPartitioningStrategy._convert_to_result

*method*

```python
def _convert_to_result(alpha: PhaseOutput, beta: Optional[PhaseOutput], system: SystemOutput, error_value: float) -> EquilibriumResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L343-L384)

### particula.equilibria.LiquidVaporPartitioningStrategy._extract_error

*method* · *staticmethod*

```python
def _extract_error(system: SystemOutput, fit_result: OptimizeResult) -> float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L451-L460)

### particula.equilibria.LiquidVaporPartitioningStrategy._is_valid_phase_output

*method* · *staticmethod*

```python
def _is_valid_phase_output(phase: Sequence[object]) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L447-L449)

### particula.equilibria.LiquidVaporPartitioningStrategy._mixture_result

*method*

```python
def _mixture_result(bulk, inventories) -> MixtureEquilibriumResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L402-L445)

### particula.equilibria.LiquidVaporPartitioningStrategy._to_phase

*method*

```python
def _to_phase(phase: PhaseOutput) -> PhaseConcentrations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L386-L400)

### particula.equilibria.LiquidVaporPartitioningStrategy.solve

*method*

```python
def solve(c_star_j_dry: NDArray[np.float64] | None = None, concentration_organic_matter: NDArray[np.float64] | None = None, molar_mass: NDArray[np.float64] | None = None, oxygen2carbon: NDArray[np.float64] | None = None, density: NDArray[np.float64] | None = None, partition_coefficient_guess: Optional[NDArray[np.float64]] = None, **mixture_inputs) -> EquilibriumResult | SpeciesEquilibrium
```

Solve for liquid-vapor equilibrium.

For the built-in BAT model, supply nonempty arrays of shape (n,)
in the same order for all n organic species. Multiply each species'
total organic mass concentration by its returned partition coefficient
to obtain its particle-phase organic mass concentration.

With ``citations.collect()``, a successful built-in solve records
the mass balance for positive organic inventory. An absent volatile
species can still have a BAT-dependent partition coefficient. Its
BAT fits are excluded from balance citations because its mass is
zero. Collect a separate phase property query to credit every row.
Configured providers use their own equilibrium methods and are
outside this attribution.

**Parameters**

- `c_star_j_dry` (`NDArray[np.float64] | None`) (default: `None`) — Dry pure-liquid saturation concentrations [µg/m³]. BAT applies the activity coefficients and molar masses.
- `concentration_organic_matter` (`NDArray[np.float64] | None`) (default: `None`) — Total organic mass concentration of each species, gas plus particle [µg/m³], excluding water.
- `molar_mass` (`NDArray[np.float64] | None`) (default: `None`) — Organic molar masses [g/mol].
- `oxygen2carbon` (`NDArray[np.float64] | None`) (default: `None`) — Atomic oxygen-to-carbon ratios [-].
- `density` (`NDArray[np.float64] | None`) (default: `None`) — Organic material densities [kg/m³].
- `partition_coefficient_guess` (`Optional[NDArray[np.float64]]`) (default: `None`) — Optional partition coefficients [-] retained for compatibility. BAT checks the shape (n,) but brackets the liquid mole balances without using the values.
- `**mixture_inputs` (`Any`) (default: `{}`) — For a configured activity model only. Omit the BAT arrays and pass `temperature` [K] with either `species_inventory` or both `inventories` and `saturation_concentrations`. For `species_inventory`, leave `water_activity=None` when constructing the strategy so the water reservoir is closed.

**Raises**

- `TypeError` — If required BAT inputs are missing or the two input
interfaces are mixed.
- `ValueError` — If BAT arrays are empty or differ in length, the
guess has the wrong shape, species or phase properties fail
validation, or water activity is prescribed with
`species_inventory`.
- `RuntimeError` — If a BAT balance fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L216-L341)

### particula.equilibria.LiquidVaporPartitioningStrategy.get_name

*method*

```python
def get_name() -> str
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriaStrategy`

Return a stable strategy identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L117-L119)

## particula.equilibria.MixtureEquilibriumResult

*class* · *dataclass*

```python
class MixtureEquilibriumResult(EquilibriumResult)
```

Bases: `particula.equilibria.equilibria_strategies.EquilibriumResult`

Re-exported from: `particula.equilibria.equilibria_strategies`

Whole-mixture bulk equilibrium with material lanes in declaration order.

Concentrations and water exchange use µg/m³. Relative humidity is a ratio.
The liquids record holds the phase-resolved AIOMFAC chemistry, or None
when the condensed state is dry or the entire inventory is gaseous.
Inspect solid_liquid for crystal and residual ion masses.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L77-L93)

### particula.equilibria.MixtureEquilibriumResult.gas_concentrations

*attribute* · *instance attribute*

```python
gas_concentrations: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L88-L88)

### particula.equilibria.MixtureEquilibriumResult.liquids

*attribute* · *instance attribute*

```python
liquids: object | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L87-L87)

### particula.equilibria.MixtureEquilibriumResult.phase_component_names

*attribute* · *instance attribute*

```python
phase_component_names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L93-L93)

### particula.equilibria.MixtureEquilibriumResult.relative_humidity

*attribute* · *instance attribute*

```python
relative_humidity: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L89-L89)

### particula.equilibria.MixtureEquilibriumResult.solid_liquid

*attribute* · *instance attribute*

```python
solid_liquid: object | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L92-L92)

### particula.equilibria.MixtureEquilibriumResult.vapor_residual

*attribute* · *instance attribute*

```python
vapor_residual: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L91-L91)

### particula.equilibria.MixtureEquilibriumResult.water_exchanged

*attribute* · *instance attribute*

```python
water_exchanged: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L90-L90)

### particula.equilibria.MixtureEquilibriumResult.alpha_phase

*attribute* · *instance attribute*

```python
alpha_phase: PhaseConcentrations
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L70-L70)

### particula.equilibria.MixtureEquilibriumResult.beta_phase

*attribute* · *instance attribute*

```python
beta_phase: Optional[PhaseConcentrations]
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L71-L71)

### particula.equilibria.MixtureEquilibriumResult.error

*attribute* · *instance attribute*

```python
error: float
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L74-L74)

### particula.equilibria.MixtureEquilibriumResult.partition_coefficients

*attribute* · *instance attribute*

```python
partition_coefficients: NDArray[np.float64]
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L72-L72)

### particula.equilibria.MixtureEquilibriumResult.water_content

*attribute* · *instance attribute*

```python
water_content: tuple[float, float]
```

Inherited from: `particula.equilibria.equilibria_strategies.EquilibriumResult`

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L73-L73)

### particula.equilibria.MixtureEquilibriumResult.__init__

*method*

```python
def __init__(alpha_phase: PhaseConcentrations, beta_phase: Optional[PhaseConcentrations], partition_coefficients: NDArray[np.float64], water_content: tuple[float, float], error: float, liquids: object | None, gas_concentrations: NDArray[np.float64], relative_humidity: float, water_exchanged: float, vapor_residual: float, solid_liquid: object | None, phase_component_names: tuple[str, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L0-L0)

## particula.equilibria.PhaseConcentrations

*class* · *dataclass*

```python
class PhaseConcentrations
```

Re-exported from: `particula.equilibria.equilibria_strategies`

Concentrations in a single phase.

**Attributes**

- `species_concentrations` (`NDArray[np.float64]`) — Species concentrations (organic + aqueous) in the phase [µg/m³].
- `water_concentration` (`float`) — Total aqueous concentration in the phase [µg/m³].
- `total_concentration` (`float`) — Total concentration (organic + water) [µg/m³].

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L41-L54)

### particula.equilibria.PhaseConcentrations.species_concentrations

*attribute* · *instance attribute*

```python
species_concentrations: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L52-L52)

### particula.equilibria.PhaseConcentrations.total_concentration

*attribute* · *instance attribute*

```python
total_concentration: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L54-L54)

### particula.equilibria.PhaseConcentrations.water_concentration

*attribute* · *instance attribute*

```python
water_concentration: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L53-L53)

### particula.equilibria.PhaseConcentrations.__init__

*method*

```python
def __init__(species_concentrations: NDArray[np.float64], water_concentration: float, total_concentration: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/equilibria_strategies.py#L0-L0)

## particula.equilibria.get_properties_for_liquid_vapor_partitioning

*function*

```python
def get_properties_for_liquid_vapor_partitioning(*args, **kwargs)
```

Legacy property helper for liquid-vapor partitioning.

Emits a :class:`DeprecationWarning` and delegates to the partitioning
implementation. Prefer the strategy interfaces for new code.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/__init__.py#L65-L79)

## particula.equilibria.liquid_vapor_obj_function

*function*

```python
def liquid_vapor_obj_function(*args, **kwargs)
```

Legacy objective function for liquid-vapor partitioning.

Emits a :class:`DeprecationWarning` and delegates to the partitioning
implementation. Prefer the strategy interfaces for new code.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/__init__.py#L82-L94)

## particula.equilibria.liquid_vapor_partitioning

*function*

```python
def liquid_vapor_partitioning(*args, **kwargs)
```

Legacy shortcut for direct liquid-vapor partitioning.

Emits a :class:`DeprecationWarning` and delegates to the partitioning
implementation. Prefer :class:`LiquidVaporPartitioningStrategy` or
:class:`Equilibria` for new code.

[View source](https://github.com/uncscode/particula/blob/main/particula/equilibria/__init__.py#L49-L62)

**Modules**

- `particula.equilibria._capture`
- `particula.equilibria.equilibria`
- `particula.equilibria.equilibria_builders`
- `particula.equilibria.equilibria_factories`
- `particula.equilibria.equilibria_strategies`
- `particula.equilibria.partitioning`
