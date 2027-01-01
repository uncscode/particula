# particula.execution.prepared_processes

*module*

Translate supported native runnables into immutable resident process plans.

Host validation finishes before any state upload. Compilers then allocate only
the selected process resources and retain the existing direct-kernel enqueue
delegates. User-defined strategies never receive an inferred GPU equivalent.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L1-L1)

## particula.execution.prepared_processes._BuiltinAdapter

*class* · *dataclass*

```python
class _BuiltinAdapter
```

Pair admitted native planning with resource-only preparation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L122-L151)

### particula.execution.prepared_processes._BuiltinAdapter.compiler

*attribute* · *instance attribute*

```python
compiler: Callable[[_ProcessPlan, BuiltinPreparationContext], Callable[[], object]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L127-L129)

### particula.execution.prepared_processes._BuiltinAdapter.planner

*attribute* · *instance attribute*

```python
planner: Callable[[Any, Aerosol], _ProcessPlan]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L126-L126)

### particula.execution.prepared_processes._BuiltinAdapter.__init__

*method*

```python
def __init__(planner: Callable[[Any, Aerosol], _ProcessPlan], compiler: Callable[[_ProcessPlan, BuiltinPreparationContext], Callable[[], object]]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L0-L0)

### particula.execution.prepared_processes._BuiltinAdapter.plan

*method*

```python
def plan(process: Any, aerosol: Aerosol) -> _ProcessPlan
```

Keep exact native validation ahead of all GPU allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L131-L134)

### particula.execution.prepared_processes._BuiltinAdapter.prepare

*method*

```python
def prepare(plan: _ProcessPlan, context: BuiltinPreparationContext) -> PreparedOperation
```

Retain the launch handler and fixed native resources explicitly.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L136-L151)

## particula.execution.prepared_processes._ProcessPlan

*class* · *dataclass*

```python
class _ProcessPlan
```

Own normalized scalar/tuple configuration independent of CPU objects.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L25-L35)

### particula.execution.prepared_processes._ProcessPlan.family

*attribute* · *instance attribute*

```python
family: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L29-L29)

### particula.execution.prepared_processes._ProcessPlan.parameters

*attribute* · *class attribute* · *instance attribute*

```python
parameters: tuple[tuple[str, Any], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L30-L30)

### particula.execution.prepared_processes._ProcessPlan.values

*property*

```python
values: dict[str, Any]
```

Make setup-only keyword arguments from the immutable plan.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L33-L35)

### particula.execution.prepared_processes._ProcessPlan.__init__

*method*

```python
def __init__(family: str, parameters: tuple[tuple[str, Any], ...] = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L0-L0)

## particula.execution.prepared_processes._builtin_adapters_by_family

*function*

```python
def _builtin_adapters_by_family() -> dict[str, _BuiltinAdapter]
```

Resolve normalized families without changing scientific admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L154-L193)

## particula.execution.prepared_processes._builtin_registry

*function*

```python
def _builtin_registry() -> ProcessRegistry[_BuiltinAdapter]
```

Build exact-type native adapters using the common registry contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L196-L257)

## particula.execution.prepared_processes._compile_coagulation

*function*

```python
def _compile_coagulation(plan, context: BuiltinPreparationContext)
```

Retain the common collision sampler with optional ion rate work.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L627-L732)

## particula.execution.prepared_processes._compile_dilution

*function*

```python
def _compile_dilution(plan: _ProcessPlan, context: BuiltinPreparationContext)
```

Bind the native exponential dilution operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L545-L566)

## particula.execution.prepared_processes._compile_process

*function*

```python
def _compile_process(plan: _ProcessPlan, context: BuiltinPreparationContext)
```

Prepare a built-in through its explicit adapter contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L537-L542)

## particula.execution.prepared_processes._compile_wall_loss

*function*

```python
def _compile_wall_loss(plan: _ProcessPlan, context: BuiltinPreparationContext)
```

Bind the admitted neutral or charged wall-loss operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L569-L607)

## particula.execution.prepared_processes._coupled_wall_plan

*function*

```python
def _coupled_wall_plan(strategy, geometry)
```

Preserve the physical chamber, axis and signed field for restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L405-L422)

## particula.execution.prepared_processes._get_coagulation_mechanism

*function*

```python
def _get_coagulation_mechanism(plan)
```

Build the native device mechanism from a validated, immutable plan.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L610-L624)

## particula.execution.prepared_processes._plan_coagulation

*function*

```python
def _plan_coagulation(process: Any, aerosol: Aerosol) -> _ProcessPlan
```

Require the ordinary GPU sampler's equal positive resolved weights.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L276-L290)

## particula.execution.prepared_processes._plan_coagulation_mechanisms

*function*

```python
def _plan_coagulation_mechanisms(strategy: Any, *, algorithm_mode: str = 'optimized') -> _ProcessPlan
```

Freeze native GPU collision laws independently of the sampling method.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L293-L395)

## particula.execution.prepared_processes._plan_dilution

*function*

```python
def _plan_dilution(process: Any, _aerosol: Aerosol) -> _ProcessPlan
```

Freeze the exact exponential dilution coefficient in inverse seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L260-L273)

## particula.execution.prepared_processes._plan_process

*function*

```python
def _plan_process(process: Any, aerosol: Aerosol) -> _ProcessPlan
```

Reject unknown runnable/strategy semantics before any GPU allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L106-L119)

## particula.execution.prepared_processes._plan_wall_loss

*function*

```python
def _plan_wall_loss(process: Any, aerosol: Aerosol) -> _ProcessPlan
```

Freeze neutral/charged chamber geometry and explicit electric fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L398-L402)

## particula.execution.prepared_processes._require_spherical_settling

*function*

```python
def _require_spherical_settling(strategy)
```

Warp requires volume-equivalent spheres for drag and diffusion.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L425-L431)

## particula.execution.prepared_processes._wall_loss_plan

*function*

```python
def _wall_loss_plan(strategy, *, statistical=False)
```

Freeze physical geometry and charge inputs for a native wall strategy.

Coupled films preserve the signed scalar and axis on both paths.
Only the original charged rectangular kernel requires a vector.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L434-L534)

## particula.execution.prepared_processes.configure_coagulation_work

*function*

```python
def configure_coagulation_work(plans, config=None, subcycling=None)
```

Freeze resource policy and sampler version in built-in process plans.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L55-L103)

## particula.execution.prepared_processes.default_coagulation_work

*function*

```python
def default_coagulation_work(plans, particles, device)
```

Choose a pair-search cap for fresh fixed-step Brownian preparation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L38-L52)

## particula.execution.prepared_processes.statistical_capabilities

*function*

```python
def statistical_capabilities(process)
```

Return explicit fixed-step support independently of resolved adapters.

**Parameters**

- `process` — A native leaf in a shared statistical endpoint cycle.

**Returns**

- Device, graph and restart support. Standalone samplers can expose
- different capabilities from this fixed-address composition.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L768-L814)

## particula.execution.prepared_processes.statistical_node_processes

*function*

```python
def statistical_node_processes(processes, registry)
```

Select the single shared node layout before uploading any arrays.

**Parameters**

- `processes` — Ordered native statistical runnables.
- `registry` — User adapters lack a statistical material projection.

**Returns**

- Growth, particle chemistry and gas kinetics in canonical binding
- order. Execution still follows the caller's original sequence.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_processes.py#L735-L765)
