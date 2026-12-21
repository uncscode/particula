# particula.execution._cpu_citations

*module*

Accepted CPU execution evidence, independent of checkpoint state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1-L1)

## particula.execution._cpu_citations._BROWNIAN_DISPATCH

*attribute* · *module attribute*

```python
_BROWNIAN_DISPATCH = _hook_inventory(brownian.BrownianCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L660-L662)

## particula.execution._cpu_citations._BROWNIAN_TRANSPORT

*attribute* · *module attribute*

```python
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L79-L79)

## particula.execution._cpu_citations._CHARGED_DIMENSIONLESS

*attribute* · *module attribute*

```python
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L674-L674)

## particula.execution._cpu_citations._COMBINE_DISPATCH

*attribute* · *module attribute*

```python
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L663-L663)

## particula.execution._cpu_citations._COMBINE_STEP

*attribute* · *module attribute*

```python
_COMBINE_STEP = CombineCoagulationStrategy.step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L673-L673)

## particula.execution._cpu_citations._EXECUTE_DISPATCH

*attribute* · *module attribute*

```python
_EXECUTE_DISPATCH = _hook_inventory(Coagulation, ('execute', '__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L655-L657)

## particula.execution._cpu_citations._KERNEL_USES

*attribute* · *module attribute*

```python
_KERNEL_USES = {mode: _BROWNIAN_TRANSPORT | {implementation} for (mode, implementation) in _PAIR.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L80-L83)

## particula.execution._cpu_citations._MISSING

*attribute* · *module attribute*

```python
_MISSING = object()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L96-L96)

## particula.execution._cpu_citations._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = Coagulation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L95-L95)

## particula.execution._cpu_citations._OTHER_TRANSPORT

*attribute* · *module attribute*

```python
_OTHER_TRANSPORT = _AIR_VISCOSITY | {'coagulation.brownian.collection', _PARTICLE_KNUDSEN, _SLIP, _MOBILITY, _MEAN_SPEED}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L72-L78)

## particula.execution._cpu_citations._PAIR

*attribute* · *module attribute*

```python
_PAIR = {'optimized': 'coagulation.brownian.kernel.optimized', 'reference': 'coagulation.brownian.kernel.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L68-L71)

## particula.execution._cpu_citations._PROCESS_DISPATCH

*attribute* · *module attribute*

```python
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L659-L659)

## particula.execution._cpu_citations._PROCESS_HOOKS

*attribute* · *module attribute*

```python
_PROCESS_HOOKS = ('execute', '_writer_fields', '_validate_batch', '_validate_gas_schema', '_box_worker', '_advance_box', '_execute_box', '_prepare_commit')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L645-L654)

## particula.execution._cpu_citations._PROCESS_RULES

*attribute* · *module attribute*

```python
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L677-L677)

## particula.execution._cpu_citations._RATE_USES

*attribute* · *module attribute*

```python
_RATE_USES = {mode: _KERNEL_USES[mode] | {coagulation_rate._GAIN, loss} for (mode, loss) in (('optimized', coagulation_rate._CONTRACTION), ('reference', coagulation_rate._OUTER))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L84-L90)

## particula.execution._cpu_citations._STEP_USES

*attribute* · *module attribute*

```python
_STEP_USES = {mode: uses | {'coagulation.brownian.discrete'} for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L91-L94)

## particula.execution._cpu_citations._STRATEGY_HOOKS

*attribute* · *module attribute*

```python
_STRATEGY_HOOKS = ('step', 'kernel', 'net_rate', 'gain_rate', 'loss_rate')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L658-L658)

## particula.execution._cpu_citations._child_return

*attribute* · *module attribute*

```python
_child_return: ContextVar[tuple] = ContextVar('brownian_child_return', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L428-L430)

## particula.execution._cpu_citations._receipt

*attribute* · *module attribute*

```python
_receipt: ContextVar[tuple] = ContextVar('brownian_transport_receipt', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L421-L423)

## particula.execution._cpu_citations.AcceptedEvidence

*class*

```python
class AcceptedEvidence
```

Retain only distinct observations and gaps across successful cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L827-L900)

### particula.execution._cpu_citations.AcceptedEvidence._report

*attribute* · *instance attribute*

```python
_report = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L835-L835)

### particula.execution._cpu_citations.AcceptedEvidence.execution

*attribute* · *instance attribute*

```python
execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L831-L831)

### particula.execution._cpu_citations.AcceptedEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L834-L834)

### particula.execution._cpu_citations.AcceptedEvidence.resumed

*attribute* · *instance attribute*

```python
resumed = resumed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L832-L832)

### particula.execution._cpu_citations.AcceptedEvidence.uses

*attribute* · *instance attribute*

```python
uses = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L833-L833)

### particula.execution._cpu_citations.AcceptedEvidence.__init__

*method*

```python
def __init__(resumed=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L830-L835)

### particula.execution._cpu_citations.AcceptedEvidence.accept

*method*

```python
def accept(stage)
```

Publish evidence once the complete native state has advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L874-L879)

### particula.execution._cpu_citations.AcceptedEvidence.record_process

*method* · *staticmethod*

```python
def record_process(process, bound_execute, uses, gaps, previous=None)
```

Stage process-level evidence conditional on accepting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L837-L872)

### particula.execution._cpu_citations.AcceptedEvidence.report

*method*

```python
def report(steps, time)
```

Resolve the catalog at most once per accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L881-L900)

## particula.execution._cpu_citations._DensityScope

*class*

```python
class _DensityScope
```

Stage the set of rates consumed by successful positive writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L722-L733)

### particula.execution._cpu_citations._DensityScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L725-L726)

### particula.execution._cpu_citations._DensityScope.__exit__

*method*

```python
def __exit__(exc_type, exc, tb)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L728-L733)

## particula.execution._cpu_citations._TransportUse

*class*

```python
class _TransportUse
```

Follow actual native returns from diffusivity to a kernel or net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L482-L632)

### particula.execution._cpu_citations._TransportUse.box

*method* · *staticmethod*

```python
def box(evaluate, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L625-L632)

### particula.execution._cpu_citations._TransportUse.discard

*method* · *staticmethod*

```python
def discard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L485-L487)

### particula.execution._cpu_citations._TransportUse.implementation

*method* · *staticmethod*

```python
def implementation(diffusivity, result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L489-L495)

### particula.execution._cpu_citations._TransportUse.kernel

*method* · *staticmethod*

```python
def kernel(method, material, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L559-L566)

### particula.execution._cpu_citations._TransportUse.material

*method* · *staticmethod*

```python
def material(law, system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L548-L557)

### particula.execution._cpu_citations._TransportUse.net

*method* · *staticmethod*

```python
def net(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L610-L623)

### particula.execution._cpu_citations._TransportUse.pair

*method* · *staticmethod*

```python
def pair(transport, pair, diffusivity, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L537-L546)

### particula.execution._cpu_citations._TransportUse.rate_return

*method* · *staticmethod*

```python
def rate_return(role, function, kernel, result, mode=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L579-L608)

### particula.execution._cpu_citations._TransportUse.selected_kernel

*method* · *staticmethod*

```python
def selected_kernel(strategy, method, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L568-L577)

### particula.execution._cpu_citations._TransportUse.transport

*method* · *staticmethod*

```python
def transport(path, radius, quotient, diffusivity, operands, speed, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L497-L535)

## particula.execution._cpu_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L411-L416)

## particula.execution._cpu_citations._density_scope

*function*

```python
def _density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L772-L782)

## particula.execution._cpu_citations._fields

*function*

```python
def _fields(component)
```

Read native storage without invoking user-defined descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L106-L114)

## particula.execution._cpu_citations._hook_inventory

*function*

```python
def _hook_inventory(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L635-L642)

## particula.execution._cpu_citations._matches

*function*

```python
def _matches(stage, *values, target=_receipt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L450-L458)

## particula.execution._cpu_citations._name

*function*

```python
def _name(component)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L680-L682)

## particula.execution._cpu_citations._namespaces

*function* · *cached*

```python
def _namespaces(mro)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L99-L103)

## particula.execution._cpu_citations._native_brownian_strategy

*function*

```python
def _native_brownian_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L158-L180)

## particula.execution._cpu_citations._native_dispatch

*function*

```python
def _native_dispatch(component, hooks, inventory)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L666-L670)

## particula.execution._cpu_citations._native_rates

*function*

```python
def _native_rates()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L128-L135)

## particula.execution._cpu_citations._native_transport_hooks

*function*

```python
def _native_transport_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L228-L232)

## particula.execution._cpu_citations._observe_return

*function*

```python
def _observe_return(stage, func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L461-L479)

## particula.execution._cpu_citations._ordinary_hook

*function*

```python
def _ordinary_hook(component, attributes, name, expected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L685-L691)

## particula.execution._cpu_citations._publish_transport

*function*

```python
def _publish_transport(observed, result, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L393-L408)

## particula.execution._cpu_citations._record_coagulation

*function*

```python
def _record_coagulation(process, strategy, gaps, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L785-L824)

## particula.execution._cpu_citations._remember

*function*

```python
def _remember(stage, *values, target=_receipt, uses=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L433-L447)

## particula.execution._cpu_citations._run_query

*function*

```python
def _run_query(stage, func, args, options, eligible)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L343-L390)

## particula.execution._cpu_citations._stored

*function*

```python
def _stored(component, name)
```

Admit an ordinary instance field only on an unmodified lookup path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L117-L125)

## particula.execution._cpu_citations._strategy_gaps

*function*

```python
def _strategy_gaps(strategy, gaps, seen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L694-L719)

## particula.execution._cpu_citations._unchanged_hooks

*function*

```python
def _unchanged_hooks(obj, hooks)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L138-L142)

## particula.execution._cpu_citations.native_brownian_transport

*function*

```python
def native_brownian_transport(process)
```

Identify the native discrete Brownian transport candidate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L145-L155)

## particula.execution._cpu_citations.observe_density_rate

*function*

```python
def observe_density_rate(evaluate, strategy, *args, **kwargs)
```

Check the working strategy after box setup and control validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L736-L742)

## particula.execution._cpu_citations.run_rate_query

*function*

```python
def run_rate_query(func, process, aerosol)
```

Admit actual helper returns only after the whole query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L183-L225)

## particula.execution._cpu_citations.run_step

*function*

```python
def run_step(func, args, kwargs)
```

Direct native execute or strategy step inside an explicit collector.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L745-L769)

## particula.execution._cpu_citations.run_strategy_query

*function*

```python
def run_strategy_query(func, strategy, particle, temperature, pressure, **options)
```

Run the original strategy and certify its actual numerical return.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L281-L340)

## particula.execution._cpu_citations.run_supplied_query

*function*

```python
def run_supplied_query(parent, *args, **options)
```

Supplied coefficients establish only the selected pair calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L235-L267)

## particula.execution._cpu_citations.run_transport_query

*function*

```python
def run_transport_query(func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L270-L278)
