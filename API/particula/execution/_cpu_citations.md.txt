# particula.execution._cpu_citations

*module*

Accepted CPU execution evidence, independent of checkpoint state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1-L1)

## particula.execution._cpu_citations._BROWNIAN_TRANSPORT

*attribute* · *module attribute*

```python
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L72-L72)

## particula.execution._cpu_citations._CHARGED_DIMENSIONLESS

*attribute* · *module attribute*

```python
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L498-L498)

## particula.execution._cpu_citations._COMBINE_DISPATCH

*attribute* · *module attribute*

```python
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L487-L487)

## particula.execution._cpu_citations._COMBINE_STEP

*attribute* · *module attribute*

```python
_COMBINE_STEP = CombineCoagulationStrategy.step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L497-L497)

## particula.execution._cpu_citations._EXECUTE_DISPATCH

*attribute* · *module attribute*

```python
_EXECUTE_DISPATCH = _hook_inventory(Coagulation, ('execute', '__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L482-L484)

## particula.execution._cpu_citations._MISSING

*attribute* · *module attribute*

```python
_MISSING = object()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L74-L74)

## particula.execution._cpu_citations._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = Coagulation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L73-L73)

## particula.execution._cpu_citations._OTHER_TRANSPORT

*attribute* · *module attribute*

```python
_OTHER_TRANSPORT = _AIR_VISCOSITY | {_PARTICLE_KNUDSEN, _SLIP, _MOBILITY, _MEAN_SPEED}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L66-L71)

## particula.execution._cpu_citations._PROCESS_DISPATCH

*attribute* · *module attribute*

```python
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L486-L486)

## particula.execution._cpu_citations._PROCESS_HOOKS

*attribute* · *module attribute*

```python
_PROCESS_HOOKS = ('execute', '_writer_fields', '_validate_batch', '_validate_gas_schema', '_box_worker', '_advance_box', '_execute_box', '_prepare_commit')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L472-L481)

## particula.execution._cpu_citations._PROCESS_RULES

*attribute* · *module attribute*

```python
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L502-L502)

## particula.execution._cpu_citations._STRATEGY_HOOKS

*attribute* · *module attribute*

```python
_STRATEGY_HOOKS = ('step', 'kernel', 'net_rate', 'gain_rate', 'loss_rate')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L485-L485)

## particula.execution._cpu_citations._child_return

*attribute* · *module attribute*

```python
_child_return: ContextVar[tuple] = ContextVar('brownian_child_return', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L294-L296)

## particula.execution._cpu_citations._receipt

*attribute* · *module attribute*

```python
_receipt: ContextVar[tuple] = ContextVar('brownian_transport_receipt', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L287-L289)

## particula.execution._cpu_citations.AcceptedEvidence

*class*

```python
class AcceptedEvidence
```

Retain only distinct observations and gaps across successful cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L588-L659)

### particula.execution._cpu_citations.AcceptedEvidence._report

*attribute* · *instance attribute*

```python
_report = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L596-L596)

### particula.execution._cpu_citations.AcceptedEvidence.execution

*attribute* · *instance attribute*

```python
execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L592-L592)

### particula.execution._cpu_citations.AcceptedEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L595-L595)

### particula.execution._cpu_citations.AcceptedEvidence.resumed

*attribute* · *instance attribute*

```python
resumed = resumed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L593-L593)

### particula.execution._cpu_citations.AcceptedEvidence.uses

*attribute* · *instance attribute*

```python
uses = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L594-L594)

### particula.execution._cpu_citations.AcceptedEvidence.__init__

*method*

```python
def __init__(resumed=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L591-L596)

### particula.execution._cpu_citations.AcceptedEvidence.accept

*method*

```python
def accept(stage)
```

Publish evidence once the complete native state has advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L633-L638)

### particula.execution._cpu_citations.AcceptedEvidence.record_process

*method* · *staticmethod*

```python
def record_process(process, bound_execute, uses, gaps)
```

Stage process-level evidence conditional on accepting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L598-L631)

### particula.execution._cpu_citations.AcceptedEvidence.report

*method*

```python
def report(steps, time)
```

Resolve the catalog at most once per accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L640-L659)

## particula.execution._cpu_citations._TransportUse

*class*

```python
class _TransportUse
```

Follow actual native returns from diffusivity to a kernel or net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L341-L459)

### particula.execution._cpu_citations._TransportUse.box

*method* · *staticmethod*

```python
def box(evaluate, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L452-L459)

### particula.execution._cpu_citations._TransportUse.discard

*method* · *staticmethod*

```python
def discard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L344-L346)

### particula.execution._cpu_citations._TransportUse.kernel

*method* · *staticmethod*

```python
def kernel(method, material, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L402-L407)

### particula.execution._cpu_citations._TransportUse.material

*method* · *staticmethod*

```python
def material(law, system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L391-L400)

### particula.execution._cpu_citations._TransportUse.net

*method* · *staticmethod*

```python
def net(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L437-L450)

### particula.execution._cpu_citations._TransportUse.pair

*method* · *staticmethod*

```python
def pair(transport, pair, diffusivity, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L380-L389)

### particula.execution._cpu_citations._TransportUse.rate_return

*method* · *staticmethod*

```python
def rate_return(role, function, kernel, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L420-L435)

### particula.execution._cpu_citations._TransportUse.selected_kernel

*method* · *staticmethod*

```python
def selected_kernel(strategy, method, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L409-L418)

### particula.execution._cpu_citations._TransportUse.transport

*method* · *staticmethod*

```python
def transport(path, radius, quotient, diffusivity, operands, speed, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L348-L378)

## particula.execution._cpu_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L277-L282)

## particula.execution._cpu_citations._fields

*function*

```python
def _fields(component)
```

Read native storage without invoking user-defined descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L84-L92)

## particula.execution._cpu_citations._hook_inventory

*function*

```python
def _hook_inventory(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L462-L469)

## particula.execution._cpu_citations._matches

*function*

```python
def _matches(stage, *values, target=_receipt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L316-L324)

## particula.execution._cpu_citations._name

*function*

```python
def _name(component)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L505-L507)

## particula.execution._cpu_citations._namespaces

*function* · *cached*

```python
def _namespaces(mro)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L77-L81)

## particula.execution._cpu_citations._native_brownian_strategy

*function*

```python
def _native_brownian_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L136-L159)

## particula.execution._cpu_citations._native_dispatch

*function*

```python
def _native_dispatch(component, hooks, inventory)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L490-L494)

## particula.execution._cpu_citations._native_rates

*function*

```python
def _native_rates()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L106-L113)

## particula.execution._cpu_citations._native_transport_hooks

*function*

```python
def _native_transport_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L199-L203)

## particula.execution._cpu_citations._observe_return

*function*

```python
def _observe_return(stage, func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L327-L338)

## particula.execution._cpu_citations._ordinary_hook

*function*

```python
def _ordinary_hook(component, attributes, name, expected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L510-L516)

## particula.execution._cpu_citations._publish_transport

*function*

```python
def _publish_transport(observed, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L264-L274)

## particula.execution._cpu_citations._record_coagulation

*function*

```python
def _record_coagulation(process, strategy, gaps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L547-L585)

## particula.execution._cpu_citations._remember

*function*

```python
def _remember(stage, *values, target=_receipt, uses=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L299-L313)

## particula.execution._cpu_citations._run_query

*function*

```python
def _run_query(stage, func, args, options, eligible)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L241-L261)

## particula.execution._cpu_citations._stored

*function*

```python
def _stored(component, name)
```

Admit an ordinary instance field only on an unmodified lookup path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L95-L103)

## particula.execution._cpu_citations._strategy_gaps

*function*

```python
def _strategy_gaps(strategy, gaps, seen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L519-L544)

## particula.execution._cpu_citations._unchanged_hooks

*function*

```python
def _unchanged_hooks(obj, hooks)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L116-L120)

## particula.execution._cpu_citations.native_brownian_transport

*function*

```python
def native_brownian_transport(process)
```

Identify the native discrete Brownian transport candidate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L123-L133)

## particula.execution._cpu_citations.run_rate_query

*function*

```python
def run_rate_query(func, process, aerosol)
```

Admit actual helper returns only after the whole query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L162-L196)

## particula.execution._cpu_citations.run_strategy_query

*function*

```python
def run_strategy_query(func, strategy, particle, temperature, pressure, **options)
```

Run the original strategy and certify its actual numerical return.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L217-L238)

## particula.execution._cpu_citations.run_transport_query

*function*

```python
def run_transport_query(func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L206-L214)
