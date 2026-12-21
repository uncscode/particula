# particula.execution._cpu_citations

*module*

Accepted CPU execution evidence, independent of checkpoint state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1-L1)

## particula.execution._cpu_citations._BROWNIAN_TRANSPORT

*attribute* · *module attribute*

```python
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L61-L61)

## particula.execution._cpu_citations._CHARGED_DIMENSIONLESS

*attribute* · *module attribute*

```python
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L482-L482)

## particula.execution._cpu_citations._COMBINE_DISPATCH

*attribute* · *module attribute*

```python
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L471-L471)

## particula.execution._cpu_citations._COMBINE_STEP

*attribute* · *module attribute*

```python
_COMBINE_STEP = CombineCoagulationStrategy.step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L481-L481)

## particula.execution._cpu_citations._EXECUTE_DISPATCH

*attribute* · *module attribute*

```python
_EXECUTE_DISPATCH = _hook_inventory(Coagulation, ('execute', '__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L466-L468)

## particula.execution._cpu_citations._MISSING

*attribute* · *module attribute*

```python
_MISSING = object()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L63-L63)

## particula.execution._cpu_citations._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = Coagulation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L62-L62)

## particula.execution._cpu_citations._OTHER_TRANSPORT

*attribute* · *module attribute*

```python
_OTHER_TRANSPORT = _AIR_VISCOSITY | {_PARTICLE_KNUDSEN, _SLIP}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L60-L60)

## particula.execution._cpu_citations._PROCESS_DISPATCH

*attribute* · *module attribute*

```python
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L470-L470)

## particula.execution._cpu_citations._PROCESS_HOOKS

*attribute* · *module attribute*

```python
_PROCESS_HOOKS = ('execute', '_writer_fields', '_validate_batch', '_validate_gas_schema', '_box_worker', '_advance_box', '_execute_box', '_prepare_commit')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L456-L465)

## particula.execution._cpu_citations._PROCESS_RULES

*attribute* · *module attribute*

```python
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L486-L486)

## particula.execution._cpu_citations._STRATEGY_HOOKS

*attribute* · *module attribute*

```python
_STRATEGY_HOOKS = ('step', 'kernel', 'net_rate', 'gain_rate', 'loss_rate')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L469-L469)

## particula.execution._cpu_citations._child_return

*attribute* · *module attribute*

```python
_child_return: ContextVar[tuple] = ContextVar('brownian_child_return', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L283-L285)

## particula.execution._cpu_citations._receipt

*attribute* · *module attribute*

```python
_receipt: ContextVar[tuple] = ContextVar('brownian_transport_receipt', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L276-L278)

## particula.execution._cpu_citations.AcceptedEvidence

*class*

```python
class AcceptedEvidence
```

Retain only distinct observations and gaps across successful cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L572-L643)

### particula.execution._cpu_citations.AcceptedEvidence._report

*attribute* · *instance attribute*

```python
_report = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L580-L580)

### particula.execution._cpu_citations.AcceptedEvidence.execution

*attribute* · *instance attribute*

```python
execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L576-L576)

### particula.execution._cpu_citations.AcceptedEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L579-L579)

### particula.execution._cpu_citations.AcceptedEvidence.resumed

*attribute* · *instance attribute*

```python
resumed = resumed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L577-L577)

### particula.execution._cpu_citations.AcceptedEvidence.uses

*attribute* · *instance attribute*

```python
uses = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L578-L578)

### particula.execution._cpu_citations.AcceptedEvidence.__init__

*method*

```python
def __init__(resumed=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L575-L580)

### particula.execution._cpu_citations.AcceptedEvidence.accept

*method*

```python
def accept(stage)
```

Publish evidence once the complete native state has advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L617-L622)

### particula.execution._cpu_citations.AcceptedEvidence.record_process

*method* · *staticmethod*

```python
def record_process(process, bound_execute, uses, gaps)
```

Stage process-level evidence conditional on accepting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L582-L615)

### particula.execution._cpu_citations.AcceptedEvidence.report

*method*

```python
def report(steps, time)
```

Resolve the catalog at most once per accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L624-L643)

## particula.execution._cpu_citations._TransportUse

*class*

```python
class _TransportUse
```

Follow actual native returns from diffusivity to a kernel or net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L330-L443)

### particula.execution._cpu_citations._TransportUse.box

*method* · *staticmethod*

```python
def box(evaluate, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L436-L443)

### particula.execution._cpu_citations._TransportUse.discard

*method* · *staticmethod*

```python
def discard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L333-L335)

### particula.execution._cpu_citations._TransportUse.kernel

*method* · *staticmethod*

```python
def kernel(method, material, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L386-L391)

### particula.execution._cpu_citations._TransportUse.material

*method* · *staticmethod*

```python
def material(law, system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L375-L384)

### particula.execution._cpu_citations._TransportUse.net

*method* · *staticmethod*

```python
def net(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L421-L434)

### particula.execution._cpu_citations._TransportUse.pair

*method* · *staticmethod*

```python
def pair(transport, pair, diffusivity, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L364-L373)

### particula.execution._cpu_citations._TransportUse.rate_return

*method* · *staticmethod*

```python
def rate_return(role, function, kernel, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L404-L419)

### particula.execution._cpu_citations._TransportUse.selected_kernel

*method* · *staticmethod*

```python
def selected_kernel(strategy, method, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L393-L402)

### particula.execution._cpu_citations._TransportUse.transport

*method* · *staticmethod*

```python
def transport(path, radius, quotient, diffusivity, operands, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L337-L362)

## particula.execution._cpu_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L266-L271)

## particula.execution._cpu_citations._fields

*function*

```python
def _fields(component)
```

Read native storage without invoking user-defined descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L73-L81)

## particula.execution._cpu_citations._hook_inventory

*function*

```python
def _hook_inventory(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L446-L453)

## particula.execution._cpu_citations._matches

*function*

```python
def _matches(stage, *values, target=_receipt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L305-L313)

## particula.execution._cpu_citations._name

*function*

```python
def _name(component)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L489-L491)

## particula.execution._cpu_citations._namespaces

*function* · *cached*

```python
def _namespaces(mro)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L66-L70)

## particula.execution._cpu_citations._native_brownian_strategy

*function*

```python
def _native_brownian_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L125-L148)

## particula.execution._cpu_citations._native_dispatch

*function*

```python
def _native_dispatch(component, hooks, inventory)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L474-L478)

## particula.execution._cpu_citations._native_rates

*function*

```python
def _native_rates()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L95-L102)

## particula.execution._cpu_citations._native_transport_hooks

*function*

```python
def _native_transport_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L188-L192)

## particula.execution._cpu_citations._observe_return

*function*

```python
def _observe_return(stage, func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L316-L327)

## particula.execution._cpu_citations._ordinary_hook

*function*

```python
def _ordinary_hook(component, attributes, name, expected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L494-L500)

## particula.execution._cpu_citations._publish_transport

*function*

```python
def _publish_transport(observed, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L253-L263)

## particula.execution._cpu_citations._record_coagulation

*function*

```python
def _record_coagulation(process, strategy, gaps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L531-L569)

## particula.execution._cpu_citations._remember

*function*

```python
def _remember(stage, *values, target=_receipt, uses=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L288-L302)

## particula.execution._cpu_citations._run_query

*function*

```python
def _run_query(stage, func, args, options, eligible)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L230-L250)

## particula.execution._cpu_citations._stored

*function*

```python
def _stored(component, name)
```

Admit an ordinary instance field only on an unmodified lookup path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L84-L92)

## particula.execution._cpu_citations._strategy_gaps

*function*

```python
def _strategy_gaps(strategy, gaps, seen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L503-L528)

## particula.execution._cpu_citations._unchanged_hooks

*function*

```python
def _unchanged_hooks(obj, hooks)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L105-L109)

## particula.execution._cpu_citations.native_brownian_transport

*function*

```python
def native_brownian_transport(process)
```

Identify the native discrete Brownian transport candidate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L112-L122)

## particula.execution._cpu_citations.run_rate_query

*function*

```python
def run_rate_query(func, process, aerosol)
```

Admit actual helper returns only after the whole query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L151-L185)

## particula.execution._cpu_citations.run_strategy_query

*function*

```python
def run_strategy_query(func, strategy, particle, temperature, pressure, **options)
```

Run the original strategy and certify its actual numerical return.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L206-L227)

## particula.execution._cpu_citations.run_transport_query

*function*

```python
def run_transport_query(func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L195-L203)
