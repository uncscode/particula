# particula.execution._cpu_citations

*module*

Accepted CPU execution evidence, independent of checkpoint state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1-L1)

## particula.execution._cpu_citations._BROWNIAN_DISPATCH

*attribute* · *module attribute*

```python
_BROWNIAN_DISPATCH = _hook_inventory(brownian.BrownianCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L872-L874)

## particula.execution._cpu_citations._BROWNIAN_TRANSPORT

*attribute* · *module attribute*

```python
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L86-L86)

## particula.execution._cpu_citations._CHARGED_DIMENSIONLESS

*attribute* · *module attribute*

```python
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L899-L899)

## particula.execution._cpu_citations._CHARGED_DISPATCH

*attribute* · *module attribute*

```python
_CHARGED_DISPATCH = _hook_inventory(ChargedCoagulationStrategy, _CHARGED_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L883-L883)

## particula.execution._cpu_citations._CHARGED_HOOKS

*attribute* · *module attribute*

```python
_CHARGED_HOOKS = (*_STRATEGY_HOOKS, 'dimensionless_kernel', 'diffusive_knudsen', 'coulomb_potential_ratio', 'friction_factor', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L875-L882)

## particula.execution._cpu_citations._CHARGED_TRANSPORT

*attribute* · *module attribute*

```python
_CHARGED_TRANSPORT = _AIR_VISCOSITY | _AIR_PATH | {_PARTICLE_KNUDSEN, _SLIP, 'particle.transport.friction.numpy', 'coagulation.charged.dimensional'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L102-L111)

## particula.execution._cpu_citations._COMBINE_DISPATCH

*attribute* · *module attribute*

```python
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L888-L888)

## particula.execution._cpu_citations._COMBINE_STEP

*attribute* · *module attribute*

```python
_COMBINE_STEP = CombineCoagulationStrategy.step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L898-L898)

## particula.execution._cpu_citations._CONTACT

*attribute* · *module attribute*

```python
_CONTACT = 'particle.coulomb.potential'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L112-L112)

## particula.execution._cpu_citations._CONTINUUM

*attribute* · *module attribute*

```python
_CONTINUUM = 'particle.coulomb.continuum'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L114-L114)

## particula.execution._cpu_citations._DIFFUSIVE

*attribute* · *module attribute*

```python
_DIFFUSIVE = 'particle.coulomb.diffusive_knudsen'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L115-L115)

## particula.execution._cpu_citations._ENHANCED

*attribute* · *module attribute*

```python
_ENHANCED = _CHARGED_TRANSPORT | {_CONTACT, _KINETIC, _CONTINUUM, _DIFFUSIVE}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L117-L117)

## particula.execution._cpu_citations._EXECUTE_DISPATCH

*attribute* · *module attribute*

```python
_EXECUTE_DISPATCH = _hook_inventory(Coagulation, ('execute', '__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L867-L869)

## particula.execution._cpu_citations._FULL_RATE

*attribute* · *module attribute*

```python
_FULL_RATE = _FULL_REFERENCE | {coagulation_rate._GAIN, coagulation_rate._OUTER}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L129-L129)

## particula.execution._cpu_citations._FULL_REFERENCE

*attribute* · *module attribute*

```python
_FULL_REFERENCE = _REFERENCE | {_DIFFUSIVE + '.numpy', dimensionless._FIT, dimensionless._CORRECTION, dimensionless._MODEL + '.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L123-L128)

## particula.execution._cpu_citations._FULL_STEP

*attribute* · *module attribute*

```python
_FULL_STEP = _FULL_RATE | {'coagulation.charged.discrete'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L130-L130)

## particula.execution._cpu_citations._KERNEL_USES

*attribute* · *module attribute*

```python
_KERNEL_USES = {mode: _BROWNIAN_TRANSPORT | {implementation} for (mode, implementation) in _PAIR.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L87-L90)

## particula.execution._cpu_citations._KINETIC

*attribute* · *module attribute*

```python
_KINETIC = 'particle.coulomb.kinetic'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L113-L113)

## particula.execution._cpu_citations._MISSING

*attribute* · *module attribute*

```python
_MISSING = object()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L132-L132)

## particula.execution._cpu_citations._MODEL_DISPATCH

*attribute* · *module attribute*

```python
_MODEL_DISPATCH = _hook_inventory(charged.CoulombGopalakrishnan2012KernelStrategy, _MODEL_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L885-L887)

## particula.execution._cpu_citations._MODEL_HOOKS

*attribute* · *module attribute*

```python
_MODEL_HOOKS = ('dimensionless', 'kernel', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L884-L884)

## particula.execution._cpu_citations._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = Coagulation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L131-L131)

## particula.execution._cpu_citations._NEUTRAL

*attribute* · *module attribute*

```python
_NEUTRAL = _CHARGED_TRANSPORT | {_DIFFUSIVE, dimensionless._FIT}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L116-L116)

## particula.execution._cpu_citations._OTHER_TRANSPORT

*attribute* · *module attribute*

```python
_OTHER_TRANSPORT = _AIR_VISCOSITY | {'coagulation.brownian.collection', _PARTICLE_KNUDSEN, _SLIP, _MOBILITY, _MEAN_SPEED}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L79-L85)

## particula.execution._cpu_citations._PAIR

*attribute* · *module attribute*

```python
_PAIR = {'optimized': 'coagulation.brownian.kernel.optimized', 'reference': 'coagulation.brownian.kernel.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L75-L78)

## particula.execution._cpu_citations._PROCESS_DISPATCH

*attribute* · *module attribute*

```python
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L871-L871)

## particula.execution._cpu_citations._PROCESS_HOOKS

*attribute* · *module attribute*

```python
_PROCESS_HOOKS = ('execute', '_writer_fields', '_validate_batch', '_validate_gas_schema', '_box_worker', '_advance_box', '_execute_box', '_prepare_commit')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L857-L866)

## particula.execution._cpu_citations._PROCESS_RULES

*attribute* · *module attribute*

```python
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L902-L902)

## particula.execution._cpu_citations._RATE_USES

*attribute* · *module attribute*

```python
_RATE_USES = {mode: _KERNEL_USES[mode] | {coagulation_rate._GAIN, loss} for (mode, loss) in (('optimized', coagulation_rate._CONTRACTION), ('reference', coagulation_rate._OUTER))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L91-L97)

## particula.execution._cpu_citations._REFERENCE

*attribute* · *module attribute*

```python
_REFERENCE = _CHARGED_TRANSPORT | {{scope}.numpy for scope in (_CONTACT, _KINETIC, _CONTINUUM)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L118-L120)

## particula.execution._cpu_citations._STEP_USES

*attribute* · *module attribute*

```python
_STEP_USES = {mode: uses | {'coagulation.brownian.discrete'} for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L98-L101)

## particula.execution._cpu_citations._STRATEGY_HOOKS

*attribute* · *module attribute*

```python
_STRATEGY_HOOKS = ('step', 'kernel', 'net_rate', 'gain_rate', 'loss_rate')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L870-L870)

## particula.execution._cpu_citations._child_return

*attribute* · *module attribute*

```python
_child_return: ContextVar[tuple] = ContextVar('brownian_child_return', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L569-L571)

## particula.execution._cpu_citations._receipt

*attribute* · *module attribute*

```python
_receipt: ContextVar[tuple] = ContextVar('brownian_transport_receipt', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L562-L564)

## particula.execution._cpu_citations.AcceptedEvidence

*class*

```python
class AcceptedEvidence
```

Retain only distinct observations and gaps across successful cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1083-L1156)

### particula.execution._cpu_citations.AcceptedEvidence._report

*attribute* · *instance attribute*

```python
_report = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1091-L1091)

### particula.execution._cpu_citations.AcceptedEvidence.execution

*attribute* · *instance attribute*

```python
execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1087-L1087)

### particula.execution._cpu_citations.AcceptedEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1090-L1090)

### particula.execution._cpu_citations.AcceptedEvidence.resumed

*attribute* · *instance attribute*

```python
resumed = resumed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1088-L1088)

### particula.execution._cpu_citations.AcceptedEvidence.uses

*attribute* · *instance attribute*

```python
uses = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1089-L1089)

### particula.execution._cpu_citations.AcceptedEvidence.__init__

*method*

```python
def __init__(resumed=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1086-L1091)

### particula.execution._cpu_citations.AcceptedEvidence.accept

*method*

```python
def accept(stage)
```

Publish evidence once the complete native state has advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1130-L1135)

### particula.execution._cpu_citations.AcceptedEvidence.record_process

*method* · *staticmethod*

```python
def record_process(process, bound_execute, uses, gaps, previous=None)
```

Stage process-level evidence conditional on accepting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1093-L1128)

### particula.execution._cpu_citations.AcceptedEvidence.report

*method*

```python
def report(steps, time)
```

Resolve the catalog at most once per accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1137-L1156)

## particula.execution._cpu_citations._DensityScope

*class*

```python
class _DensityScope
```

Stage the set of rates consumed by successful positive writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L947-L958)

### particula.execution._cpu_citations._DensityScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L950-L951)

### particula.execution._cpu_citations._DensityScope.__exit__

*method*

```python
def __exit__(exc_type, exc, tb)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L953-L958)

## particula.execution._cpu_citations._TransportUse

*class*

```python
class _TransportUse
```

Follow native returns through the selected kernel and net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L623-L844)

### particula.execution._cpu_citations._TransportUse._tile

*method* · *staticmethod*

```python
def _tile(uses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L630-L635)

### particula.execution._cpu_citations._TransportUse.box

*method* · *staticmethod*

```python
def box(evaluate, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L837-L844)

### particula.execution._cpu_citations._TransportUse.charged_cutoff

*method* · *staticmethod*

```python
def charged_cutoff(kinetic=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L642-L646)

### particula.execution._cpu_citations._TransportUse.charged_neutral

*method* · *staticmethod*

```python
def charged_neutral()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L637-L640)

### particula.execution._cpu_citations._TransportUse.charged_reference

*method* · *staticmethod*

```python
def charged_reference(selected, kn)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L657-L668)

### particula.execution._cpu_citations._TransportUse.charged_result

*method* · *staticmethod*

```python
def charged_result(result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L679-L689)

### particula.execution._cpu_citations._TransportUse.charged_strategy_result

*method* · *staticmethod*

```python
def charged_strategy_result(result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L670-L677)

### particula.execution._cpu_citations._TransportUse.charged_terms

*method* · *staticmethod*

```python
def charged_terms(fit, correction)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L648-L655)

### particula.execution._cpu_citations._TransportUse.discard

*method* · *staticmethod*

```python
def discard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L626-L628)

### particula.execution._cpu_citations._TransportUse.implementation

*method* · *staticmethod*

```python
def implementation(diffusivity, result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L691-L697)

### particula.execution._cpu_citations._TransportUse.kernel

*method* · *staticmethod*

```python
def kernel(method, material, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L761-L773)

### particula.execution._cpu_citations._TransportUse.material

*method* · *staticmethod*

```python
def material(law, system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L750-L759)

### particula.execution._cpu_citations._TransportUse.net

*method* · *staticmethod*

```python
def net(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L822-L835)

### particula.execution._cpu_citations._TransportUse.pair

*method* · *staticmethod*

```python
def pair(transport, pair, diffusivity, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L739-L748)

### particula.execution._cpu_citations._TransportUse.rate_return

*method* · *staticmethod*

```python
def rate_return(role, function, kernel, result, mode=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L791-L820)

### particula.execution._cpu_citations._TransportUse.selected_kernel

*method* · *staticmethod*

```python
def selected_kernel(strategy, method, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L775-L789)

### particula.execution._cpu_citations._TransportUse.transport

*method* · *staticmethod*

```python
def transport(path, radius, quotient, diffusivity, operands, speed, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L699-L737)

## particula.execution._cpu_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L552-L557)

## particula.execution._cpu_citations._charged_density_scope

*function*

```python
def _charged_density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1011-L1014)

## particula.execution._cpu_citations._density_scope

*function*

```python
def _density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1017-L1027)

## particula.execution._cpu_citations._fields

*function*

```python
def _fields(component)
```

Read native storage without invoking user-defined descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L142-L150)

## particula.execution._cpu_citations._hook_inventory

*function*

```python
def _hook_inventory(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L847-L854)

## particula.execution._cpu_citations._indexed_strategy

*function*

```python
def _indexed_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L244-L245)

## particula.execution._cpu_citations._matches

*function*

```python
def _matches(stage, *values, target=_receipt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L591-L599)

## particula.execution._cpu_citations._name

*function*

```python
def _name(component)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L905-L907)

## particula.execution._cpu_citations._namespaces

*function* · *cached*

```python
def _namespaces(mro)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L135-L139)

## particula.execution._cpu_citations._native_brownian_strategy

*function*

```python
def _native_brownian_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L198-L220)

## particula.execution._cpu_citations._native_charged_strategy

*function*

```python
def _native_charged_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L223-L241)

## particula.execution._cpu_citations._native_dispatch

*function*

```python
def _native_dispatch(component, hooks, inventory)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L891-L895)

## particula.execution._cpu_citations._native_process

*function*

```python
def _native_process(process, accepts)
```

Identify an admitted native discrete process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L185-L195)

## particula.execution._cpu_citations._native_rates

*function*

```python
def _native_rates()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L164-L171)

## particula.execution._cpu_citations._native_transport_hooks

*function*

```python
def _native_transport_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L356-L360)

## particula.execution._cpu_citations._observe_return

*function*

```python
def _observe_return(stage, func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L602-L620)

## particula.execution._cpu_citations._ordinary_hook

*function*

```python
def _ordinary_hook(component, attributes, name, expected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L910-L916)

## particula.execution._cpu_citations._publish_transport

*function*

```python
def _publish_transport(observed, result, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L531-L549)

## particula.execution._cpu_citations._record_coagulation

*function*

```python
def _record_coagulation(process, strategy, gaps, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1030-L1080)

## particula.execution._cpu_citations._remember

*function*

```python
def _remember(stage, *values, target=_receipt, uses=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L574-L588)

## particula.execution._cpu_citations._run_query

*function*

```python
def _run_query(stage, func, args, options, eligible)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L472-L528)

## particula.execution._cpu_citations._stored

*function*

```python
def _stored(component, name)
```

Admit an ordinary instance field only on an unmodified lookup path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L153-L161)

## particula.execution._cpu_citations._strategy_gaps

*function*

```python
def _strategy_gaps(strategy, gaps, seen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L919-L944)

## particula.execution._cpu_citations._unchanged_hooks

*function*

```python
def _unchanged_hooks(obj, hooks)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L174-L178)

## particula.execution._cpu_citations._valid_reference_inputs

*function*

```python
def _valid_reference_inputs(radius, mass, charge, temperature, pressure)
```

Bound integer operations on the original reference operands.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L248-L272)

## particula.execution._cpu_citations.native_brownian_transport

*function*

```python
def native_brownian_transport(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L181-L182)

## particula.execution._cpu_citations.observe_density_rate

*function*

```python
def observe_density_rate(evaluate, strategy, *args, **kwargs)
```

Check the working strategy after box setup and control validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L961-L977)

## particula.execution._cpu_citations.run_charged_system

*function*

```python
def run_charged_system(func, radius, mass, charge, temperature, pressure, mode)
```

Keep all provisional tiles local to this system-state query.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L275-L303)

## particula.execution._cpu_citations.run_rate_query

*function*

```python
def run_rate_query(func, process, aerosol)
```

Admit actual helper returns only after the whole query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L306-L353)

## particula.execution._cpu_citations.run_step

*function*

```python
def run_step(func, args, kwargs)
```

Direct native execute or strategy step inside an explicit collector.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L980-L1008)

## particula.execution._cpu_citations.run_strategy_query

*function*

```python
def run_strategy_query(func, strategy, particle, temperature, pressure, **options)
```

Run the original strategy and certify its actual numerical return.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L409-L469)

## particula.execution._cpu_citations.run_supplied_query

*function*

```python
def run_supplied_query(parent, *args, **options)
```

Supplied coefficients establish only the selected pair calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L363-L395)

## particula.execution._cpu_citations.run_transport_query

*function*

```python
def run_transport_query(func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L398-L406)
