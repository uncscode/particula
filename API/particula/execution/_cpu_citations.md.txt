# particula.execution._cpu_citations

*module*

Accepted CPU execution evidence, independent of checkpoint state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1-L1)

## particula.execution._cpu_citations._BROWNIAN_DISPATCH

*attribute* · *module attribute*

```python
_BROWNIAN_DISPATCH = _hook_inventory(brownian.BrownianCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L939-L941)

## particula.execution._cpu_citations._BROWNIAN_TRANSPORT

*attribute* · *module attribute*

```python
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L89-L89)

## particula.execution._cpu_citations._CHARGED_DIMENSIONLESS

*attribute* · *module attribute*

```python
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L969-L969)

## particula.execution._cpu_citations._CHARGED_DISPATCH

*attribute* · *module attribute*

```python
_CHARGED_DISPATCH = _hook_inventory(ChargedCoagulationStrategy, _CHARGED_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L950-L950)

## particula.execution._cpu_citations._CHARGED_HOOKS

*attribute* · *module attribute*

```python
_CHARGED_HOOKS = (*_STRATEGY_HOOKS, 'dimensionless_kernel', 'diffusive_knudsen', 'coulomb_potential_ratio', 'friction_factor', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L942-L949)

## particula.execution._cpu_citations._CHARGED_TRANSPORT

*attribute* · *module attribute*

```python
_CHARGED_TRANSPORT = _AIR_VISCOSITY | _AIR_PATH | {_PARTICLE_KNUDSEN, _SLIP, 'particle.transport.friction.numpy', 'coagulation.charged.dimensional'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L109-L118)

## particula.execution._cpu_citations._COMBINE_DISPATCH

*attribute* · *module attribute*

```python
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L958-L958)

## particula.execution._cpu_citations._COMBINE_STEP

*attribute* · *module attribute*

```python
_COMBINE_STEP = CombineCoagulationStrategy.step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L968-L968)

## particula.execution._cpu_citations._CONTACT

*attribute* · *module attribute*

```python
_CONTACT = 'particle.coulomb.potential'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L119-L119)

## particula.execution._cpu_citations._CONTINUUM

*attribute* · *module attribute*

```python
_CONTINUUM = 'particle.coulomb.continuum'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L121-L121)

## particula.execution._cpu_citations._DIFFUSIVE

*attribute* · *module attribute*

```python
_DIFFUSIVE = 'particle.coulomb.diffusive_knudsen'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L122-L122)

## particula.execution._cpu_citations._ENHANCED

*attribute* · *module attribute*

```python
_ENHANCED = _CHARGED_TRANSPORT | {_CONTACT, _KINETIC, _CONTINUUM, _DIFFUSIVE}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L124-L124)

## particula.execution._cpu_citations._EXECUTE_DISPATCH

*attribute* · *module attribute*

```python
_EXECUTE_DISPATCH = _hook_inventory(Coagulation, ('execute', '__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L934-L936)

## particula.execution._cpu_citations._FULL_RATE

*attribute* · *module attribute*

```python
_FULL_RATE = _FULL_REFERENCE | {coagulation_rate._GAIN, coagulation_rate._OUTER}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L136-L136)

## particula.execution._cpu_citations._FULL_REFERENCE

*attribute* · *module attribute*

```python
_FULL_REFERENCE = _REFERENCE | {_DIFFUSIVE + '.numpy', dimensionless._FIT, dimensionless._CORRECTION, dimensionless._MODEL + '.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L130-L135)

## particula.execution._cpu_citations._FULL_STEP

*attribute* · *module attribute*

```python
_FULL_STEP = _FULL_RATE | {'coagulation.charged.discrete'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L137-L137)

## particula.execution._cpu_citations._KERNEL_USES

*attribute* · *module attribute*

```python
_KERNEL_USES = {mode: _BROWNIAN_TRANSPORT | {implementation} for (mode, implementation) in _PAIR.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L90-L93)

## particula.execution._cpu_citations._KINETIC

*attribute* · *module attribute*

```python
_KINETIC = 'particle.coulomb.kinetic'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L120-L120)

## particula.execution._cpu_citations._MISSING

*attribute* · *module attribute*

```python
_MISSING = object()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L139-L139)

## particula.execution._cpu_citations._MODEL_DISPATCH

*attribute* · *module attribute*

```python
_MODEL_DISPATCH = _hook_inventory(charged.CoulombGopalakrishnan2012KernelStrategy, _MODEL_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L952-L954)

## particula.execution._cpu_citations._MODEL_HOOKS

*attribute* · *module attribute*

```python
_MODEL_HOOKS = ('dimensionless', 'kernel', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L951-L951)

## particula.execution._cpu_citations._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = Coagulation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L138-L138)

## particula.execution._cpu_citations._NEUTRAL

*attribute* · *module attribute*

```python
_NEUTRAL = _CHARGED_TRANSPORT | {_DIFFUSIVE, dimensionless._FIT}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L123-L123)

## particula.execution._cpu_citations._OTHER_TRANSPORT

*attribute* · *module attribute*

```python
_OTHER_TRANSPORT = _AIR_VISCOSITY | {'coagulation.brownian.collection', _PARTICLE_KNUDSEN, _SLIP, _MOBILITY, _MEAN_SPEED}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L82-L88)

## particula.execution._cpu_citations._PAIR

*attribute* · *module attribute*

```python
_PAIR = {'optimized': 'coagulation.brownian.kernel.optimized', 'reference': 'coagulation.brownian.kernel.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L78-L81)

## particula.execution._cpu_citations._PROCESS_DISPATCH

*attribute* · *module attribute*

```python
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L938-L938)

## particula.execution._cpu_citations._PROCESS_HOOKS

*attribute* · *module attribute*

```python
_PROCESS_HOOKS = ('execute', '_writer_fields', '_validate_batch', '_validate_gas_schema', '_box_worker', '_advance_box', '_execute_box', '_prepare_commit')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L924-L933)

## particula.execution._cpu_citations._PROCESS_RULES

*attribute* · *module attribute*

```python
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L972-L972)

## particula.execution._cpu_citations._RATE_USES

*attribute* · *module attribute*

```python
_RATE_USES = {mode: _KERNEL_USES[mode] | {coagulation_rate._GAIN, loss} for (mode, loss) in (('optimized', coagulation_rate._CONTRACTION), ('reference', coagulation_rate._OUTER))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L94-L100)

## particula.execution._cpu_citations._REFERENCE

*attribute* · *module attribute*

```python
_REFERENCE = _CHARGED_TRANSPORT | {{scope}.numpy for scope in (_CONTACT, _KINETIC, _CONTINUUM)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L125-L127)

## particula.execution._cpu_citations._SHEAR_DISPATCH

*attribute* · *module attribute*

```python
_SHEAR_DISPATCH = _hook_inventory(TurbulentShearCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L955-L957)

## particula.execution._cpu_citations._SHEAR_USES

*attribute* · *module attribute*

```python
_SHEAR_USES = {mode: kinematic_viscosity._AIR_USES | uses - _KERNEL_USES[mode] for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L101-L104)

## particula.execution._cpu_citations._STEP_USES

*attribute* · *module attribute*

```python
_STEP_USES = {mode: uses | {'coagulation.brownian.discrete'} for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L105-L108)

## particula.execution._cpu_citations._STRATEGY_HOOKS

*attribute* · *module attribute*

```python
_STRATEGY_HOOKS = ('step', 'kernel', 'net_rate', 'gain_rate', 'loss_rate')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L937-L937)

## particula.execution._cpu_citations._child_return

*attribute* · *module attribute*

```python
_child_return: ContextVar[tuple] = ContextVar('brownian_child_return', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L592-L594)

## particula.execution._cpu_citations._receipt

*attribute* · *module attribute*

```python
_receipt: ContextVar[tuple] = ContextVar('brownian_transport_receipt', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L585-L587)

## particula.execution._cpu_citations.AcceptedEvidence

*class*

```python
class AcceptedEvidence
```

Retain only distinct observations and gaps across successful cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1161-L1244)

### particula.execution._cpu_citations.AcceptedEvidence._report

*attribute* · *instance attribute*

```python
_report = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1169-L1169)

### particula.execution._cpu_citations.AcceptedEvidence.execution

*attribute* · *instance attribute*

```python
execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1165-L1165)

### particula.execution._cpu_citations.AcceptedEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1168-L1168)

### particula.execution._cpu_citations.AcceptedEvidence.resumed

*attribute* · *instance attribute*

```python
resumed = resumed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1166-L1166)

### particula.execution._cpu_citations.AcceptedEvidence.uses

*attribute* · *instance attribute*

```python
uses = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1167-L1167)

### particula.execution._cpu_citations.AcceptedEvidence.__init__

*method*

```python
def __init__(resumed=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1164-L1169)

### particula.execution._cpu_citations.AcceptedEvidence.accept

*method*

```python
def accept(stage)
```

Publish evidence once the complete native state has advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1218-L1223)

### particula.execution._cpu_citations.AcceptedEvidence.record_process

*method* · *staticmethod*

```python
def record_process(process, bound_execute, uses, gaps, previous=None)
```

Stage process-level evidence conditional on accepting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1171-L1216)

### particula.execution._cpu_citations.AcceptedEvidence.report

*method*

```python
def report(steps, time)
```

Resolve the catalog at most once per accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1225-L1244)

## particula.execution._cpu_citations._DensityScope

*class*

```python
class _DensityScope
```

Stage the set of rates consumed by successful positive writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1017-L1028)

### particula.execution._cpu_citations._DensityScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1020-L1021)

### particula.execution._cpu_citations._DensityScope.__exit__

*method*

```python
def __exit__(exc_type, exc, tb)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1023-L1028)

## particula.execution._cpu_citations._TransportUse

*class*

```python
class _TransportUse
```

Follow native returns through the selected kernel and net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L651-L911)

### particula.execution._cpu_citations._TransportUse._tile

*method* · *staticmethod*

```python
def _tile(uses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L658-L663)

### particula.execution._cpu_citations._TransportUse.box

*method* · *staticmethod*

```python
def box(evaluate, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L904-L911)

### particula.execution._cpu_citations._TransportUse.charged_cutoff

*method* · *staticmethod*

```python
def charged_cutoff(kinetic=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L670-L674)

### particula.execution._cpu_citations._TransportUse.charged_neutral

*method* · *staticmethod*

```python
def charged_neutral()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L665-L668)

### particula.execution._cpu_citations._TransportUse.charged_reference

*method* · *staticmethod*

```python
def charged_reference(selected, kn)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L685-L696)

### particula.execution._cpu_citations._TransportUse.charged_result

*method* · *staticmethod*

```python
def charged_result(result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L707-L717)

### particula.execution._cpu_citations._TransportUse.charged_strategy_result

*method* · *staticmethod*

```python
def charged_strategy_result(result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L698-L705)

### particula.execution._cpu_citations._TransportUse.charged_terms

*method* · *staticmethod*

```python
def charged_terms(fit, correction)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L676-L683)

### particula.execution._cpu_citations._TransportUse.discard

*method* · *staticmethod*

```python
def discard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L654-L656)

### particula.execution._cpu_citations._TransportUse.implementation

*method* · *staticmethod*

```python
def implementation(diffusivity, result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L719-L725)

### particula.execution._cpu_citations._TransportUse.kernel

*method* · *staticmethod*

```python
def kernel(method, material, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L814-L832)

### particula.execution._cpu_citations._TransportUse.material

*method* · *staticmethod*

```python
def material(law, system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L778-L787)

### particula.execution._cpu_citations._TransportUse.net

*method* · *staticmethod*

```python
def net(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L889-L902)

### particula.execution._cpu_citations._TransportUse.pair

*method* · *staticmethod*

```python
def pair(transport, pair, diffusivity, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L767-L776)

### particula.execution._cpu_citations._TransportUse.rate_return

*method* · *staticmethod*

```python
def rate_return(role, function, kernel, result, mode=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L858-L887)

### particula.execution._cpu_citations._TransportUse.selected_kernel

*method* · *staticmethod*

```python
def selected_kernel(strategy, method, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L834-L856)

### particula.execution._cpu_citations._TransportUse.shear

*method* · *staticmethod*

```python
def shear(air, kernel, kinematic, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L800-L807)

### particula.execution._cpu_citations._TransportUse.shear_material

*method* · *staticmethod*

```python
def shear_material(system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L809-L812)

### particula.execution._cpu_citations._TransportUse.transport

*method* · *staticmethod*

```python
def transport(path, radius, quotient, diffusivity, operands, speed, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L727-L765)

### particula.execution._cpu_citations._TransportUse.viscosity

*method* · *staticmethod*

```python
def viscosity(law, convert, dynamic, kinematic)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L789-L798)

## particula.execution._cpu_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L575-L580)

## particula.execution._cpu_citations._charged_density_scope

*function*

```python
def _charged_density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1089-L1092)

## particula.execution._cpu_citations._density_scope

*function*

```python
def _density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1095-L1105)

## particula.execution._cpu_citations._fields

*function*

```python
def _fields(component)
```

Read native storage without invoking user-defined descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L149-L157)

## particula.execution._cpu_citations._hook_inventory

*function*

```python
def _hook_inventory(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L914-L921)

## particula.execution._cpu_citations._indexed_strategy

*function*

```python
def _indexed_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L267-L268)

## particula.execution._cpu_citations._matches

*function*

```python
def _matches(stage, *values, target=_receipt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L614-L622)

## particula.execution._cpu_citations._name

*function*

```python
def _name(component)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L975-L977)

## particula.execution._cpu_citations._namespaces

*function* · *cached*

```python
def _namespaces(mro)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L142-L146)

## particula.execution._cpu_citations._native_brownian_strategy

*function*

```python
def _native_brownian_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L205-L227)

## particula.execution._cpu_citations._native_charged_strategy

*function*

```python
def _native_charged_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L230-L248)

## particula.execution._cpu_citations._native_dispatch

*function*

```python
def _native_dispatch(component, hooks, inventory)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L961-L965)

## particula.execution._cpu_citations._native_process

*function*

```python
def _native_process(process, accepts)
```

Identify an admitted native discrete process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L192-L202)

## particula.execution._cpu_citations._native_rates

*function*

```python
def _native_rates()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L171-L178)

## particula.execution._cpu_citations._native_shear_strategy

*function*

```python
def _native_shear_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L251-L264)

## particula.execution._cpu_citations._native_transport_hooks

*function*

```python
def _native_transport_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L379-L383)

## particula.execution._cpu_citations._observe_return

*function*

```python
def _observe_return(stage, func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L625-L648)

## particula.execution._cpu_citations._ordinary_hook

*function*

```python
def _ordinary_hook(component, attributes, name, expected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L980-L986)

## particula.execution._cpu_citations._publish_transport

*function*

```python
def _publish_transport(observed, result, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L554-L572)

## particula.execution._cpu_citations._record_coagulation

*function*

```python
def _record_coagulation(process, strategy, gaps, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1108-L1158)

## particula.execution._cpu_citations._remember

*function*

```python
def _remember(stage, *values, target=_receipt, uses=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L597-L611)

## particula.execution._cpu_citations._run_query

*function*

```python
def _run_query(stage, func, args, options, eligible)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L495-L551)

## particula.execution._cpu_citations._stored

*function*

```python
def _stored(component, name)
```

Admit an ordinary instance field only on an unmodified lookup path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L160-L168)

## particula.execution._cpu_citations._strategy_gaps

*function*

```python
def _strategy_gaps(strategy, gaps, seen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L989-L1014)

## particula.execution._cpu_citations._unchanged_hooks

*function*

```python
def _unchanged_hooks(obj, hooks)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L181-L185)

## particula.execution._cpu_citations._valid_reference_inputs

*function*

```python
def _valid_reference_inputs(radius, mass, charge, temperature, pressure)
```

Bound integer operations on the original reference operands.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L271-L295)

## particula.execution._cpu_citations.native_brownian_transport

*function*

```python
def native_brownian_transport(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L188-L189)

## particula.execution._cpu_citations.observe_density_rate

*function*

```python
def observe_density_rate(evaluate, strategy, *args, **kwargs)
```

Check the working strategy after box setup and control validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1031-L1055)

## particula.execution._cpu_citations.run_charged_system

*function*

```python
def run_charged_system(func, radius, mass, charge, temperature, pressure, mode)
```

Keep all provisional tiles local to this system-state query.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L298-L326)

## particula.execution._cpu_citations.run_rate_query

*function*

```python
def run_rate_query(func, process, aerosol)
```

Admit actual helper returns only after the whole query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L329-L376)

## particula.execution._cpu_citations.run_step

*function*

```python
def run_step(func, args, kwargs)
```

Direct native execute or strategy step inside an explicit collector.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1058-L1086)

## particula.execution._cpu_citations.run_strategy_query

*function*

```python
def run_strategy_query(func, strategy, particle, temperature, pressure, **options)
```

Run the original strategy and certify its actual numerical return.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L432-L492)

## particula.execution._cpu_citations.run_supplied_query

*function*

```python
def run_supplied_query(parent, *args, **options)
```

Supplied coefficients establish only the selected pair calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L386-L418)

## particula.execution._cpu_citations.run_transport_query

*function*

```python
def run_transport_query(func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L421-L429)
