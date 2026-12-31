# particula.execution._cpu_citations

*module*

Accepted CPU execution evidence, independent of checkpoint state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1-L1)

## particula.execution._cpu_citations._BINDING_DISPATCH

*attribute* · *module attribute*

```python
_BINDING_DISPATCH = _hook_inventory(BoundMechanism, _BINDING_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1081-L1081)

## particula.execution._cpu_citations._BINDING_HOOKS

*attribute* · *module attribute*

```python
_BINDING_HOOKS = ('__getattribute__', 'validate', 'requires_photolysis', 'requires_pressure', 'requires_falloff')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1074-L1080)

## particula.execution._cpu_citations._BROWNIAN_DISPATCH

*attribute* · *module attribute*

```python
_BROWNIAN_DISPATCH = _hook_inventory(brownian.BrownianCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1044-L1046)

## particula.execution._cpu_citations._BROWNIAN_TRANSPORT

*attribute* · *module attribute*

```python
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L96-L96)

## particula.execution._cpu_citations._CHARGED_DIMENSIONLESS

*attribute* · *module attribute*

```python
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1217-L1217)

## particula.execution._cpu_citations._CHARGED_DISPATCH

*attribute* · *module attribute*

```python
_CHARGED_DISPATCH = _hook_inventory(ChargedCoagulationStrategy, _CHARGED_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1055-L1055)

## particula.execution._cpu_citations._CHARGED_HOOKS

*attribute* · *module attribute*

```python
_CHARGED_HOOKS = (*_STRATEGY_HOOKS, 'dimensionless_kernel', 'diffusive_knudsen', 'coulomb_potential_ratio', 'friction_factor', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1047-L1054)

## particula.execution._cpu_citations._CHARGED_TRANSPORT

*attribute* · *module attribute*

```python
_CHARGED_TRANSPORT = _AIR_VISCOSITY | _AIR_PATH | {_PARTICLE_KNUDSEN, _SLIP, 'particle.transport.friction.numpy', 'coagulation.charged.dimensional'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L119-L128)

## particula.execution._cpu_citations._COMBINE_DISPATCH

*attribute* · *module attribute*

```python
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1063-L1063)

## particula.execution._cpu_citations._COMBINE_STEP

*attribute* · *module attribute*

```python
_COMBINE_STEP = CombineCoagulationStrategy.step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1216-L1216)

## particula.execution._cpu_citations._CONDENSATION_EXECUTE

*attribute* · *module attribute*

```python
_CONDENSATION_EXECUTE = MassCondensation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1472-L1472)

## particula.execution._cpu_citations._CONTACT

*attribute* · *module attribute*

```python
_CONTACT = 'particle.coulomb.potential'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L129-L129)

## particula.execution._cpu_citations._CONTINUUM

*attribute* · *module attribute*

```python
_CONTINUUM = 'particle.coulomb.continuum'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L131-L131)

## particula.execution._cpu_citations._DIFFUSIVE

*attribute* · *module attribute*

```python
_DIFFUSIVE = 'particle.coulomb.diffusive_knudsen'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L132-L132)

## particula.execution._cpu_citations._ENHANCED

*attribute* · *module attribute*

```python
_ENHANCED = _CHARGED_TRANSPORT | {_CONTACT, _KINETIC, _CONTINUUM, _DIFFUSIVE}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L134-L134)

## particula.execution._cpu_citations._EXECUTE_DISPATCH

*attribute* · *module attribute*

```python
_EXECUTE_DISPATCH = _hook_inventory(Coagulation, ('execute', '__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1039-L1041)

## particula.execution._cpu_citations._FULL_RATE

*attribute* · *module attribute*

```python
_FULL_RATE = _FULL_REFERENCE | {coagulation_rate._GAIN, coagulation_rate._OUTER}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L146-L146)

## particula.execution._cpu_citations._FULL_REFERENCE

*attribute* · *module attribute*

```python
_FULL_REFERENCE = _REFERENCE | {_DIFFUSIVE + '.numpy', dimensionless._FIT, dimensionless._CORRECTION, dimensionless._MODEL + '.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L140-L145)

## particula.execution._cpu_citations._FULL_STEP

*attribute* · *module attribute*

```python
_FULL_STEP = _FULL_RATE | {'coagulation.charged.discrete'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L147-L147)

## particula.execution._cpu_citations._GAS_LOOKUP

*attribute* · *module attribute*

```python
_GAS_LOOKUP = _hook_inventory(GasChemistry, ('__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1073-L1073)

## particula.execution._cpu_citations._KERNEL_USES

*attribute* · *module attribute*

```python
_KERNEL_USES = {mode: _BROWNIAN_TRANSPORT | {implementation} for (mode, implementation) in _PAIR.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L97-L100)

## particula.execution._cpu_citations._KINETIC

*attribute* · *module attribute*

```python
_KINETIC = 'particle.coulomb.kinetic'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L130-L130)

## particula.execution._cpu_citations._MISSING

*attribute* · *module attribute*

```python
_MISSING = object()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L149-L149)

## particula.execution._cpu_citations._MODEL_DISPATCH

*attribute* · *module attribute*

```python
_MODEL_DISPATCH = _hook_inventory(charged.CoulombGopalakrishnan2012KernelStrategy, _MODEL_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1057-L1059)

## particula.execution._cpu_citations._MODEL_HOOKS

*attribute* · *module attribute*

```python
_MODEL_HOOKS = ('dimensionless', 'kernel', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1056-L1056)

## particula.execution._cpu_citations._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = Coagulation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L148-L148)

## particula.execution._cpu_citations._NEUTRAL

*attribute* · *module attribute*

```python
_NEUTRAL = _CHARGED_TRANSPORT | {_DIFFUSIVE, dimensionless._FIT}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L133-L133)

## particula.execution._cpu_citations._OTHER_TRANSPORT

*attribute* · *module attribute*

```python
_OTHER_TRANSPORT = _AIR_VISCOSITY | {'coagulation.brownian.collection', _PARTICLE_KNUDSEN, _SLIP, _MOBILITY, _MEAN_SPEED}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L89-L95)

## particula.execution._cpu_citations._PAIR

*attribute* · *module attribute*

```python
_PAIR = {'optimized': 'coagulation.brownian.kernel.optimized', 'reference': 'coagulation.brownian.kernel.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L85-L88)

## particula.execution._cpu_citations._PROCESS_DISPATCH

*attribute* · *module attribute*

```python
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1043-L1043)

## particula.execution._cpu_citations._PROCESS_HOOKS

*attribute* · *module attribute*

```python
_PROCESS_HOOKS = ('execute', '_writer_fields', '_validate_batch', '_validate_gas_schema', '_box_worker', '_advance_box', '_execute_box', '_prepare_commit', '_publish_batch')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1028-L1038)

## particula.execution._cpu_citations._PROCESS_RULES

*attribute* · *module attribute*

```python
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1220-L1220)

## particula.execution._cpu_citations._RATE_USES

*attribute* · *module attribute*

```python
_RATE_USES = {mode: _KERNEL_USES[mode] | {coagulation_rate._GAIN, loss} for (mode, loss) in (('optimized', coagulation_rate._CONTRACTION), ('reference', coagulation_rate._OUTER))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L101-L107)

## particula.execution._cpu_citations._REFERENCE

*attribute* · *module attribute*

```python
_REFERENCE = _CHARGED_TRANSPORT | {{scope}.numpy for scope in (_CONTACT, _KINETIC, _CONTINUUM)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L135-L137)

## particula.execution._cpu_citations._SHEAR

*attribute* · *module attribute*

```python
_SHEAR = 'coagulation.shear.kernel'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L108-L108)

## particula.execution._cpu_citations._SHEAR_DISPATCH

*attribute* · *module attribute*

```python
_SHEAR_DISPATCH = _hook_inventory(TurbulentShearCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1060-L1062)

## particula.execution._cpu_citations._SHEAR_KERNEL_USES

*attribute* · *module attribute*

```python
_SHEAR_KERNEL_USES = kinematic_viscosity._AIR_USES | {_SHEAR}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L110-L110)

## particula.execution._cpu_citations._SHEAR_UPDATE

*attribute* · *module attribute*

```python
_SHEAR_UPDATE = 'coagulation.shear.discrete'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L109-L109)

## particula.execution._cpu_citations._SHEAR_USES

*attribute* · *module attribute*

```python
_SHEAR_USES = {mode: _SHEAR_KERNEL_USES | uses - _KERNEL_USES[mode] for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L111-L114)

## particula.execution._cpu_citations._STEP_USES

*attribute* · *module attribute*

```python
_STEP_USES = {mode: uses | {'coagulation.brownian.discrete'} for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L115-L118)

## particula.execution._cpu_citations._STRATEGY_HOOKS

*attribute* · *module attribute*

```python
_STRATEGY_HOOKS = ('step', 'kernel', 'net_rate', 'gain_rate', 'loss_rate')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1042-L1042)

## particula.execution._cpu_citations._child_return

*attribute* · *module attribute*

```python
_child_return: ContextVar[tuple] = ContextVar('brownian_child_return', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L680-L682)

## particula.execution._cpu_citations._receipt

*attribute* · *module attribute*

```python
_receipt: ContextVar[tuple] = ContextVar('brownian_transport_receipt', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L673-L675)

## particula.execution._cpu_citations.AcceptedEvidence

*class*

```python
class AcceptedEvidence
```

Retain only distinct observations and gaps across successful cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1496-L1586)

### particula.execution._cpu_citations.AcceptedEvidence._report

*attribute* · *instance attribute*

```python
_report = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1504-L1504)

### particula.execution._cpu_citations.AcceptedEvidence.execution

*attribute* · *instance attribute*

```python
execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1500-L1500)

### particula.execution._cpu_citations.AcceptedEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1503-L1503)

### particula.execution._cpu_citations.AcceptedEvidence.resumed

*attribute* · *instance attribute*

```python
resumed = resumed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1501-L1501)

### particula.execution._cpu_citations.AcceptedEvidence.uses

*attribute* · *instance attribute*

```python
uses = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1502-L1502)

### particula.execution._cpu_citations.AcceptedEvidence.__init__

*method*

```python
def __init__(resumed=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1499-L1504)

### particula.execution._cpu_citations.AcceptedEvidence.accept

*method*

```python
def accept(stage)
```

Publish evidence once the complete native state has advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1560-L1565)

### particula.execution._cpu_citations.AcceptedEvidence.record_process

*method* · *staticmethod*

```python
def record_process(process, bound_execute, uses, gaps, previous=None)
```

Stage process-level evidence conditional on accepting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1506-L1558)

### particula.execution._cpu_citations.AcceptedEvidence.report

*method*

```python
def report(steps, time)
```

Resolve the catalog at most once per accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1567-L1586)

## particula.execution._cpu_citations._CondensationScope

*class*

```python
class _CondensationScope(_collection._Boundary)
```

Bases: `particula.citations._collection._Boundary`

Keep process marks private until the owner accepts the entire cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1475-L1493)

### particula.execution._cpu_citations._CondensationScope.gaps

*attribute* · *class attribute* · *instance attribute*

```python
gaps: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1478-L1478)

### particula.execution._cpu_citations._CondensationScope.process

*attribute* · *instance attribute*

```python
process = process
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1483-L1483)

### particula.execution._cpu_citations._CondensationScope.uses

*attribute* · *class attribute* · *instance attribute*

```python
uses: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1479-L1479)

### particula.execution._cpu_citations._CondensationScope._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L164-L164)

### particula.execution._cpu_citations._CondensationScope._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L163-L163)

### particula.execution._cpu_citations._CondensationScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1485-L1486)

### particula.execution._cpu_citations._CondensationScope.__init__

*method*

```python
def __init__(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1481-L1483)

### particula.execution._cpu_citations._CondensationScope._commit

*method*

```python
def _commit(frame)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1488-L1493)

### particula.execution._cpu_citations._CondensationScope.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L173-L189)

### particula.execution._cpu_citations._CondensationScope._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L166-L171)

### particula.execution._cpu_citations._CondensationScope._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L191-L210)

## particula.execution._cpu_citations._DensityScope

*class*

```python
class _DensityScope
```

Stage the set of rates consumed by successful positive writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1298-L1309)

### particula.execution._cpu_citations._DensityScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1301-L1302)

### particula.execution._cpu_citations._DensityScope.__exit__

*method*

```python
def __exit__(exc_type, exc, tb)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1304-L1309)

## particula.execution._cpu_citations._HeatingScope

*class*

```python
class _HeatingScope(_collection._Boundary)
```

Bases: `particula.citations._collection._Boundary`

Keep optical and thermal observations private until cycle acceptance.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1285-L1295)

### particula.execution._cpu_citations._HeatingScope.gaps

*attribute* · *class attribute* · *instance attribute*

```python
gaps: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1288-L1288)

### particula.execution._cpu_citations._HeatingScope.uses

*attribute* · *class attribute* · *instance attribute*

```python
uses: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1289-L1289)

### particula.execution._cpu_citations._HeatingScope._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L164-L164)

### particula.execution._cpu_citations._HeatingScope._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L163-L163)

### particula.execution._cpu_citations._HeatingScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1291-L1292)

### particula.execution._cpu_citations._HeatingScope._commit

*method*

```python
def _commit(frame)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1294-L1295)

### particula.execution._cpu_citations._HeatingScope.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L173-L189)

### particula.execution._cpu_citations._HeatingScope.__init__

*method*

```python
def __init__()
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L162-L164)

### particula.execution._cpu_citations._HeatingScope._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L166-L171)

### particula.execution._cpu_citations._HeatingScope._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L191-L210)

## particula.execution._cpu_citations._TransportUse

*class*

```python
class _TransportUse
```

Follow native returns through the selected kernel and net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L745-L1015)

### particula.execution._cpu_citations._TransportUse._tile

*method* · *staticmethod*

```python
def _tile(uses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L752-L757)

### particula.execution._cpu_citations._TransportUse.box

*method* · *staticmethod*

```python
def box(evaluate, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1008-L1015)

### particula.execution._cpu_citations._TransportUse.charged_cutoff

*method* · *staticmethod*

```python
def charged_cutoff(kinetic=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L764-L768)

### particula.execution._cpu_citations._TransportUse.charged_neutral

*method* · *staticmethod*

```python
def charged_neutral()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L759-L762)

### particula.execution._cpu_citations._TransportUse.charged_reference

*method* · *staticmethod*

```python
def charged_reference(selected, kn)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L779-L790)

### particula.execution._cpu_citations._TransportUse.charged_result

*method* · *staticmethod*

```python
def charged_result(result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L801-L811)

### particula.execution._cpu_citations._TransportUse.charged_strategy_result

*method* · *staticmethod*

```python
def charged_strategy_result(result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L792-L799)

### particula.execution._cpu_citations._TransportUse.charged_terms

*method* · *staticmethod*

```python
def charged_terms(fit, correction)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L770-L777)

### particula.execution._cpu_citations._TransportUse.discard

*method* · *staticmethod*

```python
def discard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L748-L750)

### particula.execution._cpu_citations._TransportUse.implementation

*method* · *staticmethod*

```python
def implementation(diffusivity, result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L813-L819)

### particula.execution._cpu_citations._TransportUse.kernel

*method* · *staticmethod*

```python
def kernel(method, material, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L918-L938)

### particula.execution._cpu_citations._TransportUse.material

*method* · *staticmethod*

```python
def material(law, system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L872-L881)

### particula.execution._cpu_citations._TransportUse.net

*method* · *staticmethod*

```python
def net(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L993-L1006)

### particula.execution._cpu_citations._TransportUse.pair

*method* · *staticmethod*

```python
def pair(transport, pair, diffusivity, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L861-L870)

### particula.execution._cpu_citations._TransportUse.rate_return

*method* · *staticmethod*

```python
def rate_return(role, function, kernel, result, mode=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L962-L991)

### particula.execution._cpu_citations._TransportUse.selected_kernel

*method* · *staticmethod*

```python
def selected_kernel(strategy, method, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L940-L960)

### particula.execution._cpu_citations._TransportUse.shear

*method* · *staticmethod*

```python
def shear(air, kernel, kinematic, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L895-L907)

### particula.execution._cpu_citations._TransportUse.shear_material

*method* · *staticmethod*

```python
def shear_material(system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L909-L916)

### particula.execution._cpu_citations._TransportUse.transport

*method* · *staticmethod*

```python
def transport(path, radius, quotient, diffusivity, operands, speed, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L821-L859)

### particula.execution._cpu_citations._TransportUse.viscosity

*method* · *staticmethod*

```python
def viscosity(law, convert, dynamic, kinematic)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L883-L893)

## particula.execution._cpu_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L663-L668)

## particula.execution._cpu_citations._charged_density_scope

*function*

```python
def _charged_density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1377-L1380)

## particula.execution._cpu_citations._density_scope

*function*

```python
def _density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1383-L1393)

## particula.execution._cpu_citations._fields

*function*

```python
def _fields(component)
```

Read native storage without invoking user-defined descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L159-L167)

## particula.execution._cpu_citations._gas_scope

*function*

```python
def _gas_scope(process, aerosol=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1199-L1213)

## particula.execution._cpu_citations._heating_scope

*function*

```python
def _heating_scope(process, execute, gaps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1273-L1282)

## particula.execution._cpu_citations._hook_inventory

*function*

```python
def _hook_inventory(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1018-L1025)

## particula.execution._cpu_citations._indexed_strategy

*function*

```python
def _indexed_strategy(obj, *, stage='step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L286-L291)

## particula.execution._cpu_citations._matches

*function*

```python
def _matches(stage, *values, target=_receipt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L704-L712)

## particula.execution._cpu_citations._name

*function*

```python
def _name(component)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1231-L1233)

## particula.execution._cpu_citations._namespaces

*function* · *cached*

```python
def _namespaces(mro)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L152-L156)

## particula.execution._cpu_citations._native_brownian_strategy

*function*

```python
def _native_brownian_strategy(obj, *, stage='step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L228-L246)

## particula.execution._cpu_citations._native_charged_strategy

*function*

```python
def _native_charged_strategy(obj, *, stage='step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L249-L263)

## particula.execution._cpu_citations._native_dispatch

*function*

```python
def _native_dispatch(component, hooks, inventory)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1066-L1070)

## particula.execution._cpu_citations._native_gas_rates

*function*

```python
def _native_gas_rates(bound, *, closed, stiff)
```

Check only the rate evaluators consumed by this channel set.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1084-L1127)

## particula.execution._cpu_citations._native_gas_solver

*function*

```python
def _native_gas_solver(process, bound)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1144-L1179)

## particula.execution._cpu_citations._native_gas_staging

*function*

```python
def _native_gas_staging(process, aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1182-L1196)

## particula.execution._cpu_citations._native_process

*function*

```python
def _native_process(process, accepts)
```

Identify an admitted native discrete process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L202-L212)

## particula.execution._cpu_citations._native_rate_path

*function*

```python
def _native_rate_path(stage)
```

Check the rate callable selected by this query or step.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L215-L225)

## particula.execution._cpu_citations._native_rates

*function*

```python
def _native_rates()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L181-L188)

## particula.execution._cpu_citations._native_shear_strategy

*function*

```python
def _native_shear_strategy(obj, *, stage='step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L266-L283)

## particula.execution._cpu_citations._native_stages

*function*

```python
def _native_stages(stiff)
```

Qualify the selected gas solver's path to the derivative.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1130-L1141)

## particula.execution._cpu_citations._native_transport_hooks

*function*

```python
def _native_transport_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L405-L409)

## particula.execution._cpu_citations._nested_shear_query

*function*

```python
def _nested_shear_query(func, native, args)
```

Match each shear return to its immediate consumer.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L447-L465)

## particula.execution._cpu_citations._observe_return

*function*

```python
def _observe_return(stage, func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L715-L742)

## particula.execution._cpu_citations._ordinary_hook

*function*

```python
def _ordinary_hook(component, attributes, name, expected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1236-L1242)

## particula.execution._cpu_citations._publish_transport

*function*

```python
def _publish_transport(observed, result, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L642-L660)

## particula.execution._cpu_citations._record_coagulation

*function*

```python
def _record_coagulation(process, strategy, gaps, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1396-L1429)

## particula.execution._cpu_citations._record_composite

*function*

```python
def _record_composite(process, strategy, gaps)
```

Admit a native sum or retain the uncovered strategy paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1432-L1469)

## particula.execution._cpu_citations._record_process_rule

*function*

```python
def _record_process_rule(process, rule, uses)
```

Stage an optional unconditional use after confirming native dispatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1223-L1228)

## particula.execution._cpu_citations._remember

*function*

```python
def _remember(stage, *values, target=_receipt, uses=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L685-L701)

## particula.execution._cpu_citations._run_query

*function*

```python
def _run_query(stage, func, args, options, eligible)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L582-L639)

## particula.execution._cpu_citations._stored

*function*

```python
def _stored(component, name)
```

Admit an ordinary instance field only on an unmodified lookup path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L170-L178)

## particula.execution._cpu_citations._strategy_gaps

*function*

```python
def _strategy_gaps(strategy, gaps, seen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1245-L1270)

## particula.execution._cpu_citations._unchanged_hooks

*function*

```python
def _unchanged_hooks(obj, hooks)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L191-L195)

## particula.execution._cpu_citations._valid_reference_inputs

*function*

```python
def _valid_reference_inputs(radius, mass, charge, temperature, pressure)
```

Bound integer operations on the original reference operands.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L294-L318)

## particula.execution._cpu_citations.native_brownian_transport

*function*

```python
def native_brownian_transport(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L198-L199)

## particula.execution._cpu_citations.observe_density_rate

*function*

```python
def observe_density_rate(evaluate, strategy, *args, **kwargs)
```

Check the working strategy after box setup and control validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1312-L1338)

## particula.execution._cpu_citations.run_charged_system

*function*

```python
def run_charged_system(func, radius, mass, charge, temperature, pressure, mode)
```

Keep all provisional tiles local to this system-state query.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L321-L349)

## particula.execution._cpu_citations.run_rate_query

*function*

```python
def run_rate_query(func, process, aerosol)
```

Admit actual helper returns only after the whole query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L352-L402)

## particula.execution._cpu_citations.run_shear_query

*function*

```python
def run_shear_query(func, native, radius, dissipation, *inputs)
```

Separate supplied viscosity from the validated air calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L468-L502)

## particula.execution._cpu_citations.run_step

*function*

```python
def run_step(func, args, kwargs)
```

Direct native execute or strategy step inside an explicit collector.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1341-L1374)

## particula.execution._cpu_citations.run_strategy_query

*function*

```python
def run_strategy_query(func, strategy, particle, temperature, pressure, **options)
```

Run the original strategy and certify its actual numerical return.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L516-L579)

## particula.execution._cpu_citations.run_supplied_query

*function*

```python
def run_supplied_query(parent, *args, **options)
```

Supplied coefficients establish only the selected pair calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L412-L444)

## particula.execution._cpu_citations.run_transport_query

*function*

```python
def run_transport_query(func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L505-L513)
