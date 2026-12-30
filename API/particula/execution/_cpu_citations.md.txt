# particula.execution._cpu_citations

*module*

Accepted CPU execution evidence, independent of checkpoint state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1-L1)

## particula.execution._cpu_citations._BROWNIAN_DISPATCH

*attribute* · *module attribute*

```python
_BROWNIAN_DISPATCH = _hook_inventory(brownian.BrownianCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L941-L943)

## particula.execution._cpu_citations._BROWNIAN_TRANSPORT

*attribute* · *module attribute*

```python
_BROWNIAN_TRANSPORT = _OTHER_TRANSPORT | _AIR_PATH
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L91-L91)

## particula.execution._cpu_citations._CHARGED_DIMENSIONLESS

*attribute* · *module attribute*

```python
_CHARGED_DIMENSIONLESS = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L971-L971)

## particula.execution._cpu_citations._CHARGED_DISPATCH

*attribute* · *module attribute*

```python
_CHARGED_DISPATCH = _hook_inventory(ChargedCoagulationStrategy, _CHARGED_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L952-L952)

## particula.execution._cpu_citations._CHARGED_HOOKS

*attribute* · *module attribute*

```python
_CHARGED_HOOKS = (*_STRATEGY_HOOKS, 'dimensionless_kernel', 'diffusive_knudsen', 'coulomb_potential_ratio', 'friction_factor', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L944-L951)

## particula.execution._cpu_citations._CHARGED_TRANSPORT

*attribute* · *module attribute*

```python
_CHARGED_TRANSPORT = _AIR_VISCOSITY | _AIR_PATH | {_PARTICLE_KNUDSEN, _SLIP, 'particle.transport.friction.numpy', 'coagulation.charged.dimensional'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L111-L120)

## particula.execution._cpu_citations._COMBINE_DISPATCH

*attribute* · *module attribute*

```python
_COMBINE_DISPATCH = _hook_inventory(CombineCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L960-L960)

## particula.execution._cpu_citations._COMBINE_STEP

*attribute* · *module attribute*

```python
_COMBINE_STEP = CombineCoagulationStrategy.step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L970-L970)

## particula.execution._cpu_citations._CONDENSATION_EXECUTE

*attribute* · *module attribute*

```python
_CONDENSATION_EXECUTE = MassCondensation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1188-L1188)

## particula.execution._cpu_citations._CONTACT

*attribute* · *module attribute*

```python
_CONTACT = 'particle.coulomb.potential'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L121-L121)

## particula.execution._cpu_citations._CONTINUUM

*attribute* · *module attribute*

```python
_CONTINUUM = 'particle.coulomb.continuum'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L123-L123)

## particula.execution._cpu_citations._DIFFUSIVE

*attribute* · *module attribute*

```python
_DIFFUSIVE = 'particle.coulomb.diffusive_knudsen'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L124-L124)

## particula.execution._cpu_citations._ENHANCED

*attribute* · *module attribute*

```python
_ENHANCED = _CHARGED_TRANSPORT | {_CONTACT, _KINETIC, _CONTINUUM, _DIFFUSIVE}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L126-L126)

## particula.execution._cpu_citations._EXECUTE_DISPATCH

*attribute* · *module attribute*

```python
_EXECUTE_DISPATCH = _hook_inventory(Coagulation, ('execute', '__getattribute__'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L936-L938)

## particula.execution._cpu_citations._FULL_RATE

*attribute* · *module attribute*

```python
_FULL_RATE = _FULL_REFERENCE | {coagulation_rate._GAIN, coagulation_rate._OUTER}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L138-L138)

## particula.execution._cpu_citations._FULL_REFERENCE

*attribute* · *module attribute*

```python
_FULL_REFERENCE = _REFERENCE | {_DIFFUSIVE + '.numpy', dimensionless._FIT, dimensionless._CORRECTION, dimensionless._MODEL + '.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L132-L137)

## particula.execution._cpu_citations._FULL_STEP

*attribute* · *module attribute*

```python
_FULL_STEP = _FULL_RATE | {'coagulation.charged.discrete'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L139-L139)

## particula.execution._cpu_citations._KERNEL_USES

*attribute* · *module attribute*

```python
_KERNEL_USES = {mode: _BROWNIAN_TRANSPORT | {implementation} for (mode, implementation) in _PAIR.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L92-L95)

## particula.execution._cpu_citations._KINETIC

*attribute* · *module attribute*

```python
_KINETIC = 'particle.coulomb.kinetic'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L122-L122)

## particula.execution._cpu_citations._MISSING

*attribute* · *module attribute*

```python
_MISSING = object()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L141-L141)

## particula.execution._cpu_citations._MODEL_DISPATCH

*attribute* · *module attribute*

```python
_MODEL_DISPATCH = _hook_inventory(charged.CoulombGopalakrishnan2012KernelStrategy, _MODEL_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L954-L956)

## particula.execution._cpu_citations._MODEL_HOOKS

*attribute* · *module attribute*

```python
_MODEL_HOOKS = ('dimensionless', 'kernel', '__getattribute__')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L953-L953)

## particula.execution._cpu_citations._NATIVE_EXECUTE

*attribute* · *module attribute*

```python
_NATIVE_EXECUTE = Coagulation.execute
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L140-L140)

## particula.execution._cpu_citations._NEUTRAL

*attribute* · *module attribute*

```python
_NEUTRAL = _CHARGED_TRANSPORT | {_DIFFUSIVE, dimensionless._FIT}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L125-L125)

## particula.execution._cpu_citations._OTHER_TRANSPORT

*attribute* · *module attribute*

```python
_OTHER_TRANSPORT = _AIR_VISCOSITY | {'coagulation.brownian.collection', _PARTICLE_KNUDSEN, _SLIP, _MOBILITY, _MEAN_SPEED}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L84-L90)

## particula.execution._cpu_citations._PAIR

*attribute* · *module attribute*

```python
_PAIR = {'optimized': 'coagulation.brownian.kernel.optimized', 'reference': 'coagulation.brownian.kernel.reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L80-L83)

## particula.execution._cpu_citations._PROCESS_DISPATCH

*attribute* · *module attribute*

```python
_PROCESS_DISPATCH = _hook_inventory(Coagulation, _PROCESS_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L940-L940)

## particula.execution._cpu_citations._PROCESS_HOOKS

*attribute* · *module attribute*

```python
_PROCESS_HOOKS = ('execute', '_writer_fields', '_validate_batch', '_validate_gas_schema', '_box_worker', '_advance_box', '_execute_box', '_prepare_commit')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L926-L935)

## particula.execution._cpu_citations._PROCESS_RULES

*attribute* · *module attribute*

```python
_PROCESS_RULES: dict[tuple[type, Callable], Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L974-L974)

## particula.execution._cpu_citations._RATE_USES

*attribute* · *module attribute*

```python
_RATE_USES = {mode: _KERNEL_USES[mode] | {coagulation_rate._GAIN, loss} for (mode, loss) in (('optimized', coagulation_rate._CONTRACTION), ('reference', coagulation_rate._OUTER))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L96-L102)

## particula.execution._cpu_citations._REFERENCE

*attribute* · *module attribute*

```python
_REFERENCE = _CHARGED_TRANSPORT | {{scope}.numpy for scope in (_CONTACT, _KINETIC, _CONTINUUM)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L127-L129)

## particula.execution._cpu_citations._SHEAR_DISPATCH

*attribute* · *module attribute*

```python
_SHEAR_DISPATCH = _hook_inventory(TurbulentShearCoagulationStrategy, _STRATEGY_HOOKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L957-L959)

## particula.execution._cpu_citations._SHEAR_USES

*attribute* · *module attribute*

```python
_SHEAR_USES = {mode: kinematic_viscosity._AIR_USES | uses - _KERNEL_USES[mode] for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L103-L106)

## particula.execution._cpu_citations._STEP_USES

*attribute* · *module attribute*

```python
_STEP_USES = {mode: uses | {'coagulation.brownian.discrete'} for (mode, uses) in _RATE_USES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L107-L110)

## particula.execution._cpu_citations._STRATEGY_HOOKS

*attribute* · *module attribute*

```python
_STRATEGY_HOOKS = ('step', 'kernel', 'net_rate', 'gain_rate', 'loss_rate')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L939-L939)

## particula.execution._cpu_citations._child_return

*attribute* · *module attribute*

```python
_child_return: ContextVar[tuple] = ContextVar('brownian_child_return', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L594-L596)

## particula.execution._cpu_citations._receipt

*attribute* · *module attribute*

```python
_receipt: ContextVar[tuple] = ContextVar('brownian_transport_receipt', default=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L587-L589)

## particula.execution._cpu_citations.AcceptedEvidence

*class*

```python
class AcceptedEvidence
```

Retain only distinct observations and gaps across successful cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1212-L1300)

### particula.execution._cpu_citations.AcceptedEvidence._report

*attribute* · *instance attribute*

```python
_report = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1220-L1220)

### particula.execution._cpu_citations.AcceptedEvidence.execution

*attribute* · *instance attribute*

```python
execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1216-L1216)

### particula.execution._cpu_citations.AcceptedEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1219-L1219)

### particula.execution._cpu_citations.AcceptedEvidence.resumed

*attribute* · *instance attribute*

```python
resumed = resumed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1217-L1217)

### particula.execution._cpu_citations.AcceptedEvidence.uses

*attribute* · *instance attribute*

```python
uses = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1218-L1218)

### particula.execution._cpu_citations.AcceptedEvidence.__init__

*method*

```python
def __init__(resumed=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1215-L1220)

### particula.execution._cpu_citations.AcceptedEvidence.accept

*method*

```python
def accept(stage)
```

Publish evidence once the complete native state has advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1274-L1279)

### particula.execution._cpu_citations.AcceptedEvidence.record_process

*method* · *staticmethod*

```python
def record_process(process, bound_execute, uses, gaps, previous=None)
```

Stage process-level evidence conditional on accepting the cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1222-L1272)

### particula.execution._cpu_citations.AcceptedEvidence.report

*method*

```python
def report(steps, time)
```

Resolve the catalog at most once per accepted boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1281-L1300)

## particula.execution._cpu_citations._CondensationScope

*class*

```python
class _CondensationScope(_collection._Boundary)
```

Bases: `particula.citations._collection._Boundary`

Keep process marks private until the owner accepts the entire cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1191-L1209)

### particula.execution._cpu_citations._CondensationScope.gaps

*attribute* · *class attribute* · *instance attribute*

```python
gaps: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1194-L1194)

### particula.execution._cpu_citations._CondensationScope.process

*attribute* · *instance attribute*

```python
process = process
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1199-L1199)

### particula.execution._cpu_citations._CondensationScope.uses

*attribute* · *class attribute* · *instance attribute*

```python
uses: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1195-L1195)

### particula.execution._cpu_citations._CondensationScope._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L156-L156)

### particula.execution._cpu_citations._CondensationScope._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L155-L155)

### particula.execution._cpu_citations._CondensationScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1201-L1202)

### particula.execution._cpu_citations._CondensationScope.__init__

*method*

```python
def __init__(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1197-L1199)

### particula.execution._cpu_citations._CondensationScope._commit

*method*

```python
def _commit(frame)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1204-L1209)

### particula.execution._cpu_citations._CondensationScope.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L165-L181)

### particula.execution._cpu_citations._CondensationScope._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L158-L163)

### particula.execution._cpu_citations._CondensationScope._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L183-L202)

## particula.execution._cpu_citations._DensityScope

*class*

```python
class _DensityScope
```

Stage the set of rates consumed by successful positive writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1044-L1055)

### particula.execution._cpu_citations._DensityScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1047-L1048)

### particula.execution._cpu_citations._DensityScope.__exit__

*method*

```python
def __exit__(exc_type, exc, tb)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1050-L1055)

## particula.execution._cpu_citations._HeatingScope

*class*

```python
class _HeatingScope(_collection._Boundary)
```

Bases: `particula.citations._collection._Boundary`

Keep optical and thermal observations private until cycle acceptance.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1031-L1041)

### particula.execution._cpu_citations._HeatingScope.gaps

*attribute* · *class attribute* · *instance attribute*

```python
gaps: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1034-L1034)

### particula.execution._cpu_citations._HeatingScope.uses

*attribute* · *class attribute* · *instance attribute*

```python
uses: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1035-L1035)

### particula.execution._cpu_citations._HeatingScope._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L156-L156)

### particula.execution._cpu_citations._HeatingScope._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L155-L155)

### particula.execution._cpu_citations._HeatingScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1037-L1038)

### particula.execution._cpu_citations._HeatingScope._commit

*method*

```python
def _commit(frame)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1040-L1041)

### particula.execution._cpu_citations._HeatingScope.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L165-L181)

### particula.execution._cpu_citations._HeatingScope.__init__

*method*

```python
def __init__()
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L154-L156)

### particula.execution._cpu_citations._HeatingScope._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L158-L163)

### particula.execution._cpu_citations._HeatingScope._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L183-L202)

## particula.execution._cpu_citations._TransportUse

*class*

```python
class _TransportUse
```

Follow native returns through the selected kernel and net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L653-L913)

### particula.execution._cpu_citations._TransportUse._tile

*method* · *staticmethod*

```python
def _tile(uses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L660-L665)

### particula.execution._cpu_citations._TransportUse.box

*method* · *staticmethod*

```python
def box(evaluate, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L906-L913)

### particula.execution._cpu_citations._TransportUse.charged_cutoff

*method* · *staticmethod*

```python
def charged_cutoff(kinetic=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L672-L676)

### particula.execution._cpu_citations._TransportUse.charged_neutral

*method* · *staticmethod*

```python
def charged_neutral()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L667-L670)

### particula.execution._cpu_citations._TransportUse.charged_reference

*method* · *staticmethod*

```python
def charged_reference(selected, kn)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L687-L698)

### particula.execution._cpu_citations._TransportUse.charged_result

*method* · *staticmethod*

```python
def charged_result(result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L709-L719)

### particula.execution._cpu_citations._TransportUse.charged_strategy_result

*method* · *staticmethod*

```python
def charged_strategy_result(result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L700-L707)

### particula.execution._cpu_citations._TransportUse.charged_terms

*method* · *staticmethod*

```python
def charged_terms(fit, correction)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L678-L685)

### particula.execution._cpu_citations._TransportUse.discard

*method* · *staticmethod*

```python
def discard()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L656-L658)

### particula.execution._cpu_citations._TransportUse.implementation

*method* · *staticmethod*

```python
def implementation(diffusivity, result, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L721-L727)

### particula.execution._cpu_citations._TransportUse.kernel

*method* · *staticmethod*

```python
def kernel(method, material, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L816-L834)

### particula.execution._cpu_citations._TransportUse.material

*method* · *staticmethod*

```python
def material(law, system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L780-L789)

### particula.execution._cpu_citations._TransportUse.net

*method* · *staticmethod*

```python
def net(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L891-L904)

### particula.execution._cpu_citations._TransportUse.pair

*method* · *staticmethod*

```python
def pair(transport, pair, diffusivity, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L769-L778)

### particula.execution._cpu_citations._TransportUse.rate_return

*method* · *staticmethod*

```python
def rate_return(role, function, kernel, result, mode=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L860-L889)

### particula.execution._cpu_citations._TransportUse.selected_kernel

*method* · *staticmethod*

```python
def selected_kernel(strategy, method, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L836-L858)

### particula.execution._cpu_citations._TransportUse.shear

*method* · *staticmethod*

```python
def shear(air, kernel, kinematic, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L802-L809)

### particula.execution._cpu_citations._TransportUse.shear_material

*method* · *staticmethod*

```python
def shear_material(system, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L811-L814)

### particula.execution._cpu_citations._TransportUse.transport

*method* · *staticmethod*

```python
def transport(path, radius, quotient, diffusivity, operands, speed, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L729-L767)

### particula.execution._cpu_citations._TransportUse.viscosity

*method* · *staticmethod*

```python
def viscosity(law, convert, dynamic, kinematic)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L791-L800)

## particula.execution._cpu_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L577-L582)

## particula.execution._cpu_citations._charged_density_scope

*function*

```python
def _charged_density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1116-L1119)

## particula.execution._cpu_citations._density_scope

*function*

```python
def _density_scope(mode, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1122-L1132)

## particula.execution._cpu_citations._fields

*function*

```python
def _fields(component)
```

Read native storage without invoking user-defined descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L151-L159)

## particula.execution._cpu_citations._heating_scope

*function*

```python
def _heating_scope(process, execute, gaps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1019-L1028)

## particula.execution._cpu_citations._hook_inventory

*function*

```python
def _hook_inventory(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L916-L923)

## particula.execution._cpu_citations._indexed_strategy

*function*

```python
def _indexed_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L269-L270)

## particula.execution._cpu_citations._matches

*function*

```python
def _matches(stage, *values, target=_receipt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L616-L624)

## particula.execution._cpu_citations._name

*function*

```python
def _name(component)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L977-L979)

## particula.execution._cpu_citations._namespaces

*function* · *cached*

```python
def _namespaces(mro)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L144-L148)

## particula.execution._cpu_citations._native_brownian_strategy

*function*

```python
def _native_brownian_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L207-L229)

## particula.execution._cpu_citations._native_charged_strategy

*function*

```python
def _native_charged_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L232-L250)

## particula.execution._cpu_citations._native_dispatch

*function*

```python
def _native_dispatch(component, hooks, inventory)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L963-L967)

## particula.execution._cpu_citations._native_process

*function*

```python
def _native_process(process, accepts)
```

Identify an admitted native discrete process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L194-L204)

## particula.execution._cpu_citations._native_rates

*function*

```python
def _native_rates()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L173-L180)

## particula.execution._cpu_citations._native_shear_strategy

*function*

```python
def _native_shear_strategy(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L253-L266)

## particula.execution._cpu_citations._native_transport_hooks

*function*

```python
def _native_transport_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L381-L385)

## particula.execution._cpu_citations._observe_return

*function*

```python
def _observe_return(stage, func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L627-L650)

## particula.execution._cpu_citations._ordinary_hook

*function*

```python
def _ordinary_hook(component, attributes, name, expected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L982-L988)

## particula.execution._cpu_citations._publish_transport

*function*

```python
def _publish_transport(observed, result, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L556-L574)

## particula.execution._cpu_citations._record_coagulation

*function*

```python
def _record_coagulation(process, strategy, gaps, previous)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1135-L1185)

## particula.execution._cpu_citations._remember

*function*

```python
def _remember(stage, *values, target=_receipt, uses=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L599-L613)

## particula.execution._cpu_citations._run_query

*function*

```python
def _run_query(stage, func, args, options, eligible)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L497-L553)

## particula.execution._cpu_citations._stored

*function*

```python
def _stored(component, name)
```

Admit an ordinary instance field only on an unmodified lookup path.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L162-L170)

## particula.execution._cpu_citations._strategy_gaps

*function*

```python
def _strategy_gaps(strategy, gaps, seen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L991-L1016)

## particula.execution._cpu_citations._unchanged_hooks

*function*

```python
def _unchanged_hooks(obj, hooks)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L183-L187)

## particula.execution._cpu_citations._valid_reference_inputs

*function*

```python
def _valid_reference_inputs(radius, mass, charge, temperature, pressure)
```

Bound integer operations on the original reference operands.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L273-L297)

## particula.execution._cpu_citations.native_brownian_transport

*function*

```python
def native_brownian_transport(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L190-L191)

## particula.execution._cpu_citations.observe_density_rate

*function*

```python
def observe_density_rate(evaluate, strategy, *args, **kwargs)
```

Check the working strategy after box setup and control validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1058-L1082)

## particula.execution._cpu_citations.run_charged_system

*function*

```python
def run_charged_system(func, radius, mass, charge, temperature, pressure, mode)
```

Keep all provisional tiles local to this system-state query.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L300-L328)

## particula.execution._cpu_citations.run_rate_query

*function*

```python
def run_rate_query(func, process, aerosol)
```

Admit actual helper returns only after the whole query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L331-L378)

## particula.execution._cpu_citations.run_step

*function*

```python
def run_step(func, args, kwargs)
```

Direct native execute or strategy step inside an explicit collector.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L1085-L1113)

## particula.execution._cpu_citations.run_strategy_query

*function*

```python
def run_strategy_query(func, strategy, particle, temperature, pressure, **options)
```

Run the original strategy and certify its actual numerical return.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L434-L494)

## particula.execution._cpu_citations.run_supplied_query

*function*

```python
def run_supplied_query(parent, *args, **options)
```

Supplied coefficients establish only the selected pair calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L388-L420)

## particula.execution._cpu_citations.run_transport_query

*function*

```python
def run_transport_query(func, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_citations.py#L423-L431)
