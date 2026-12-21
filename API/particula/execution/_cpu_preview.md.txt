# particula.execution._cpu_preview

*module*

Walk declared native configuration edges without evaluating physics.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L1-L1)

## particula.execution._cpu_preview._BROWNIAN_DEPENDENCIES

*attribute* · *module attribute*

```python
_BROWNIAN_DEPENDENCIES = {'discrete Brownian update': 'coagulation.brownian.discrete', 'Brownian pair kernel': 'coagulation.brownian.kernel', 'Brownian collection length': 'coagulation.brownian.collection', : _DISCRETE_TRANSPORT, 'mechanical mobility': 'particle.transport.mobility', 'mean thermal speed': 'particle.transport.mean_thermal_speed', : _DISCRETE_RATES}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L91-L99)

## particula.execution._cpu_preview._CHARGED_DEPENDENCIES

*attribute* · *module attribute*

```python
_CHARGED_DEPENDENCIES = {: _DISCRETE_TRANSPORT, 'particle friction': 'particle.transport.friction', 'contact potential': 'particle.coulomb.potential', 'kinetic enhancement': 'particle.coulomb.kinetic', 'continuum enhancement': 'particle.coulomb.continuum', 'diffusive Knudsen number': 'particle.coulomb.diffusive_knudsen', 'hard-sphere fit': 'coagulation.charged.hard_sphere', 'attractive correction': 'coagulation.charged.attraction', 'dimensional conversion': 'coagulation.charged.dimensional', : _DISCRETE_RATES}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L100-L111)

## particula.execution._cpu_preview._CHILDREN

*attribute* · *module attribute*

```python
_CHILDREN = {Coagulation: ('coagulation_strategy'), CombineCoagulationStrategy: ('strategies'), ChargedCoagulationStrategy: ('kernel_strategy'), Dilution: ('dilution_strategy'), MassCondensation: ('condensation_strategy'), Nucleation: ('source_config'), NucleationSourceConfig: ('strategy'), WallLoss: ('wall_loss_strategy'), cs.CondensationIsothermal: _THERMODYNAMICS, cs.CondensationIsothermalStaggered: _THERMODYNAMICS, cs.CondensationLatentHeat: (*_THERMODYNAMICS, '_latent_heat_strategy'), vp.LiquidClausiusHybridStrategy: ('liquid_strategy', 'clausius_strategy')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L60-L73)

## particula.execution._cpu_preview._DEPENDENCIES

*attribute* · *module attribute*

```python
_DEPENDENCIES: dict[type, tuple[tuple[str, str], ...]] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L132-L132)

## particula.execution._cpu_preview._DISCRETE_RATES

*attribute* · *module attribute*

```python
_DISCRETE_RATES = {'discrete gain': 'coagulation.discrete.gain', 'discrete loss': 'coagulation.discrete.loss'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L87-L90)

## particula.execution._cpu_preview._DISCRETE_TRANSPORT

*attribute* · *module attribute*

```python
_DISCRETE_TRANSPORT = {'dynamic viscosity': 'gas.viscosity.sutherland', 'air Sutherland constant': 'gas.viscosity.air_constant', 'reference viscosity': 'gas.viscosity.reference_viscosity', 'reference temperature': 'gas.viscosity.reference_temperature', 'molecular mean free path': 'gas.mean_free_path', 'dry air molar mass': 'gas.mean_free_path.air_molar_mass', 'particle Knudsen number': 'particle.transport.knudsen', 'Cunningham slip correction': 'particle.transport.slip'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L77-L86)

## particula.execution._cpu_preview._SCOPES

*attribute* · *module attribute*

```python
_SCOPES: dict[tuple[type, str], str] = {(brownian.BrownianCoagulationStrategy, name): scope for (name, scope) in _BROWNIAN_DEPENDENCIES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L112-L115)

## particula.execution._cpu_preview._THERMODYNAMICS

*attribute* · *module attribute*

```python
_THERMODYNAMICS = ('activity_strategy', 'surface_strategy', 'vapor_pressure_strategy')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L55-L59)

## particula.execution._cpu_preview._brownian_transport_candidate

*function*

```python
def _brownian_transport_candidate(rows, process, path)
```

Dry candidate for a single native discrete Brownian process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L265-L281)

## particula.execution._cpu_preview._candidate

*function*

```python
def _candidate(rows, path, cls, key='', basis='configured')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L135-L144)

## particula.execution._cpu_preview._charged_candidates

*function*

```python
def _charged_candidates(rows, obj, path, basis, mode, standalone)
```

Name the configured model once and leave result choices conditional.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L328-L344)

## particula.execution._cpu_preview._children

*function*

```python
def _children(rows, obj, cls, path, basis, ancestors, mode, native_process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L151-L169)

## particula.execution._cpu_preview._has_charged_candidate

*function*

```python
def _has_charged_candidate(obj: object, mode: object) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L256-L262)

## particula.execution._cpu_preview._inherits_native_step

*function*

```python
def _inherits_native_step() -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L226-L232)

## particula.execution._cpu_preview._native_charged_hooks

*function*

```python
def _native_charged_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L235-L253)

## particula.execution._cpu_preview._opaque

*function*

```python
def _opaque(rows, path, component, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L147-L148)

## particula.execution._cpu_preview._opaque_dispatch

*function*

```python
def _opaque_dispatch(obj: object) -> bool
```

Detect opaque hooks without binding their descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L182-L223)

## particula.execution._cpu_preview._plain_storage

*function*

```python
def _plain_storage(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L172-L179)

## particula.execution._cpu_preview._resolved_pair_candidate

*function*

```python
def _resolved_pair_candidate(rows, process, path)
```

Only the top-level resolved step selects a direct pair evaluator.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L284-L325)

## particula.execution._cpu_preview._selector

*function*

```python
def _selector(rows, path, cls, field, value, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L404-L408)

## particula.execution._cpu_preview._visit

*function*

```python
def _visit(rows, obj, path, basis, ancestors, mode, *, native_process=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L347-L401)

## particula.execution._cpu_preview.configuration_report

*function*

```python
def configuration_report(processes: tuple, coupling: object | None) -> Report
```

Describe the configured processes without accessing scientific state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L411-L442)
