# particula.execution._cpu_preview

*module*

Walk declared native configuration edges without evaluating physics.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L1-L1)

## particula.execution._cpu_preview._BROWNIAN_DEPENDENCIES

*attribute* · *module attribute*

```python
_BROWNIAN_DEPENDENCIES = {'discrete Brownian update': 'coagulation.brownian.discrete', 'Brownian pair kernel': 'coagulation.brownian.kernel', 'Brownian collection length': 'coagulation.brownian.collection', : _DISCRETE_TRANSPORT, 'mechanical mobility': 'particle.transport.mobility', 'mean thermal speed': 'particle.transport.mean_thermal_speed', : _DISCRETE_RATES}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L94-L102)

## particula.execution._cpu_preview._CHARGED_DEPENDENCIES

*attribute* · *module attribute*

```python
_CHARGED_DEPENDENCIES = {: _DISCRETE_TRANSPORT, 'particle friction': 'particle.transport.friction', 'contact potential': 'particle.coulomb.potential', 'kinetic enhancement': 'particle.coulomb.kinetic', 'continuum enhancement': 'particle.coulomb.continuum', 'diffusive Knudsen number': 'particle.coulomb.diffusive_knudsen', 'hard-sphere fit': 'coagulation.charged.hard_sphere', 'attractive correction': 'coagulation.charged.attraction', 'dimensional conversion': 'coagulation.charged.dimensional', : _DISCRETE_RATES}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L103-L114)

## particula.execution._cpu_preview._CHILDREN

*attribute* · *module attribute*

```python
_CHILDREN = {Coagulation: ('coagulation_strategy'), CombineCoagulationStrategy: ('strategies'), ChargedCoagulationStrategy: ('kernel_strategy'), Dilution: ('dilution_strategy'), MassCondensation: ('condensation_strategy'), Nucleation: ('source_config'), NucleationSourceConfig: ('strategy'), WallLoss: ('wall_loss_strategy'), cs.CondensationIsothermal: _THERMODYNAMICS, cs.CondensationIsothermalStaggered: _THERMODYNAMICS, cs.CondensationLatentHeat: (*_THERMODYNAMICS, '_latent_heat_strategy'), vp.LiquidClausiusHybridStrategy: ('liquid_strategy', 'clausius_strategy')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L63-L76)

## particula.execution._cpu_preview._DEPENDENCIES

*attribute* · *module attribute*

```python
_DEPENDENCIES: dict[type, tuple[tuple[str, str], ...]] = {TurbulentShearCoagulationStrategy: (('turbulent shear kernel', 'conditional'))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L136-L140)

## particula.execution._cpu_preview._DISCRETE_RATES

*attribute* · *module attribute*

```python
_DISCRETE_RATES = {'discrete gain': 'coagulation.discrete.gain', 'discrete loss': 'coagulation.discrete.loss'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L90-L93)

## particula.execution._cpu_preview._DISCRETE_TRANSPORT

*attribute* · *module attribute*

```python
_DISCRETE_TRANSPORT = {'dynamic viscosity': 'gas.viscosity.sutherland', 'air Sutherland constant': 'gas.viscosity.air_constant', 'reference viscosity': 'gas.viscosity.reference_viscosity', 'reference temperature': 'gas.viscosity.reference_temperature', 'molecular mean free path': 'gas.mean_free_path', 'dry air molar mass': 'gas.mean_free_path.air_molar_mass', 'particle Knudsen number': 'particle.transport.knudsen', 'Cunningham slip correction': 'particle.transport.slip'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L80-L89)

## particula.execution._cpu_preview._SCOPES

*attribute* · *module attribute*

```python
_SCOPES: dict[tuple[type, str], str] = {(brownian.BrownianCoagulationStrategy, name): scope for (name, scope) in _BROWNIAN_DEPENDENCIES.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L115-L118)

## particula.execution._cpu_preview._THERMODYNAMICS

*attribute* · *module attribute*

```python
_THERMODYNAMICS = ('activity_strategy', 'surface_strategy', 'vapor_pressure_strategy')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L58-L62)

## particula.execution._cpu_preview._brownian_transport_candidate

*function*

```python
def _brownian_transport_candidate(rows, process, path)
```

Dry candidate for a single native discrete Brownian process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L273-L289)

## particula.execution._cpu_preview._candidate

*function*

```python
def _candidate(rows, path, cls, key='', basis='configured')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L143-L152)

## particula.execution._cpu_preview._charged_candidates

*function*

```python
def _charged_candidates(rows, obj, path, basis, mode, standalone)
```

Name the configured model once and leave result choices conditional.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L336-L352)

## particula.execution._cpu_preview._children

*function*

```python
def _children(rows, obj, cls, path, basis, ancestors, mode, native_process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L159-L177)

## particula.execution._cpu_preview._has_charged_candidate

*function*

```python
def _has_charged_candidate(obj: object, mode: object) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L264-L270)

## particula.execution._cpu_preview._inherits_native_step

*function*

```python
def _inherits_native_step() -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L234-L240)

## particula.execution._cpu_preview._native_charged_hooks

*function*

```python
def _native_charged_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L243-L261)

## particula.execution._cpu_preview._opaque

*function*

```python
def _opaque(rows, path, component, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L155-L156)

## particula.execution._cpu_preview._opaque_dispatch

*function*

```python
def _opaque_dispatch(obj: object) -> bool
```

Detect opaque hooks without binding their descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L190-L231)

## particula.execution._cpu_preview._plain_storage

*function*

```python
def _plain_storage(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L180-L187)

## particula.execution._cpu_preview._resolved_pair_candidate

*function*

```python
def _resolved_pair_candidate(rows, process, path)
```

Only the top-level resolved step selects a direct pair evaluator.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L292-L333)

## particula.execution._cpu_preview._selector

*function*

```python
def _selector(rows, path, cls, field, value, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L416-L420)

## particula.execution._cpu_preview._visit

*function*

```python
def _visit(rows, obj, path, basis, ancestors, mode, *, native_process=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L355-L413)

## particula.execution._cpu_preview.configuration_report

*function*

```python
def configuration_report(processes: tuple, coupling: object | None) -> Report
```

Describe the configured processes without accessing scientific state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L423-L454)
