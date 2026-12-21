# particula.execution._cpu_preview

*module*

Walk declared native configuration edges without evaluating physics.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L1-L1)

## particula.execution._cpu_preview._CHILDREN

*attribute* · *module attribute*

```python
_CHILDREN = {Coagulation: ('coagulation_strategy'), CombineCoagulationStrategy: ('strategies'), ChargedCoagulationStrategy: ('kernel_strategy'), Dilution: ('dilution_strategy'), MassCondensation: ('condensation_strategy'), Nucleation: ('source_config'), NucleationSourceConfig: ('strategy'), WallLoss: ('wall_loss_strategy'), cs.CondensationIsothermal: _THERMODYNAMICS, cs.CondensationIsothermalStaggered: _THERMODYNAMICS, cs.CondensationLatentHeat: (*_THERMODYNAMICS, '_latent_heat_strategy'), vp.LiquidClausiusHybridStrategy: ('liquid_strategy', 'clausius_strategy')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L59-L72)

## particula.execution._cpu_preview._DEPENDENCIES

*attribute* · *module attribute*

```python
_DEPENDENCIES: dict[type, tuple[tuple[str, str], ...]] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L82-L82)

## particula.execution._cpu_preview._SCOPES

*attribute* · *module attribute*

```python
_SCOPES: dict[tuple[type, str], str] = {(brownian.BrownianCoagulationStrategy, 'particle Knudsen number'): 'particle.transport.knudsen'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L76-L80)

## particula.execution._cpu_preview._THERMODYNAMICS

*attribute* · *module attribute*

```python
_THERMODYNAMICS = ('activity_strategy', 'surface_strategy', 'vapor_pressure_strategy')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L54-L58)

## particula.execution._cpu_preview._brownian_transport_candidate

*function*

```python
def _brownian_transport_candidate(rows, process, path)
```

Dry candidate for a single native discrete Brownian process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L207-L222)

## particula.execution._cpu_preview._candidate

*function*

```python
def _candidate(rows, path, cls, key='', basis='configured')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L85-L94)

## particula.execution._cpu_preview._children

*function*

```python
def _children(rows, obj, cls, path, basis, ancestors, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L101-L111)

## particula.execution._cpu_preview._has_charged_candidate

*function*

```python
def _has_charged_candidate(obj: object, mode: object) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L198-L204)

## particula.execution._cpu_preview._inherits_native_step

*function*

```python
def _inherits_native_step() -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L168-L174)

## particula.execution._cpu_preview._native_charged_hooks

*function*

```python
def _native_charged_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L177-L195)

## particula.execution._cpu_preview._opaque

*function*

```python
def _opaque(rows, path, component, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L97-L98)

## particula.execution._cpu_preview._opaque_dispatch

*function*

```python
def _opaque_dispatch(obj: object) -> bool
```

Detect opaque hooks without binding their descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L124-L165)

## particula.execution._cpu_preview._plain_storage

*function*

```python
def _plain_storage(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L114-L121)

## particula.execution._cpu_preview._resolved_pair_candidate

*function*

```python
def _resolved_pair_candidate(rows, process, path)
```

Only the top-level resolved step selects a direct pair evaluator.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L225-L266)

## particula.execution._cpu_preview._selector

*function*

```python
def _selector(rows, path, cls, field, value, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L315-L319)

## particula.execution._cpu_preview._visit

*function*

```python
def _visit(rows, obj, path, basis, ancestors, mode, *, native_process=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L269-L312)

## particula.execution._cpu_preview.configuration_report

*function*

```python
def configuration_report(processes: tuple, coupling: object | None) -> Report
```

Describe the configured processes without accessing scientific state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L322-L353)
