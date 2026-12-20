# particula.execution._cpu_preview

*module*

Walk declared native configuration edges without evaluating physics.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L1-L1)

## particula.execution._cpu_preview._CHILDREN

*attribute* · *module attribute*

```python
_CHILDREN = {Coagulation: ('coagulation_strategy'), CombineCoagulationStrategy: ('strategies'), ChargedCoagulationStrategy: ('kernel_strategy'), Dilution: ('dilution_strategy'), MassCondensation: ('condensation_strategy'), Nucleation: ('source_config'), NucleationSourceConfig: ('strategy'), WallLoss: ('wall_loss_strategy'), cs.CondensationIsothermal: _THERMODYNAMICS, cs.CondensationIsothermalStaggered: _THERMODYNAMICS, cs.CondensationLatentHeat: (*_THERMODYNAMICS, '_latent_heat_strategy'), vp.LiquidClausiusHybridStrategy: ('liquid_strategy', 'clausius_strategy')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L55-L68)

## particula.execution._cpu_preview._DEPENDENCIES

*attribute* · *module attribute*

```python
_DEPENDENCIES: dict[type, tuple[tuple[str, str], ...]] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L74-L74)

## particula.execution._cpu_preview._SCOPES

*attribute* · *module attribute*

```python
_SCOPES: dict[tuple[type, str], str] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L72-L72)

## particula.execution._cpu_preview._THERMODYNAMICS

*attribute* · *module attribute*

```python
_THERMODYNAMICS = ('activity_strategy', 'surface_strategy', 'vapor_pressure_strategy')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L50-L54)

## particula.execution._cpu_preview._candidate

*function*

```python
def _candidate(rows, path, cls, key='', basis='configured')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L77-L86)

## particula.execution._cpu_preview._children

*function*

```python
def _children(rows, obj, cls, path, basis, ancestors, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L93-L103)

## particula.execution._cpu_preview._has_charged_candidate

*function*

```python
def _has_charged_candidate(obj: object, mode: object) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L190-L196)

## particula.execution._cpu_preview._inherits_native_step

*function*

```python
def _inherits_native_step() -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L160-L166)

## particula.execution._cpu_preview._native_charged_hooks

*function*

```python
def _native_charged_hooks()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L169-L187)

## particula.execution._cpu_preview._opaque

*function*

```python
def _opaque(rows, path, component, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L89-L90)

## particula.execution._cpu_preview._opaque_dispatch

*function*

```python
def _opaque_dispatch(obj: object) -> bool
```

Detect opaque hooks without binding their descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L116-L157)

## particula.execution._cpu_preview._plain_storage

*function*

```python
def _plain_storage(obj)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L106-L113)

## particula.execution._cpu_preview._resolved_pair_candidate

*function*

```python
def _resolved_pair_candidate(rows, process, path)
```

Only the top-level resolved step selects a direct pair evaluator.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L199-L240)

## particula.execution._cpu_preview._selector

*function*

```python
def _selector(rows, path, cls, field, value, basis)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L288-L292)

## particula.execution._cpu_preview._visit

*function*

```python
def _visit(rows, obj, path, basis, ancestors, mode, *, native_process=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L243-L285)

## particula.execution._cpu_preview.configuration_report

*function*

```python
def configuration_report(processes: tuple, coupling: object | None) -> Report
```

Describe the configured processes without accessing scientific state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_preview.py#L295-L326)
