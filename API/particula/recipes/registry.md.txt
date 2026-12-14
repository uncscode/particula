# particula.recipes.registry

*module*

Closed registry for offline simulation discovery and factory dispatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L1-L1)

## particula.recipes.registry._FACTORIES

*attribute* · *module attribute*

```python
_FACTORIES = {('coagulation.brownian', '1'): (CoagulationFactory, 'brownian')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L12-L12)

## particula.recipes.registry._FIELDS

*attribute* · *module attribute*

```python
_FIELDS = ('number_density', 'particle_mass_density', 'volume', 'particle_population', 'particle_masses')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L13-L19)

## particula.recipes.registry._build_process

*function*

```python
def _build_process(process: dict) -> Coagulation
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L76-L81)

## particula.recipes.registry.operation_catalog

*function*

```python
def operation_catalog(execution_mode: str = 'cpu_native') -> list[dict]
```

Describe installed operations for a particular execution mode.

**Parameters**

- `execution_mode` (`str`) (default: `'cpu_native'`) — Only native NumPy CPU execution is available in v1.

**Returns**

- (`list[dict]`) — Detached JSON records with operation, version, input and observable
- (`list[dict]`) — axes and units, and parameter schemas. Unsupported modes return [].

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L32-L73)

## particula.recipes.registry.simulation_schema

*function*

```python
def simulation_schema() -> dict
```

Return a fresh copy of the installed simulation v1 JSON Schema.

The schema describes JSON structure. Use resolve_simulation to
check the input binding, physical state and numerical limits as well.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L22-L29)
