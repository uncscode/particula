# particula.recipes.registry

*module*

Closed registry for offline simulation discovery and factory dispatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L1-L1)

## particula.recipes.registry.BROWNIAN

*attribute* · *module attribute*

```python
BROWNIAN = 'coagulation.brownian'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L13-L13)

## particula.recipes.registry.ISOTHERMAL

*attribute* · *module attribute*

```python
ISOTHERMAL = 'condensation.isothermal'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L14-L14)

## particula.recipes.registry._FACTORIES

*attribute* · *module attribute*

```python
_FACTORIES = {(BROWNIAN, '1'): _brownian, (ISOTHERMAL, '1'): build_condensation}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L26-L26)

## particula.recipes.registry._FIELDS

*attribute* · *module attribute*

```python
_FIELDS = ('number_density', 'particle_mass_density', 'volume', 'particle_population', 'particle_masses')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L27-L33)

## particula.recipes.registry._brownian

*function*

```python
def _brownian(process, state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L17-L23)

## particula.recipes.registry._build_process

*function*

```python
def _build_process(process, state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L114-L115)

## particula.recipes.registry._schema

*function*

```python
def _schema(name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L36-L38)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L64-L111)

## particula.recipes.registry.simulation_schema

*function*

```python
def simulation_schema(operation: str | None = None) -> dict
```

Return a detached v1 schema for all simulations or one operation ID.

Use resolve_simulation for input binding and numerical limits. A target
restricted to one operation can request only that operation's schema.
Unknown identifiers raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L41-L61)
