# particula.execution.prepared_updates

*module*

Explicit host forcing and thermodynamic freshness for prepared sessions.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_updates.py#L1-L1)

## particula.execution.prepared_updates.apply_forcing

*function*

```python
def apply_forcing(owner: Any, updates: tuple[tuple[Any, np.ndarray], ...])
```

Observe prior work and finish an explicit, validated upload boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_updates.py#L28-L47)

## particula.execution.prepared_updates.bind_refresh

*function*

```python
def bind_refresh(prepared, gas, environment, failure, gated_precursor)
```

Bind the single optional source gate to every resident refresh.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_updates.py#L50-L101)

## particula.execution.prepared_updates.compose_operations

*function*

```python
def compose_operations(context: BuiltinPreparationContext, plans, operations, statistical_precursor)
```

Refresh saturation before declared consumers and after complete steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_updates.py#L104-L142)

## particula.execution.prepared_updates.forcing_array

*function*

```python
def forcing_array(value, shape, name, *, positive)
```

Own finite physical host values with scalar/species/box broadcasting.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_updates.py#L12-L25)

## particula.execution.prepared_updates.validate_extension_freshness

*function*

```python
def validate_extension_freshness(plans)
```

Check native and registered plans for a missing saturation refresh.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_updates.py#L145-L171)

## particula.execution.prepared_updates.validate_saturation_dependencies

*function*

```python
def validate_saturation_dependencies(configurations, *, native_reader, native_writer)
```

Reject stale saturation in a repeating cycle without a refresh.

**Parameters**

- `configurations` — Chemistry or extension read and write declarations.
- `native_reader` — Whether nucleation checks a saturation interval.
- `native_writer` — Whether dilution or nucleation can change the gas.

**Raises**

- `ValueError` — If saturation can become stale before a consumer runs,
including across the boundary between consecutive cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_updates.py#L174-L199)
