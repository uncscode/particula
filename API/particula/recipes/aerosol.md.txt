# particula.recipes.aerosol

*module*

Single-box aerosol inputs for discrete, single-material simulations.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L1-L1)

## particula.recipes.aerosol._AXES

*attribute* · *module attribute*

```python
_AXES = {k: axes for (k, (_, _, axes)) in _FIELDS.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L32-L32)

## particula.recipes.aerosol._FIELDS

*attribute* · *module attribute*

```python
_FIELDS = {'masses': ('particles', 'kg', ['box', 'slot', 'material']), 'population': ('particles', 'count', ['box', 'slot']), 'charge': ('particles', 'elementary_charge', ['box', 'slot']), 'density': ('particles', 'kg m^-3', ['material']), 'volume': ('particles', 'm^3', ['box']), 'molar_mass': ('gas', 'kg mol^-1', ['gas']), 'partitioning': ('gas', None, ['gas']), 'concentration': ('gas', 'kg m^-3', ['box', 'gas']), 'temperature': ('environment', 'K', ['box']), 'pressure': ('environment', 'Pa', ['box']), 'saturation_ratio': ('environment', None, ['box', 'gas'])}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L18-L30)

## particula.recipes.aerosol._MAX_BYTES

*attribute* · *module attribute*

```python
_MAX_BYTES = 1024 * 1024
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L15-L15)

## particula.recipes.aerosol._UNITS

*attribute* · *module attribute*

```python
_UNITS = {k: unit for (k, (_, unit, _)) in _FIELDS.items() if unit}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L31-L31)

## particula.recipes.aerosol._check_layout

*function*

```python
def _check_layout(metadata, descriptors)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L67-L82)

## particula.recipes.aerosol._check_names

*function*

```python
def _check_names(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L35-L45)

## particula.recipes.aerosol._check_values

*function*

```python
def _check_values(arrays)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L100-L136)

## particula.recipes.aerosol._group

*function*

```python
def _group(arrays, owner)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L139-L142)

## particula.recipes.aerosol._metadata

*function*

```python
def _metadata(names, slots)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L48-L64)

## particula.recipes.aerosol._preflight

*function*

```python
def _preflight(manifest, count)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L85-L97)

## particula.recipes.aerosol._read_input

*function*

```python
def _read_input(path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L188-L221)

## particula.recipes.aerosol.load_aerosol

*function*

```python
def load_aerosol(path: str | Path) -> Aerosol
```

Read a detached, validated version 1 initial state.

**Parameters**

- `path` (`str | Path`) — Aerosol archive of at most 1 MiB on disk and expanded. Members must be unencrypted and stored or DEFLATE-compressed.

**Returns**

- (`Aerosol`) — A native aerosol with ordered gas species and raw bin counts.

**Raises**

- `ValueError` — For corrupt archives or unsupported scientific inputs.
- `OSError` — If the input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L224-L238)

## particula.recipes.aerosol.save_aerosol

*function*

```python
def save_aerosol(state: Aerosol, path: str | Path) -> None
```

Save a version 1 initial state without advancing or mutating it.

**Parameters**

- `state` (`Aerosol`) — One discrete box, one material, 4–1024 increasing radii. Supply finite float64 SI arrays and a boolean gas mask. Counts, gas concentrations and saturation ratios are nonnegative. Charge may have either sign. Other numeric inputs are positive.
- `path` (`str | Path`) — Destination for the bounded numeric archive. Replaced atomically.

**Raises**

- `ValueError` — For unsupported layouts, extensions or invalid values.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L145-L185)
