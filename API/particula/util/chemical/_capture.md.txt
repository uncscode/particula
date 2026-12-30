# particula.util.chemical._capture

*module*

Citation selection for direct chemical lookups.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/_capture.py#L1-L1)

## particula.util.chemical._capture._numeric

*function*

```python
def _numeric(value)
```

Inspect each sequence once and leave shape validation to NumPy.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/_capture.py#L19-L35)

## particula.util.chemical._capture._numeric_leaf

*function*

```python
def _numeric_leaf(value)
```

Exclude opaque conversions and boolean arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/_capture.py#L38-L42)

## particula.util.chemical._capture.grid_eligible

*function*

```python
def grid_eligible(backend, identifier, temperature)
```

Check operands before a conversion hook can rewrite the input.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/_capture.py#L45-L51)

## particula.util.chemical._capture.observing

*function*

```python
def observing(identifier)
```

Require an explicit collection and a nonblank native identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/_capture.py#L10-L16)

## particula.util.chemical._capture.record_grid

*function*

```python
def record_grid(scope, eligible, temps, result)
```

Credit Thermo once for a complete, finite temperature query.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/_capture.py#L54-L65)
