# particula.activity._capture

*module*

Stage nested activity calculations until the enclosing query succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_capture.py#L1-L1)

## particula.activity._capture._finite

*function*

```python
def _finite(value)
```

Check arrays, phase records, and sampled-curve diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_capture.py#L39-L45)

## particula.activity._capture._in_domain

*function*

```python
def _in_domain(arguments)
```

Check bound parameter names for physical compositions and ratios.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_capture.py#L22-L36)

## particula.activity._capture._supported

*function*

```python
def _supported(value, depth=0)
```

Allow native operands and optional functional group names.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_capture.py#L11-L19)

## particula.activity._capture.activity_query

*function*

```python
def activity_query(*scopes, require_nonzero=False)
```

Commit nested uses only for successful nonempty native results.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_capture.py#L65-L103)

## particula.activity._capture.observing

*function*

```python
def observing()
```

Skip extra selection checks outside active, unmasked queries.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_capture.py#L56-L62)

## particula.activity._capture.selected

*function*

```python
def selected(scope)
```

Record a contributing branch within an activity query.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_capture.py#L48-L53)
