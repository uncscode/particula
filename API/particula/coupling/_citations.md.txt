# particula.coupling._citations

*module*

Keep nested coupling observations provisional until the caller succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/_citations.py#L1-L1)

## particula.coupling._citations.observed

*function*

```python
def observed(result, *scopes)
```

Record completed, finite dispersion queries in an explicit scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/_citations.py#L48-L52)

## particula.coupling._citations.selected

*function*

```python
def selected(scope, *values)
```

Record a native branch with optional host result checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/_citations.py#L38-L45)

## particula.coupling._citations.staged

*function*

```python
def staged(func=None, *, accept_owner=None)
```

Publish nested uses on normal return and optional owner acceptance.

A completed native step or interval keeps its credit if an external
caller raises later. A schedule also needs constructor acceptance.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/_citations.py#L10-L35)
