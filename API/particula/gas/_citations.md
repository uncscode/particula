# particula.gas._citations

*module*

Observe completed native gas queries in explicit collection scopes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/_citations.py#L1-L1)

## particula.gas._citations._evaluate

*function*

```python
def _evaluate(calculate, args, kwargs, dispatch)
```

Return the numerical result and whether native dispatch qualified.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/_citations.py#L19-L29)

## particula.gas._citations._finite

*function*

```python
def _finite(value)
```

Avoid invoking overloaded operators or coercing opaque operands.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/_citations.py#L12-L16)

## particula.gas._citations.gas_query

*function*

```python
def gas_query(*scopes, select=None, dispatch=None)
```

Publish direct uses only after validation and a finite native return.

A selector receives explicitly supplied arguments, so a caller can
override a default with an equal value. Mask nested calls until the
enclosing calculation has established which inputs contributed.
For a composite query, dispatch is a context variable. When active
(non-None), the calculation sets it to True only if it used the
native helpers. Reset it on exit, including when the query fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/_citations.py#L32-L79)
