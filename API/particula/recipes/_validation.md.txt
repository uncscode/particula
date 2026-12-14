# particula.recipes._validation

*module*

Strict JSON and scalar checks shared by the offline recipe formats.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_validation.py#L1-L1)

## particula.recipes._validation._decode_json

*function*

```python
def _decode_json(recipe, kind)
```

Decode JSON after the source document or archive has been bounded.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_validation.py#L17-L25)

## particula.recipes._validation._document

*function*

```python
def _document(recipe, kind, limit=65536)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_validation.py#L9-L14)

## particula.recipes._validation._integer

*function*

```python
def _integer(value, path, maximum=1000000, *, minimum=1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_validation.py#L39-L47)

## particula.recipes._validation._keys

*function*

```python
def _keys(value, path, required, optional=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_validation.py#L28-L36)

## particula.recipes._validation._number

*function*

```python
def _number(value, path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_validation.py#L50-L58)
