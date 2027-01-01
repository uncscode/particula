# particula._json

*module*

Strict JSON and scalar checks for archives, recipes and strategies.

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L1-L1)

## particula._json._decode_json

*function*

```python
def _decode_json(recipe, kind)
```

Decode JSON after the source document or archive has been bounded.

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L38-L46)

## particula._json._document

*function*

```python
def _document(recipe, kind, limit=65536)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L30-L35)

## particula._json._integer

*function*

```python
def _integer(value, path, maximum=1000000, *, minimum=1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L64-L72)

## particula._json._json_load

*function*

```python
def _json_load(data, *, parse_float=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L18-L27)

## particula._json._keys

*function*

```python
def _keys(value, path, required, optional=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L49-L61)

## particula._json._number

*function*

```python
def _number(value, path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L75-L83)

## particula._json._unique_object

*function*

```python
def _unique_object(pairs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_json.py#L9-L15)
