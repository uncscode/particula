# particula._version

*module*

Order supported Particula identities without normalizing stored versions.

[View source](https://github.com/uncscode/particula/blob/main/particula/_version.py#L1-L1)

## particula._version._parts

*function*

```python
def _parts(value: str) -> tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_version.py#L7-L10)

## particula._version.release_key

*function*

```python
def release_key(value: str) -> tuple[int, ...]
```

Accept only canonical stable releases as catalog bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/_version.py#L13-L15)

## particula._version.runtime_key

*function*

```python
def runtime_key(value: str) -> tuple[int, ...]
```

Order dated builds before their final release, as in PEP 440.

[View source](https://github.com/uncscode/particula/blob/main/particula/_version.py#L18-L31)
