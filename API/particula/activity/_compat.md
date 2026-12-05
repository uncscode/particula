# particula.activity._compat

*module*

Compatibility wrappers for activity functions scheduled for removal.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_compat.py#L1-L1)

## particula.activity._compat._P

*attribute* · *module attribute*

```python
_P = ParamSpec('_P')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_compat.py#L8-L8)

## particula.activity._compat._R

*attribute* · *module attribute*

```python
_R = TypeVar('_R')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_compat.py#L9-L9)

## particula.activity._compat._deprecated_alias

*function*

```python
def _deprecated_alias(legacy_name: str, replacement: Callable[_P, _R]) -> Callable[_P, _R]
```

Preserve the signature and forward calls to the replacement.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_compat.py#L22-L38)

## particula.activity._compat._warn_renamed

*function*

```python
def _warn_renamed(legacy_name: str, replacement_name: str) -> None
```

Warn at the site that called the deprecated activity function.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/_compat.py#L12-L19)
