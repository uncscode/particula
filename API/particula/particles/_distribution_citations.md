# particula.particles._distribution_citations

*module*

Lazy evidence for accepted CPU particle distribution calculations.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L1-L1)

## particula.particles._distribution_citations._P

*attribute* · *module attribute*

```python
_P = ParamSpec('_P')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L12-L12)

## particula.particles._distribution_citations._R

*attribute* · *module attribute*

```python
_R = TypeVar('_R')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L13-L13)

## particula.particles._distribution_citations._native_conversion

*function*

```python
def _native_conversion(func, args, kwargs) -> bool
```

Exclude operands that can replace the width arithmetic themselves.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L41-L48)

## particula.particles._distribution_citations.array_query

*function*

```python
def array_query(*scopes: str, native_only: bool = False) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]
```

Isolate validation and publish only finite, nonempty array results.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L51-L73)

## particula.particles._distribution_citations.record

*function*

```python
def record(scope: str, *, selected: bool = True) -> None
```

Publish a selected branch only inside an explicit collector.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L16-L21)

## particula.particles._distribution_citations.record_array

*function*

```python
def record_array(result, *scopes: str) -> None
```

Exclude empty, overloaded and nonfinite results from array credit.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L24-L38)

## particula.particles._distribution_citations.staged_distribution

*function*

```python
def staged_distribution(func: Callable[_P, _R]) -> Callable[_P, _R]
```

Discard intermediate selections if the enclosing operation fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_distribution_citations.py#L76-L90)
