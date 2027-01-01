# particula._strategy_description

*module*

Offline descriptions for discrete strategies with scalar SI parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L1-L1)

## particula._strategy_description.DiscreteStrategy

*class* · *dataclass*

```python
class DiscreteStrategy
```

Declare a versioned operation and its required positive SI quantities.

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L19-L83)

### particula._strategy_description.DiscreteStrategy.operation

*attribute* · *instance attribute*

```python
operation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L23-L23)

### particula._strategy_description.DiscreteStrategy.quantities

*attribute* · *class attribute* · *instance attribute*

```python
quantities: tuple[tuple[str, str], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L25-L25)

### particula._strategy_description.DiscreteStrategy.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L24-L24)

### particula._strategy_description.DiscreteStrategy.builder_key

*property*

```python
builder_key: str
```

Return the local name within the declaring factory.

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L28-L30)

### particula._strategy_description.DiscreteStrategy.__init__

*method*

```python
def __init__(operation: str, version: str, quantities: tuple[tuple[str, str], ...] = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L0-L0)

### particula._strategy_description.DiscreteStrategy.bind

*method*

```python
def bind(parameters: Mapping[str, object], *, path: str = 'parameters') -> dict
```

Return fresh native setter arguments without invoking a builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L58-L83)

### particula._strategy_description.DiscreteStrategy.schema

*method*

```python
def schema() -> dict
```

Describe the standalone input, without runnable controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L32-L56)

## particula._strategy_description._quantity_pattern

*function*

```python
def _quantity_pattern(unit: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_strategy_description.py#L11-L16)
