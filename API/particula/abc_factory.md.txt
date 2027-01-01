# particula.abc_factory

*module*

Abstract base class for factories that use builders to create strategies.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L1-L1)

## particula.abc_factory.BuilderT

*attribute* · *module attribute*

```python
BuilderT = TypeVar('BuilderT')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L15-L15)

## particula.abc_factory.StrategyT

*attribute* · *module attribute*

```python
StrategyT = TypeVar('StrategyT')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L16-L16)

## particula.abc_factory._DEFAULT_VERSION

*attribute* · *module attribute*

```python
_DEFAULT_VERSION = '1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L12-L12)

## particula.abc_factory.logger

*attribute* · *module attribute*

```python
logger = logging.getLogger('particula')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L11-L11)

## particula.abc_factory.StrategyFactoryABC

*class*

```python
class StrategyFactoryABC(ABC, Generic[BuilderT, StrategyT])
```

Bases: `ABC`, ``

Abstract base class for strategy factories.

This class provides a generic interface for creating strategy objects
using builder objects. Standalone JSON is opt-in. Only strategies with
an explicit description appear in available().

**Functions**

- `- get_builders` — Returns the mapping of strategy types to builder instances.
- `- get_strategy` — Gets the strategy instance for the specified strategy.

**Examples**

```py title="Simple Usage"
my_factory = SomeSpecificFactory()
strategy_instance = my_factory.get_strategy(
    "example_type", {"param": 123}
)
# strategy_instance is now built using "example_type"
```

References:
- "Factory Method Pattern,"
[Wikipedia](https://en.wikipedia.org/wiki/Factory_method_pattern)

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L19-L174)

### particula.abc_factory.StrategyFactoryABC._descriptions

*attribute* · *class attribute*

```python
_descriptions: tuple[DiscreteStrategy, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L46-L46)

### particula.abc_factory.StrategyFactoryABC._description

*method*

```python
def _description(strategy_type: str, version: str) -> DiscreteStrategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L52-L62)

### particula.abc_factory.StrategyFactoryABC._resolve

*method*

```python
def _resolve(config: Mapping[str, Any]) -> tuple[str, dict]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L72-L77)

### particula.abc_factory.StrategyFactoryABC.available

*method*

```python
def available() -> tuple[str, ...]
```

List local types that accept standalone JSON descriptions.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L48-L50)

### particula.abc_factory.StrategyFactoryABC.from_dict

*method*

```python
def from_dict(config: Mapping[str, Any]) -> StrategyT
```

Build from a mapping with the same fields and units as the JSON.

Invalid descriptions raise ValueError. Use from_json for raw input
to detect duplicate keys and retain precision during parsing.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L95-L102)

### particula.abc_factory.StrategyFactoryABC.from_json

*method*

```python
def from_json(config_json: str | bytes) -> StrategyT
```

Validate raw JSON text or bytes and build the described strategy.

Duplicate keys, nonfinite constants and unsupported descriptions
raise ValueError before dispatch to get_strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L87-L93)

### particula.abc_factory.StrategyFactoryABC.get_builders

*method* · *abstract*

```python
def get_builders() -> Dict[str, BuilderT]
```

Retrieve a mapping of strategy types to builder instances.

**Returns**

- `dict` (`Dict[str, BuilderT]`) — A dictionary that maps strategy type names (str) to
- (`Dict[str, BuilderT]`) — builder instances.

**Examples**

```py title="Coagulation Factory Example"
from particula.dynamics import CoagulationFactory

builders = CoagulationFactory().get_builders()
# Example result:
# {
#     "brownian": BrownianCoagulationBuilder(),
#     "charged": ChargedCoagulationBuilder(),
#     "turbulent_shear": TurbulentShearCoagulationBuilder(),
#     "turbulent_dns": TurbulentDNSCoagulationBuilder(),
#     "combine": CombineCoagulationStrategyBuilder(),
# }
```

> **References**
>
> - "Factory Method Pattern,"
> [Wikipedia](https://en.wikipedia.org/wiki/Factory_method_pattern)

```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L104-L131)

### particula.abc_factory.StrategyFactoryABC.get_strategy

*method*

```python
def get_strategy(strategy_type: str, parameters: Optional[Dict[str, Any]] = None) -> StrategyT
```

Create a strategy instance using its corresponding builder.

**Parameters**

- `strategy_type` (`str`) — Name of the strategy to build.
- `parameters` (`Dict[str, Any]`) (default: `None`) — Dictionary of parameters to configure the chosen builder.

**Returns**

- `StrategyT` (`StrategyT`) — The built strategy object corresponding to the specified type.

**Raises**

- `ValueError` — If the `strategy_type` is unknown, or if any required
parameter is invalid/missing for the chosen builder.

**Examples**

```py title="Strategy Creation Example"
my_factory = SomeStrategyFactory()
my_strategy = my_factory.get_strategy(
    "desired_strategy", {"param_x": 42}
)
# my_strategy is now an instance configured with param_x=42
```

> **References**
>
> - "Factory Method Pattern,"
> [Wikipedia](https://en.wikipedia.org/wiki/Factory_method_pattern)

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L133-L174)

### particula.abc_factory.StrategyFactoryABC.schema

*method*

```python
def schema(strategy_type: str) -> dict
```

Return a detached JSON Schema for a supported local type.

Version defaults to "1". Use validate for numerical range checks.
Unknown types raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L64-L70)

### particula.abc_factory.StrategyFactoryABC.validate

*method*

```python
def validate(config_json: str | bytes) -> None
```

Check raw JSON without creating builders or strategies.

Returns None on success. Invalid descriptions, including duplicate
keys and unsupported versions, raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L79-L85)
