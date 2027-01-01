# particula.dynamics.wall_loss.wall_loss_factories

*module*

Wall loss strategy factory.

Provides a factory for creating neutral or charged wall loss strategies by
name using registered builders.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L1-L1)

## particula.dynamics.wall_loss.wall_loss_factories.BuilderType

*attribute* · *module attribute*

```python
BuilderType = Union[SphericalWallLossBuilder, RectangularWallLossBuilder, ChargedWallLossBuilder, CylindricalWallLossBuilder]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L21-L26)

## particula.dynamics.wall_loss.wall_loss_factories.SPHERICAL_V1

*attribute* · *module attribute*

```python
SPHERICAL_V1 = DiscreteStrategy('wall_loss.spherical', '1', (('chamber_radius', 'm'), ('wall_eddy_diffusivity', '1/s')))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L28-L32)

## particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory

*class*

```python
class WallLossFactory(StrategyFactoryABC)
```

Bases: `particula.abc_factory.StrategyFactoryABC`

Factory for wall loss strategies.

Builds wall loss strategies using registered builders and the
:class:`StrategyFactoryABC` workflow.

> **Supported strategy types**
>
> - "spherical": ``SphericalWallLossStrategy`` for spherical chambers.
> - "rectangular": ``RectangularWallLossStrategy`` for box chambers.
> - "coupled_rectangular", "coupled_spherical", "coupled_cylindrical":
>   absorbing films with a uniform horizontal electric field.
> - "cylindrical": ``CylindricalWallLossStrategy`` for upright cylinders.
> - "charged": ``ChargedWallLossStrategy`` with image-charge
>   enhancement and optional electric-field drift; requires geometry
>   and matching size parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L35-L103)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory._descriptions

*attribute* · *class attribute* · *instance attribute*

```python
_descriptions = (SPHERICAL_V1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L52-L52)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.get_builders

*method*

```python
def get_builders() -> Dict[str, BuilderType]
```

Return available wall loss builders keyed by strategy name.

**Returns**

- (`Dict[str, BuilderType]`) — Dict[str, BuilderType]: Mapping of strategy type to builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L54-L68)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.get_strategy

*method*

```python
def get_strategy(strategy_type: str, parameters: Optional[Dict[str, Any]] = None)
```

Create a wall loss strategy using its corresponding builder.

**Parameters**

- `strategy_type` (`str`) — Strategy name ("spherical", "rectangular", "cylindrical", "charged", or a "coupled_" geometry).
- `parameters` (`Optional[Dict[str, Any]]`) (default: `None`) — Builder settings for geometry, wall_eddy_diffusivity and optional distribution_type. Coupled strategies require field_axis and scalar wall_electric_field. Only "charged" accepts wall_potential and a rectangular field vector.

**Returns**

- `result` (`WallLossStrategy`) — The configured wall loss strategy.

**Raises**

- `ValueError` — If ``strategy_type`` is unknown or parameters are
invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L70-L103)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory._description

*method*

```python
def _description(strategy_type: str, version: str) -> DiscreteStrategy
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L52-L62)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory._resolve

*method*

```python
def _resolve(config: Mapping[str, Any]) -> tuple[str, dict]
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L72-L77)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.available

*method*

```python
def available() -> tuple[str, ...]
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

List local types that accept standalone JSON descriptions.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L48-L50)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.from_dict

*method*

```python
def from_dict(config: Mapping[str, Any]) -> StrategyT
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Build from a mapping with the same fields and units as the JSON.

Invalid descriptions raise ValueError. Use from_json for raw input
to detect duplicate keys and retain precision during parsing.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L95-L102)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.from_json

*method*

```python
def from_json(config_json: str | bytes) -> StrategyT
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Validate raw JSON text or bytes and build the described strategy.

Duplicate keys, nonfinite constants and unsupported descriptions
raise ValueError before dispatch to get_strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L87-L93)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.schema

*method*

```python
def schema(strategy_type: str) -> dict
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Return a detached JSON Schema for a supported local type.

Version defaults to "1". Use validate for numerical range checks.
Unknown types raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L64-L70)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.validate

*method*

```python
def validate(config_json: str | bytes) -> None
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Check raw JSON without creating builders or strategies.

Returns None on success. Invalid descriptions, including duplicate
keys and unsupported versions, raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L79-L85)
