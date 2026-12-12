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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L20-L25)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L28-L94)

### particula.dynamics.wall_loss.wall_loss_factories.WallLossFactory.get_builders

*method*

```python
def get_builders() -> Dict[str, BuilderType]
```

Return available wall loss builders keyed by strategy name.

**Returns**

- (`Dict[str, BuilderType]`) — Dict[str, BuilderType]: Mapping of strategy type to builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L45-L59)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L61-L94)
