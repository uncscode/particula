# particula.dynamics.wall_loss.wall_loss_builders

*module*

Wall loss strategy builders.

Provides builder classes for constructing wall loss strategies with validated
parameters and unit conversion support.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L1-L1)

## particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder

*class*

```python
class ChargedWallLossBuilder(SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderDistributionTypeMixin, BuilderChamberRadiusMixin, BuilderChamberDimensionsMixin, BuilderWallPotentialMixin, BuilderWallElectricFieldMixin)
```

Bases: `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`, `particula.builder_mixin.BuilderChamberRadiusMixin`, `particula.builder_mixin.BuilderChamberDimensionsMixin`, `particula.builder_mixin.BuilderWallPotentialMixin`, `particula.builder_mixin.BuilderWallElectricFieldMixin`

Builder for charged wall loss strategies.

Configures image-charge-enhanced wall loss with optional
electric-field drift for spherical or rectangular chambers.
Requires geometry plus the matching size parameter. Zero wall potential
still allows charge-driven enhancement.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L141-L306)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.chamber_geometry

*attribute* · *instance attribute*

```python
chamber_geometry: Optional[str] = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L170-L170)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Optional[Tuple[float, float, float]] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L712-L712)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.wall_potential

*attribute* · *instance attribute*

```python
wall_potential: float = 0.0
```

Inherited from: `particula.builder_mixin.BuilderWallPotentialMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L795-L795)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: Union[float, Tuple[float, float, float]] = 0.0
```

Inherited from: `particula.builder_mixin.BuilderWallElectricFieldMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L837-L837)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.__init__

*method*

```python
def __init__()
```

Initialize the charged wall loss builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L158-L170)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.build

*method*

```python
def build() -> ChargedWallLossStrategy
```

Build and return a charged wall loss strategy.

**Returns**

- `ChargedWallLossStrategy` (`ChargedWallLossStrategy`) — Charged strategy with geometry-specific sizing and electrostatic settings.

**Raises**

- `ValueError` — If geometry is unset, matching size parameters are
missing, or required values are not provided.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L265-L306)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Check charged geometry, field and optional settling settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L192-L215)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_chamber_geometry

*method*

```python
def set_chamber_geometry(chamber_geometry: str)
```

Set chamber geometry.

**Parameters**

- `chamber_geometry` (`str`) — ``"spherical"`` or ``"rectangular"``.

**Returns**

- `result` (`ChargedWallLossBuilder`) — This instance for method chaining.

**Raises**

- `ValueError` — If ``chamber_geometry`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L172-L190)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict)
```

Set required and optional parameters from mapping.

**Parameters**

- `parameters` (`dict`) — Mapping containing required ``wall_eddy_diffusivity`` and ``chamber_geometry`` plus optional geometry size, ``wall_potential``, and ``wall_electric_field`` entries with optional ``*_units`` keys.

**Returns**

- `result` (`ChargedWallLossBuilder`) — This instance for method chaining.

**Raises**

- `ValueError` — If required keys are missing or unexpected keys are
provided.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L217-L263)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_wall_eddy_diffusivity

*method*

```python
def set_wall_eddy_diffusivity(wall_eddy_diffusivity: float, wall_eddy_diffusivity_units: str = '1/s') -> BuilderWallEddyDiffusivityMixin
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

Set wall eddy diffusivity in 1/s.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity value.
- `wall_eddy_diffusivity_units` (`str`) (default: `'1/s'`) — Units for the value. Defaults to "1/s".

**Returns**

- `self` (`BuilderWallEddyDiffusivityMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``wall_eddy_diffusivity`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L618-L648)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_distribution_type

*method*

```python
def set_distribution_type(distribution_type: str) -> Self
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

Set the distribution type.

**Parameters**

- `distribution_type` (`str`) — One of "discrete", "continuous_pdf", or "particle_resolved".

**Returns**

- `self` (`BuilderDistributionTypeMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L946-L966)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_chamber_radius

*method*

```python
def set_chamber_radius(chamber_radius: float, chamber_radius_units: str = 'm') -> BuilderChamberRadiusMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

Set the chamber radius in meters.

**Parameters**

- `chamber_radius` (`float`) — Chamber radius value.
- `chamber_radius_units` (`str`) (default: `'m'`) — Units for the value. Defaults to "m".

**Returns**

- `self` (`BuilderChamberRadiusMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_radius`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L665-L697)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_chamber_dimensions

*method*

```python
def set_chamber_dimensions(chamber_dimensions: Tuple[float, float, float], chamber_dimensions_units: str = 'm') -> BuilderChamberDimensionsMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

Set rectangular chamber dimensions in meters.

**Parameters**

- `chamber_dimensions` (`Tuple[float, float, float]`) — Tuple of (length, width, height).
- `chamber_dimensions_units` (`str`) (default: `'m'`) — Units for the values. Defaults to "m".

**Returns**

- `self` (`BuilderChamberDimensionsMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_dimensions`` is not length three or any
value is non-positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L714-L779)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_wall_potential

*method*

```python
def set_wall_potential(wall_potential: float, wall_potential_units: str = 'V') -> BuilderWallPotentialMixin
```

Inherited from: `particula.builder_mixin.BuilderWallPotentialMixin`

Set wall potential in volts.

**Parameters**

- `wall_potential` (`float`) — Electrostatic wall potential in volts. Zero keeps the chamber neutral but still allows image-charge effects for charged particles.
- `wall_potential_units` (`str`) (default: `'V'`) — Units for ``wall_potential``. Defaults to "V".

**Returns**

- `self` (`BuilderWallPotentialMixin`) — Self for method chaining.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L797-L820)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder._validate_wall_electric_field

*method*

```python
def _validate_wall_electric_field(wall_electric_field: Union[float, Tuple[float, float, float]]) -> Union[float, Tuple[float, float, float]]
```

Inherited from: `particula.builder_mixin.BuilderWallElectricFieldMixin`

Validate and normalize wall electric field inputs.

**Parameters**

- `wall_electric_field` (`Union[float, Tuple[float, float, float]]`) — Scalar magnitude or ``(Ex, Ey, Ez)`` tuple.

**Returns**

- (`Union[float, Tuple[float, float, float]]`) — Union[float, Tuple[float, float, float]]: Validated scalar or tuple.

**Raises**

- `ValueError` — If tuple length is not three or entries are not finite.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L839-L864)

### particula.dynamics.wall_loss.wall_loss_builders.ChargedWallLossBuilder.set_wall_electric_field

*method*

```python
def set_wall_electric_field(wall_electric_field: Union[float, Tuple[float, float, float]], wall_electric_field_units: str = 'V/m') -> BuilderWallElectricFieldMixin
```

Inherited from: `particula.builder_mixin.BuilderWallElectricFieldMixin`

Set wall electric field magnitude in V/m.

**Parameters**

- `wall_electric_field` (`Union[float, Tuple[float, float, float]]`) — Scalar magnitude for spherical chambers or a three-element ``(Ex, Ey, Ez)`` tuple for rectangular chambers. Use ``0.0`` to disable field-driven drift.
- `wall_electric_field_units` (`str`) (default: `'V/m'`) — Units for ``wall_electric_field``. Defaults to "V/m".

**Returns**

- `self` (`BuilderWallElectricFieldMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If the tuple is not length three or any entry is not
finite.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L866-L929)

## particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder

*class*

```python
class CoupledCylindricalWallLossBuilder(_CoupledFieldBuilder, CylindricalWallLossBuilder)
```

Bases: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`, `particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder`

Configure cylindrical wall loss in a uniform horizontal field.

Set the chamber radius and height [m], the near-wall eddy
coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L498-L530)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.field_axis

*attribute* · *instance attribute*

```python
field_axis: str | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L373-L373)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L374-L374)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.chamber_height

*attribute* · *instance attribute*

```python
chamber_height: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L331-L331)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.build

*method*

```python
def build() -> CoupledCylindricalWallLossStrategy
```

Build the cylindrical strategy with the configured field.

**Raises**

- `ValueError` — If a required setting is missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L507-L530)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Require an explicit axis and field alongside chamber geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L369-L374)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject neutral mobility before any field or geometry setter runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L376-L380)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_field_axis

*method*

```python
def set_field_axis(field_axis: str) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Select the direction of the uniform field.

**Parameters**

- `field_axis` (`str`) — "x" or "y", along length or width in a box.

**Returns**

- (`Self`) — This builder with the horizontal axis set.

**Raises**

- `ValueError` — If the axis is unsupported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L388-L403)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject a neutral transport law on an electric film.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L382-L386)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_wall_electric_field

*method*

```python
def set_wall_electric_field(wall_electric_field: float, wall_electric_field_units: str = 'V/m') -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Store the signed field along the selected axis in V/m.

**Parameters**

- `wall_electric_field` (`float`) — Finite scalar, positive along the chosen axis.
- `wall_electric_field_units` (`str`) (default: `'V/m'`) — Electric field units convertible to V/m.

**Returns**

- (`Self`) — This builder with the converted field.

**Raises**

- `ValueError` — If the field is nonfinite or not a real scalar.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L405-L429)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_chamber_height

*method*

```python
def set_chamber_height(chamber_height: float, chamber_height_units: str = 'm') -> CylindricalWallLossBuilder
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder`

Set the vertical chamber height, stored in meters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L333-L345)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_wall_eddy_diffusivity

*method*

```python
def set_wall_eddy_diffusivity(wall_eddy_diffusivity: float, wall_eddy_diffusivity_units: str = '1/s') -> BuilderWallEddyDiffusivityMixin
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

Set wall eddy diffusivity in 1/s.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity value.
- `wall_eddy_diffusivity_units` (`str`) (default: `'1/s'`) — Units for the value. Defaults to "1/s".

**Returns**

- `self` (`BuilderWallEddyDiffusivityMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``wall_eddy_diffusivity`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L618-L648)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_chamber_radius

*method*

```python
def set_chamber_radius(chamber_radius: float, chamber_radius_units: str = 'm') -> BuilderChamberRadiusMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

Set the chamber radius in meters.

**Parameters**

- `chamber_radius` (`float`) — Chamber radius value.
- `chamber_radius_units` (`str`) (default: `'m'`) — Units for the value. Defaults to "m".

**Returns**

- `self` (`BuilderChamberRadiusMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_radius`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L665-L697)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledCylindricalWallLossBuilder.set_distribution_type

*method*

```python
def set_distribution_type(distribution_type: str) -> Self
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

Set the distribution type.

**Parameters**

- `distribution_type` (`str`) — One of "discrete", "continuous_pdf", or "particle_resolved".

**Returns**

- `self` (`BuilderDistributionTypeMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L946-L966)

## particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder

*class*

```python
class CoupledRectangularWallLossBuilder(_CoupledFieldBuilder, RectangularWallLossBuilder)
```

Bases: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`, `particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder`

Configure rectangular wall loss in a uniform horizontal field.

Set length, width and height [m], the near-wall eddy
coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L432-L462)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.field_axis

*attribute* · *instance attribute*

```python
field_axis: str | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L373-L373)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L374-L374)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Optional[Tuple[float, float, float]] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L712-L712)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.build

*method*

```python
def build() -> CoupledRectangularWallLossStrategy
```

Build the rectangular strategy with the configured field.

**Raises**

- `ValueError` — If a required setting is missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L441-L462)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Require an explicit axis and field alongside chamber geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L369-L374)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject neutral mobility before any field or geometry setter runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L376-L380)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_field_axis

*method*

```python
def set_field_axis(field_axis: str) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Select the direction of the uniform field.

**Parameters**

- `field_axis` (`str`) — "x" or "y", along length or width in a box.

**Returns**

- (`Self`) — This builder with the horizontal axis set.

**Raises**

- `ValueError` — If the axis is unsupported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L388-L403)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject a neutral transport law on an electric film.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L382-L386)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_wall_electric_field

*method*

```python
def set_wall_electric_field(wall_electric_field: float, wall_electric_field_units: str = 'V/m') -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Store the signed field along the selected axis in V/m.

**Parameters**

- `wall_electric_field` (`float`) — Finite scalar, positive along the chosen axis.
- `wall_electric_field_units` (`str`) (default: `'V/m'`) — Electric field units convertible to V/m.

**Returns**

- (`Self`) — This builder with the converted field.

**Raises**

- `ValueError` — If the field is nonfinite or not a real scalar.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L405-L429)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_wall_eddy_diffusivity

*method*

```python
def set_wall_eddy_diffusivity(wall_eddy_diffusivity: float, wall_eddy_diffusivity_units: str = '1/s') -> BuilderWallEddyDiffusivityMixin
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

Set wall eddy diffusivity in 1/s.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity value.
- `wall_eddy_diffusivity_units` (`str`) (default: `'1/s'`) — Units for the value. Defaults to "1/s".

**Returns**

- `self` (`BuilderWallEddyDiffusivityMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``wall_eddy_diffusivity`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L618-L648)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_chamber_dimensions

*method*

```python
def set_chamber_dimensions(chamber_dimensions: Tuple[float, float, float], chamber_dimensions_units: str = 'm') -> BuilderChamberDimensionsMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

Set rectangular chamber dimensions in meters.

**Parameters**

- `chamber_dimensions` (`Tuple[float, float, float]`) — Tuple of (length, width, height).
- `chamber_dimensions_units` (`str`) (default: `'m'`) — Units for the values. Defaults to "m".

**Returns**

- `self` (`BuilderChamberDimensionsMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_dimensions`` is not length three or any
value is non-positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L714-L779)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledRectangularWallLossBuilder.set_distribution_type

*method*

```python
def set_distribution_type(distribution_type: str) -> Self
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

Set the distribution type.

**Parameters**

- `distribution_type` (`str`) — One of "discrete", "continuous_pdf", or "particle_resolved".

**Returns**

- `self` (`BuilderDistributionTypeMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L946-L966)

## particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder

*class*

```python
class CoupledSphericalWallLossBuilder(_CoupledFieldBuilder, SphericalWallLossBuilder)
```

Bases: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`, `particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder`

Configure spherical wall loss in a uniform horizontal field.

Set the chamber radius [m], the near-wall eddy
coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L465-L495)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.field_axis

*attribute* · *instance attribute*

```python
field_axis: str | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L373-L373)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L374-L374)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.build

*method*

```python
def build() -> CoupledSphericalWallLossStrategy
```

Build the spherical strategy with the configured field.

**Raises**

- `ValueError` — If a required setting is missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L474-L495)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Require an explicit axis and field alongside chamber geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L369-L374)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject neutral mobility before any field or geometry setter runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L376-L380)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_field_axis

*method*

```python
def set_field_axis(field_axis: str) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Select the direction of the uniform field.

**Parameters**

- `field_axis` (`str`) — "x" or "y", along length or width in a box.

**Returns**

- (`Self`) — This builder with the horizontal axis set.

**Raises**

- `ValueError` — If the axis is unsupported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L388-L403)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject a neutral transport law on an electric film.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L382-L386)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_wall_electric_field

*method*

```python
def set_wall_electric_field(wall_electric_field: float, wall_electric_field_units: str = 'V/m') -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Store the signed field along the selected axis in V/m.

**Parameters**

- `wall_electric_field` (`float`) — Finite scalar, positive along the chosen axis.
- `wall_electric_field_units` (`str`) (default: `'V/m'`) — Electric field units convertible to V/m.

**Returns**

- (`Self`) — This builder with the converted field.

**Raises**

- `ValueError` — If the field is nonfinite or not a real scalar.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L405-L429)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_wall_eddy_diffusivity

*method*

```python
def set_wall_eddy_diffusivity(wall_eddy_diffusivity: float, wall_eddy_diffusivity_units: str = '1/s') -> BuilderWallEddyDiffusivityMixin
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

Set wall eddy diffusivity in 1/s.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity value.
- `wall_eddy_diffusivity_units` (`str`) (default: `'1/s'`) — Units for the value. Defaults to "1/s".

**Returns**

- `self` (`BuilderWallEddyDiffusivityMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``wall_eddy_diffusivity`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L618-L648)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_chamber_radius

*method*

```python
def set_chamber_radius(chamber_radius: float, chamber_radius_units: str = 'm') -> BuilderChamberRadiusMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

Set the chamber radius in meters.

**Parameters**

- `chamber_radius` (`float`) — Chamber radius value.
- `chamber_radius_units` (`str`) (default: `'m'`) — Units for the value. Defaults to "m".

**Returns**

- `self` (`BuilderChamberRadiusMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_radius`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L665-L697)

### particula.dynamics.wall_loss.wall_loss_builders.CoupledSphericalWallLossBuilder.set_distribution_type

*method*

```python
def set_distribution_type(distribution_type: str) -> Self
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

Set the distribution type.

**Parameters**

- `distribution_type` (`str`) — One of "discrete", "continuous_pdf", or "particle_resolved".

**Returns**

- `self` (`BuilderDistributionTypeMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L946-L966)

## particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder

*class*

```python
class CylindricalWallLossBuilder(MobilityBuilder, SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderChamberRadiusMixin, BuilderDistributionTypeMixin)
```

Bases: `particula.dynamics.mass_mobility.MobilityBuilder`, `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderChamberRadiusMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`

Build an upright cylindrical wall-loss strategy using SI lengths.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L309-L363)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.chamber_height

*attribute* · *instance attribute*

```python
chamber_height: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L331-L331)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Initialize the required wall-mixing and geometry inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L318-L331)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.build

*method*

```python
def build() -> CylindricalWallLossStrategy
```

Return the configured neutral cylindrical strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L347-L363)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.set_chamber_height

*method*

```python
def set_chamber_height(chamber_height: float, chamber_height_units: str = 'm') -> CylindricalWallLossBuilder
```

Set the vertical chamber height, stored in meters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L333-L345)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Allow the optional relation alongside required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L107-L111)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Set the calibration or restore volume-equivalent transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L99-L105)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.set_wall_eddy_diffusivity

*method*

```python
def set_wall_eddy_diffusivity(wall_eddy_diffusivity: float, wall_eddy_diffusivity_units: str = '1/s') -> BuilderWallEddyDiffusivityMixin
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

Set wall eddy diffusivity in 1/s.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity value.
- `wall_eddy_diffusivity_units` (`str`) (default: `'1/s'`) — Units for the value. Defaults to "1/s".

**Returns**

- `self` (`BuilderWallEddyDiffusivityMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``wall_eddy_diffusivity`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L618-L648)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.set_chamber_radius

*method*

```python
def set_chamber_radius(chamber_radius: float, chamber_radius_units: str = 'm') -> BuilderChamberRadiusMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

Set the chamber radius in meters.

**Parameters**

- `chamber_radius` (`float`) — Chamber radius value.
- `chamber_radius_units` (`str`) (default: `'m'`) — Units for the value. Defaults to "m".

**Returns**

- `self` (`BuilderChamberRadiusMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_radius`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L665-L697)

### particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder.set_distribution_type

*method*

```python
def set_distribution_type(distribution_type: str) -> Self
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

Set the distribution type.

**Parameters**

- `distribution_type` (`str`) — One of "discrete", "continuous_pdf", or "particle_resolved".

**Returns**

- `self` (`BuilderDistributionTypeMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L946-L966)

## particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder

*class*

```python
class RectangularWallLossBuilder(MobilityBuilder, SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderChamberDimensionsMixin, BuilderDistributionTypeMixin)
```

Bases: `particula.dynamics.mass_mobility.MobilityBuilder`, `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderChamberDimensionsMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`

Builder for rectangular wall loss strategies.

Validates wall eddy diffusivity, chamber dimensions, and distribution type
before constructing :class:`RectangularWallLossStrategy`.

**Attributes**

- `wall_eddy_diffusivity` (`Optional[float]`) — Wall eddy diffusivity in 1/s.
- `chamber_dimensions` (`Optional[Tuple[float, float, float]]`) — Tuple of (length, width, height) in meters.
- `distribution_type` (`str`) — Distribution type for the strategy output.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L86-L138)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Optional[Tuple[float, float, float]] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L712-L712)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.__init__

*method*

```python
def __init__()
```

Initialize the rectangular wall loss builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L104-L115)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.build

*method*

```python
def build() -> RectangularWallLossStrategy
```

Build and return the rectangular wall loss strategy.

**Returns**

- `RectangularWallLossStrategy` (`RectangularWallLossStrategy`) — Configured wall loss strategy.

**Raises**

- `ValueError` — If required parameters are missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L117-L138)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Allow the optional relation alongside required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L107-L111)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Set the calibration or restore volume-equivalent transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L99-L105)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.set_wall_eddy_diffusivity

*method*

```python
def set_wall_eddy_diffusivity(wall_eddy_diffusivity: float, wall_eddy_diffusivity_units: str = '1/s') -> BuilderWallEddyDiffusivityMixin
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

Set wall eddy diffusivity in 1/s.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity value.
- `wall_eddy_diffusivity_units` (`str`) (default: `'1/s'`) — Units for the value. Defaults to "1/s".

**Returns**

- `self` (`BuilderWallEddyDiffusivityMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``wall_eddy_diffusivity`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L618-L648)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.set_chamber_dimensions

*method*

```python
def set_chamber_dimensions(chamber_dimensions: Tuple[float, float, float], chamber_dimensions_units: str = 'm') -> BuilderChamberDimensionsMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

Set rectangular chamber dimensions in meters.

**Parameters**

- `chamber_dimensions` (`Tuple[float, float, float]`) — Tuple of (length, width, height).
- `chamber_dimensions_units` (`str`) (default: `'m'`) — Units for the values. Defaults to "m".

**Returns**

- `self` (`BuilderChamberDimensionsMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_dimensions`` is not length three or any
value is non-positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L714-L779)

### particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder.set_distribution_type

*method*

```python
def set_distribution_type(distribution_type: str) -> Self
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

Set the distribution type.

**Parameters**

- `distribution_type` (`str`) — One of "discrete", "continuous_pdf", or "particle_resolved".

**Returns**

- `self` (`BuilderDistributionTypeMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L946-L966)

## particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder

*class*

```python
class SphericalWallLossBuilder(MobilityBuilder, SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderChamberRadiusMixin, BuilderDistributionTypeMixin)
```

Bases: `particula.dynamics.mass_mobility.MobilityBuilder`, `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderChamberRadiusMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`

Builder for spherical wall loss strategies.

Validates wall eddy diffusivity, chamber radius, and distribution type
before constructing :class:`SphericalWallLossStrategy`.

**Attributes**

- `wall_eddy_diffusivity` (`Optional[float]`) — Wall eddy diffusivity in 1/s.
- `chamber_radius` (`Optional[float]`) — Chamber radius in meters.
- `distribution_type` (`str`) — Distribution type for the strategy output.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L34-L83)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.__init__

*method*

```python
def __init__()
```

Initialize the spherical wall loss builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L52-L60)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.build

*method*

```python
def build() -> SphericalWallLossStrategy
```

Build and return the spherical wall loss strategy.

**Returns**

- `SphericalWallLossStrategy` (`SphericalWallLossStrategy`) — Configured wall loss strategy.

**Raises**

- `ValueError` — If required parameters are missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L62-L83)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Allow the optional relation alongside required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L107-L111)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Set the calibration or restore volume-equivalent transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L99-L105)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.set_wall_eddy_diffusivity

*method*

```python
def set_wall_eddy_diffusivity(wall_eddy_diffusivity: float, wall_eddy_diffusivity_units: str = '1/s') -> BuilderWallEddyDiffusivityMixin
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

Set wall eddy diffusivity in 1/s.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity value.
- `wall_eddy_diffusivity_units` (`str`) (default: `'1/s'`) — Units for the value. Defaults to "1/s".

**Returns**

- `self` (`BuilderWallEddyDiffusivityMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``wall_eddy_diffusivity`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L618-L648)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.set_chamber_radius

*method*

```python
def set_chamber_radius(chamber_radius: float, chamber_radius_units: str = 'm') -> BuilderChamberRadiusMixin
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

Set the chamber radius in meters.

**Parameters**

- `chamber_radius` (`float`) — Chamber radius value.
- `chamber_radius_units` (`str`) (default: `'m'`) — Units for the value. Defaults to "m".

**Returns**

- `self` (`BuilderChamberRadiusMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``chamber_radius`` is not positive.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L665-L697)

### particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder.set_distribution_type

*method*

```python
def set_distribution_type(distribution_type: str) -> Self
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

Set the distribution type.

**Parameters**

- `distribution_type` (`str`) — One of "discrete", "continuous_pdf", or "particle_resolved".

**Returns**

- `self` (`BuilderDistributionTypeMixin`) — Self for method chaining.

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L946-L966)

## particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder

*class*

```python
class _CoupledFieldBuilder(BuilderABC)
```

Bases: `particula.abc_builder.BuilderABC`

Add a signed horizontal field to a geometry builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L366-L429)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.field_axis

*attribute* · *instance attribute*

```python
field_axis: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L373-L373)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L374-L374)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.__init__

*method*

```python
def __init__() -> None
```

Require an explicit axis and field alongside chamber geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L369-L374)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Reject neutral mobility before any field or geometry setter runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L376-L380)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.set_field_axis

*method*

```python
def set_field_axis(field_axis: str) -> Self
```

Select the direction of the uniform field.

**Parameters**

- `field_axis` (`str`) — "x" or "y", along length or width in a box.

**Returns**

- (`Self`) — This builder with the horizontal axis set.

**Raises**

- `ValueError` — If the axis is unsupported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L388-L403)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Reject a neutral transport law on an electric film.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L382-L386)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.set_wall_electric_field

*method*

```python
def set_wall_electric_field(wall_electric_field: float, wall_electric_field_units: str = 'V/m') -> Self
```

Store the signed field along the selected axis in V/m.

**Parameters**

- `wall_electric_field` (`float`) — Finite scalar, positive along the chosen axis.
- `wall_electric_field_units` (`str`) (default: `'V/m'`) — Electric field units convertible to V/m.

**Returns**

- (`Self`) — This builder with the converted field.

**Raises**

- `ValueError` — If the field is nonfinite or not a real scalar.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L405-L429)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.build

*method* · *abstract*

```python
def build() -> Any
```

Inherited from: `particula.abc_builder.BuilderABC`

Build and return the strategy object with the set parameters.

**Returns**

- `Any` (`Any`) — The built strategy object.

**Examples**

```py
builder = Builder()
strategy = builder.build()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L153-L165)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict[str, Any]) -> BuilderABC
```

Inherited from: `particula.abc_builder.BuilderABC`

Set parameters from a dictionary, handling any '_units' suffix.

**Parameters**

- `parameters` (`dict[str, Any]`) — The parameters dictionary to set.

**Returns**

- `BuilderABC` (`BuilderABC`) — This builder object with the set parameters.

**Raises**

- `ValueError` — If any required key is missing.
- `Warning` — If using default units for any parameter.

**Examples**

```py
builder = Builder().set_parameters({
    "parameter1": 1,
    "parameter2": 2,
    "parameter2_units": "K",
})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L96-L130)
