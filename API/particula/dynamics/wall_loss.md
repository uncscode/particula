# particula.dynamics.wall_loss

*module*

Wall loss utilities, strategies, builders, and factory.

Spheres, rectangular chambers and upright circular cylinders support
neutral deposition and coupled diffusion with uniform horizontal electric
drift. The separate charged strategy for spheres and boxes includes image
forces even at zero wall potential.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/__init__.py#L1-L1)

## particula.dynamics.wall_loss.ChargedWallLossBuilder

*class*

```python
class ChargedWallLossBuilder(SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderDistributionTypeMixin, BuilderChamberRadiusMixin, BuilderChamberDimensionsMixin, BuilderWallPotentialMixin, BuilderWallElectricFieldMixin)
```

Bases: `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`, `particula.builder_mixin.BuilderChamberRadiusMixin`, `particula.builder_mixin.BuilderChamberDimensionsMixin`, `particula.builder_mixin.BuilderWallPotentialMixin`, `particula.builder_mixin.BuilderWallElectricFieldMixin`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_builders`

Builder for charged wall loss strategies.

Configures image-charge-enhanced wall loss with optional
electric-field drift for spherical or rectangular chambers.
Requires geometry plus the matching size parameter. Zero wall potential
still allows charge-driven enhancement.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L141-L306)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.chamber_geometry

*attribute* · *instance attribute*

```python
chamber_geometry: Optional[str] = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L170-L170)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Optional[Tuple[float, float, float]] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L712-L712)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.wall_potential

*attribute* · *instance attribute*

```python
wall_potential: float = 0.0
```

Inherited from: `particula.builder_mixin.BuilderWallPotentialMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L795-L795)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: Union[float, Tuple[float, float, float]] = 0.0
```

Inherited from: `particula.builder_mixin.BuilderWallElectricFieldMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L837-L837)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.__init__

*method*

```python
def __init__()
```

Initialize the charged wall loss builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L158-L170)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.build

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Check charged geometry, field and optional settling settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L192-L215)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_chamber_geometry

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_parameters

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.ChargedWallLossBuilder.pre_build_check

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_wall_eddy_diffusivity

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_distribution_type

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_chamber_radius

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_chamber_dimensions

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_wall_potential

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder._validate_wall_electric_field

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

### particula.dynamics.wall_loss.ChargedWallLossBuilder.set_wall_electric_field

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

## particula.dynamics.wall_loss.ChargedWallLossStrategy

*class*

```python
class ChargedWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Wall loss strategy with electrostatic effects.

The image multiplier uses a particle-pair contact energy. Its validity
for deposition is unestablished, especially at high charge or small
radius. McMurry and Rader (1985), Eqs. (4)–(5), distinguish image
attraction and field drift and omit image forces from their chamber
calculation. Their results do not validate this multiplier.

CPU evaluations warn when the enhanced diffusion-only film speed
exceeds the incident flux per unit concentration of a Maxwellian.
This diagnostic leaves the coefficient unchanged. Warp does not warn.

Like Warp ``mode="charged"``, this adds signed no-slip Stokes drift to
the image-enhanced neutral coefficient. At fixed temperature the drift
is independent of pressure. Diffusion and settling still depend on
pressure, so the total loss can change. Zero charge gives neutral loss.

Omitting the Cunningham factor underestimates drift speed for a 100 nm
diameter particle in air at 298.15 K by a factor of 2.90 at 101325 Pa
and 22.6 at 10132.5 Pa. For slip-corrected drift, the coupled wall loss
strategies use a uniform horizontal field and perfectly absorbing films.
They exclude image forces and wall potential.

> **References**
>
> McMurry, P. H., & Rader, D. J. (1985). Aerosol wall losses in
> electrically charged chambers. Aerosol Science and Technology, 4(3),
> 249–268. https://doi.org/10.1080/02786828508959054
> Lai, A. C. K., & Nazaroff, W. W. (2000). Modeling indoor particle
> deposition from turbulent flow onto smooth surfaces. J. Aerosol Sci.,
> 31(4), 463–476.
> Hinds, W. C. (1999). *Aerosol Technology*. Wiley.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L526-L996)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Union[Tuple[float, float, float], None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L562-L562)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.chamber_geometry

*attribute* · *instance attribute*

```python
chamber_geometry: str = geometry
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L640-L640)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Union[float, None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L561-L561)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: Union[float, Tuple[float, float, float]] = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L642-L642)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.wall_potential

*attribute* · *instance attribute*

```python
wall_potential: float = float(wall_potential)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L641-L641)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._geometry_scale

*property*

```python
_geometry_scale: float
```

Return characteristic geometry length for field scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L668-L674)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_geometry: str, chamber_radius: Union[float, None] = None, chamber_dimensions: Union[Tuple[float, float, float], None] = None, wall_potential: float = 0.0, wall_electric_field: Union[float, Tuple[float, float, float]] = 0.0, distribution_type: str = 'discrete', *, shape_factor: ShapeFactor = 1.0) -> None
```

Initialize charged wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_geometry` (`str`) — Geometry string ("spherical" or "rectangular").
- `chamber_radius` (`Union[float, None]`) (default: `None`) — Radius for spherical chambers [m].
- `chamber_dimensions` (`Union[Tuple[float, float, float], None]`) (default: `None`) — Dimensions (length, width, height) for rectangular chambers [m].
- `wall_potential` (`float`) (default: `0.0`) — Wall potential [V]; zero keeps image-charge term.
- `wall_electric_field` (`Union[float, Tuple[float, float, float]]`) (default: `0.0`) — Scalar field [V/m] or three-vector whose magnitude is added to the potential-derived field. A scalar retains its sign.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) (default: `'discrete'`) — Distribution type.

**Raises**

- `ValueError` — If geometry is invalid or required geometry parameters
are missing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L566-L642)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._combine_coefficients

*method*

```python
def _combine_coefficients(neutral: NDArray[np.float64], electrostatic_factor: NDArray[np.float64], drift_term: NDArray[np.float64]) -> NDArray[np.float64]
```

Combine neutral, electrostatic, and drift contributions.

**Parameters**

- `neutral` (`NDArray[np.float64]`) — Neutral wall loss coefficient in 1/s.
- `electrostatic_factor` (`NDArray[np.float64]`) — Multiplicative factor from image charge.
- `drift_term` (`NDArray[np.float64]`) — Additive drift term in 1/s.

**Returns**

- (`NDArray[np.float64]`) — Combined wall loss coefficient clipped to non-negative finite
- (`NDArray[np.float64]`) — values.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L811-L833)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._drift_term

*method*

```python
def _drift_term(particle_radius: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Compute electric-field drift contribution.

Returns zero when charge is zero or when the resolved electric field
is zero.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii in meters.
- `particle_charge` (`NDArray[np.float64]`) — Particle charge in elementary charges.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.

**Returns**

- (`NDArray[np.float64]`) — Additive drift term in 1/s for the wall loss coefficient.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L773-L809)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._electrostatic_factor

*method*

```python
def _electrostatic_factor(particle_radius: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float) -> NDArray[np.float64]
```

Return the heuristic image multiplier, including at zero field.

Exponentiate the absolute self-pair contact energy in thermal units,
capped at 50 for numerical reasons. Zero charge gives exactly one.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii in meters.
- `particle_charge` (`NDArray[np.float64]`) — Particle charge in elementary charges.
- `temperature` (`float`) — Gas temperature in kelvin.

**Returns**

- (`NDArray[np.float64]`) — Multiplicative electrostatic factor for the wall loss coefficient.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L713-L752)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._neutral_transport

*method*

```python
def _neutral_transport(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Return neutral loss [s⁻¹] and its Brownian diffusivity [m²/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L676-L711)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._resolve_electric_field

*method*

```python
def _resolve_electric_field() -> float
```

Return resolved electric field magnitude in V/m.

Combines the configured wall electric field (scalar or vector) with a
geometry-scaled potential-derived field; returns zero when both are
zero.

**Returns**

- (`float`) — Total electric field magnitude in volts per meter.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L754-L771)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L644-L665)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.compute_coefficient_from_arrays

*method*

```python
def compute_coefficient_from_arrays(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Compute charged wall loss coefficient from explicit arrays.

Public method for computing coefficients with explicit charge arrays,
useful for rate helpers and direct calculations without cached state.

A RuntimeWarning flags enhanced diffusion above the one-sided
thermal flux benchmark, independently of settling and field drift.
Smaller enhancements can also be physically inaccurate.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii in meters.
- `particle_density` (`NDArray[np.float64]`) — Particle densities in kg/m³.
- `particle_charge` (`NDArray[np.float64]`) — Particle charge in elementary charges.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.

**Returns**

- (`NDArray[np.float64]`) — Wall loss coefficient in 1/s for each particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L893-L972)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Compute charged wall loss coefficient from particle properties.

Applies image-charge enhancement even when ``wall_potential`` is zero
and computes drift from the applied and potential-derived fields.
Zero charge gives the neutral coefficient. Particle-resolved active
subsets are supported.

**Parameters**

- `particle` (`ParticleData`) — Native particle data providing radius, density, and charge.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss coefficient in 1/s as a scalar or array.

**Warns**

- `RuntimeWarning` — If the image multiplier takes diffusion above
the one-sided thermal flux benchmark.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L835-L861)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.loss_coefficient_for_particles

*method*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Compute charged wall loss coefficient for provided particle arrays.

This charge-free interface assumes neutral particles. For charged
material, use ``compute_coefficient_from_arrays`` with explicit charge
arrays. No earlier particle evaluation supplies implicit charge state.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii in meters.
- `particle_density` (`NDArray[np.float64]`) — Particle densities in kg/m³.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.

**Returns**

- (`NDArray[np.float64]`) — Wall loss coefficient in 1/s for each particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L863-L891)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Advance particle-resolved concentration with charged wall loss.

Computes survival probabilities using neutral, image-charge, and
optional drift contributions. Clamps probabilities to [0, 1] and
updates particle concentrations and distributions.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.
- `time_step` (`float`) — Time step in seconds.

**Returns**

- (`ParticleData`) — Updated native particle data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L974-L996)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.ChargedWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.ChargedWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder

*class*

```python
class CoupledCylindricalWallLossBuilder(_CoupledFieldBuilder, CylindricalWallLossBuilder)
```

Bases: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`, `particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_builders`

Configure cylindrical wall loss in a uniform horizontal field.

Set the chamber radius and height [m], the near-wall eddy
coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L498-L530)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.field_axis

*attribute* · *instance attribute*

```python
field_axis: str | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L373-L373)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L374-L374)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.chamber_height

*attribute* · *instance attribute*

```python
chamber_height: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L331-L331)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.build

*method*

```python
def build() -> CoupledCylindricalWallLossStrategy
```

Build the cylindrical strategy with the configured field.

**Raises**

- `ValueError` — If a required setting is missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L507-L530)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Require an explicit axis and field alongside chamber geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L369-L374)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject neutral mobility before any field or geometry setter runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L376-L380)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_field_axis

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

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject a neutral transport law on an electric film.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L382-L386)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_wall_electric_field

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

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_chamber_height

*method*

```python
def set_chamber_height(chamber_height: float, chamber_height_units: str = 'm') -> CylindricalWallLossBuilder
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders.CylindricalWallLossBuilder`

Set the vertical chamber height, stored in meters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L333-L345)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.pre_build_check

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

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_wall_eddy_diffusivity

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

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_chamber_radius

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

### particula.dynamics.wall_loss.CoupledCylindricalWallLossBuilder.set_distribution_type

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

## particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy

*class*

```python
class CoupledCylindricalWallLossStrategy(_CoupledFilm, CylindricalWallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`, `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Average horizontal electric drift around an upright circular cylinder.

The field has no normal component on the absorbing floor and ceiling.
Only the side wall responds to the field. Both horizontal axes give the
same integrated loss. Image forces and wall potential are excluded.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1506-L1564)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1544-L1544)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1545-L1545)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.chamber_height

*attribute* · *instance attribute*

```python
chamber_height = chamber_height
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1346-L1346)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius = chamber_radius
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1345-L1345)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, chamber_height: float, *, field_axis: str, wall_electric_field: float, distribution_type: str = 'discrete', shape_factor: ShapeFactor = 1.0) -> None
```

Configure a closed upright cylinder in a uniform horizontal field.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Positive near-wall eddy coefficient [s⁻¹].
- `chamber_radius` (`float`) — Positive internal radius [m].
- `chamber_height` (`float`) — Positive internal height [m].
- `field_axis` (`str`) — Horizontal axis, "x" or "y".
- `wall_electric_field` (`float`) — Finite signed field along that axis [V/m].
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) (default: `'discrete'`) — Native discrete, continuous_pdf or particle_resolved population.

**Raises**

- `ValueError` — For invalid geometry, field, mixing or representation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1516-L1552)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Replace the side-wall flux and retain neutral cap loss [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1554-L1564)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1167-L1174)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.compute_coefficient_from_arrays

*method*

```python
def compute_coefficient_from_arrays(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

Return the whole-chamber loss coefficient [s⁻¹] for each particle.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Positive radii [m], shape (n,).
- `particle_density` (`NDArray[np.float64]`) — Positive material densities [kg/m³], shape (n,).
- `particle_charge` (`NDArray[np.float64]`) — Signed elementary charges per particle, shape (n,).
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] of shape (n,). Reversing charge exchanges
- (`NDArray[np.float64]`) — the collecting and opposing surfaces and preserves total loss.

**Raises**

- `ValueError` — For invalid inputs or unrepresentable transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1176-L1248)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

Return the cylindrical loss coefficient for each native slot.

**Parameters**

- `particle` (`ParticleData`) — Single-box particle data matching the distribution type. Coupled loss uses the signed charge number in each slot.
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] of shape (n_slots,).

**Raises**

- `TypeError` — If particle is not native ParticleData.
- `ValueError` — For invalid state, configuration or gas conditions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1354-L1372)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.loss_coefficient_for_particles

*method*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

Return neutral cylindrical loss coefficients for particle arrays.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Positive particle radii [m].
- `particle_density` (`NDArray[np.float64]`) — Positive material densities [kg/m³].
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] broadcast over the particle inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1374-L1416)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Advance the native particle data by one wall loss step.

For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
applies a deterministic first-order loss to the number
concentration in each bin. For ``"particle_resolved"``, it
applies a stochastic removal process using binomial random draws
based on survival probability.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].
- `time_step` (`float`) — Time step [s].

**Returns**

- (`ParticleData`) — Updated native particle data (same instance).

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.CoupledCylindricalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder

*class*

```python
class CoupledRectangularWallLossBuilder(_CoupledFieldBuilder, RectangularWallLossBuilder)
```

Bases: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`, `particula.dynamics.wall_loss.wall_loss_builders.RectangularWallLossBuilder`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_builders`

Configure rectangular wall loss in a uniform horizontal field.

Set length, width and height [m], the near-wall eddy
coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L432-L462)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.field_axis

*attribute* · *instance attribute*

```python
field_axis: str | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L373-L373)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L374-L374)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Optional[Tuple[float, float, float]] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L712-L712)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.build

*method*

```python
def build() -> CoupledRectangularWallLossStrategy
```

Build the rectangular strategy with the configured field.

**Raises**

- `ValueError` — If a required setting is missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L441-L462)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Require an explicit axis and field alongside chamber geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L369-L374)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject neutral mobility before any field or geometry setter runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L376-L380)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_field_axis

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

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject a neutral transport law on an electric film.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L382-L386)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_wall_electric_field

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

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.pre_build_check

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

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_wall_eddy_diffusivity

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

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_chamber_dimensions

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

### particula.dynamics.wall_loss.CoupledRectangularWallLossBuilder.set_distribution_type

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

## particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy

*class*

```python
class CoupledRectangularWallLossStrategy(_CoupledFilm, RectangularWallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`, `particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Couple diffusion and electric drift across one vertical wall pair.

The field is uniform and the two absorbing films are identical. Particle
charge is signed in elementary charges. There is no image force or wall
potential. The other four faces retain the neutral rectangular law.
See Crump and Seinfeld (1981), doi:10.1016/0021-8502(81)90036-7, for
neutral transport and the process guide for the two-film derivation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1251-L1311)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1296-L1296)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1297-L1297)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Tuple[float, float, float] = (float(chamber_dimensions[0]), float(chamber_dimensions[1]), float(chamber_dimensions[2]))
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1086-L1090)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_dimensions: tuple[float, float, float], *, field_axis: str, wall_electric_field: float, distribution_type: str = 'discrete', shape_factor: ShapeFactor = 1.0) -> None
```

Configure a signed, uniform field normal to opposing side walls.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Positive near-wall eddy coefficient [s⁻¹].
- `chamber_dimensions` (`tuple[float, float, float]`) — Positive length, width and height [m].
- `field_axis` (`str`) — "x" along length or "y" along width.
- `wall_electric_field` (`float`) — Signed field along that axis [V/m].
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) (default: `'discrete'`) — Native discrete, continuous_pdf or particle_resolved population.

**Raises**

- `ValueError` — For invalid geometry, field, mixing or representation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1263-L1298)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Replace the neutral loss on the field-aligned wall pair [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1300-L1311)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1167-L1174)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.compute_coefficient_from_arrays

*method*

```python
def compute_coefficient_from_arrays(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

Return the whole-chamber loss coefficient [s⁻¹] for each particle.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Positive radii [m], shape (n,).
- `particle_density` (`NDArray[np.float64]`) — Positive material densities [kg/m³], shape (n,).
- `particle_charge` (`NDArray[np.float64]`) — Signed elementary charges per particle, shape (n,).
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] of shape (n,). Reversing charge exchanges
- (`NDArray[np.float64]`) — the collecting and opposing surfaces and preserves total loss.

**Raises**

- `ValueError` — For invalid inputs or unrepresentable transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1176-L1248)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy`

Return the rectangular wall loss coefficient for the state.

**Parameters**

- `particle` (`ParticleData`) — Single-box particle data matching the distribution type. Coupled loss uses the signed charge number in each slot.
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Loss coefficients [s⁻¹] of shape (n_slots,).

**Raises**

- `TypeError` — If particle is not native ParticleData.
- `ValueError` — For invalid state, configuration or gas conditions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1096-L1117)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.loss_coefficient_for_particles

*method*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy`

Return wall loss coefficient for provided particle properties.

This charge-free interface assumes neutral particles. Use
compute_coefficient_from_arrays on the coupled strategy to supply
signed charge numbers.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii [m].
- `particle_density` (`NDArray[np.float64]`) — Particle densities [kg/m^3].
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Wall loss coefficient [1/s] for each particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1119-L1154)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Advance the native particle data by one wall loss step.

For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
applies a deterministic first-order loss to the number
concentration in each bin. For ``"particle_resolved"``, it
applies a stochastic removal process using binomial random draws
based on survival probability.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].
- `time_step` (`float`) — Time step [s].

**Returns**

- (`ParticleData`) — Updated native particle data (same instance).

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.CoupledRectangularWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder

*class*

```python
class CoupledSphericalWallLossBuilder(_CoupledFieldBuilder, SphericalWallLossBuilder)
```

Bases: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`, `particula.dynamics.wall_loss.wall_loss_builders.SphericalWallLossBuilder`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_builders`

Configure spherical wall loss in a uniform horizontal field.

Set the chamber radius [m], the near-wall eddy
coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L465-L495)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.field_axis

*attribute* · *instance attribute*

```python
field_axis: str | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L373-L373)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float | None = None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L374-L374)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.build

*method*

```python
def build() -> CoupledSphericalWallLossStrategy
```

Build the spherical strategy with the configured field.

**Raises**

- `ValueError` — If a required setting is missing or invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L474-L495)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Require an explicit axis and field alongside chamber geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L369-L374)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject neutral mobility before any field or geometry setter runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L376-L380)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_field_axis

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

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_builders._CoupledFieldBuilder`

Reject a neutral transport law on an electric film.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L382-L386)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_wall_electric_field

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

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.pre_build_check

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

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_wall_eddy_diffusivity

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

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_chamber_radius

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

### particula.dynamics.wall_loss.CoupledSphericalWallLossBuilder.set_distribution_type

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

## particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy

*class*

```python
class CoupledSphericalWallLossStrategy(_CoupledFilm, SphericalWallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`, `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Integrate the resultant of horizontal drift and settling on a sphere.

The uniform field is projected onto the local outward normal. Rotational
symmetry permits the same surface average for either horizontal axis.
At zero charge, this surface integral is equivalent to the neutral
strategy's first Debye function formulation.
Image forces and wall potential are excluded.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1419-L1503)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1455-L1455)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1456-L1456)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: float = chamber_radius
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L456-L456)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, *, field_axis: str, wall_electric_field: float, distribution_type: str = 'discrete', shape_factor: ShapeFactor = 1.0) -> None
```

Configure a sphere in a uniform horizontal field.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Positive near-wall eddy coefficient [s⁻¹].
- `chamber_radius` (`float`) — Positive internal radius [m].
- `field_axis` (`str`) — Horizontal axis, "x" or "y".
- `wall_electric_field` (`float`) — Finite signed field along that axis [V/m].
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) (default: `'discrete'`) — Native discrete, continuous_pdf or particle_resolved population.

**Raises**

- `ValueError` — For invalid geometry, field, mixing or representation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1429-L1463)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Integrate the combined drift over all surface normals [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1465-L1472)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.loss_coefficient_for_particles

*method*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Evaluate the full spherical surface integral for neutral particles.

Use compute_coefficient_from_arrays to supply signed charge numbers.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Positive particle radii [m], shape (n,).
- `particle_density` (`NDArray[np.float64]`) — Positive material densities [kg/m³], shape (n,).
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] of shape (n,).

**Raises**

- `ValueError` — For invalid inputs or unrepresentable transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1474-L1503)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1167-L1174)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.compute_coefficient_from_arrays

*method*

```python
def compute_coefficient_from_arrays(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

Return the whole-chamber loss coefficient [s⁻¹] for each particle.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Positive radii [m], shape (n,).
- `particle_density` (`NDArray[np.float64]`) — Positive material densities [kg/m³], shape (n,).
- `particle_charge` (`NDArray[np.float64]`) — Signed elementary charges per particle, shape (n,).
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] of shape (n,). Reversing charge exchanges
- (`NDArray[np.float64]`) — the collecting and opposing surfaces and preserves total loss.

**Raises**

- `ValueError` — For invalid inputs or unrepresentable transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1176-L1248)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

Return the spherical wall loss coefficient for the given state.

The neutral strategy evaluates the first Debye function.
The coupled strategy also reads the current particle charges and
integrates the resultant drift over the sphere.

**Parameters**

- `particle` (`ParticleData`) — Single-box particle data matching the distribution type. Coupled loss uses the signed charge number in each slot.
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Loss coefficients [s⁻¹] of shape (n_slots,).

**Raises**

- `TypeError` — If particle is not native ParticleData.
- `ValueError` — For invalid state, configuration or gas conditions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L462-L487)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Advance the native particle data by one wall loss step.

For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
applies a deterministic first-order loss to the number
concentration in each bin. For ``"particle_resolved"``, it
applies a stochastic removal process using binomial random draws
based on survival probability.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].
- `time_step` (`float`) — Time step [s].

**Returns**

- (`ParticleData`) — Updated native particle data (same instance).

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.CoupledSphericalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.CylindricalWallLossBuilder

*class*

```python
class CylindricalWallLossBuilder(MobilityBuilder, SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderChamberRadiusMixin, BuilderDistributionTypeMixin)
```

Bases: `particula.dynamics.mass_mobility.MobilityBuilder`, `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderChamberRadiusMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_builders`

Build an upright cylindrical wall-loss strategy using SI lengths.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L309-L363)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.chamber_height

*attribute* · *instance attribute*

```python
chamber_height: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L331-L331)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.__init__

*method*

```python
def __init__() -> None
```

Initialize the required wall-mixing and geometry inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L318-L331)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.build

*method*

```python
def build() -> CylindricalWallLossStrategy
```

Return the configured neutral cylindrical strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L347-L363)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.set_chamber_height

*method*

```python
def set_chamber_height(chamber_height: float, chamber_height_units: str = 'm') -> CylindricalWallLossBuilder
```

Set the vertical chamber height, stored in meters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L333-L345)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Allow the optional relation alongside required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L107-L111)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Set the calibration or restore volume-equivalent transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L99-L105)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.pre_build_check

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

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.set_wall_eddy_diffusivity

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

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.set_chamber_radius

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

### particula.dynamics.wall_loss.CylindricalWallLossBuilder.set_distribution_type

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

## particula.dynamics.wall_loss.CylindricalWallLossStrategy

*class*

```python
class CylindricalWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Model neutral deposition in a closed, upright circular cylinder.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Coefficient of near-wall eddy diffusion [s^-1].
- `chamber_radius` (`float`) — Internal cylinder radius [m].
- `chamber_height` (`float`) — Internal cylinder height [m].
- `distribution_type` (`str`) (default: `'discrete'`) — Particle distribution used by the strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1314-L1416)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.chamber_height

*attribute* · *instance attribute*

```python
chamber_height = chamber_height
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1346-L1346)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius = chamber_radius
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1345-L1345)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, chamber_height: float, distribution_type: str = 'discrete', *, shape_factor: ShapeFactor = 1.0, mobility_diameter: MassMobility | None = None) -> None
```

Initialize the upright cylinder with dimensions in metres.

Use a scalar settling shape factor ≥ 1 for resolved particles.
Fixed bins also accept one drag ratio per volume-equivalent radius.
Optional mobility_diameter sets diffusion and settling from a CPU
mass–mobility law and requires unity shape factor.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1324-L1347)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1349-L1352)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Return the cylindrical loss coefficient for each native slot.

**Parameters**

- `particle` (`ParticleData`) — Single-box particle data matching the distribution type. Coupled loss uses the signed charge number in each slot.
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] of shape (n_slots,).

**Raises**

- `TypeError` — If particle is not native ParticleData.
- `ValueError` — For invalid state, configuration or gas conditions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1354-L1372)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.loss_coefficient_for_particles

*method*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Return neutral cylindrical loss coefficients for particle arrays.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Positive particle radii [m].
- `particle_density` (`NDArray[np.float64]`) — Positive material densities [kg/m³].
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Loss coefficients [s⁻¹] broadcast over the particle inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1374-L1416)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Advance the native particle data by one wall loss step.

For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
applies a deterministic first-order loss to the number
concentration in each bin. For ``"particle_resolved"``, it
applies a stochastic removal process using binomial random draws
based on survival probability.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].
- `time_step` (`float`) — Time step [s].

**Returns**

- (`ParticleData`) — Updated native particle data (same instance).

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.CylindricalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.RectangularWallLossBuilder

*class*

```python
class RectangularWallLossBuilder(MobilityBuilder, SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderChamberDimensionsMixin, BuilderDistributionTypeMixin)
```

Bases: `particula.dynamics.mass_mobility.MobilityBuilder`, `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderChamberDimensionsMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_builders`

Builder for rectangular wall loss strategies.

Validates wall eddy diffusivity, chamber dimensions, and distribution type
before constructing :class:`RectangularWallLossStrategy`.

**Attributes**

- `wall_eddy_diffusivity` (`Optional[float]`) — Wall eddy diffusivity in 1/s.
- `chamber_dimensions` (`Optional[Tuple[float, float, float]]`) — Tuple of (length, width, height) in meters.
- `distribution_type` (`str`) — Distribution type for the strategy output.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L86-L138)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Optional[Tuple[float, float, float]] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberDimensionsMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L712-L712)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.__init__

*method*

```python
def __init__()
```

Initialize the rectangular wall loss builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L104-L115)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.build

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

### particula.dynamics.wall_loss.RectangularWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Allow the optional relation alongside required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L107-L111)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Set the calibration or restore volume-equivalent transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L99-L105)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.RectangularWallLossBuilder.pre_build_check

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

### particula.dynamics.wall_loss.RectangularWallLossBuilder.set_wall_eddy_diffusivity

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

### particula.dynamics.wall_loss.RectangularWallLossBuilder.set_chamber_dimensions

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

### particula.dynamics.wall_loss.RectangularWallLossBuilder.set_distribution_type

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

## particula.dynamics.wall_loss.RectangularWallLossStrategy

*class*

```python
class RectangularWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Wall loss strategy for rectangular (box) chambers.

Calculates particle wall deposition in rectangular chamber geometry
using turbulent diffusion and gravitational settling. Supports
discrete, continuous PDF, and particle-resolved distributions.

**Attributes**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_dimensions` (`Tuple[float, float, float]`) — Chamber dimensions (length, width, height) [m].
- `distribution_type` (`str`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Examples**

```pycon
>>> import particula as par
>>> particle = par.particles.create_lognormal_binned_particle_data(
...     distribution_type="discrete",
... )
>>> strategy = par.dynamics.RectangularWallLossStrategy(
...     wall_eddy_diffusivity=0.001,
...     chamber_dimensions=(1.0, 0.5, 0.5),
...     distribution_type="discrete",
... )
>>> rate = strategy.rate(
...     particle=particle,
...     temperature=298.0,
...     pressure=101325.0,
... )
>>> _ = strategy.step(
...     particle=particle,
...     temperature=298.0,
...     pressure=101325.0,
...     time_step=0.1,
... )
```

> **References**
>
> Crump, J. G., & Seinfeld, J. H. (1981). Turbulent deposition and
> gravitational sedimentation of an aerosol in a vessel of arbitrary
> shape. Journal of Aerosol Science, 12(5), 405–415.
> McMurry, P. H., & Rader, D. J. (1985). Aerosol wall losses in
> electrically charged chambers. Aerosol Science and Technology, 4(3),
> 249–268.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L999-L1154)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Tuple[float, float, float] = (float(chamber_dimensions[0]), float(chamber_dimensions[1]), float(chamber_dimensions[2]))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1086-L1090)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.RectangularWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_dimensions: Tuple[float, float, float], distribution_type: str = 'discrete', *, shape_factor: ShapeFactor = 1.0, mobility_diameter: MassMobility | None = None) -> None
```

Initialize rectangular wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_dimensions` (`Tuple[float, float, float]`) — Chamber dimensions (length, width, height) in meters. All must be positive.
- `mobility_diameter` (`MassMobility | None`) (default: `None`) — CPU mass–mobility law for diffusion and settling. Requires unity shape factor.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) (default: `'discrete'`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Raises**

- `ValueError` — If ``chamber_dimensions`` does not contain exactly
three positive values.
- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1045-L1090)

### particula.dynamics.wall_loss.RectangularWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1092-L1094)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Return the rectangular wall loss coefficient for the state.

**Parameters**

- `particle` (`ParticleData`) — Single-box particle data matching the distribution type. Coupled loss uses the signed charge number in each slot.
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Loss coefficients [s⁻¹] of shape (n_slots,).

**Raises**

- `TypeError` — If particle is not native ParticleData.
- `ValueError` — For invalid state, configuration or gas conditions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1096-L1117)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.loss_coefficient_for_particles

*method*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Return wall loss coefficient for provided particle properties.

This charge-free interface assumes neutral particles. Use
compute_coefficient_from_arrays on the coupled strategy to supply
signed charge numbers.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii [m].
- `particle_density` (`NDArray[np.float64]`) — Particle densities [kg/m^3].
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Wall loss coefficient [1/s] for each particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1119-L1154)

### particula.dynamics.wall_loss.RectangularWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.RectangularWallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Advance the native particle data by one wall loss step.

For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
applies a deterministic first-order loss to the number
concentration in each bin. For ``"particle_resolved"``, it
applies a stochastic removal process using binomial random draws
based on survival probability.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].
- `time_step` (`float`) — Time step [s].

**Returns**

- (`ParticleData`) — Updated native particle data (same instance).

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.RectangularWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.RectangularWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.RectangularWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.SphericalWallLossBuilder

*class*

```python
class SphericalWallLossBuilder(MobilityBuilder, SettlingBuilder, BuilderWallEddyDiffusivityMixin, BuilderChamberRadiusMixin, BuilderDistributionTypeMixin)
```

Bases: `particula.dynamics.mass_mobility.MobilityBuilder`, `particula.dynamics._settling.SettlingBuilder`, `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`, `particula.builder_mixin.BuilderChamberRadiusMixin`, `particula.builder_mixin.BuilderDistributionTypeMixin`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_builders`

Builder for spherical wall loss strategies.

Validates wall eddy diffusivity, chamber radius, and distribution type
before constructing :class:`SphericalWallLossStrategy`.

**Attributes**

- `wall_eddy_diffusivity` (`Optional[float]`) — Wall eddy diffusivity in 1/s.
- `chamber_radius` (`Optional[float]`) — Chamber radius in meters.
- `distribution_type` (`str`) — Distribution type for the strategy output.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L34-L83)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.shape_factor

*attribute* · *class attribute* · *instance attribute*

```python
shape_factor: ShapeFactor = 1.0
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L65-L65)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderWallEddyDiffusivityMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L616-L616)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Optional[float] = None
```

Inherited from: `particula.builder_mixin.BuilderChamberRadiusMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L663-L663)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = 'discrete'
```

Inherited from: `particula.builder_mixin.BuilderDistributionTypeMixin`

[View source](https://github.com/uncscode/particula/blob/main/particula/builder_mixin.py#L944-L944)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.__init__

*method*

```python
def __init__()
```

Initialize the spherical wall loss builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_builders.py#L52-L60)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.build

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

### particula.dynamics.wall_loss.SphericalWallLossBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Allow the optional relation alongside required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L107-L111)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Set the calibration or restore volume-equivalent transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L99-L105)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Inherited from: `particula.dynamics.mass_mobility.MobilityBuilder`

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.set_shape_factor

*method*

```python
def set_shape_factor(shape_factor: ShapeFactor) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingBuilder`

Set common or per-bin drag relative to equal-volume spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L67-L70)

### particula.dynamics.wall_loss.SphericalWallLossBuilder.pre_build_check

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

### particula.dynamics.wall_loss.SphericalWallLossBuilder.set_wall_eddy_diffusivity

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

### particula.dynamics.wall_loss.SphericalWallLossBuilder.set_chamber_radius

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

### particula.dynamics.wall_loss.SphericalWallLossBuilder.set_distribution_type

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

## particula.dynamics.wall_loss.SphericalWallLossStrategy

*class*

```python
class SphericalWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Wall loss strategy for spherical chambers.

Calculates particle wall deposition in spherical chamber geometry
using turbulent diffusion and gravitational settling.

**Attributes**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_radius` (`float`) — Radius of the spherical chamber [m].
- `distribution_type` (`str`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Examples**

```pycon
>>> from particula.dynamics.wall_loss.wall_loss_strategies import (
...     SphericalWallLossStrategy,
... )
>>> strategy = SphericalWallLossStrategy(
...     wall_eddy_diffusivity=0.001,
...     chamber_radius=0.5,
...     distribution_type="discrete",
... )
>>> rate = strategy.rate(
...     particle=particle,
...     temperature=298.0,
...     pressure=101325.0,
... )
>>> particle = strategy.step(
...     particle=particle,
...     temperature=298.0,
...     pressure=101325.0,
...     time_step=1.0,
... )
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L386-L523)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: float = chamber_radius
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L456-L456)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.SphericalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, distribution_type: str = 'discrete', *, shape_factor: ShapeFactor = 1.0, mobility_diameter: MassMobility | None = None) -> None
```

Initialize spherical wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_radius` (`float`) — Radius of the spherical chamber [m].
- `mobility_diameter` (`MassMobility | None`) (default: `None`) — CPU mass–mobility law for diffusion and settling. Requires unity shape factor.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) (default: `'discrete'`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L422-L456)

### particula.dynamics.wall_loss.SphericalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L458-L460)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Return the spherical wall loss coefficient for the given state.

The neutral strategy evaluates the first Debye function.
The coupled strategy also reads the current particle charges and
integrates the resultant drift over the sphere.

**Parameters**

- `particle` (`ParticleData`) — Single-box particle data matching the distribution type. Coupled loss uses the signed charge number in each slot.
- `temperature` (`float`) — Positive gas temperature [K].
- `pressure` (`float`) — Positive gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Loss coefficients [s⁻¹] of shape (n_slots,).

**Raises**

- `TypeError` — If particle is not native ParticleData.
- `ValueError` — For invalid state, configuration or gas conditions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L462-L487)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.loss_coefficient_for_particles

*method*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Return the wall loss coefficient for given particle properties.

This method is used for particle-resolved simulations where we
need to calculate coefficients for a subset of active particles.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii [m].
- `particle_density` (`NDArray[np.float64]`) — Particle densities [kg/m^3].
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Wall loss coefficient [1/s] for each particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L489-L523)

### particula.dynamics.wall_loss.SphericalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.SphericalWallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Advance the native particle data by one wall loss step.

For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
applies a deterministic first-order loss to the number
concentration in each bin. For ``"particle_resolved"``, it
applies a stochastic removal process using binomial random draws
based on survival probability.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].
- `time_step` (`float`) — Time step [s].

**Returns**

- (`ParticleData`) — Updated native particle data (same instance).

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.SphericalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.SphericalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.SphericalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.WallLossFactory

*class*

```python
class WallLossFactory(StrategyFactoryABC)
```

Bases: `particula.abc_factory.StrategyFactoryABC`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_factories`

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

### particula.dynamics.wall_loss.WallLossFactory._descriptions

*attribute* · *class attribute* · *instance attribute*

```python
_descriptions = (SPHERICAL_V1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L52-L52)

### particula.dynamics.wall_loss.WallLossFactory.get_builders

*method*

```python
def get_builders() -> Dict[str, BuilderType]
```

Return available wall loss builders keyed by strategy name.

**Returns**

- (`Dict[str, BuilderType]`) — Dict[str, BuilderType]: Mapping of strategy type to builder.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_factories.py#L54-L68)

### particula.dynamics.wall_loss.WallLossFactory.get_strategy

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

### particula.dynamics.wall_loss.WallLossFactory._description

*method*

```python
def _description(strategy_type: str, version: str) -> DiscreteStrategy
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L52-L62)

### particula.dynamics.wall_loss.WallLossFactory._resolve

*method*

```python
def _resolve(config: Mapping[str, Any]) -> tuple[str, dict]
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L72-L77)

### particula.dynamics.wall_loss.WallLossFactory.available

*method*

```python
def available() -> tuple[str, ...]
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

List local types that accept standalone JSON descriptions.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L48-L50)

### particula.dynamics.wall_loss.WallLossFactory.from_dict

*method*

```python
def from_dict(config: Mapping[str, Any]) -> StrategyT
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Build from a mapping with the same fields and units as the JSON.

Invalid descriptions raise ValueError. Use from_json for raw input
to detect duplicate keys and retain precision during parsing.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L95-L102)

### particula.dynamics.wall_loss.WallLossFactory.from_json

*method*

```python
def from_json(config_json: str | bytes) -> StrategyT
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Validate raw JSON text or bytes and build the described strategy.

Duplicate keys, nonfinite constants and unsupported descriptions
raise ValueError before dispatch to get_strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L87-L93)

### particula.dynamics.wall_loss.WallLossFactory.schema

*method*

```python
def schema(strategy_type: str) -> dict
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Return a detached JSON Schema for a supported local type.

Version defaults to "1". Use validate for numerical range checks.
Unknown types raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L64-L70)

### particula.dynamics.wall_loss.WallLossFactory.validate

*method*

```python
def validate(config_json: str | bytes) -> None
```

Inherited from: `particula.abc_factory.StrategyFactoryABC`

Check raw JSON without creating builders or strategies.

Returns None on success. Invalid descriptions, including duplicate
keys and unsupported versions, raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_factory.py#L79-L85)

## particula.dynamics.wall_loss.WallLossStrategy

*class*

```python
class WallLossStrategy(MobilityStrategy, SettlingShape, ABC)
```

Bases: `particula.dynamics.mass_mobility.MobilityStrategy`, `particula.dynamics._settling.SettlingShape`, `ABC`

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Abstract base class for wall loss strategies.

Wall loss strategies compute wall loss coefficients and associated
rates for different distribution types.

Subclasses can extend ``_validate_configuration`` to check their own
geometry and other mutable inputs before native CPU evaluation. Call
``super()._validate_configuration()`` to retain the common check.

**Attributes**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `distribution_type` (`str`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").
- `random_generator` (`np.random.Generator`) — Random number generator for stochastic particle-resolved simulations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L163-L383)

### particula.dynamics.wall_loss.WallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.WallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.WallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.WallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.WallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.WallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.WallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, distribution_type: str, *, shape_factor: ShapeFactor = 1.0) -> None
```

Initialize the wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L185-L219)

### particula.dynamics.wall_loss.WallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.WallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Check mixing and settling before evaluating or preparing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L221-L226)

### particula.dynamics.wall_loss.WallLossStrategy.loss_coefficient

*method* · *abstract*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Return the wall loss coefficient for the given state.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss coefficient [1/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L259-L275)

### particula.dynamics.wall_loss.WallLossStrategy.loss_coefficient_for_particles

*method* · *abstract*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Return the wall loss coefficient for given particle properties.

This method is used for particle-resolved simulations where we
need to calculate coefficients for a subset of active particles.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii [m].
- `particle_density` (`NDArray[np.float64]`) — Particle densities [kg/m^3].
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Wall loss coefficient [1/s] for each particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L277-L298)

### particula.dynamics.wall_loss.WallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Return the wall loss rate for the given state.

Each entry is ``-k * population / volume``, where ``k`` is the wall
loss coefficient [s⁻¹] and ``volume`` is the represented air volume
[m³]. Negative values indicate loss.

For the total number rate [m⁻³ s⁻¹], sum the rates over discrete
bins or resolved slots. A continuous PDF gives rates per metre of
radius. Use ``np.trapezoid(rates, particle.radius_grid)``
to account for nonuniform spacing.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L300-L325)

### particula.dynamics.wall_loss.WallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Return the wall loss rate as an array.

For the total number rate [m⁻³ s⁻¹], sum the signed rates over
discrete bins or resolved slots. For a continuous radius PDF, use
``np.trapezoid(rates, particle.radius_grid)`` to integrate over the
radius nodes in metres.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Bin or slot rates [m⁻³ s⁻¹] or radius PDF rates [m⁻⁴ s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L327-L354)

### particula.dynamics.wall_loss.WallLossStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float) -> ParticleData
```

Advance the native particle data by one wall loss step.

For ``"discrete"`` and ``"continuous_pdf"`` distributions, this
applies a deterministic first-order loss to the number
concentration in each bin. For ``"particle_resolved"``, it
applies a stochastic removal process using binomial random draws
based on survival probability.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to update.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].
- `time_step` (`float`) — Time step [s].

**Returns**

- (`ParticleData`) — Updated native particle data (same instance).

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.WallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.WallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.WallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.get_charged_wall_loss_rate

*function*

```python
def get_charged_wall_loss_rate(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], particle_concentration: Union[float, NDArray[np.float64]], particle_charge: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_geometry: str, chamber_radius: Union[float, None] = None, chamber_dimensions: Union[Tuple[float, float, float], None] = None, wall_potential: float = 0.0, wall_electric_field: Union[float, Tuple[float, float, float]] = 0.0, *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Re-exported from: `particula.dynamics.wall_loss.rate`

Calculate charged wall loss rate for spherical or rectangular chambers.

Uses ``ChargedWallLossStrategy``, which adds signed no-slip Stokes drift
to the image-enhanced neutral coefficient, as in Warp ``mode="charged"``.
At fixed temperature the drift is independent of pressure. Diffusion
and settling can still change the total rate with pressure.

The image multiplier is a heuristic with no established validity range.
A RuntimeWarning flags enhanced diffusion above the one-sided thermal
flux benchmark. The rate is unchanged. Check the model over all
relevant particle sizes and charges before interpreting the result.

Omitting the Cunningham factor underestimates drift speed for a 100 nm
diameter particle in air at 298.15 K by a factor of 2.90 at 101325 Pa
and 22.6 at 10132.5 Pa. The coupled wall loss strategies instead use
slip-corrected drift in a uniform horizontal field with perfectly
absorbing films. They exclude image forces and wall potential.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity in s⁻¹.
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radius in meters.
- `particle_density` (`Union[float, NDArray[np.float64]]`) — Particle density in kg/m³.
- `particle_concentration` (`Union[float, NDArray[np.float64]]`) — Particle concentration in #/m³.
- `particle_charge` (`Union[float, NDArray[np.float64]]`) — Particle charge in elementary charge units.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.
- `chamber_geometry` (`str`) — Geometry name, ``"spherical"`` or ``"rectangular"``.
- `chamber_radius` (`Union[float, None]`) (default: `None`) — Chamber radius in meters for spherical geometry.
- `chamber_dimensions` (`Union[Tuple[float, float, float], None]`) (default: `None`) — ``(length, width, height)`` in meters for rectangular geometry.
- `wall_potential` (`float`) (default: `0.0`) — Wall potential in volts. Zero still enables image-charge effects when charge is non-zero.
- `wall_electric_field` (`Union[float, Tuple[float, float, float]]`) (default: `0.0`) — Signed scalar field or vector whose magnitude is used [V/m]. The wall potential also contributes to the field.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Scalar or one per bin. Diffusion is unchanged.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Charged wall loss rate in #/m³·s as scalar or array matching
- (`Union[float, NDArray[np.float64]]`) — ``particle_concentration``.

**Raises**

- `ValueError` — If geometry arguments are inconsistent or not finite.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/rate.py#L161-L242)

## particula.dynamics.wall_loss.get_particle_resolved_wall_loss_step

*function*

```python
def get_particle_resolved_wall_loss_step(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], concentration: NDArray[np.float64], loss_coefficient_func: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]], time_step: float, random_generator: np.random.Generator) -> NDArray[np.float64]
```

Re-exported from: `particula.dynamics.wall_loss.wall_loss_strategies`

Perform particle-resolved wall loss step with stochastic removal.

For particle-resolved simulations, each computational particle survives
with probability ``exp(-k * dt)``, where ``k`` is the size-dependent wall
loss coefficient. Binomial draws determine which particles are lost to the
walls.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Array of particle radii [m].
- `particle_density` (`NDArray[np.float64]`) — Array of particle densities [kg/m^3].
- `concentration` (`NDArray[np.float64]`) — Array of particle concentrations [#/m^3].
- `loss_coefficient_func` (`Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]`) — Callable returning wall loss coefficient for provided particle radius and density. Temperature, pressure, and geometry should be bound via closure.
- `time_step` (`float`) — Time step [s].
- `random_generator` (`np.random.Generator`) — Random number generator for stochastic draws.

**Returns**

- (`NDArray[np.float64]`) — Array of survival indicators (1.0 for survived, 0.0 for lost).

**Examples**

```pycon
>>> import numpy as np
>>> from particula.dynamics.wall_loss.wall_loss_strategies import (
...     get_particle_resolved_wall_loss_step,
... )
>>> radius = np.array([1e-7, 2e-7, 3e-7])
>>> density = np.array([1000.0, 1000.0, 1000.0])
>>> concentration = np.array([1e6, 1e6, 1e6])
>>> def coeff_func(r, d):
...     return 1e-4 * np.ones_like(r)
>>> rng = np.random.default_rng(42)
>>> survived = get_particle_resolved_wall_loss_step(
...     particle_radius=radius,
...     particle_density=density,
...     concentration=concentration,
...     loss_coefficient_func=coeff_func,
...     time_step=1.0,
...     random_generator=rng,
... )
>>> print(survived)
[1. 1. 1.]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L82-L160)

## particula.dynamics.wall_loss.get_rectangle_wall_loss_rate

*function*

```python
def get_rectangle_wall_loss_rate(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], particle_concentration: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_dimensions: Tuple[float, float, float], *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Re-exported from: `particula.dynamics.wall_loss.rate`

Calculate the wall loss rate for a rectangular chamber.

The loss rate is computed as ``L = -k c`` where ``k`` is the wall
loss coefficient [1/s] and ``c`` is the particle concentration
[#/m³]. The coefficient is obtained from the rectangular wall loss
coefficient computed via
:func:`get_rectangle_wall_loss_coefficient_via_system_state`.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [s⁻¹].
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radius [m].
- `particle_density` (`Union[float, NDArray[np.float64]]`) — Particle density [kg/m³].
- `particle_concentration` (`Union[float, NDArray[np.float64]]`) — Particle concentration [#/m³].
- `temperature` (`float`) — System temperature [K].
- `pressure` (`float`) — System pressure [Pa].
- `chamber_dimensions` (`Tuple[float, float, float]`) — Chamber dimensions ``(length, width, height)`` [m].
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Scalar or one per bin. Diffusion is unchanged.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m³·s] as a scalar or array.

**Examples**

```pycon
>>> import particula as par
>>> loss_rate = par.dynamics.wall_loss.get_rectangle_wall_loss_rate(
...     wall_eddy_diffusivity=1e-4,
...     particle_radius=5e-8,
...     particle_density=1200.0,
...     particle_concentration=2e10,
...     temperature=300.0,
...     pressure=101325.0,
...     chamber_dimensions=(1.0, 0.5, 0.5),
... )
>>> loss_rate
```

> **References**
>
> Hinds, W. C. "Aerosol Technology." 2nd ed. John Wiley & Sons, 1999.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/rate.py#L95-L158)

## particula.dynamics.wall_loss.get_spherical_wall_loss_rate

*function*

```python
def get_spherical_wall_loss_rate(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], particle_concentration: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_radius: float, *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Re-exported from: `particula.dynamics.wall_loss.rate`

Calculate the wall loss rate for a spherical chamber.

The loss rate is computed as ``L = -k c`` where ``k`` is the wall
loss coefficient [1/s] and ``c`` is the particle concentration
[#/m³]. The coefficient is obtained from the spherical wall loss
coefficient computed via
:func:`get_spherical_wall_loss_coefficient_via_system_state`.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [s⁻¹].
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radius [m].
- `particle_density` (`Union[float, NDArray[np.float64]]`) — Particle density [kg/m³].
- `particle_concentration` (`Union[float, NDArray[np.float64]]`) — Particle concentration [#/m³].
- `temperature` (`float`) — System temperature [K].
- `pressure` (`float`) — System pressure [Pa].
- `chamber_radius` (`float`) — Radius of the spherical chamber [m].
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Scalar or one per bin. Diffusion is unchanged.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m³·s] as a scalar or array.

**Examples**

```pycon
>>> import particula as par
>>> rate = par.dynamics.wall_loss.get_spherical_wall_loss_rate(
...     wall_eddy_diffusivity=1e-3,
...     particle_radius=1e-7,
...     particle_density=1000.0,
...     particle_concentration=1e11,
...     temperature=298.0,
...     pressure=101325.0,
...     chamber_radius=0.5,
... )
>>> rate
```

> **References**
>
> Wikipedia contributors. "Aerosol dynamics." *Wikipedia*.
> https://en.wikipedia.org/wiki/Aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/rate.py#L27-L91)

**Modules**

- `particula.dynamics.wall_loss._native`
- `particula.dynamics.wall_loss.rate`
- `particula.dynamics.wall_loss.wall_loss_builders`
- `particula.dynamics.wall_loss.wall_loss_factories`
- `particula.dynamics.wall_loss.wall_loss_strategies`
