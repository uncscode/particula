# particula.dynamics.wall_loss.wall_loss_strategies

*module*

Wall loss strategy abstractions and implementations.

Defines abstract and concrete strategies for modeling particle wall
loss processes in different chamber geometries. Strategies operate on
:class:`~particula.particles.particle_data.ParticleData`
objects with explicit distribution metadata. Implementations are
provided for spherical, rectangular, and upright cylindrical chambers.

Strategies require explicitly tagged single-box ``ParticleData``.
Discrete and resolved populations store counts. A radius PDF stores
represented number per metre of radius. Dividing by air volume [m³] gives
the corresponding density c. For each slot, the wall loss rate is -k c,
where k is the nonnegative deposition coefficient [s⁻¹]. Native steps
stage updates before writing to caller-owned arrays.

Coupled strategies project uniform horizontal electric drift and settling
onto absorbing walls. They use signed charge numbers from the current
particle data. Only the separate charged strategy includes image forces.

> **References**
>
> Crump, J. G., & Seinfeld, J. H. (1981). Turbulent deposition and
> gravitational sedimentation of an aerosol in a vessel of arbitrary
> shape. Journal of Aerosol Science, 12(5), 405–415.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1-L1)

## particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy

*class*

```python
class ChargedWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Wall loss strategy with electrostatic effects.

Extends neutral wall loss with image-charge enhancement, optional
electric-field drift, and diffusion modification for charged particles.
Behaves as the neutral strategy when both charge and field terms are zero
while still applying the image-charge-only enhancement when charge is
non-zero and ``wall_potential`` is zero.

> **References**
>
> McMurry, P. H., & Rader, D. J. (1985). Aerosol wall losses in
> electrically charged chambers. Aerosol Science and Technology, 4(3),
> 249–268.
> Lai, A. C. K., & Nazaroff, W. W. (2000). Modeling indoor particle
> deposition from turbulent flow onto smooth surfaces. J. Aerosol Sci.,
> 31(4), 463–476.
> Hinds, W. C. (1999). *Aerosol Technology*. Wiley.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L447-L871)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Union[Tuple[float, float, float], None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L468-L468)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.chamber_geometry

*attribute* · *instance attribute*

```python
chamber_geometry: str = geometry
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L539-L539)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Union[float, None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L467-L467)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: Union[float, Tuple[float, float, float]] = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L541-L541)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.wall_potential

*attribute* · *instance attribute*

```python
wall_potential: float = float(wall_potential)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L540-L540)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._geometry_scale

*property*

```python
_geometry_scale: float
```

Return characteristic geometry length for field scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L567-L573)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_geometry: str, chamber_radius: Union[float, None] = None, chamber_dimensions: Union[Tuple[float, float, float], None] = None, wall_potential: float = 0.0, wall_electric_field: Union[float, Tuple[float, float, float]] = 0.0, distribution_type: str = 'discrete') -> None
```

Initialize charged wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_geometry` (`str`) — Geometry string ("spherical" or "rectangular").
- `chamber_radius` (`Union[float, None]`) (default: `None`) — Radius for spherical chambers [m].
- `chamber_dimensions` (`Union[Tuple[float, float, float], None]`) (default: `None`) — Dimensions (length, width, height) for rectangular chambers [m].
- `wall_potential` (`float`) (default: `0.0`) — Wall potential [V]; zero keeps image-charge term.
- `wall_electric_field` (`Union[float, Tuple[float, float, float]]`) (default: `0.0`) — Electric field magnitude [V/m] (scalar) or 3-vector for rectangular chambers. Zero disables drift term.
- `distribution_type` (`str`) (default: `'discrete'`) — Distribution type.

**Raises**

- `ValueError` — If geometry is invalid or required geometry parameters
are missing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L472-L541)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._combine_coefficients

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L709-L731)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._drift_term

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L671-L707)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._electrostatic_factor

*method*

```python
def _electrostatic_factor(particle_radius: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float) -> NDArray[np.float64]
```

Compute electrostatic enhancement factor.

Applies image-charge-derived enhancement based on particle charge.
Returns ones when charge is zero so the strategy reduces to neutral
even if ``wall_potential`` is zero.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii in meters.
- `particle_charge` (`NDArray[np.float64]`) — Particle charge in elementary charges.
- `temperature` (`float`) — Gas temperature in kelvin.

**Returns**

- (`NDArray[np.float64]`) — Multiplicative electrostatic factor for the wall loss coefficient.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L617-L650)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._neutral_coefficient

*method*

```python
def _neutral_coefficient(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Return neutral wall loss coefficient for configured geometry.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii in meters.
- `particle_density` (`NDArray[np.float64]`) — Particle densities in kg/m³.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.

**Returns**

- (`NDArray[np.float64]`) — Neutral wall loss coefficient in 1/s for each particle size.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L575-L615)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._resolve_electric_field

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L652-L669)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L543-L564)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.compute_coefficient_from_arrays

*method*

```python
def compute_coefficient_from_arrays(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Compute charged wall loss coefficient from explicit arrays.

Public method for computing coefficients with explicit charge arrays,
useful for rate helpers and direct calculations without cached state.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Particle radii in meters.
- `particle_density` (`NDArray[np.float64]`) — Particle densities in kg/m³.
- `particle_charge` (`NDArray[np.float64]`) — Particle charge in elementary charges.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.

**Returns**

- (`NDArray[np.float64]`) — Wall loss coefficient in 1/s for each particle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L803-L847)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Compute charged wall loss coefficient from particle properties.

Applies image-charge enhancement even when ``wall_potential`` is zero
and adds drift when ``wall_electric_field`` is non-zero.
Reduces to the neutral coefficient when charge and field are zero and
supports particle-resolved active subsets.

**Parameters**

- `particle` (`ParticleData`) — Native particle data providing radius, density, and charge.
- `temperature` (`float`) — Gas temperature in kelvin.
- `pressure` (`float`) — Gas pressure in pascals.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss coefficient in 1/s as a scalar or array.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L733-L755)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L757-L801)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L849-L871)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

## particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy

*class*

```python
class CoupledCylindricalWallLossStrategy(_CoupledFilm, CylindricalWallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`, `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

Average horizontal electric drift around an upright circular cylinder.

The field has no normal component on the absorbing floor and ceiling.
Only the side wall responds to the field. Both horizontal axes give the
same integrated loss. Image forces and wall potential are excluded.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1333-L1386)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1367-L1367)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1368-L1368)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.chamber_height

*attribute* · *instance attribute*

```python
chamber_height = chamber_height
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1185-L1185)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius = chamber_radius
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1184-L1184)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, chamber_height: float, *, field_axis: str, wall_electric_field: float, distribution_type: str = 'discrete') -> None
```

Configure a closed upright cylinder in a uniform horizontal field.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Positive near-wall eddy coefficient [s⁻¹].
- `chamber_radius` (`float`) — Positive internal radius [m].
- `chamber_height` (`float`) — Positive internal height [m].
- `field_axis` (`str`) — Horizontal axis, "x" or "y".
- `wall_electric_field` (`float`) — Finite signed field along that axis [V/m].
- `distribution_type` (`str`) (default: `'discrete'`) — Native discrete, continuous_pdf or particle_resolved population.

**Raises**

- `ValueError` — For invalid geometry, field, mixing or representation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1343-L1374)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Replace the side-wall flux and retain neutral cap loss [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1376-L1386)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1027-L1034)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.compute_coefficient_from_arrays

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1036-L1106)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.loss_coefficient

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1193-L1211)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1213-L1250)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy

*class*

```python
class CoupledRectangularWallLossStrategy(_CoupledFilm, RectangularWallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`, `particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy`

Couple diffusion and electric drift across one vertical wall pair.

The field is uniform and the two absorbing films are identical. Particle
charge is signed in elementary charges. There is no image force or wall
potential. The other four faces retain the neutral rectangular law.
See Crump and Seinfeld (1981), doi:10.1016/0021-8502(81)90036-7, for
neutral transport and the process guide for the two-film derivation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1109-L1162)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1147-L1147)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1148-L1148)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Tuple[float, float, float] = (float(chamber_dimensions[0]), float(chamber_dimensions[1]), float(chamber_dimensions[2]))
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L951-L955)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_dimensions: tuple[float, float, float], *, field_axis: str, wall_electric_field: float, distribution_type: str = 'discrete') -> None
```

Configure a signed, uniform field normal to opposing side walls.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Positive near-wall eddy coefficient [s⁻¹].
- `chamber_dimensions` (`tuple[float, float, float]`) — Positive length, width and height [m].
- `field_axis` (`str`) — "x" along length or "y" along width.
- `wall_electric_field` (`float`) — Signed field along that axis [V/m].
- `distribution_type` (`str`) (default: `'discrete'`) — Native discrete, continuous_pdf or particle_resolved population.

**Raises**

- `ValueError` — For invalid geometry, field, mixing or representation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1121-L1149)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Replace the neutral loss on the field-aligned wall pair [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1151-L1162)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1027-L1034)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.compute_coefficient_from_arrays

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1036-L1106)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.loss_coefficient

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L961-L982)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L984-L1014)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy

*class*

```python
class CoupledSphericalWallLossStrategy(_CoupledFilm, SphericalWallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`, `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

Integrate the resultant of horizontal drift and settling on a sphere.

The uniform field is projected onto the local outward normal. Rotational
symmetry permits the same surface average for either horizontal axis.
The full surface integral also applies at zero charge. It can differ
slightly from the neutral strategy's numerical Debye approximation.
Image forces and wall potential are excluded.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1253-L1330)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1285-L1285)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1286-L1286)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: float = chamber_radius
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L382-L382)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, *, field_axis: str, wall_electric_field: float, distribution_type: str = 'discrete') -> None
```

Configure a sphere in a uniform horizontal field.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Positive near-wall eddy coefficient [s⁻¹].
- `chamber_radius` (`float`) — Positive internal radius [m].
- `field_axis` (`str`) — Horizontal axis, "x" or "y".
- `wall_electric_field` (`float`) — Finite signed field along that axis [V/m].
- `distribution_type` (`str`) (default: `'discrete'`) — Native discrete, continuous_pdf or particle_resolved population.

**Raises**

- `ValueError` — For invalid geometry, field, mixing or representation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1263-L1290)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Integrate the combined drift over all surface normals [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1292-L1299)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1301-L1330)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1027-L1034)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.compute_coefficient_from_arrays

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1036-L1106)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

Return the spherical wall loss coefficient for the given state.

The neutral strategy uses the spherical Debye approximation.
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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L388-L413)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy

*class*

```python
class CylindricalWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Model neutral deposition in a closed, upright circular cylinder.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Coefficient of near-wall eddy diffusion [s^-1].
- `chamber_radius` (`float`) — Internal cylinder radius [m].
- `chamber_height` (`float`) — Internal cylinder height [m].
- `distribution_type` (`str`) (default: `'discrete'`) — Particle distribution used by the strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1165-L1250)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.chamber_height

*attribute* · *instance attribute*

```python
chamber_height = chamber_height
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1185-L1185)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius = chamber_radius
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1184-L1184)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, chamber_height: float, distribution_type: str = 'discrete') -> None
```

Initialize and validate the upright cylinder configuration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1175-L1186)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1188-L1191)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.loss_coefficient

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1193-L1211)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1213-L1250)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy

*class*

```python
class RectangularWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L874-L1014)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Tuple[float, float, float] = (float(chamber_dimensions[0]), float(chamber_dimensions[1]), float(chamber_dimensions[2]))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L951-L955)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_dimensions: Tuple[float, float, float], distribution_type: str = 'discrete') -> None
```

Initialize rectangular wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_dimensions` (`Tuple[float, float, float]`) — Chamber dimensions (length, width, height) in meters. All must be positive.
- `distribution_type` (`str`) (default: `'discrete'`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Raises**

- `ValueError` — If ``chamber_dimensions`` does not contain exactly
three positive values.
- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L920-L955)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L957-L959)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.loss_coefficient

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L961-L982)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L984-L1014)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy

*class*

```python
class SphericalWallLossStrategy(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L322-L444)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: float = chamber_radius
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L382-L382)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, chamber_radius: float, distribution_type: str = 'discrete') -> None
```

Initialize spherical wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `chamber_radius` (`float`) — Radius of the spherical chamber [m].
- `distribution_type` (`str`) (default: `'discrete'`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L358-L382)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L384-L386)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.loss_coefficient

*method*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Return the spherical wall loss coefficient for the given state.

The neutral strategy uses the spherical Debye approximation.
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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L388-L413)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L415-L444)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy

*class*

```python
class WallLossStrategy(ABC)
```

Bases: `ABC`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L149-L319)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, distribution_type: str) -> None
```

Initialize the wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `distribution_type` (`str`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L171-L197)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Check the shared wall-mixing input before evaluating or preparing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L199-L203)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.loss_coefficient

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L205-L221)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.loss_coefficient_for_particles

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L223-L244)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm

*class*

```python
class _CoupledFilm(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Common charge-aware transport for a uniform horizontal field.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1017-L1106)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.field_axis

*attribute* · *instance attribute*

```python
field_axis: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1020-L1020)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1021-L1021)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L196-L196)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L197-L197)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L195-L195)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._integrate_films

*method* · *abstract*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Integrate the normal flux over the specific chamber surface.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1023-L1025)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1027-L1034)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.compute_coefficient_from_arrays

*method*

```python
def compute_coefficient_from_arrays(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], particle_charge: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1036-L1106)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, distribution_type: str) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Initialize the wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `distribution_type` (`str`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L171-L197)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.loss_coefficient

*method* · *abstract*

```python
def loss_coefficient(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss coefficient for the given state.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss coefficient [1/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L205-L221)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.loss_coefficient_for_particles

*method* · *abstract*

```python
def loss_coefficient_for_particles(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L223-L244)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate for the given state.

The loss rate is computed as ``-k(Dp) * c`` where ``k(Dp)`` is the
size-dependent wall loss coefficient and ``c`` is the particle number
concentration.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Wall loss rate [#/m^3 s] (negative values indicate loss).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L246-L266)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.rate

*method*

```python
def rate(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Return the wall loss rate as an array.

**Parameters**

- `particle` (`ParticleData`) — Native particle data to evaluate.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — Array of wall loss rates [#/m^3 s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L268-L290)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.step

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L292-L319)

## particula.dynamics.wall_loss.wall_loss_strategies._validate_chamber_dimensions

*function*

```python
def _validate_chamber_dimensions(dimensions: object) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L57-L65)

## particula.dynamics.wall_loss.wall_loss_strategies.get_particle_resolved_wall_loss_step

*function*

```python
def get_particle_resolved_wall_loss_step(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], concentration: NDArray[np.float64], loss_coefficient_func: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]], time_step: float, random_generator: np.random.Generator) -> NDArray[np.float64]
```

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L68-L146)
