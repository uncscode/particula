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
particle data. Only the separate charged strategy uses a heuristic
image multiplier.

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

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Union[Tuple[float, float, float], None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L562-L562)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.chamber_geometry

*attribute* · *instance attribute*

```python
chamber_geometry: str = geometry
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L640-L640)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: Union[float, None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L561-L561)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: Union[float, Tuple[float, float, float]] = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L642-L642)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.wall_potential

*attribute* · *instance attribute*

```python
wall_potential: float = float(wall_potential)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L641-L641)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._geometry_scale

*property*

```python
_geometry_scale: float
```

Return characteristic geometry length for field scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L668-L674)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.__init__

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L811-L833)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L773-L809)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._electrostatic_factor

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

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._neutral_transport

*method*

```python
def _neutral_transport(particle_radius: NDArray[np.float64], particle_density: NDArray[np.float64], temperature: float, pressure: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Return neutral loss [s⁻¹] and its Brownian diffusivity [m²/s].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L676-L711)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L754-L771)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L644-L665)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.compute_coefficient_from_arrays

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

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.loss_coefficient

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L863-L891)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L974-L996)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy.rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.ChargedWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1506-L1564)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1544-L1544)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1545-L1545)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.chamber_height

*attribute* · *instance attribute*

```python
chamber_height = chamber_height
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1346-L1346)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius = chamber_radius
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1345-L1345)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.__init__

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

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Replace the side-wall flux and retain neutral cap loss [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1554-L1564)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1167-L1174)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1176-L1248)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1354-L1372)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1374-L1416)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledCylindricalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1251-L1311)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1296-L1296)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1297-L1297)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Tuple[float, float, float] = (float(chamber_dimensions[0]), float(chamber_dimensions[1]), float(chamber_dimensions[2]))
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1086-L1090)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.__init__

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

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Replace the neutral loss on the field-aligned wall pair [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1300-L1311)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1167-L1174)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1176-L1248)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1096-L1117)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1119-L1154)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledRectangularWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy

*class*

```python
class CoupledSphericalWallLossStrategy(_CoupledFilm, SphericalWallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`, `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

Integrate the resultant of horizontal drift and settling on a sphere.

The uniform field is projected onto the local outward normal. Rotational
symmetry permits the same surface average for either horizontal axis.
At zero charge, this surface integral is equivalent to the neutral
strategy's first Debye function formulation.
Image forces and wall potential are excluded.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1419-L1503)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.field_axis

*attribute* · *instance attribute*

```python
field_axis = field_axis
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1455-L1455)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field = wall_electric_field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1456-L1456)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: float = chamber_radius
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L456-L456)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.__init__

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

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._integrate_films

*method*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Integrate the combined drift over all surface normals [s⁻¹].

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1465-L1472)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1474-L1503)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1167-L1174)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1176-L1248)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.loss_coefficient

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

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.CoupledSphericalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1314-L1416)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.chamber_height

*attribute* · *instance attribute*

```python
chamber_height = chamber_height
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1346-L1346)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius = chamber_radius
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1345-L1345)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.__init__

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

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1349-L1352)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1354-L1372)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1374-L1416)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.CylindricalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L999-L1154)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.chamber_dimensions

*attribute* · *instance attribute*

```python
chamber_dimensions: Tuple[float, float, float] = (float(chamber_dimensions[0]), float(chamber_dimensions[1]), float(chamber_dimensions[2]))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1086-L1090)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.__init__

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

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1092-L1094)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1096-L1117)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1119-L1154)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.RectangularWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L386-L523)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: float = chamber_radius
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L456-L456)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.__init__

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

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L458-L460)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.loss_coefficient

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L489-L523)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.SphericalWallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy

*class*

```python
class WallLossStrategy(MobilityStrategy, SettlingShape, ABC)
```

Bases: `particula.dynamics.mass_mobility.MobilityStrategy`, `particula.dynamics._settling.SettlingShape`, `ABC`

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

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.__init__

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

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

Check mixing and settling before evaluating or preparing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L221-L226)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L259-L275)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L277-L298)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm

*class*

```python
class _CoupledFilm(WallLossStrategy)
```

Bases: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Common charge-aware transport for a uniform horizontal field.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1157-L1248)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.field_axis

*attribute* · *instance attribute*

```python
field_axis: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1160-L1160)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.wall_electric_field

*attribute* · *instance attribute*

```python
wall_electric_field: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1161-L1161)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str = distribution_type
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L217-L217)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.random_generator

*attribute* · *instance attribute*

```python
random_generator: np.random.Generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L219-L219)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L218-L218)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: float = wall_eddy_diffusivity
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L216-L216)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._integrate_films

*method* · *abstract*

```python
def _integrate_films(diffusion, settling, speed, drift)
```

Integrate the normal flux over the specific chamber surface.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1163-L1165)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._validate_configuration

*method*

```python
def _validate_configuration() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1167-L1174)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L1176-L1248)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.__init__

*method*

```python
def __init__(wall_eddy_diffusivity: float, distribution_type: str, *, shape_factor: ShapeFactor = 1.0) -> None
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Initialize the wall loss strategy.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity [1/s].
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Use a scalar for resolved particles or a scalar or one value per bin for fixed grids.
- `distribution_type` (`str`) — Distribution type ("discrete", "continuous_pdf", or "particle_resolved").

**Raises**

- `ValueError` — If ``distribution_type`` is not supported.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L185-L219)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._transport_sphere

*method*

```python
def _transport_sphere(radius, density)
```

Inherited from: `particula.dynamics.wall_loss.wall_loss_strategies.WallLossStrategy`

Match mobility and mass for diffusion and Stokes settling only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L228-L257)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L259-L275)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L277-L298)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.loss_rate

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

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm.rate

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L356-L383)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

Inherited from: `particula.dynamics.mass_mobility.MobilityStrategy`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.wall_loss.wall_loss_strategies._CoupledFilm._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

## particula.dynamics.wall_loss.wall_loss_strategies._validate_chamber_dimensions

*function*

```python
def _validate_chamber_dimensions(dimensions: object) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L71-L79)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/wall_loss_strategies.py#L82-L160)
