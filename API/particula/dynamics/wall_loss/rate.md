# particula.dynamics.wall_loss.rate

*module*

Calculate wall loss rates for particles in various geometries.

Supports neutral spherical and rectangular rate helpers plus charged wall
loss with image-charge enhancement and optional electric-field drift.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/wall_loss/rate.py#L1-L1)

## particula.dynamics.wall_loss.rate.get_charged_wall_loss_rate

*function*

```python
def get_charged_wall_loss_rate(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], particle_concentration: Union[float, NDArray[np.float64]], particle_charge: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_geometry: str, chamber_radius: Union[float, None] = None, chamber_dimensions: Union[Tuple[float, float, float], None] = None, wall_potential: float = 0.0, wall_electric_field: Union[float, Tuple[float, float, float]] = 0.0, *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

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

## particula.dynamics.wall_loss.rate.get_rectangle_wall_loss_rate

*function*

```python
def get_rectangle_wall_loss_rate(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], particle_concentration: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_dimensions: Tuple[float, float, float], *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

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

## particula.dynamics.wall_loss.rate.get_spherical_wall_loss_rate

*function*

```python
def get_spherical_wall_loss_rate(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], particle_concentration: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_radius: float, *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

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
