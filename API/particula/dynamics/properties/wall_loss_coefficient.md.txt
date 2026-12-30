# particula.dynamics.properties.wall_loss_coefficient

*module*

Wall loss coefficient calculations for particles in chambers.

This module provides functions to calculate the wall loss coefficients
for particles in spherical, rectangular, or upright cylindrical chambers. These
coefficients are crucial in understanding particle lifetimes, as they
define the rates at which particles deposit onto chamber walls under
various conditions (e.g., eddy diffusivity, settling velocity, diffusion
coefficient).

> **References**
>
> - Crump, J. G., & Seinfeld, J. H. (1981). TURBULENT DEPOSITION AND
>   GRAVITATIONAL SEDIMENTATION OF AN AEROSOL IN A VESSEL OF ARBITRARY
>   SHAPE. In J Aerosol Sct (Vol. 12, Issue 5).
>   https://doi.org/10.1016/0021-8502(81)90036-7
> - Crump, J. G., Flagan, R. C., & Seinfeld, J. H. (1982). Particle wall
>   loss rates in vessels. Aerosol Science and Technology, 2(3), 303-309.
>   https://doi.org/10.1080/02786828308958636
> - McMurry, P. H., & Rader, D. J. (1985). Aerosol Wall Losses in
>   Electrically Charged Chambers. Aerosol Science and Technology, 4(3),
>   249-268. https://doi.org/10.1080/02786828508959054

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L1-L1)

## particula.dynamics.properties.wall_loss_coefficient._FILM_NODES

*attribute* · *module attribute*

```python
_FILM_NODES = _nodes + 1 / 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L122-L122)

## particula.dynamics.properties.wall_loss_coefficient._FILM_WEIGHTS

*attribute* · *module attribute*

```python
_FILM_WEIGHTS = _weights / 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L123-L123)

## particula.dynamics.properties.wall_loss_coefficient._absorbing_face_velocities

*function*

```python
def _absorbing_face_velocities(diffusion_speed: NDArray[np.float64], drift: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Return deposition speeds [m/s] on the low and high coordinate faces.

Each absorbing film has resistance 1/u, with u the neutral one-face
diffusion speed. For outward drift v the steady speed is v/(1-exp(-v/u)).
Evaluate the collecting face first so even strong drift requires only
negative exponential arguments. The sum equals |v| coth(|v|/(2u)).

**Parameters**

- `diffusion_speed` (`NDArray[np.float64]`) — Positive neutral speed u [m/s], shape (n,).
- `drift` (`NDArray[np.float64]`) — Signed velocity toward the high coordinate [m/s], shape (n,).

**Returns**

- (`tuple[NDArray[np.float64], NDArray[np.float64]]`) — Low- and high-face speeds [m/s], each of shape (n,).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L172-L210)

## particula.dynamics.properties.wall_loss_coefficient._curved_film_speed

*function*

```python
def _curved_film_speed(speed: NDArray[np.float64], velocity: NDArray[np.float64], *, cylinder: bool) -> NDArray[np.float64]
```

Average the two-face law over opposing curved surface normals [m/s].

For x equal to the absolute normal velocity divided by twice the
neutral film speed, x*coth(x) splits into projected drift and a residual
2x/expm1(2x). Beyond x=20 the residual is below 2e-16. Integrating only
the remaining interval resolves the narrow arc near tangency even at
very strong drift. Loop over nodes to bound memory for large populations.

**Parameters**

- `speed` (`NDArray[np.float64]`) — Neutral diffusion speed [m/s] for each particle, shape (n,).
- `velocity` (`NDArray[np.float64]`) — Horizontal drift for a cylinder or resultant of drift and settling for a sphere [m/s], shape (n,).
- `cylinder` (`bool`) — Average the cylinder side wall if true, else the sphere.

**Returns**

- (`NDArray[np.float64]`) — Mean deposition speeds [m/s], shape (n,).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L126-L169)

## particula.dynamics.properties.wall_loss_coefficient.get_cylindrical_wall_loss_coefficient

*function*

```python
def get_cylindrical_wall_loss_coefficient(wall_eddy_diffusivity: float, diffusion_coefficient: Union[float, NDArray[np.float64]], settling_velocity: Union[float, NDArray[np.float64]], chamber_radius: float, chamber_height: float) -> Union[float, NDArray[np.float64]]
```

Calculate neutral wall loss in a closed, upright circular cylinder.

Equation 31 of Crump and Seinfeld (1981) yields a side-wall term
proportional to the perimeter-to-area ratio (2/R) and a combined
floor and ceiling term proportional to 1/H. The model assumes a
well-mixed bulk and thin wall boundary layers.
https://doi.org/10.1016/0021-8502(81)90036-7

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Coefficient of near-wall eddy diffusion [s^-1].
- `diffusion_coefficient` (`Union[float, NDArray[np.float64]]`) — Brownian diffusion coefficient [m^2/s].
- `settling_velocity` (`Union[float, NDArray[np.float64]]`) — Terminal settling speed [m/s].
- `chamber_radius` (`float`) — Internal cylinder radius [m].
- `chamber_height` (`float`) — Internal cylinder height [m].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — First-order loss coefficient [s^-1], broadcast over transport inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L459-L493)

## particula.dynamics.properties.wall_loss_coefficient.get_rectangle_wall_loss_coefficient

*function*

```python
def get_rectangle_wall_loss_coefficient(wall_eddy_diffusivity: Union[float, NDArray[np.float64]], diffusion_coefficient: Union[float, NDArray[np.float64]], settling_velocity: Union[float, NDArray[np.float64]], chamber_dimensions: Tuple[float, float, float]) -> Union[float, NDArray[np.float64]]
```

Calculate the particle wall loss coefficient in a rectangular chamber.

This function computes the wall loss coefficient (β₀) for a rectangular
chamber of length (L), width (W), and height (H). The side walls collect
diffusing particles. At the floor and ceiling, settling alters the
diffusion flux. In the zero-settling limit
each face has the same deposition speed, 2√(DₑD)/π.

**Parameters**

- `wall_eddy_diffusivity` (`Union[float, NDArray[np.float64]]`) — Wall eddy diffusivity in s⁻¹.
- `diffusion_coefficient` (`Union[float, NDArray[np.float64]]`) — Particle diffusion coefficient in m²/s.
- `settling_velocity` (`Union[float, NDArray[np.float64]]`) — Particle settling velocity in m/s.
- `chamber_dimensions` (`Tuple[float, float, float]`) — A tuple (length, width, height) in m.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The wall loss coefficient β₀ (float or NDArray[np.float64]), in s⁻¹.

Examples:
```py title="Example (float inputs)"
from particula.dynamics.properties.wall_loss_coefficient import (
    get_rectangle_wall_loss_coefficient
)

beta_0 = get_rectangle_wall_loss_coefficient(
    wall_eddy_diffusivity=1e-3,
    diffusion_coefficient=1e-5,
    settling_velocity=2e-4,
    chamber_dimensions=(1.0, 0.5, 0.5)
)
print(f"{beta_0:.9f}")
# Example output: 0.000818104
```

References:
- Crump, J. G., & Seinfeld, J. H. (1981). TURBULENT DEPOSITION AND
  GRAVITATIONAL SEDIMENTATION OF AN AEROSOL IN A VESSEL OF ARBITRARY
  SHAPE. J Aerosol Sci, 12(5).
  https://doi.org/10.1016/0021-8502(81)90036-7

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L213-L282)

## particula.dynamics.properties.wall_loss_coefficient.get_rectangle_wall_loss_coefficient_via_system_state

*function*

```python
def get_rectangle_wall_loss_coefficient_via_system_state(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_dimensions: Tuple[float, float, float], *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Calculate the wall loss coefficient for a rectangular chamber based on
the system state.

This function computes the wall loss coefficient for a rectangular chamber
using the system's physical state, including the wall eddy diffusivity,
particle properties (radius, density), and environmental conditions
(temperature, pressure). The chamber dimensions (length, width, height)
are also considered.

**Parameters**

- `wall_eddy_diffusivity` (`float`) — The rate of wall eddy diffusivity in inverse seconds (s⁻¹).
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — The radius of the particle in meters (m).
- `particle_density` (`Union[float, NDArray[np.float64]]`) — The density of the particle in kilograms per cubic meter (kg/m³).
- `temperature` (`float`) — The temperature of the system in Kelvin (K).
- `pressure` (`float`) — The pressure of the system in Pascals (Pa).
- `chamber_dimensions` (`Tuple[float, float, float]`) — A tuple containing the length, width, and height of the rectangular chamber in meters (m).
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Scalar or one per bin. Diffusion is unchanged.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The calculated wall loss coefficient for the rectangular chamber.

> **References**
>
> - Crump, J. G., & Seinfeld, J. H. (1981). TURBULENT DEPOSITION AND
>     GRAVITATIONAL SEDIMENTATION OF AN AEROSOL IN A VESSEL OF ARBITRARY
>     SHAPE. In J Aerosol Sct (Vol. 12, Issue 5).
>     https://doi.org/10.1016/0021-8502(81)90036-7

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L383-L456)

## particula.dynamics.properties.wall_loss_coefficient.get_spherical_wall_loss_coefficient

*function*

```python
def get_spherical_wall_loss_coefficient(wall_eddy_diffusivity: Union[float, NDArray[np.float64]], diffusion_coefficient: Union[float, NDArray[np.float64]], settling_velocity: Union[float, NDArray[np.float64]], chamber_radius: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the particle wall loss coefficient in a spherical chamber.

This function computes the wall loss coefficient based on a spherical
chamber approximation. It uses the wall eddy diffusivity, particle
diffusion coefficient, particle settling velocity, and chamber radius.
The calculation is:

- k = 6 × √(Dₑ × D) / (π × R) × f + vₛ × (3 / (4 × R))
    - k is the wall loss coefficient [s⁻¹],
    - Dₑ is the wall eddy diffusivity coefficient [s⁻¹],
    - D is the particle diffusion coefficient [m²/s],
    - f is the Debye function evaluation (unitless),
    - vₛ is the settling velocity [m/s],
    - R is the chamber radius [m].

**Parameters**

- `wall_eddy_diffusivity` (`Union[float, NDArray[np.float64]]`) — The wall eddy diffusivity coefficient in s⁻¹.
- `diffusion_coefficient` (`Union[float, NDArray[np.float64]]`) — The diffusion coefficient of the particle in m²/s.
- `settling_velocity` (`Union[float, NDArray[np.float64]]`) — The particle settling velocity in m/s.
- `chamber_radius` (`Union[float, NDArray[np.float64]]`) — The spherical chamber radius in m.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The wall loss coefficient k, in inverse seconds (float or NDArray[np.float64]).

Examples:
```py title="Example (float inputs)"
from particula.dynamics.properties.wall_loss_coefficient import (
    get_spherical_wall_loss_coefficient
)

k_value = get_spherical_wall_loss_coefficient(
    wall_eddy_diffusivity=1e-2,
    diffusion_coefficient=5e-6,
    settling_velocity=1e-4,
    chamber_radius=0.5
)
print(f"{k_value:.9f}")
# Example output: 0.000865766
```

References:
- Crump, J. G., Flagan, R. C., & Seinfeld, J. H. (1982). Particle wall
  loss rates in vessels. Aerosol Science and Technology, 2(3), 303-309.
  https://doi.org/10.1080/02786828308958636

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L46-L116)

## particula.dynamics.properties.wall_loss_coefficient.get_spherical_wall_loss_coefficient_via_system_state

*function*

```python
def get_spherical_wall_loss_coefficient_via_system_state(wall_eddy_diffusivity: float, particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], temperature: float, pressure: float, chamber_radius: Union[float, NDArray[np.float64]], *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Calculate spherical wall loss coefficient via system state.

Uses the system's physical conditions (particle radius, density,
temperature, pressure) to compute the needed diffusion and settling velocity
before calculating the spherical wall loss coefficient:

- k = f(
    wall_eddy_diffusivity,
    diffusion_coefficient_via_system_state,
    settling_velocity_via_system_state,
    chamber_radius
)

**Parameters**

- `wall_eddy_diffusivity` (`float`) — Wall eddy diffusivity in s⁻¹.
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radius in m.
- `particle_density` (`Union[float, NDArray[np.float64]]`) — Particle density in kg/m³.
- `temperature` (`float`) — System temperature in K.
- `pressure` (`float`) — System pressure in Pa.
- `chamber_radius` (`Union[float, NDArray[np.float64]]`) — Chamber radius in m.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Scalar or one per bin. Diffusion is unchanged.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The computed wall loss coefficient k (float or NDArray[np.float64]) in s⁻¹.

Examples:
```py title="Example"
from particula.dynamics.properties.wall_loss_coefficient import (
    get_spherical_wall_loss_coefficient_via_system_state
)

k_value = get_spherical_wall_loss_coefficient_via_system_state(
    wall_eddy_diffusivity=1e-2,
    particle_radius=1e-7,
    particle_density=1000,
    temperature=298,
    pressure=101325,
    chamber_radius=0.5
)
print(f"{k_value:.9g}")
# Example output: 6.55028115e-06
```

References:
- Crump, J. G., Flagan, R. C., & Seinfeld, J. H. (1982). Particle wall
  loss rates in vessels. Aerosol Science and Technology, 2(3), 303-309.
  https://doi.org/10.1080/02786828308958636

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/properties/wall_loss_coefficient.py#L286-L379)
