# particula.particles.properties.settling_velocity

*module*

Particle settling velocity in a fluid.

The dynamic shape factor χ compares drag at equal volume and speed
(DeCarlo et al., 2004, https://doi.org/10.1080/027868290903907).
Supply χ for the appropriate flow regime. A fixed ratio at finite Reynolds
number is a modeling assumption. Orientation is unspecified.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L1-L1)

## particula.particles.properties.settling_velocity.ShapeFactor

*attribute* · *module attribute*

```python
ShapeFactor = float | NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L44-L44)

## particula.particles.properties.settling_velocity._BIN

*attribute* · *module attribute*

```python
_BIN = _bin_factor
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L722-L722)

## particula.particles.properties.settling_velocity._BRENT

*attribute* · *module attribute*

```python
_BRENT = brentq
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L718-L718)

## particula.particles.properties.settling_velocity._DRAG

*attribute* · *module attribute*

```python
_DRAG = _drag_coefficient
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L720-L720)

## particula.particles.properties.settling_velocity._KINEMATIC

*attribute* · *module attribute*

```python
_KINEMATIC = get_kinematic_viscosity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L716-L716)

## particula.particles.properties.settling_velocity._KNUDSEN

*attribute* · *module attribute*

```python
_KNUDSEN = get_knudsen_number
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L712-L712)

## particula.particles.properties.settling_velocity._MINIMIZE

*attribute* · *module attribute*

```python
_MINIMIZE = fminbound
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L719-L719)

## particula.particles.properties.settling_velocity._MISMATCH

*attribute* · *module attribute*

```python
_MISMATCH = _velocity_mismatch
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L724-L724)

## particula.particles.properties.settling_velocity._PATH

*attribute* · *module attribute*

```python
_PATH = _unobserved_path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L711-L711)

## particula.particles.properties.settling_velocity._REYNOLDS

*attribute* · *module attribute*

```python
_REYNOLDS = get_particle_reynolds_number
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L717-L717)

## particula.particles.properties.settling_velocity._SCALE

*attribute* · *module attribute*

```python
_SCALE = _scale_stokes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L723-L723)

## particula.particles.properties.settling_velocity._SHAPE

*attribute* · *module attribute*

```python
_SHAPE = _shape_factor
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L721-L721)

## particula.particles.properties.settling_velocity._SLIP

*attribute* · *module attribute*

```python
_SLIP = get_cunningham_slip_correction
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L713-L713)

## particula.particles.properties.settling_velocity._STOKES

*attribute* · *module attribute*

```python
_STOKES = get_particle_settling_velocity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L714-L714)

## particula.particles.properties.settling_velocity._STOKES_METHOD

*attribute* · *module attribute*

```python
_STOKES_METHOD = _stokes_method
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L715-L715)

## particula.particles.properties.settling_velocity._VISCOSITY

*attribute* · *module attribute*

```python
_VISCOSITY = _unobserved_viscosity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L710-L710)

## particula.particles.properties.settling_velocity._bin_factor

*function*

```python
def _bin_factor(value: ShapeFactor, shape: tuple[int, ...]) -> ShapeFactor
```

Match the last axis without creating new broadcast dimensions.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L74-L81)

## particula.particles.properties.settling_velocity._drag_coefficient

*function*

```python
def _drag_coefficient(reynolds_number: float) -> float
```

Return drag coefficient c_d given a Reynolds number Re.

**Parameters**

- `reynolds_number` (`float`) — Reynolds number [-].

**Returns**

- (`float`) — Drag coefficient c_d [-].

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L643-L664)

## particula.particles.properties.settling_velocity._scale_stokes

*function*

```python
def _scale_stokes(speed, shape_factor: ShapeFactor)
```

Retain the spherical calculation, including its dtype, at unity.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L84-L91)

## particula.particles.properties.settling_velocity._select_standard_drag

*function*

```python
def _select_standard_drag(re)
```

Select only the returned speed's branch of the piecewise fit.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L630-L640)

## particula.particles.properties.settling_velocity._shape_factor

*function*

```python
def _shape_factor(value: ShapeFactor, *, bins: int | None = None) -> ShapeFactor
```

Check dimensionless drag ratios before and after conversion to fp64.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L47-L71)

## particula.particles.properties.settling_velocity._stokes_method

*function*

```python
def _stokes_method()
```

Check the shape helpers before entering the masked Stokes query.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L294-L299)

## particula.particles.properties.settling_velocity._velocity_mismatch

*function*

```python
def _velocity_mismatch(velocity: float, radius: float, rho_p: float, fluid_density: float, kinematic_viscosity: float, gravitational_acceleration: float, shape_factor: float = 1.0) -> float
```

Calculate the mismatch between predicted and actual velocities.

**Parameters**

- `velocity` (`float`) — Current estimate of particle velocity [m/s].
- `radius` (`float`) — Particle radius [m].
- `rho_p` (`float`) — Particle density [kg/m³].
- `fluid_density` (`float`) — Fluid density [kg/m³].
- `kinematic_viscosity` (`float`) — Kinematic viscosity of the fluid [m²/s].
- `gravitational_acceleration` (`float`) — Gravitational acceleration [m/s²].
- `shape_factor` (`float`) (default: `1.0`) — Drag ratio at the volume-equivalent radius.

**Returns**

- (`float`) — Squared difference between predicted and actual velocities.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L668-L706)

## particula.particles.properties.settling_velocity.get_particle_settling_velocity

*function*

```python
def get_particle_settling_velocity(particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], slip_correction_factor: Union[float, NDArray[np.float64]], dynamic_viscosity: float, gravitational_acceleration: float = STANDARD_GRAVITY, fluid_density: float = 0.0, *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Calculate particle settling velocity using Stokes' law.

Use this approximation for creeping flow, typically at particle
Reynolds numbers below about 0.1. Estimate Re = ρ_f (2r) |vₛ| / μ
using the actual fluid density and the settling speed relative to
the fluid. This function does not check Re. At higher Re, use
`get_particle_settling_velocity_with_drag` for particles denser
than the fluid.

For spherical water drops (1000 kg/m³) in air (1.2 kg/m³, viscosity
1.8 × 10⁻⁵ Pa·s) with unit slip correction and standard gravity, the
Stokes estimate of Re reaches 0.1 at a diameter of about 37 µm and
1 near 79 µm. At 200 µm, Stokes' law gives 1.21 m/s compared with
0.71 m/s from the default drag model.

The settling velocity (vₛ) is given by the equation:

- vₛ = (2 × r² × (ρₚ − ρ_f) × g × C_c) / (9 × μ × χ)
    - vₛ : Settling velocity in m/s
    - r : Particle radius in m
    - ρₚ : Particle density in kg/m³
    - ρ_f : Fluid density in kg/m³
    - g : Gravitational acceleration in m/s²
    - C_c : Cunningham slip correction factor (dimensionless)
    - μ : Dynamic viscosity in Pa·s
    - χ : Dynamic shape factor (dimensionless)

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — The radius of the particle in meters.
- `particle_density` (`Union[float, NDArray[np.float64]]`) — The density of the particle in kg/m³.
- `slip_correction_factor` (`Union[float, NDArray[np.float64]]`) — Account for non-continuum effects (dimensionless).
- `dynamic_viscosity` (`float`) — Dynamic viscosity of the fluid in Pa·s.
- `gravitational_acceleration` (`float`) (default: `STANDARD_GRAVITY`) — Gravitational acceleration in m/s².
- `fluid_density` (`float`) (default: `0.0`) — The fluid density in kg/m³. Defaults to 0.0.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Dynamic drag ratio χ relative to a sphere of equal volume at the same speed. Finite scalar ≥ 1 or one value per bin. Use volume-equivalent radii and slip corrections.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Settling velocity of the particle in m/s.

**Examples**

```py title="Array Input Example"
import numpy as np
import particula as par
# Water drops in air, 16, 24 and 32 µm in diameter.
speed = par.particles.get_particle_settling_velocity(
    particle_radius=np.array([8e-6, 12e-6, 16e-6]),
    particle_density=1000.0,
    slip_correction_factor=1.0,
    dynamic_viscosity=1.8e-5,
    fluid_density=1.2,
)
print(speed.round(5))  # [0.00774 0.01741 0.03096] m/s
```

> **References**
>
> - Cimbala, J. M., ME 433, Lesson 10 C, Stokes Particle Settling,
>   p. 3 (approximate Reynolds number limit), Penn State.
> - "Stokes' Law," Wikipedia,
>   https://en.wikipedia.org/wiki/Stokes%27_law

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L94-L186)

## particula.particles.properties.settling_velocity.get_particle_settling_velocity_via_inertia

*function*

```python
def get_particle_settling_velocity_via_inertia(particle_inertia_time: Union[float, NDArray[np.float64]], particle_radius: Union[float, NDArray[np.float64]], relative_velocity: Union[float, NDArray[np.float64]], slip_correction_factor: Union[float, NDArray[np.float64]], gravitational_acceleration: float, kinematic_viscosity: float, *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Calculate gravitational settling velocity using particle inertia time.

The settling velocity (vₛ) is determined by:

- vₛ = (g × τₚ × C_c) / (χ × f(Reₚ))
    - g is gravitational acceleration (m/s²).
    - τₚ is the no-slip Stokes response time of a sphere (s).
    - C_c is the Cunningham slip correction factor (dimensionless).
    - χ is the dynamic shape factor (dimensionless).
    - f(Reₚ) is the drag correction factor, 1 + 0.15 × Reₚ^0.687.
    - Reₚ is particle Reynolds number (dimensionless).

As the relative speed approaches zero, f(Reₚ) approaches 1 and the
speed approaches the result of `get_particle_settling_velocity`.
Compare the same particle, viscosity, gravity, slip and shape factors,
and neglect buoyancy (`fluid_density=0` in that function only).

**Parameters**

- `particle_inertia_time` (`Union[float, NDArray[np.float64]]`) — No-slip sphere time (s) from `get_particle_inertia_time`, before any shape correction. This function multiplies by `slip_correction_factor`, so passing a slip-corrected time counts slip twice.
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radius in meters (m).
- `relative_velocity` (`Union[float, NDArray[np.float64]]`) — Prescribed positive particle–fluid speed (m/s) for the Reynolds number. This helper does not solve for the terminal speed.
- `slip_correction_factor` (`Union[float, NDArray[np.float64]]`) — Cunningham slip correction factor (dimensionless).
- `gravitational_acceleration` (`float`) — Gravitational acceleration (m/s²).
- `kinematic_viscosity` (`float`) — Kinematic viscosity of the fluid (m²/s).
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Dynamic drag ratio χ relative to a sphere of equal volume at the same speed. Finite scalar ≥ 1 or one value per bin. Use volume-equivalent radii and slip corrections.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Particle settling velocity in m/s.

**Examples**

```py title="Example"
import particula as par
# A 1 µm diameter sphere in air at 298.15 K and 101325 Pa.
radius = 0.5e-6
nu = par.gas.get_dynamic_viscosity(298.15) / 1.184
tau = par.particles.get_particle_inertia_time(radius, 1000, 1.184, nu)
path = par.gas.get_molecule_mean_free_path(temperature=298.15)
slip = par.particles.get_cunningham_slip_correction(
    par.particles.get_knudsen_number(path, radius)
)
speed = par.particles.get_particle_settling_velocity_via_inertia(
    particle_inertia_time=tau,
    particle_radius=radius,
    relative_velocity=1e-4,
    slip_correction_factor=slip,
    gravitational_acceleration=9.80665,
    kinematic_viscosity=nu,
)
# About 3.46e-5 m/s. Passing tau * slip gives 4.04e-5 m/s.
```

> **References**
>
> - Ayala, O., Rosa, B., Wang, L. P., & Grabowski, W. W. (2008).
>   "Effects of turbulence on the geometric collision rate of
>   sedimenting droplets. Part 1. Results from direct numerical
>   simulation." New Journal of Physics, 10.
>   https://doi.org/10.1088/1367-2630/10/7/075015

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L189-L291)

## particula.particles.properties.settling_velocity.get_particle_settling_velocity_via_system_state

*function*

```python
def get_particle_settling_velocity_via_system_state(particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], temperature: float, pressure: float, *, shape_factor: ShapeFactor = 1.0) -> Union[float, NDArray[np.float64]]
```

Compute the particle settling velocity based on system state parameters.

This function calculates the dynamic viscosity from temperature, the mean
free path from the same system state, and the Knudsen number of the
particle, then applies the slip correction factor. Finally, it returns
the settling velocity from Stokes' law with slip correction.

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radius in meters (m).
- `particle_density` (`Union[float, NDArray[np.float64]]`) — Particle density in kg/m³.
- `temperature` (`float`) — Temperature of the system in Kelvin (K).
- `pressure` (`float`) — Pressure of the system in Pascals (Pa).
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Dynamic drag ratio χ relative to a sphere of equal volume at the same speed. Finite scalar ≥ 1 or one value per bin. Use volume-equivalent radii and slip corrections.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Settling velocity of the particle in m/s.

**Examples**

```py title="System State Example"
import particula as par
par.particles.get_particle_settling_velocity_via_system_state(
    particle_radius=1e-6,
    particle_density=1200,
    temperature=298.15,
    pressure=101325
)
# Output: ...
```

> **References**
>
> - Gas viscosity property estimation:
>   https://en.wikipedia.org/wiki/Viscosity#Gases
> - Slip correction and Knudsen number relations from:
>   Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric
>   Chemistry and Physics. Wiley-Interscience.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L302-L384)

## particula.particles.properties.settling_velocity.get_particle_settling_velocity_with_drag

*function*

```python
def get_particle_settling_velocity_with_drag(particle_radius: Union[float, NDArray[np.float64]], particle_density: Union[float, NDArray[np.float64]], fluid_density: float, dynamic_viscosity: float, slip_correction_factor: Union[float, NDArray[np.float64]], gravitational_acceleration: float = STANDARD_GRAVITY, re_threshold: float = 0.1, tol: float = 1e-06, max_iter: int = 100, *, shape_factor: ShapeFactor = 1.0, drag_model: str = 'standard') -> Union[float, NDArray[np.float64]]
```

Calculate terminal speed for particles denser than the fluid.

The defaults (`drag_model="standard"`, `shape_factor=1`) describe
a rigid sphere. Raindrops larger than about 1 mm in diameter flatten
as they fall, so the sphere model can overestimate their fall speed
(Imai, 1950). Neither drag model predicts drop deformation.

The standard model multiplies sphere drag by the supplied shape
factor χ at each trial speed. The opt-in "schiller_naumann_dense" model
retains slip throughout and neglects buoyancy (ρₚ ≫ ρ_f). It solves
v (1 + 0.15 Re(v)^0.687) = ρₚ g (2r)² C_c / (18 μ χ) for Re ≤ 1000.
Extending a fixed χ beyond creeping flow is a modeling assumption.

The standard model uses particle diameter (2r) and the slip- and
shape-corrected Stokes velocity to estimate the Reynolds number.
If the magnitude of this estimate is below `re_threshold` (default
0.1), it returns that velocity. This switch is a numerical choice.
The physical limit of creeping flow is approximate.

- vₛ(Stokes) = (2/9) × [r² × (ρₚ − ρ_f) × g × C_c] / (μ χ)

At or above the threshold, the magnitude of the Stokes velocity sets
the upper search bound. The numerical force balance omits the slip
correction. For trial speeds with 0 < Re ≤ 0.2, the drag coefficient
is 24/Re and the positive root in this regime is the no-slip Stokes
speed. A slip factor below one puts this root above the search bound.
With a slip factor above one, a slightly larger particle can settle
more slowly as it crosses the default threshold.

For 0.2 < Re < 1, Particula interpolates the drag relative to Stokes
on log-log axes, from 1 at Re = 0.2 to 1.15 at Re = 1. This continuous
approximation joins the low-Re limit to the Schiller–Naumann factor
1 + 0.15 Re^0.687 used for 1 ≤ Re < 1000. At Re ≥ 1000 the model
uses a constant drag coefficient of 0.44. Rerun saved calculations
with terminal Re between 0.2 and 1, including speeds pinned near 1
by the former abrupt switch. The interpolation is a modeling choice,
independent of the slip switch controlled by `re_threshold`.

- vₛ = fminbound(mismatch, 0, v_upper)
    - mismatch = (v_pred - v)²
    - v_pred = sqrt((8 × r × (ρₚ - ρ_f) × g) / (3 × ρ_f × c_d × χ))

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radius (m).
- `particle_density` (`Union[float, NDArray[np.float64]]`) — Particle density (kg/m³).
- `fluid_density` (`float`) — Fluid density (kg/m³).
- `dynamic_viscosity` (`float`) — Fluid dynamic viscosity (Pa·s).
- `slip_correction_factor` (`Union[float, NDArray[np.float64]]`) — Slip correction factor, dimensionless.
- `gravitational_acceleration` (`float`) (default: `STANDARD_GRAVITY`) — Gravitational acceleration (m/s²), default is 9.80665.
- `re_threshold` (`float`) (default: `0.1`) — Reynolds number threshold (dimensionless), default is 0.1. Applies only to the standard law.
- `tol` (`float`) (default: `1e-06`) — Absolute speed tolerance (m/s), default 1e-6. The dense solver further limits the tolerance to 1e-13 times the shape-adjusted Stokes speed for fine particles.
- `max_iter` (`int`) (default: `100`) — Maximum evaluations for the standard minimizer or iterations for the dense-particle root solver (default 100).
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Dynamic drag ratio χ relative to a sphere of equal volume at the same speed. Finite scalar ≥ 1 or one value per bin. Use volume-equivalent radii and slip corrections.
- `drag_model` (`str`) (default: `'standard'`) — "standard" (piecewise sphere law) or "schiller_naumann_dense" (dense particles in dilute suspension).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Terminal settling velocity (m/s). Scalar or NDArray.

**Examples**

```py title="Example"
import numpy as np
import particula as par
r_array = np.array([1e-6, 5e-5, 2e-4])
rho_array = np.array([1500, 2000, 1850])
par.particles.get_particle_settling_velocity_with_drag(
    particle_radius=r_array,
    particle_density=rho_array,
    fluid_density=1.225,
    dynamic_viscosity=1.8e-5,
    slip_correction_factor=np.array([1.0, 0.95, 1.1])
)
# Output: array([...])
```

> **References**
>
> - Imai, I. (1950). On the Velocity of Falling Raindrops.
>   https://doi.org/10.2151/jmsj1923.28.4_113
> - Holdich, R. G., Fundamentals of Particle Technology, ch. 5,
>   p. 46, exercise 5.1 (approximate Stokes limit).
>   https://particles.org.uk/particle_technology_book/chapter_5.pdf
> - Schiller, L. and Naumann, A. (1933), VDI-Zeitschrift 77,
>   318–320 (finite-Re sphere drag).
> - Seinfeld, J. H., & Pandis, S. N. (2016). *Atmospheric Chemistry
>   and Physics*, 3rd ed., John Wiley & Sons.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/settling_velocity.py#L387-L627)
