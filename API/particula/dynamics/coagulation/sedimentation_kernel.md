# particula.dynamics.coagulation.sedimentation_kernel

*module*

Sedimentation kernel for aerosol particles.

Differential settling lets faster particles overtake slower ones and
potentially collide with them. The kernel follows
Equation 13A.4 from Seinfeld and Pandis (2016), proportional to the difference
in settling velocities and the combined projected area of two particles.

> **Equation**
>
> - K(i, j) = (π / 4) × (Dᵢ + Dⱼ)² × |vᵢ - vⱼ| × Eᵢⱼ
>   - Dᵢ, Dⱼ : diameters of particle i and j [m],
>   - vᵢ, vⱼ : settling velocities [m/s],
>   - Eᵢⱼ : collision efficiency (dimensionless).

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry
>   and physics (3rd ed.). John Wiley & Sons. Chapter 13, Equation 13A.4.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L1-L1)

## particula.dynamics.coagulation.sedimentation_kernel.CollisionEfficiency

*attribute* · *module attribute*

```python
CollisionEfficiency = float | Callable[[float, float], float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L42-L42)

## particula.dynamics.coagulation.sedimentation_kernel._MISSING_EFFICIENCY

*attribute* · *module attribute*

```python
_MISSING_EFFICIENCY = 'No built-in collision efficiency. Supply collision_efficiency or set calculate_collision_efficiency=False for geometric collisions.'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L44-L47)

## particula.dynamics.coagulation.sedimentation_kernel._drag_speeds

*function*

```python
def _drag_speeds(radius: NDArray[np.float64], density: float | NDArray[np.float64], temperature: float, pressure: float, shape_factor: ShapeFactor = 1.0) -> NDArray[np.float64]
```

Return terminal speeds [m/s] with shape-adjusted drag in dry air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L207-L255)

## particula.dynamics.coagulation.sedimentation_kernel._efficiency_value

*function*

```python
def _efficiency_value(value: object) -> float
```

Validate the effective-to-geometric cross-section ratio.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L61-L77)

## particula.dynamics.coagulation.sedimentation_kernel._normalize_efficiency

*function*

```python
def _normalize_efficiency(efficiency: CollisionEfficiency | None) -> CollisionEfficiency | None
```

Keep user functions intact and store constants as Python floats.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L80-L86)

## particula.dynamics.coagulation.sedimentation_kernel._pair_vector

*function*

```python
def _pair_vector(values: NDArray[np.float64], name: str) -> NDArray[np.float64]
```

Validate a vector before pair broadcasting or scalar callback use.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L89-L103)

## particula.dynamics.coagulation.sedimentation_kernel._validate_settling_model

*function*

```python
def _validate_settling_model(settling_model: str) -> None
```

Reject unknown laws before computing or translating a kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L198-L204)

## particula.dynamics.coagulation.sedimentation_kernel.calculate_collision_efficiency_function

*function*

```python
def calculate_collision_efficiency_function(radius1: float, radius2: float) -> float
```

Retain the legacy placeholder for radii in metres.

**Raises**

- `NotImplementedError` — Always. Pass a user function to the kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L50-L58)

## particula.dynamics.coagulation.sedimentation_kernel.get_sedimentation_kernel_sp2016

*function*

```python
def get_sedimentation_kernel_sp2016(particle_radius: NDArray[np.float64], settling_velocities: NDArray[np.float64], calculate_collision_efficiency: bool = True, *, collision_efficiency: CollisionEfficiency | None = None) -> NDArray[np.float64]
```

Calculate sedimentation kernel for aerosol particles (Eq 13A.4).

A faster particle can overtake a slower one. The kernel depends on
the combined diameters, the absolute difference in supplied settling
velocities and the collision efficiency.

Equation:
- K(i, j) = (π / 4) × (Dᵢ + Dⱼ)² × |vᵢ - vⱼ| × Eᵢⱼ
    - Dᵢ, Dⱼ : diameters of particle i and j [m],
    - vᵢ, vⱼ : settling velocities [m/s],
    - Eᵢⱼ : collision efficiency (dimensionless).

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Nonnegative, finite 1D array of radii [m].
- `settling_velocities` (`NDArray[np.float64]`) — Matching finite 1D array of velocities [m/s].
- `calculate_collision_efficiency` (`bool`) (default: `True`) — True (default) requires a supplied efficiency. False assumes unity and rejects a supplied value.
- `collision_efficiency` (`CollisionEfficiency | None`) (default: `None`) — Dimensionless constant or deterministic function of (smaller radius, larger radius) in metres. Return a finite real scalar >= 0, including for equal radii.

**Returns**

- (`NDArray[np.float64]`) — Sedimentation kernel matrix [m³/s], shape (n, n).

**Raises**

- `ValueError` — Invalid vectors, efficiency, or flag combination.
- `NotImplementedError` — True without a supplied efficiency.

**Examples**

```py title="Example"
import numpy as np
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016,
)

rads = np.array([1e-7, 2e-7])
vels = np.array([5e-3, 1e-2])
kernel = get_sedimentation_kernel_sp2016(
    rads, vels, calculate_collision_efficiency=False
)
print(kernel)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry
>   and physics (3rd ed.). John Wiley & Sons. Chapter 13, Equation 13A.4.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L106-L195)

## particula.dynamics.coagulation.sedimentation_kernel.get_sedimentation_kernel_sp2016_via_system_state

*function*

```python
def get_sedimentation_kernel_sp2016_via_system_state(particle_radius: NDArray[np.float64], particle_density: float | NDArray[np.float64], temperature: float, pressure: float, calculate_collision_efficiency: bool = True, *, settling_model: str = 'stokes', shape_factor: ShapeFactor = 1.0, collision_efficiency: CollisionEfficiency | None = None) -> NDArray[np.float64]
```

Calculate the sedimentation kernel (Equation 13A.4) via system state.

The default uses slip-corrected Stokes speeds at all sizes and neglects
buoyancy. Both laws use pressure for the mean free path. The rigid-sphere
drag solver also uses ideal dry-air density p M_air / (R T) for buoyancy
and Reynolds number. It retains slip for Stokes Re below 0.1 and solves
the no-slip drag balance otherwise. Nearly equal spheres straddling
this cutoff can have a finite speed difference even as their size
difference approaches zero. Unit efficiency gives a geometric swept
volume per second, not a measured collection rate.

**Parameters**

- `particle_radius` (`NDArray[np.float64]`) — Array of particle radii [m].
- `particle_density` (`float | NDArray[np.float64]`) — Common density or one density per radius [kg/m³].
- `temperature` (`float`) — Temperature [K].
- `pressure` (`float`) — Pressure [Pa].
- `calculate_collision_efficiency` (`bool`) (default: `True`) — True (default) requires a supplied efficiency. False assumes unity and rejects a supplied value.
- `collision_efficiency` (`CollisionEfficiency | None`) (default: `None`) — Dimensionless constant or deterministic function of (smaller radius, larger radius) in metres. Return a finite real scalar >= 0, including for equal radii.
- `settling_model` (`str`) (default: `'stokes'`) — "stokes" (default) or "drag" for positive-radius particles denser than air.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Settling drag ratio ≥ 1 at the volume-equivalent diameter. Scalar or one value per radius. Collision area and efficiency still use the original radii.

**Returns**

- (`NDArray[np.float64]`) — Sedimentation kernel matrix [m³/s], shape (n, n).

**Raises**

- `TypeError` — If drag inputs lack an array of radii or a scalar or
array of densities.
- `ValueError` — Invalid settling model, inputs or efficiency controls.
- `NotImplementedError` — True without a supplied efficiency.

**Examples**

```py title="Example"
import numpy as np
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016_via_system_state,
)

rads = np.array([1e-7, 2e-7])
dens = np.array([1000, 1200])
kernel = get_sedimentation_kernel_sp2016_via_system_state(
    particle_radius=rads,
    particle_density=dens,
    temperature=298,
    pressure=101325,
    calculate_collision_efficiency=False,
)
print(kernel)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry
>   and physics (3rd ed.). John Wiley & Sons. Chapter 13, Equation 13A.4.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L258-L362)
