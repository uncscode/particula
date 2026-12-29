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

## particula.dynamics.coagulation.sedimentation_kernel._drag_speeds

*function*

```python
def _drag_speeds(radius: NDArray[np.float64], density: float | NDArray[np.float64], temperature: float, pressure: float) -> NDArray[np.float64]
```

Return terminal speeds [m/s] of rigid spheres in ideal dry air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L159-L204)

## particula.dynamics.coagulation.sedimentation_kernel._validate_settling_model

*function*

```python
def _validate_settling_model(settling_model: str) -> None
```

Reject unknown laws before computing or translating a kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L150-L156)

## particula.dynamics.coagulation.sedimentation_kernel.calculate_collision_efficiency_function

*function*

```python
def calculate_collision_efficiency_function(radius1: float, radius2: float) -> float
```

Calculate the collision efficiency between two particles (placeholder).

This function calculates the collision efficiency E for two particles
of radii radius1 and radius2, which can depend on additional factors
(e.g., fluid flow or electrostatic forces). Currently not implemented.

**Parameters**

- `radius1` (`float`) — The radius of the first particle [m].
- `radius2` (`float`) — The radius of the second particle [m].

**Returns**

- (`float`) — Collision efficiency [dimensionless].

**Examples**

```py
# Not implemented
calculate_collision_efficiency_function(1e-7, 2e-7)
# Raises NotImplementedError
```

> **References**
>
> - Saffman, P. G., & Turner, J. S. (1956). On the collision of drops
>   in turbulent clouds. Journal of Fluid Mechanics, 1(1), 16-30.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L40-L70)

## particula.dynamics.coagulation.sedimentation_kernel.get_sedimentation_kernel_sp2016

*function*

```python
def get_sedimentation_kernel_sp2016(particle_radius: NDArray[np.float64], settling_velocities: NDArray[np.float64], calculate_collision_efficiency: bool = True) -> NDArray[np.float64]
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

- `particle_radius` (`NDArray[np.float64]`) — Array of particle radii [m].
- `settling_velocities` (`NDArray[np.float64]`) — Array of particle settling velocities [m/s].
- `calculate_collision_efficiency` (`bool`) (default: `True`) — Set to False to assume unit collision efficiency (Eᵢⱼ = 1) for every pair. Defaults to True.

**Returns**

- (`NDArray[np.float64]`) — Sedimentation kernel matrix [m³/s], shape (n, n).

**Raises**

- `NotImplementedError` — The default (True) requests a collision
efficiency calculation that is not yet implemented.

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L73-L147)

## particula.dynamics.coagulation.sedimentation_kernel.get_sedimentation_kernel_sp2016_via_system_state

*function*

```python
def get_sedimentation_kernel_sp2016_via_system_state(particle_radius: NDArray[np.float64], particle_density: float | NDArray[np.float64], temperature: float, pressure: float, calculate_collision_efficiency: bool = True, *, settling_model: str = 'stokes') -> NDArray[np.float64]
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
- `calculate_collision_efficiency` (`bool`) (default: `True`) — Set to False to assume unit collision efficiency (Eᵢⱼ = 1) for every pair. Defaults to True.
- `settling_model` (`str`) (default: `'stokes'`) — "stokes" (default) or "drag" for positive-radius rigid spheres denser than air.

**Returns**

- (`NDArray[np.float64]`) — Sedimentation kernel matrix [m³/s], shape (n, n).

**Raises**

- `TypeError` — If drag inputs lack an array of radii or a scalar or
array of densities.
- `ValueError` — For an unknown settling model or invalid drag inputs.
- `NotImplementedError` — The default (True) requests a collision
efficiency calculation that is not yet implemented.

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/sedimentation_kernel.py#L207-L289)
