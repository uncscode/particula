"""Sedimentation kernel for aerosol particles.

Differential settling lets faster particles overtake slower ones and
potentially collide with them. The kernel follows
Equation 13A.4 from Seinfeld and Pandis (2016), proportional to the difference
in settling velocities and the combined projected area of two particles.

Equation:
    - K(i, j) = (π / 4) × (Dᵢ + Dⱼ)² × |vᵢ - vⱼ| × Eᵢⱼ
      - Dᵢ, Dⱼ : diameters of particle i and j [m],
      - vᵢ, vⱼ : settling velocities [m/s],
      - Eᵢⱼ : collision efficiency (dimensionless).

References:
    - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry
      and physics (3rd ed.). John Wiley & Sons. Chapter 13, Equation 13A.4.
"""

from numbers import Real

import numpy as np
from numpy.typing import NDArray

from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.gas.properties.mean_free_path import _unobserved_path
from particula.particles.properties.knudsen_number_module import (
    get_knudsen_number,
)
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_via_system_state,
    get_particle_settling_velocity_with_drag,
)
from particula.particles.properties.slip_correction_module import (
    get_cunningham_slip_correction,
)
from particula.util.constants import GAS_CONSTANT, MOLECULAR_WEIGHT_AIR
from particula.util.validate_inputs import validate_inputs


def calculate_collision_efficiency_function(
    radius1: float, radius2: float
) -> float:
    """Calculate the collision efficiency between two particles (placeholder).

    This function calculates the collision efficiency E for two particles
    of radii radius1 and radius2, which can depend on additional factors
    (e.g., fluid flow or electrostatic forces). Currently not implemented.

    Args:
        radius1: The radius of the first particle [m].
        radius2: The radius of the second particle [m].

    Returns:
        Collision efficiency [dimensionless].

    Examples:
        ```py
        # Not implemented
        calculate_collision_efficiency_function(1e-7, 2e-7)
        # Raises NotImplementedError
        ```

    References:
        - Saffman, P. G., & Turner, J. S. (1956). On the collision of drops
          in turbulent clouds. Journal of Fluid Mechanics, 1(1), 16-30.
    """
    # Implement the actual collision efficiency calculation here
    raise NotImplementedError(
        "Collision efficiency calculation not implemented yet."
    )


def get_sedimentation_kernel_sp2016(
    particle_radius: NDArray[np.float64],
    settling_velocities: NDArray[np.float64],
    calculate_collision_efficiency: bool = True,
) -> NDArray[np.float64]:
    """Calculate sedimentation kernel for aerosol particles (Eq 13A.4).

    A faster particle can overtake a slower one. The kernel depends on
    the combined diameters, the absolute difference in supplied settling
    velocities and the collision efficiency.

    Equation:
    - K(i, j) = (π / 4) × (Dᵢ + Dⱼ)² × |vᵢ - vⱼ| × Eᵢⱼ
        - Dᵢ, Dⱼ : diameters of particle i and j [m],
        - vᵢ, vⱼ : settling velocities [m/s],
        - Eᵢⱼ : collision efficiency (dimensionless).

    Args:
        particle_radius: Array of particle radii [m].
        settling_velocities: Array of particle settling velocities [m/s].
        calculate_collision_efficiency: Set to False to assume unit collision
            efficiency (Eᵢⱼ = 1) for every pair. Defaults to True.

    Returns:
        Sedimentation kernel matrix [m³/s], shape (n, n).

    Raises:
        NotImplementedError: The default (True) requests a collision
            efficiency calculation that is not yet implemented.

    Examples:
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

    References:
        - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry
          and physics (3rd ed.). John Wiley & Sons. Chapter 13, Equation 13A.4.
    """
    diameter_matrix = 2 * (
        particle_radius[:, np.newaxis] + particle_radius[np.newaxis, :]
    )
    velocity_diff_matrix = np.abs(
        settling_velocities[:, np.newaxis] - settling_velocities[np.newaxis, :]
    )

    if calculate_collision_efficiency:
        # An empty vector never calls the placeholder to report the error.
        if not particle_radius.size:
            raise NotImplementedError(
                "Collision efficiency calculation not implemented yet."
            )
        collision_efficiency_matrix = np.vectorize(
            calculate_collision_efficiency_function
        )(particle_radius[:, np.newaxis], particle_radius[np.newaxis, :])
    else:
        collision_efficiency_matrix = np.ones_like(diameter_matrix)

    return (
        np.pi
        / 4
        * diameter_matrix**2
        * velocity_diff_matrix
        * collision_efficiency_matrix
    )


def _validate_settling_model(settling_model: str) -> None:
    """Reject unknown laws before computing or translating a kernel."""
    if not isinstance(settling_model, str) or settling_model not in (
        "stokes",
        "drag",
    ):
        raise ValueError("settling_model must be 'stokes' or 'drag'")


def _drag_speeds(
    radius: NDArray[np.float64],
    density: float | NDArray[np.float64],
    temperature: float,
    pressure: float,
) -> NDArray[np.float64]:
    """Return terminal speeds [m/s] of rigid spheres in ideal dry air."""
    if not isinstance(radius, np.ndarray):
        raise TypeError("drag requires particle_radius as a NumPy array")
    if not isinstance(density, (Real, np.ndarray)):
        raise TypeError("drag requires scalar or NumPy array particle_density")
    if np.ndim(temperature) or np.ndim(pressure):
        raise ValueError("drag requires scalar temperature and pressure")
    air_density = pressure * MOLECULAR_WEIGHT_AIR / (GAS_CONSTANT * temperature)
    if radius.ndim != 1 or np.shape(density) not in ((), (1,), radius.shape):
        raise ValueError(
            "drag requires 1D radii and matching or common density"
        )
    for name, values in (
        ("particle_radius", radius),
        ("particle_density", density),
    ):
        if np.asarray(values).dtype.kind not in "iuf" or not np.all(
            np.isfinite(values)
        ):
            raise ValueError(f"drag requires finite real {name}")
    if np.any(radius <= 0):
        raise ValueError("drag requires positive particle radii")
    if np.any(density <= air_density):
        raise ValueError("drag requires particles denser than air")
    if not radius.size:
        return np.empty(0, dtype=np.float64)
    viscosity = _unobserved_viscosity(temperature=temperature)
    path = _unobserved_path(
        temperature=temperature, pressure=pressure, dynamic_viscosity=viscosity
    )
    slip = get_cunningham_slip_correction(get_knudsen_number(path, radius))
    speed = get_particle_settling_velocity_with_drag(
        particle_radius=radius,
        particle_density=density,
        fluid_density=air_density,
        dynamic_viscosity=viscosity,
        slip_correction_factor=slip,
    )
    # The solver returns a scalar even for a one-element vector.
    return np.atleast_1d(speed)


@validate_inputs({"temperature": "positive", "pressure": "positive"})
def get_sedimentation_kernel_sp2016_via_system_state(
    particle_radius: NDArray[np.float64],
    particle_density: float | NDArray[np.float64],
    temperature: float,
    pressure: float,
    calculate_collision_efficiency: bool = True,
    *,
    settling_model: str = "stokes",
) -> NDArray[np.float64]:
    """Calculate the sedimentation kernel (Equation 13A.4) via system state.

    The default uses slip-corrected Stokes speeds at all sizes and neglects
    buoyancy. Both laws use pressure for the mean free path. The rigid-sphere
    drag solver also uses ideal dry-air density p M_air / (R T) for buoyancy
    and Reynolds number. It retains slip for Stokes Re below 0.1 and solves
    the no-slip drag balance otherwise. Nearly equal spheres straddling
    this cutoff can have a finite speed difference even as their size
    difference approaches zero. Unit efficiency gives a geometric swept
    volume per second, not a measured collection rate.

    Args:
        particle_radius: Array of particle radii [m].
        particle_density: Common density or one density per radius [kg/m³].
        temperature: Temperature [K].
        pressure: Pressure [Pa].
        calculate_collision_efficiency: Set to False to assume unit collision
            efficiency (Eᵢⱼ = 1) for every pair. Defaults to True.
        settling_model: "stokes" (default) or "drag" for positive-radius
            rigid spheres denser than air.

    Returns:
        Sedimentation kernel matrix [m³/s], shape (n, n).

    Raises:
        TypeError: If drag inputs lack an array of radii or a scalar or
            array of densities.
        ValueError: For an unknown settling model or invalid drag inputs.
        NotImplementedError: The default (True) requests a collision
            efficiency calculation that is not yet implemented.

    Examples:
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

    References:
        - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry
          and physics (3rd ed.). John Wiley & Sons. Chapter 13, Equation 13A.4.
    """
    _validate_settling_model(settling_model)
    settling_velocities: float | NDArray[np.float64]
    if settling_model == "drag":
        settling_velocities = _drag_speeds(
            particle_radius, particle_density, temperature, pressure
        )
    else:
        settling_velocities = get_particle_settling_velocity_via_system_state(
            particle_radius=particle_radius,
            particle_density=particle_density,
            temperature=temperature,
            pressure=pressure,
        )

    return get_sedimentation_kernel_sp2016(
        particle_radius=particle_radius,
        settling_velocities=np.asarray(settling_velocities, dtype=np.float64),
        calculate_collision_efficiency=calculate_collision_efficiency,
    )
