"""Turbulent shear kernel for coagulation (Saffman & Turner, 1956).

This module computes the collision kernel attributed to turbulent shear
in a fluid. Equation (1) of Saffman & Turner (1956) gives the collision
rate for small drops moving with the air. Particles gain relative
velocities due to turbulent velocity gradients, increasing collision likelihood.

Equation:
    - K(D₁, D₂) = √(π × eₖ / (120 × ν)) × (D₁ + D₂)³
      - eₖ : Turbulent kinetic energy dissipation rate [m²/s³],
      - ν : Kinematic viscosity [m²/s],
      - D₁, D₂ : particle diameters [m].

References:
    - Saffman, P. G., & Turner, J. S. (1956). On the collision of drops
      in turbulent clouds. Journal of Fluid Mechanics, 1(1), 16-30.
      https://doi.org/10.1017/S0022112056000020
"""

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import current_witness, seen_marks
from particula.gas.properties.kinematic_viscosity import (
    _unobserved_air as get_kinematic_viscosity_via_system_state,
)


def get_turbulent_shear_kernel_st1956(
    particle_radius: NDArray[np.float64],
    turbulent_dissipation: float,
    kinematic_viscosity: float,
) -> NDArray[np.float64]:
    """Calculate the turbulent shear kernel (Saffman & Turner, 1956, Eq. 1).

    This function implements the formula for collisions induced by turbulent
    shear. The turbulent dissipation rate and kinematic viscosity determine
    how rapidly eddies drive particle collisions.

    Equation:
    - K(D₁, D₂) = √(π × eₖ / (120 × ν)) × (D₁ + D₂)³
        - eₖ : Turbulent kinetic energy dissipation rate [m²/s³],
        - ν : Kinematic viscosity [m²/s],
        - D₁, D₂ : diameters of particles [m].

    Args:
        particle_radius: Array of particle radii [m].
        turbulent_dissipation: Turbulent energy dissipation rate [m²/s³].
        kinematic_viscosity: Kinematic viscosity [m²/s].

    Returns:
        Turbulent shear kernel matrix [m³/s], shape (n, n).

    Examples:
        ```py title="Example"
        import numpy as np

        r = np.array([1e-7, 2e-7])
        k_matrix = get_turbulent_shear_kernel_st1956(
            particle_radius=r,
            turbulent_dissipation=1e-3,
            kinematic_viscosity=1.5e-5
        )
        print(k_matrix)
        ```

    References:
        - Saffman, P. G., & Turner, J. S. (1956). On the collision of drops
          in turbulent clouds. Journal of Fluid Mechanics, 1(1), 16-30.
    """
    if seen_marks() is not None:
        from particula.execution._cpu_citations import run_shear_query

        return run_shear_query(
            _pair,
            _NATIVE_EVALUATE,
            particle_radius,
            turbulent_dissipation,
            kinematic_viscosity,
        )
    return _pair(particle_radius, turbulent_dissipation, kinematic_viscosity)


def _pair(particle_radius, turbulent_dissipation, kinematic_viscosity):
    """Evaluate the diameter form of the pair coefficient."""
    diameter_sum_matrix = (
        particle_radius[:, np.newaxis] + particle_radius[np.newaxis, :]
    ) * 2  # Convert from radius to diameter sum

    return (
        np.pi * turbulent_dissipation / (120 * kinematic_viscosity)
    ) ** 0.5 * diameter_sum_matrix**3


def get_turbulent_shear_kernel_st1956_via_system_state(
    particle_radius: NDArray[np.float64],
    turbulent_dissipation: float,
    temperature: float,
    fluid_density: float,
) -> NDArray[np.float64]:
    """Calculate the turbulent shear kernel using system state data.

    This version derives the kinematic viscosity from the temperature and
    fluid density, then uses get_turbulent_shear_kernel_st1956 for the
    Saffman & Turner (1956) formula:

    Equation:
        - K(D₁, D₂) = √(π × eₖ / (120 × ν)) × (D₁ + D₂)³
          - eₖ : Turbulent dissipation rate [m²/s³],
          - ν : Kinematic viscosity [m²/s],
          - D₁, D₂ : particle diameters [m].

    Args:
        particle_radius: Array of particle radii [m].
        turbulent_dissipation: Turbulent dissipation rate [m²/s³].
        temperature: Temperature [K].
        fluid_density: Fluid density [kg/m³].

    Returns:
        Turbulent shear kernel matrix [m³/s], shape (n, n).

    Examples:
        ```py title="Example"
        import numpy as np

        r = np.array([1e-7, 2e-7])
        kernel_matrix = get_turbulent_shear_kernel_st1956_via_system_state(
            particle_radius=r,
            turbulent_dissipation=1e-3,
            temperature=300,
            fluid_density=1.2
        )
        print(kernel_matrix)
        ```

    References:
        - Saffman, P. G., & Turner, J. S. (1956). On the collision of drops
          in turbulent clouds. Journal of Fluid Mechanics, 1(1), 16-30.
    """
    if seen_marks() is not None:
        from particula.execution._cpu_citations import run_shear_query

        return run_shear_query(
            _system,
            _NATIVE_SYSTEM_EVALUATE,
            particle_radius,
            turbulent_dissipation,
            temperature,
            fluid_density,
        )
    return _system(
        particle_radius, turbulent_dissipation, temperature, fluid_density
    )


def _system(particle_radius, turbulent_dissipation, temperature, fluid_density):
    """Pass the computed viscosity to the selected pair law."""
    air = get_kinematic_viscosity_via_system_state
    kinematic_viscosity = air(
        temperature=temperature, fluid_density=fluid_density
    )
    kernel = get_turbulent_shear_kernel_st1956
    result = kernel(
        particle_radius=particle_radius,
        turbulent_dissipation=turbulent_dissipation,
        kinematic_viscosity=kinematic_viscosity,
    )
    if witness := current_witness():
        witness.shear(air, kernel, kinematic_viscosity, result)
    return result


_NATIVE_PAIR = get_turbulent_shear_kernel_st1956
_NATIVE_SYSTEM = get_turbulent_shear_kernel_st1956_via_system_state
_NATIVE_EVALUATE = _pair
_NATIVE_SYSTEM_EVALUATE = _system
