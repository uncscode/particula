"""Particle inertia time calculation."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.particles._property_citations import property_query
from particula.util.validate_inputs import validate_inputs


@property_query("particle.transport.inertia")
@validate_inputs(
    {
        "particle_radius": "nonnegative",
        "particle_density": "positive",
        "fluid_density": "positive",
        "kinematic_viscosity": "positive",
    }
)
def get_particle_inertia_time(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_density: Union[float, NDArray[np.float64]],
    fluid_density: Union[float, NDArray[np.float64]],
    kinematic_viscosity: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Compute the no-slip Stokes response time of a sphere.

    At low particle Reynolds number, the time scale for a sphere to
    respond to changes in fluid velocity follows from Stokes drag.

    - τ_p = (2 / 9) × (ρ_p / ρ_f) × (r² / ν)
        - τ_p is the particle inertia time in seconds (s).
        - ρ_p is the particle density (kg/m³).
        - ρ_f is the surrounding fluid density (kg/m³).
        - r is the particle radius (m).
        - ν is the kinematic viscosity of the fluid (m²/s).

    To account for gas slip, multiply τ_p by the Cunningham factor C_c
    from `get_cunningham_slip_correction`. Slip becomes more important
    as the particle radius decreases relative to the gas mean free path.
    The corrected time τ_p × C_c equals the particle mass times
    `get_aerodynamic_mobility(r, C_c, μ)` for dynamic viscosity μ = ρ_f × ν.

    Pass τ_p unchanged to `get_particle_settling_velocity_via_inertia`.
    It applies the slip correction itself.

    Args:
        particle_radius: Particle radius in meters (m).
        particle_density: Density of the particle in kg/m³.
        fluid_density: Density of the fluid in kg/m³.
        kinematic_viscosity: Kinematic viscosity of the fluid in m²/s.

    Returns:
        No-slip response time in seconds, with NumPy broadcasting.

    Examples:
        ```py title="Example"
        import particula as par
        par.particles.get_particle_inertia_time(
            particle_radius=1e-6,
            particle_density=1000.0,
            fluid_density=1.225,
            kinematic_viscosity=1.5e-5
        )
        # Approximately 1.21e-5 s before slip correction.
        ```

    References:
        - Ayala, O., Rosa, B., & Wang, L. P. (2008). "Effects of turbulence on
          the geometric collision rate of sedimenting droplets. Part 2. Theory
          and parameterization." New Journal of Physics, 10.
          https://doi.org/10.1088/1367-2630/10/7/075016
    """
    return (
        (2 / 9)
        * (particle_density / fluid_density)
        * (particle_radius**2 / (kinematic_viscosity))
    )
