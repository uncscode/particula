"""Wall loss coefficient calculations for particles in chambers.

This module provides functions to calculate the wall loss coefficients
for particles in spherical, rectangular, or upright cylindrical chambers. These
coefficients are crucial in understanding particle lifetimes, as they
define the rates at which particles deposit onto chamber walls under
various conditions (e.g., eddy diffusivity, settling velocity, diffusion
coefficient).

References:
    - Crump, J. G., & Seinfeld, J. H. (1981). TURBULENT DEPOSITION AND
      GRAVITATIONAL SEDIMENTATION OF AN AEROSOL IN A VESSEL OF ARBITRARY
      SHAPE. In J Aerosol Sct (Vol. 12, Issue 5).
      https://doi.org/10.1016/0021-8502(81)90036-7
    - Crump, J. G., Flagan, R. C., & Seinfeld, J. H. (1982). Particle wall
      loss rates in vessels. Aerosol Science and Technology, 2(3), 303-309.
      https://doi.org/10.1080/02786828308958636
    - McMurry, P. H., & Rader, D. J. (1985). Aerosol Wall Losses in
      Electrically Charged Chambers. Aerosol Science and Technology, 4(3),
      249-268. https://doi.org/10.1080/02786828508959054
"""

from typing import Tuple, Union

import numpy as np
from numpy.typing import NDArray

from particula.particles import (
    get_debye_function,
    get_diffusion_coefficient_via_system_state,
    get_particle_settling_velocity_via_system_state,
)


def get_spherical_wall_loss_coefficient(
    wall_eddy_diffusivity: Union[float, NDArray[np.float64]],
    diffusion_coefficient: Union[float, NDArray[np.float64]],
    settling_velocity: Union[float, NDArray[np.float64]],
    chamber_radius: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the particle wall loss coefficient in a spherical chamber.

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

    Args:
        wall_eddy_diffusivity: The wall eddy diffusivity coefficient in s⁻¹.
        diffusion_coefficient: The diffusion coefficient of the particle
            in m²/s.
        settling_velocity: The particle settling velocity in m/s.
        chamber_radius: The spherical chamber radius in m.

    Returns:
        The wall loss coefficient k, in inverse seconds
            (float or NDArray[np.float64]).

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
    print(k_value)
    # Example output: 0.0012
    ```

    References:
    - Crump, J. G., Flagan, R. C., & Seinfeld, J. H. (1982). Particle wall
      loss rates in vessels. Aerosol Science and Technology, 2(3), 303-309.
      https://doi.org/10.1080/02786828308958636
    """
    transport_speed, settling_speed = np.broadcast_arrays(
        np.sqrt(wall_eddy_diffusivity * diffusion_coefficient),
        settling_velocity,
    )
    # The Debye function tends to 1 at zero settling. With zero diffusive
    # transport the entire Debye term vanishes, leaving the projected area.
    debye_factor = np.ones_like(transport_speed)
    coupled = (transport_speed != 0) & (settling_speed != 0)
    if np.any(coupled):
        debye_factor[coupled] = get_debye_function(
            variable=np.pi
            * settling_speed[coupled]
            / (2 * transport_speed[coupled])
        )
    return 6 * transport_speed * debye_factor / (
        np.pi * chamber_radius
    ) + settling_speed / (4 * chamber_radius / 3)


def get_rectangle_wall_loss_coefficient(
    wall_eddy_diffusivity: Union[float, NDArray[np.float64]],
    diffusion_coefficient: Union[float, NDArray[np.float64]],
    settling_velocity: Union[float, NDArray[np.float64]],
    chamber_dimensions: Tuple[float, float, float],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the particle wall loss coefficient in a rectangular chamber.

    This function computes the wall loss coefficient (β₀) for a rectangular
    chamber of length (L), width (W), and height (H). The side walls collect
    diffusing particles. At the floor and ceiling, settling alters the
    diffusion flux. In the zero-settling limit
    each face has the same deposition speed, 2√(DₑD)/π.

    Args:
        wall_eddy_diffusivity: Wall eddy diffusivity in s⁻¹.
        diffusion_coefficient: Particle diffusion coefficient in m²/s.
        settling_velocity: Particle settling velocity in m/s.
        chamber_dimensions: A tuple (length, width, height) in m.

    Returns:
        The wall loss coefficient β₀ (float or NDArray[np.float64]), in s⁻¹.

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
    print(beta_0)
    # Example output: 0.0009
    ```

    References:
    - Crump, J. G., & Seinfeld, J. H. (1981). TURBULENT DEPOSITION AND
      GRAVITATIONAL SEDIMENTATION OF AN AEROSOL IN A VESSEL OF ARBITRARY
      SHAPE. J Aerosol Sci, 12(5).
      https://doi.org/10.1016/0021-8502(81)90036-7
    """
    length, width, height = chamber_dimensions
    transport_speed, settling_speed = np.broadcast_arrays(
        np.sqrt(wall_eddy_diffusivity * diffusion_coefficient),
        np.abs(settling_velocity),
    )
    vertical_diffusion_speed = 4 * transport_speed / np.pi
    argument = np.divide(
        settling_speed,
        vertical_diffusion_speed,
        out=np.full_like(transport_speed, np.inf),
        where=transport_speed != 0,
    )
    # With no settling, both horizontal faces collect diffusion. With no
    # diffusive transport, tanh(inf) gives the floor-only settling flux.
    vertical_speed = np.divide(
        settling_speed,
        np.tanh(argument),
        out=np.array(vertical_diffusion_speed, copy=True),
        where=argument != 0,
    )
    return (
        vertical_diffusion_speed * (1 / length + 1 / width)
        + vertical_speed / height
    )


# pylint: disable=too-many-positional-arguments, too-many-arguments
def get_spherical_wall_loss_coefficient_via_system_state(
    wall_eddy_diffusivity: float,
    particle_radius: Union[float, NDArray[np.float64]],
    particle_density: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    chamber_radius: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate spherical wall loss coefficient via system state.

    Uses the system's physical conditions (particle radius, density,
    temperature, pressure) to compute the needed diffusion and settling velocity
    before calculating the spherical wall loss coefficient:

    - k = f(
        wall_eddy_diffusivity,
        diffusion_coefficient_via_system_state,
        settling_velocity_via_system_state,
        chamber_radius
    )

    Args:
        wall_eddy_diffusivity: Wall eddy diffusivity in s⁻¹.
        particle_radius: Particle radius in m.
        particle_density: Particle density in kg/m³.
        temperature: System temperature in K.
        pressure: System pressure in Pa.
        chamber_radius: Chamber radius in m.

    Returns:
        The computed wall loss coefficient k (float or NDArray[np.float64])
            in s⁻¹.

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
    print(k_value)
    # Example output: 0.0018
    ```

    References:
    - Crump, J. G., Flagan, R. C., & Seinfeld, J. H. (1982). Particle wall
      loss rates in vessels. Aerosol Science and Technology, 2(3), 303-309.
      https://doi.org/10.1080/02786828308958636
    """
    # Step 1: Get particle diffusion coefficient
    diffusion_coefficient = get_diffusion_coefficient_via_system_state(
        particle_radius=particle_radius,
        temperature=temperature,
        pressure=pressure,
    )

    # Step 2: Get particle settling velocity
    settling_velocity = get_particle_settling_velocity_via_system_state(
        particle_radius=particle_radius,
        particle_density=particle_density,
        temperature=temperature,
        pressure=pressure,
    )

    # Step 3: Calculate the wall loss coefficient for the spherical chamber
    return get_spherical_wall_loss_coefficient(
        wall_eddy_diffusivity=wall_eddy_diffusivity,
        diffusion_coefficient=diffusion_coefficient,
        settling_velocity=settling_velocity,
        chamber_radius=chamber_radius,
    )


# pylint: disable=too-many-positional-arguments, too-many-arguments
def get_rectangle_wall_loss_coefficient_via_system_state(
    wall_eddy_diffusivity: float,
    particle_radius: Union[float, NDArray[np.float64]],
    particle_density: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    chamber_dimensions: Tuple[float, float, float],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the wall loss coefficient for a rectangular chamber based on
    the system state.

    This function computes the wall loss coefficient for a rectangular chamber
    using the system's physical state, including the wall eddy diffusivity,
    particle properties (radius, density), and environmental conditions
    (temperature, pressure). The chamber dimensions (length, width, height)
    are also considered.

    Args:
        wall_eddy_diffusivity: The rate of wall eddy diffusivity in inverse
            seconds (s⁻¹).
        particle_radius: The radius of the particle in meters (m).
        particle_density: The density of the particle in kilograms per cubic
            meter (kg/m³).
        temperature: The temperature of the system in Kelvin (K).
        pressure: The pressure of the system in Pascals (Pa).
        chamber_dimensions: A tuple containing the length, width, and height
            of the rectangular chamber in meters (m).

    Returns:
        The calculated wall loss coefficient for the rectangular chamber.

    References:
        - Crump, J. G., & Seinfeld, J. H. (1981). TURBULENT DEPOSITION AND
            GRAVITATIONAL SEDIMENTATION OF AN AEROSOL IN A VESSEL OF ARBITRARY
            SHAPE. In J Aerosol Sct (Vol. 12, Issue 5).
            https://doi.org/10.1016/0021-8502(81)90036-7
    """
    # Step 1: Get particle settling velocity
    settling_velocity = get_particle_settling_velocity_via_system_state(
        particle_radius=particle_radius,
        particle_density=particle_density,
        temperature=temperature,
        pressure=pressure,
    )

    # Step 2: Get particle diffusion coefficient
    diffusion_coefficient = get_diffusion_coefficient_via_system_state(
        particle_radius=particle_radius,
        temperature=temperature,
        pressure=pressure,
    )

    # Step 3: Calculate and return the wall loss coefficient for the chamber
    return get_rectangle_wall_loss_coefficient(
        wall_eddy_diffusivity=wall_eddy_diffusivity,
        diffusion_coefficient=diffusion_coefficient,
        settling_velocity=settling_velocity,
        chamber_dimensions=chamber_dimensions,
    )


def get_cylindrical_wall_loss_coefficient(
    wall_eddy_diffusivity: float,
    diffusion_coefficient: Union[float, NDArray[np.float64]],
    settling_velocity: Union[float, NDArray[np.float64]],
    chamber_radius: float,
    chamber_height: float,
) -> Union[float, NDArray[np.float64]]:
    """Calculate neutral wall loss in a closed, upright circular cylinder.

    Equation 31 of Crump and Seinfeld (1981) yields a side-wall term
    proportional to the perimeter-to-area ratio (2/R) and a combined
    floor and ceiling term proportional to 1/H. The model assumes a
    well-mixed bulk and thin wall boundary layers.
    https://doi.org/10.1016/0021-8502(81)90036-7

    Args:
        wall_eddy_diffusivity: Coefficient of near-wall eddy diffusion [s^-1].
        diffusion_coefficient: Brownian diffusion coefficient [m^2/s].
        settling_velocity: Terminal settling speed [m/s].
        chamber_radius: Internal cylinder radius [m].
        chamber_height: Internal cylinder height [m].

    Returns:
        First-order loss coefficient [s^-1], broadcast over transport inputs.
    """
    speed = 4 * np.sqrt(wall_eddy_diffusivity * diffusion_coefficient) / np.pi
    speed, settling = np.broadcast_arrays(speed, np.abs(settling_velocity))
    argument = np.divide(
        settling, speed, out=np.full_like(speed, np.inf), where=speed > 0
    )
    caps = np.divide(
        settling, np.tanh(argument), out=speed.copy(), where=argument > 0
    )
    return speed / chamber_radius + caps / chamber_height
