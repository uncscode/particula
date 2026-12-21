"""Brownian pair kernels for spherical aerosol particles.

The flux matching follows Fuchs (1955), §49, pp. 263–265. Jacobson et al.
(1994), §3.3, Eqs. (17), (21)–(22), give the unequal-particle geometry
and unit-efficiency form (doi:10.1016/1352-2310(94)90280-1).
"""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula import gas, particles
from particula._citation_guard import current_witness, seen_marks
from particula.dynamics.coagulation._optimized_cpu import (
    brownian_kernel_optimized,
    validate_algorithm_mode,
)
from particula.util.constants import BOLTZMANN_CONSTANT


def get_brownian_kernel(
    particle_radius: Union[float, NDArray[np.float64]],
    diffusivity_particle: Union[float, NDArray[np.float64]],
    g_collection_term_particle: Union[float, NDArray[np.float64]],
    mean_thermal_speed_particle: Union[float, NDArray[np.float64]],
    alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0,
    *,
    algorithm_mode: str = "optimized",
) -> Union[float, NDArray[np.float64]]:
    """Calculate the Brownian coagulation kernel for aerosol particles.

    For contact distance R = rᵢ + rⱼ and D = Dᵢ + Dⱼ, the pair kernel
    satisfies 1/K = 1/[4πD(R + Δ)] + 1/[πR²αv]. The matching distance
    Δ = √(gᵢ² + gⱼ²) and relative speed v = √(vᵢ² + vⱼ²) combine
    the supplied single-particle values separately. Use positive radii,
    diffusivities, speeds and efficiencies.

    Args:
        particle_radius: The radius of the particles [m].
        diffusivity_particle: The diffusivity of the particles [m²/s].
        g_collection_term_particle: Single-particle overshoot g [m].
        mean_thermal_speed_particle: The mean thermal speed of the
            particles [m/s].
        alpha_collision_efficiency: The collision efficiency of the
            particles [dimensionless].
        algorithm_mode: "optimized" broadcasts or tiles compatible inputs
            and otherwise falls back to "reference", the full matrix law.

    Returns:
        Square matrix of Brownian coagulation kernel for aerosol particles
            [m³/s].

    References:
        - Fuchs (1955), §49, Eqs. (49.15)–(49.19), (49.23).
        - Jacobson et al. (1994), §3.3, Eq. (17) for unit efficiency.
    """
    if seen_marks() is not None and current_witness() is None:
        from particula.execution._cpu_citations import run_supplied_query

        return run_supplied_query(
            _pair_kernel,
            particle_radius,
            diffusivity_particle,
            g_collection_term_particle,
            mean_thermal_speed_particle,
            alpha_collision_efficiency,
            algorithm_mode=algorithm_mode,
        )
    return _pair_kernel(
        particle_radius,
        diffusivity_particle,
        g_collection_term_particle,
        mean_thermal_speed_particle,
        alpha_collision_efficiency,
        algorithm_mode=algorithm_mode,
    )


def _pair_kernel(
    particle_radius,
    diffusivity_particle,
    g_collection_term_particle,
    mean_thermal_speed_particle,
    alpha_collision_efficiency,
    *,
    algorithm_mode,
):
    """Select the implementation only after the complete matrix returns."""
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        backend = brownian_kernel_optimized
        optimized = backend(
            particle_radius=particle_radius,
            diffusivity_particle=diffusivity_particle,
            g_collection_term_particle=g_collection_term_particle,
            mean_thermal_speed_particle=mean_thermal_speed_particle,
            alpha_collision_efficiency=alpha_collision_efficiency,
        )
        witness = current_witness()
        if witness is not None:
            if backend is not _NATIVE_OPTIMIZED:
                # A custom backend may write into the fallback's inputs.
                witness.discard()
            elif optimized is not None:
                witness.implementation(
                    diffusivity_particle, optimized, "optimized"
                )
        if optimized is not None:
            return optimized
    # Reference implementation
    # Convert 1D arrays to 2D square matrices
    # Type narrowing: convert scalar to array if needed for len() compatibility
    diffusivity_arr: NDArray[np.float64] = np.atleast_1d(diffusivity_particle)
    radius_arr: NDArray[np.float64] = np.atleast_1d(particle_radius)
    g_collection_arr: NDArray[np.float64] = np.atleast_1d(
        g_collection_term_particle
    )
    mean_thermal_speed_arr: NDArray[np.float64] = np.atleast_1d(
        mean_thermal_speed_particle
    )

    diffusivity_matrix = np.tile(diffusivity_arr, (len(diffusivity_arr), 1))
    radius_matrix = np.tile(radius_arr, (len(radius_arr), 1))
    g_collection_term_matrix = (
        np.tile(g_collection_arr, (len(g_collection_arr), 1)) ** 2
    )
    mean_thermal_speed_matrix = (
        np.tile(mean_thermal_speed_arr, (len(mean_thermal_speed_arr), 1)) ** 2
    )

    # Sum of diffusivities and radii across particles
    sum_diffusivity = diffusivity_matrix + np.transpose(diffusivity_matrix)
    sum_radius = radius_matrix + np.transpose(radius_matrix)

    # Square root of sums for g-collection terms and mean thermal speeds
    g_term_sqrt = np.sqrt(
        g_collection_term_matrix + np.transpose(g_collection_term_matrix)
    )
    thermal_speed_sqrt = np.sqrt(
        mean_thermal_speed_matrix + np.transpose(mean_thermal_speed_matrix)
    )

    result = (4 * np.pi * sum_diffusivity * sum_radius) / (
        sum_radius / (sum_radius + g_term_sqrt)
        + 4
        * sum_diffusivity
        / (sum_radius * thermal_speed_sqrt * alpha_collision_efficiency)
    )
    witness = current_witness()
    if witness is not None:
        witness.implementation(diffusivity_particle, result, "reference")
    return result


def get_brownian_kernel_via_system_state(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    alpha_collision_efficiency: Union[float, NDArray[np.float64]] = 1.0,
    *,
    algorithm_mode: str = "optimized",
) -> Union[float, NDArray[np.float64]]:
    """Calculate the Brownian coagulation kernel using system state parameters.

    Compute particle diffusivity D = kT B from mechanical mobility B,
    mean thermal speed c and jump length ℓ = 8D/(πc). The single-particle
    overshoot g [m] enters the pair law in ``get_brownian_kernel``.

    Args:
        particle_radius: The radius of the particles [m].
        particle_mass: The mass of the particles [kg].
        temperature: The temperature of the air [K].
        pressure: The pressure of the air [Pa].
        alpha_collision_efficiency: The collision efficiency of the
            particles [dimensionless].
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        Square matrix of Brownian coagulation kernel for aerosol particles
            [m³/s].

    References:
        - Jacobson et al. (1994), §3.3, Eqs. (17), (20)–(22).
    """
    if seen_marks() is not None:
        from particula.execution._cpu_citations import run_transport_query

        return run_transport_query(
            _system_state_kernel,
            particle_radius,
            particle_mass,
            temperature,
            pressure,
            alpha_collision_efficiency,
            algorithm_mode=algorithm_mode,
        )
    return _system_state_kernel(
        particle_radius,
        particle_mass,
        temperature,
        pressure,
        alpha_collision_efficiency,
        algorithm_mode=algorithm_mode,
    )


def _system_state_kernel(
    particle_radius,
    particle_mass,
    temperature,
    pressure,
    alpha_collision_efficiency=1.0,
    *,
    algorithm_mode="optimized",
):
    """Evaluate the pair kernel from the selected transport coefficients."""
    mode = validate_algorithm_mode(algorithm_mode)
    transport = _get_brownian_transport
    (
        particle_diffusivity,
        g_collection_term_particle,
        mean_thermal_speed_particle,
    ) = transport(particle_radius, particle_mass, temperature, pressure)
    pair_kernel = get_brownian_kernel
    result = pair_kernel(
        particle_radius=particle_radius,
        diffusivity_particle=particle_diffusivity,
        g_collection_term_particle=g_collection_term_particle,
        mean_thermal_speed_particle=mean_thermal_speed_particle,
        alpha_collision_efficiency=alpha_collision_efficiency,
        algorithm_mode=mode,
    )
    witness = current_witness()
    if witness is not None:
        witness.pair(transport, pair_kernel, particle_diffusivity, result)
    return result


def _get_brownian_transport(
    particle_radius, particle_mass, temperature, pressure
):
    """Calculate the Fuchs transport coefficients independently for each member.

    Args:
        particle_radius: Wet sphere-equivalent radii (m).
        particle_mass: Wet masses (kg/member) in the same order.
        temperature: Parcel air temperature (K).
        pressure: Parcel air pressure (Pa).

    Returns:
        Brownian diffusivity (m²/s), collection length (m) and mean thermal
        speed (m/s), each with the input member shape.
    """
    # calculations to get particle diffusivity
    viscosity = gas.get_dynamic_viscosity
    dynamic_viscosity = viscosity(temperature)
    gas_path = gas.get_molecule_mean_free_path
    air_mean_free_path = gas_path(
        temperature=temperature,
        pressure=pressure,
        dynamic_viscosity=dynamic_viscosity,
    )
    quotient = particles.get_knudsen_number
    knudsen_number = quotient(
        air_mean_free_path,
        particle_radius,
    )
    slip = particles.get_cunningham_slip_correction
    slip_correction = slip(knudsen_number=knudsen_number)
    mobility = particles.get_aerodynamic_mobility
    aerodynamic_mobility = mobility(
        particle_radius, slip_correction, dynamic_viscosity
    )
    diffusion = _brownian_diffusivity
    particle_diffusivity = diffusion(temperature, aerodynamic_mobility)

    # get thermal speed
    speed = particles.get_mean_thermal_speed
    mean_thermal_speed_particle = speed(particle_mass, temperature)

    # get g collection term
    path = _mean_free_path_l
    mean_free_path_particle = path(
        diffusivity_particle=particle_diffusivity,
        mean_thermal_speed_particle=mean_thermal_speed_particle,
    )
    collection = _g_collection_term
    g_collection_term_particle = collection(
        mean_free_path_particle, particle_radius
    )
    witness = current_witness()
    if witness is not None:
        witness.transport(
            air_mean_free_path,
            particle_radius,
            knudsen_number,
            particle_diffusivity,
            (dynamic_viscosity, slip_correction),
            mean_thermal_speed_particle,
            (
                viscosity,
                gas_path,
                quotient,
                slip,
                mobility,
                diffusion,
                speed,
                path,
                collection,
            ),
        )
    return (
        particle_diffusivity,
        g_collection_term_particle,
        mean_thermal_speed_particle,
    )


def _mean_free_path_l(
    diffusivity_particle: Union[float, NDArray[np.float64]],
    mean_thermal_speed_particle: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the mean free path of particles for coagulation.

    The effective jump length ℓ = 8D/(πc) uses particle diffusivity D
    and mean thermal speed c. It differs from the gas molecular path.

    Args:
        diffusivity_particle: The diffusivity of the particles [m²/s].
        mean_thermal_speed_particle: The mean thermal speed of the
            particles [m/s].

    Returns:
        The mean free path of the particles [m].

    References:
        - Jacobson et al. (1994), §3.3, Eq. (22).
    """
    return 8 * diffusivity_particle / (np.pi * mean_thermal_speed_particle)


def _g_collection_term(
    mean_free_path_particle: Union[float, NDArray[np.float64]],
    particle_radius: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the `g` collection term for Brownian coagulation.

    For diameter d = 2r and particle jump length ℓ, the mean radial
    overshoot is g = [(d + ℓ)³ − (d² + ℓ²)^(3/2)]/(3dℓ) − d.
    Pairing equal overshoots gives √2 g at the matching sphere.

    Args:
        mean_free_path_particle: The mean free path of the particles [m].
        particle_radius: The radius of the particles [m].

    Returns:
        The single-particle collection length [m].

    References:
        - Fuchs (1955), §49, Eq. (49.13) and the following paragraph.
        - Jacobson et al. (1994), §3.3, Eq. (21).
    """
    return (
        (2 * particle_radius + mean_free_path_particle) ** 3
        - (4 * particle_radius**2 + mean_free_path_particle**2) ** (3 / 2)
    ) / (6 * particle_radius * mean_free_path_particle) - 2 * particle_radius


def _brownian_diffusivity(
    temperature: Union[float, NDArray[np.float64]],
    aerodynamic_mobility: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the diffusivity of particles due to Brownian motion.

    This function calculates the diffusivity of particles due to Brownian
    motion, which is essentially the scaled aerodynamic mobility of the
    particles. The equation used is:

    - D = k × T × B
        - D is the diffusivity of the particles [m²/s].
        - k is the Boltzmann constant [J/K].
        - T is the temperature of the air [K].
        - B is the mechanical mobility of the particles [s/kg].

    Args:
        temperature: The temperature of the air [K].
        aerodynamic_mobility: The mechanical mobility of the particles
            [s/kg].

    Returns:
        The diffusivity of the particles due to Brownian motion [m²/s].

    References:
        - Fuchs (1955), §49, p. 262, following Eq. (49.12).
    """
    return float(BOLTZMANN_CONSTANT) * temperature * aerodynamic_mobility


# Freeze the transport consumers at definition time. A replaced pair law or
# slip function can return finite arrays while discarding the quotient.
_NATIVE_TRANSPORT_HOOKS = (
    (globals(), "_pair_kernel", _pair_kernel),
    (globals(), "_system_state_kernel", _system_state_kernel),
    (globals(), "_get_brownian_transport", _get_brownian_transport),
    (globals(), "get_brownian_kernel", get_brownian_kernel),
    (globals(), "brownian_kernel_optimized", brownian_kernel_optimized),
    (globals(), "_brownian_diffusivity", _brownian_diffusivity),
    (globals(), "_mean_free_path_l", _mean_free_path_l),
    (globals(), "_g_collection_term", _g_collection_term),
    (vars(gas), "get_dynamic_viscosity", gas.get_dynamic_viscosity),
    (vars(gas), "get_molecule_mean_free_path", gas.get_molecule_mean_free_path),
    (vars(particles), "get_knudsen_number", particles.get_knudsen_number),
    (
        vars(particles),
        "get_cunningham_slip_correction",
        particles.get_cunningham_slip_correction,
    ),
    (
        vars(particles),
        "get_aerodynamic_mobility",
        particles.get_aerodynamic_mobility,
    ),
    (
        vars(particles),
        "get_mean_thermal_speed",
        particles.get_mean_thermal_speed,
    ),
)

_NATIVE_TRANSPORT = _get_brownian_transport
_NATIVE_PAIR = get_brownian_kernel
_NATIVE_PAIR_KERNEL = _pair_kernel

_NATIVE_OPTIMIZED = brownian_kernel_optimized
_NATIVE_TRANSPORT_FUNCTIONS = (
    gas.get_dynamic_viscosity,
    gas.get_molecule_mean_free_path,
    particles.get_knudsen_number,
    particles.get_cunningham_slip_correction,
    particles.get_aerodynamic_mobility,
    _brownian_diffusivity,
    particles.get_mean_thermal_speed,
    _mean_free_path_l,
    _g_collection_term,
)
