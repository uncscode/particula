"""Charged dimensional kernel for coagulation calculated from system state."""

# pylint: disable=duplicate-code

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import current_witness, seen_marks
from particula.dynamics.coagulation._optimized_cpu import (
    MODEL_CHAHL_2019,
    MODEL_DYACHKOV_2007,
    MODEL_GATTI_2008,
    MODEL_GOPALAKRISHNAN_2012,
    MODEL_HARD_SPHERE,
    charged_kernel_matrix_optimized,
    validate_algorithm_mode,
)
from particula.dynamics.coagulation.charged_dimensionless_kernel import (
    get_coulomb_kernel_chahl2019,
    get_coulomb_kernel_dyachkov2007,
    get_coulomb_kernel_gatti2008,
    get_coulomb_kernel_gopalakrishnan2012,
    get_dimensional_kernel,
    get_hard_sphere_kernel,
)
from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.gas.properties.mean_free_path import _unobserved_path
from particula.particles import (
    get_cunningham_slip_correction,
    get_knudsen_number,
)
from particula.particles.properties.coulomb_enhancement import (
    _unobserved_potential,
)
from particula.particles.properties.diffusive_knudsen_module import (
    _unobserved_diffusive_knudsen,
)
from particula.particles.properties.friction_factor_module import (
    _unobserved_friction,
)
from particula.util import get_reduced_self_broadcast


def _system_state_properties(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Get the system state properties for charged particles.

    Args:
        particle_radius: The radius of the particles [m].
        particle_mass: The mass of the particles [kg].
        particle_charge: Signed elementary charge counts.
        temperature: The temperature of the system [K].
        pressure: The pressure of the system [Pa].

    Returns:
        coulomb_potential_ratio: The Coulomb potential ratio
            [dimensionless].
        diffusive_knudsen: The diffusive knudsen number [dimensionless].
        sum_of_radii: The sum of the radii of the particles [m].
        reduced_mass: The reduced mass of the particles [kg].
        reduced_friction_factor: The reduced friction factor of the
            particles [kg/s].

    Examples: (This is an internal helper and typically not called directly.)
    """
    # get properties
    dynamic_viscosity = _unobserved_viscosity(temperature=temperature)

    # get knudsen number
    knudsen_number = get_knudsen_number(
        mean_free_path=_unobserved_path(
            temperature=temperature,
            dynamic_viscosity=dynamic_viscosity,
            pressure=pressure,
        ),
        particle_radius=particle_radius,
    )

    # get friction factor
    friction_factor = _unobserved_friction(
        particle_radius=particle_radius,
        dynamic_viscosity=_unobserved_viscosity(temperature=temperature),
        slip_correction=get_cunningham_slip_correction(
            knudsen_number=knudsen_number
        ),
    )

    # get coulomb potential ratio
    coulomb_potential_ratio = _unobserved_potential(
        particle_radius=particle_radius,
        charge=particle_charge,  # type: ignore
        temperature=temperature,
    )

    # get diffusive knudsen number
    diffusive_knudsen = _unobserved_diffusive_knudsen(
        particle_radius=particle_radius,
        particle_mass=particle_mass,
        friction_factor=friction_factor,
        coulomb_potential_ratio=coulomb_potential_ratio,
        temperature=temperature,
    )

    # Ensure all values are arrays for indexing and broadcasting operations
    # This converts scalars to 1-element arrays, and leaves arrays unchanged
    radius_array = np.atleast_1d(particle_radius)
    mass_array = np.atleast_1d(particle_mass)
    friction_array = np.atleast_1d(friction_factor)
    coulomb_array = np.atleast_1d(coulomb_potential_ratio)
    diffusive_kn_array = np.atleast_1d(diffusive_knudsen)

    sum_of_radii = radius_array[:, np.newaxis] + radius_array[np.newaxis, :]
    reduced_mass = get_reduced_self_broadcast(mass_array)
    reduced_friction_factor = get_reduced_self_broadcast(friction_array)

    return (
        coulomb_array,
        diffusive_kn_array,
        sum_of_radii,
        reduced_mass,
        reduced_friction_factor,
    )


def get_hard_sphere_kernel_via_system_state(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    *,
    algorithm_mode: str = "optimized",
) -> NDArray[np.float64]:
    """The hard sphere dimensioned coagulation kernel via system state.

    For the hard sphere kernel, the dimensionless kernel is computed
    internally based on the diffusive Knudsen number, then converted
    to the dimensioned form using the system state properties
    (particle radius, mass, charge, temperature, pressure).
    coulomb potential ratio, sum of radii, reduced mass...etc are all
    calculated from the system state properties (temperature, pressure, etc.).
    These are used to calculate the dimensionless kernel, which is then
    converted to the dimensioned kernel.

    Args:
        particle_radius: The radius of the particles [m].
        particle_mass: The mass of the particles [kg].
        particle_charge: The charge of the particles [C].
        temperature: The temperature of the system [K].
        pressure: The pressure of the system [Pa].
        algorithm_mode: Implementation mode: ``"optimized"`` (default, tiled
            symmetric transport-reusing evaluation with automatic fallback to
            reference) or ``"reference"`` (original textbook path).

    Returns:
        The dimensioned coagulation kernel, as a square matrix, of all
            particle-particle interactions [m^3/s].

    Examples:
        ``` py title="Example Usage"
        kernel_matrix = get_hard_sphere_kernel_via_system_state(
            p_radius, p_mass, p_charge, 298.15, 101325
        )
        # kernel_matrix is an N×N array of rates
        ```

    References:
    - Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
      collisions in aerosols and dusty plasmas. Physical Review E, 85, 026410,
      equation (5) for the hard-sphere fit and its four coefficients.
      https://doi.org/10.1103/PhysRevE.85.026410
    """
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        optimized = charged_kernel_matrix_optimized(
            MODEL_HARD_SPHERE,
            particle_radius,
            particle_mass,
            particle_charge,
            temperature,
            pressure,
        )
        if optimized is not None:
            return optimized
    # Reference textbook implementation
    (
        coulomb_potential_ratio,
        diffusive_knudsen,
        sum_of_radii,
        reduced_mass,
        reduced_friction_factor,
    ) = _system_state_properties(
        particle_radius=particle_radius,
        particle_mass=particle_mass,
        particle_charge=particle_charge,
        temperature=temperature,
        pressure=pressure,
    )

    # get dimensionless kernel
    dimensionless_kernel_raw = get_hard_sphere_kernel(
        diffusive_knudsen=diffusive_knudsen,
    )

    # get dimensioned kernel

    # Ensure dimensionless_kernel is an array
    dimensionless_kernel = np.atleast_1d(dimensionless_kernel_raw)

    return get_dimensional_kernel(
        dimensionless_kernel=dimensionless_kernel,
        coulomb_potential_ratio=coulomb_potential_ratio,
        sum_of_radii=sum_of_radii,
        reduced_mass=reduced_mass,
        reduced_friction_factor=reduced_friction_factor,
    )


def get_coulomb_kernel_dyachkov2007_via_system_state(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    *,
    algorithm_mode: str = "optimized",
) -> NDArray[np.float64]:
    """The dimensioned coagulation kernel via Dyachkov (2007).

    Args:
        particle_radius: The radius of the particles [m].
        particle_mass: The mass of the particles [kg].
        particle_charge: The charge of the particles [C].
        temperature: The temperature of the system [K].
        pressure: The pressure of the system [Pa].
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        The dimensioned coagulation kernel, as a square matrix,
            [m^3/s].

    Examples:
        ``` py title="Example Usage"
        import particula as par
        kernel_dyachkov = (
            par.dynamics.get_coulomb_kernel_dyachkov2007_via_system_state(
                p_radius, p_mass, p_charge, 298.15, 101325
            )
        )
        print(kernel_dyachkov.shape)
        ```

    References:
    - D'yachkov, L. G., Khrapak, A. G., Khrapak, S. A., & Morfill, G. E.
      (2007). Model of grain charging in collisional plasmas accounting for
      collisionless layer. Physics of Plasmas, 14, 042102.
      https://doi.org/10.1063/1.2713719
    """
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        optimized = charged_kernel_matrix_optimized(
            MODEL_DYACHKOV_2007,
            particle_radius,
            particle_mass,
            particle_charge,
            temperature,
            pressure,
        )
        if optimized is not None:
            return optimized
    (
        coulomb_potential_ratio,
        diffusive_knudsen,
        sum_of_radii,
        reduced_mass,
        reduced_friction_factor,
    ) = _system_state_properties(
        particle_radius=particle_radius,
        particle_mass=particle_mass,
        particle_charge=particle_charge,
        temperature=temperature,
        pressure=pressure,
    )
    dimensionless_kernel_raw = get_coulomb_kernel_dyachkov2007(
        diffusive_knudsen=diffusive_knudsen,
        coulomb_potential_ratio=coulomb_potential_ratio,
    )

    # Ensure dimensionless_kernel is an array
    dimensionless_kernel = np.atleast_1d(dimensionless_kernel_raw)

    return get_dimensional_kernel(
        dimensionless_kernel=dimensionless_kernel,
        coulomb_potential_ratio=coulomb_potential_ratio,
        sum_of_radii=sum_of_radii,
        reduced_mass=reduced_mass,
        reduced_friction_factor=reduced_friction_factor,
    )


def get_coulomb_kernel_gatti2008_via_system_state(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    *,
    algorithm_mode: str = "optimized",
) -> NDArray[np.float64]:
    """The dimensioned coagulation kernel via system state using Gatti (2008).

    Args:
        particle_radius: The radius of the particles [m].
        particle_mass: The mass of the particles [kg].
        particle_charge: The charge of the particles [C].
        temperature: The temperature of the system [K].
        pressure: The pressure of the system [Pa].
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        The dimensioned coagulation kernel, as a square matrix,
            [m^3/s].

    Examples:
        ``` py title="Example Usage"
        import particula as par
        kernel_gatti = (
            par.dynamics.get_coulomb_kernel_gatti2008_via_system_state(
                p_radius, p_mass, p_charge, 298.15, 101325
            )
        )
        print(kernel_gatti)
        ```

    References:
    - Gatti, M., & Kortshagen, U. (2008). Analytical model of particle
      charging in plasmas over a wide range of collisionality. Physical Review
      E - Statistical, Nonlinear, and Soft Matter Physics, 78(4).
      https://doi.org/10.1103/PhysRevE.78.046402
    """
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        optimized = charged_kernel_matrix_optimized(
            MODEL_GATTI_2008,
            particle_radius,
            particle_mass,
            particle_charge,
            temperature,
            pressure,
        )
        if optimized is not None:
            return optimized
    (
        coulomb_potential_ratio,
        diffusive_knudsen,
        sum_of_radii,
        reduced_mass,
        reduced_friction_factor,
    ) = _system_state_properties(
        particle_radius=particle_radius,
        particle_mass=particle_mass,
        particle_charge=particle_charge,
        temperature=temperature,
        pressure=pressure,
    )
    dimensionless_kernel_raw = get_coulomb_kernel_gatti2008(
        diffusive_knudsen=diffusive_knudsen,
        coulomb_potential_ratio=coulomb_potential_ratio,
    )

    # Ensure dimensionless_kernel is an array
    dimensionless_kernel = np.atleast_1d(dimensionless_kernel_raw)

    return get_dimensional_kernel(
        dimensionless_kernel=dimensionless_kernel,
        coulomb_potential_ratio=coulomb_potential_ratio,
        sum_of_radii=sum_of_radii,
        reduced_mass=reduced_mass,
        reduced_friction_factor=reduced_friction_factor,
    )


def get_coulomb_kernel_gopalakrishnan2012_via_system_state(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    *,
    algorithm_mode: str = "optimized",
) -> NDArray[np.float64]:
    """Gopalakrishnan (2012) dimensioned coagulation kernel via system state.

    Args:
        particle_radius: The radius of the particles [m].
        particle_mass: The mass of the particles [kg].
        particle_charge: The charge of the particles [elementary charges].
        temperature: The temperature of the system [K].
        pressure: The pressure of the system [Pa].
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        The dimensioned coagulation kernel, as a square matrix,
            [m^3/s].

    Examples:
        ``` py title="Example Usage"
        import particula as par
        kernel_gopal = (
            par.dynamics.get_coulomb_kernel_gopalakrishnan2012_via_system_state(
                p_radius, p_mass, p_charge, 298.15, 101325
            )
        )
        # kernel_gopal is an N×N matrix [m^3/s]
        ```

    References:
    - Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced collisions
      in aerosols and dusty plasmas. Physical Review E - Statistical, Nonlinear
      and Soft Matter Physics, 85(2).
      https://doi.org/10.1103/PhysRevE.85.026410
    """
    if seen_marks() is not None:
        from particula.execution._cpu_citations import run_charged_system

        return run_charged_system(
            _gopal_system,
            particle_radius,
            particle_mass,
            particle_charge,
            temperature,
            pressure,
            algorithm_mode,
        )
    return _gopal_system(
        particle_radius,
        particle_mass,
        particle_charge,
        temperature,
        pressure,
        algorithm_mode,
    )


def _gopal_system(
    particle_radius,
    particle_mass,
    particle_charge,
    temperature,
    pressure,
    algorithm_mode,
):
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        optimized = charged_kernel_matrix_optimized(
            MODEL_GOPALAKRISHNAN_2012,
            particle_radius,
            particle_mass,
            particle_charge,
            temperature,
            pressure,
        )
        if optimized is not None:
            if witness := current_witness():
                witness.charged_result(optimized, "optimized")
            return optimized
    (
        coulomb_potential_ratio,
        diffusive_knudsen,
        sum_of_radii,
        reduced_mass,
        reduced_friction_factor,
    ) = _system_state_properties(
        particle_radius=particle_radius,
        particle_mass=particle_mass,
        particle_charge=particle_charge,
        temperature=temperature,
        pressure=pressure,
    )
    dimensionless_kernel_raw = get_coulomb_kernel_gopalakrishnan2012(
        diffusive_knudsen=diffusive_knudsen,
        coulomb_potential_ratio=coulomb_potential_ratio,
    )

    # Ensure dimensionless_kernel is an array
    dimensionless_kernel = np.atleast_1d(dimensionless_kernel_raw)

    result = get_dimensional_kernel(
        dimensionless_kernel=dimensionless_kernel,
        coulomb_potential_ratio=coulomb_potential_ratio,
        sum_of_radii=sum_of_radii,
        reduced_mass=reduced_mass,
        reduced_friction_factor=reduced_friction_factor,
    )
    if witness := current_witness():
        witness.charged_result(result, "reference")
    return result


def get_coulomb_kernel_chahl2019_via_system_state(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    particle_charge: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    *,
    algorithm_mode: str = "optimized",
) -> NDArray[np.float64]:
    """Chahl (2019) dimensioned coagulation kernel via system state.

    Args:
        particle_radius: The radius of the particles [m].
        particle_mass: The mass of the particles [kg].
        particle_charge: The charge of the particles [C].
        temperature: The temperature of the system [K].
        pressure: The pressure of the system [Pa].
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        The dimensioned coagulation kernel, as a square matrix,
            [m^3/s].

    Examples:
        ``` py title="Example Usage"
        import particula as par
        kernel_chahl = ()
            par.dynamics.get_coulomb_kernel_chahl2019_via_system_state(
            p_radius, p_mass, p_charge, 298.15, 101325
            )
        )
        print(kernel_chahl)
        ```

    References:
    - Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
        molecular regime Coulombic collisions in aerosols and dusty plasmas.
        Aerosol Science and Technology, 53(8), 933-957.
        https://doi.org/10.1080/02786826.2019.1614522
    """
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        optimized = charged_kernel_matrix_optimized(
            MODEL_CHAHL_2019,
            particle_radius,
            particle_mass,
            particle_charge,
            temperature,
            pressure,
        )
        if optimized is not None:
            return optimized
    (
        coulomb_potential_ratio,
        diffusive_knudsen,
        sum_of_radii,
        reduced_mass,
        reduced_friction_factor,
    ) = _system_state_properties(
        particle_radius=particle_radius,
        particle_mass=particle_mass,
        particle_charge=particle_charge,
        temperature=temperature,
        pressure=pressure,
    )
    dimensionless_kernel_raw = get_coulomb_kernel_chahl2019(
        diffusive_knudsen=diffusive_knudsen,
        coulomb_potential_ratio=coulomb_potential_ratio,
    )

    # Ensure dimensionless_kernel is an array
    dimensionless_kernel = np.atleast_1d(dimensionless_kernel_raw)

    return get_dimensional_kernel(
        dimensionless_kernel=dimensionless_kernel,
        coulomb_potential_ratio=coulomb_potential_ratio,
        sum_of_radii=sum_of_radii,
        reduced_mass=reduced_mass,
        reduced_friction_factor=reduced_friction_factor,
    )
