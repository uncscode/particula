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

from collections.abc import Callable
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import unqualified
from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.gas.properties.mean_free_path import _unobserved_path
from particula.particles.properties.knudsen_number_module import (
    get_knudsen_number,
)
from particula.particles.properties.settling_velocity import (
    ShapeFactor,
    _shape_factor,
    get_particle_settling_velocity_via_system_state,
    get_particle_settling_velocity_with_drag,
)
from particula.particles.properties.slip_correction_module import (
    get_cunningham_slip_correction,
)
from particula.util.constants import GAS_CONSTANT, MOLECULAR_WEIGHT_AIR
from particula.util.validate_inputs import validate_inputs

CollisionEfficiency = float | Callable[[float, float], float]

_MISSING_EFFICIENCY = (
    "No built-in collision efficiency. Supply collision_efficiency or set "
    "calculate_collision_efficiency=False for geometric collisions."
)


def calculate_collision_efficiency_function(
    radius1: float, radius2: float
) -> float:
    """Retain the legacy placeholder for radii in metres.

    Raises:
        NotImplementedError: Always. Pass a user function to the kernel.
    """
    raise NotImplementedError(_MISSING_EFFICIENCY)


def _efficiency_value(value: object) -> float:
    """Validate the effective-to-geometric cross-section ratio."""
    message = "collision_efficiency must give a finite nonnegative real scalar"
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Real
    ):
        raise ValueError(message)
    # Check the original sign before a tiny negative can round to -0.0.
    if value < 0:
        raise ValueError(message)
    try:
        factor = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not np.isfinite(factor) or factor < 0:
        raise ValueError(message)
    return factor


def _normalize_efficiency(
    efficiency: CollisionEfficiency | None,
) -> CollisionEfficiency | None:
    """Keep user functions intact and store constants as Python floats."""
    if efficiency is None or callable(efficiency):
        return efficiency
    return _efficiency_value(efficiency)


def _pair_vector(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """Validate a vector before pair broadcasting or scalar callback use."""
    if (
        not isinstance(values, np.ndarray)
        or np.ma.is_masked(values)
        or values.ndim != 1
        or values.dtype.kind not in "iuf"
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(f"{name} must be an unmasked finite real 1D array")
    with np.errstate(over="ignore"):
        vector = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be finite in float64")
    return vector


def get_sedimentation_kernel_sp2016(
    particle_radius: NDArray[np.float64],
    settling_velocities: NDArray[np.float64],
    calculate_collision_efficiency: bool = True,
    *,
    collision_efficiency: CollisionEfficiency | None = None,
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
        particle_radius: Nonnegative, finite 1D array of radii [m].
        settling_velocities: Matching finite 1D array of velocities [m/s].
        calculate_collision_efficiency: True (default) requires a supplied
            efficiency. False assumes unity and rejects a supplied value.
        collision_efficiency: Dimensionless constant or deterministic function
            of (smaller radius, larger radius) in metres. Return a finite real
            scalar >= 0, including for equal radii.

    Returns:
        Sedimentation kernel matrix [m³/s], shape (n, n).

    Raises:
        ValueError: Invalid vectors, efficiency, or flag combination.
        NotImplementedError: True without a supplied efficiency.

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
    if not isinstance(calculate_collision_efficiency, (bool, np.bool_)):
        raise ValueError("calculate_collision_efficiency must be boolean")
    if calculate_collision_efficiency and collision_efficiency is None:
        raise NotImplementedError(_MISSING_EFFICIENCY)
    if not calculate_collision_efficiency and collision_efficiency is not None:
        raise ValueError(
            "collision_efficiency conflicts with "
            "calculate_collision_efficiency=False"
        )

    radius = _pair_vector(particle_radius, "particle_radius")
    speed = _pair_vector(settling_velocities, "settling_velocities")
    if radius.shape != speed.shape or np.any(particle_radius < 0):
        raise ValueError(
            "require nonnegative radii and one velocity per radius"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        diameter = 2 * (radius[:, None] + radius[None, :])
        kernel = (
            np.pi / 4 * diameter**2 * np.abs(speed[:, None] - speed[None, :])
        )
        if collision_efficiency is not None and not callable(
            collision_efficiency
        ):
            kernel *= _efficiency_value(collision_efficiency)

    if callable(collision_efficiency):
        # Evaluate each unordered pair once, independent of storage order.
        for i, first in enumerate(radius):
            for j in range(i, radius.size):
                small, large = sorted((float(first), float(radius[j])))
                factor = _efficiency_value(collision_efficiency(small, large))
                kernel[i, j] = kernel[j, i] = float(kernel[i, j]) * factor
    if not np.all(np.isfinite(kernel)):
        raise ValueError("sedimentation kernel must be finite")
    return kernel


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
    shape_factor: ShapeFactor = 1.0,
) -> NDArray[np.float64]:
    """Return terminal speeds [m/s] with shape-adjusted drag in dry air."""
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
        _shape_factor(shape_factor, bins=0)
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
        shape_factor=shape_factor,
    )
    # The solver returns a scalar even for a one-element vector.
    return np.atleast_1d(speed)


@unqualified
@validate_inputs({"temperature": "positive", "pressure": "positive"})
def get_sedimentation_kernel_sp2016_via_system_state(
    particle_radius: NDArray[np.float64],
    particle_density: float | NDArray[np.float64],
    temperature: float,
    pressure: float,
    calculate_collision_efficiency: bool = True,
    *,
    settling_model: str = "stokes",
    shape_factor: ShapeFactor = 1.0,
    collision_efficiency: CollisionEfficiency | None = None,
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
        calculate_collision_efficiency: True (default) requires a supplied
            efficiency. False assumes unity and rejects a supplied value.
        collision_efficiency: Dimensionless constant or deterministic function
            of (smaller radius, larger radius) in metres. Return a finite real
            scalar >= 0, including for equal radii.
        settling_model: "stokes" (default) or "drag" for positive-radius
            particles denser than air.
        shape_factor: Settling drag ratio ≥ 1 at the volume-equivalent
            diameter. Scalar or one value per radius. Collision area and
            efficiency still use the original radii.

    Returns:
        Sedimentation kernel matrix [m³/s], shape (n, n).

    Raises:
        TypeError: If drag inputs lack an array of radii or a scalar or
            array of densities.
        ValueError: Invalid settling model, inputs or efficiency controls.
        NotImplementedError: True without a supplied efficiency.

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
    # Reject missing or complex inputs before the speed laws can coerce them.
    for name, values in (
        ("particle_radius", particle_radius),
        ("particle_density", particle_density),
        ("temperature", temperature),
        ("pressure", pressure),
    ):
        if np.ma.is_masked(values) or np.iscomplexobj(values):
            raise ValueError(f"require unmasked finite real {name}")
    settling_velocities: float | NDArray[np.float64]
    if settling_model == "drag":
        settling_velocities = _drag_speeds(
            particle_radius,
            particle_density,
            temperature,
            pressure,
            shape_factor,
        )
    else:
        settling_velocities = get_particle_settling_velocity_via_system_state(
            particle_radius=particle_radius,
            particle_density=particle_density,
            temperature=temperature,
            pressure=pressure,
            shape_factor=shape_factor,
        )

    return get_sedimentation_kernel_sp2016(
        particle_radius=particle_radius,
        settling_velocities=np.asanyarray(settling_velocities),
        calculate_collision_efficiency=calculate_collision_efficiency,
        collision_efficiency=collision_efficiency,
    )
