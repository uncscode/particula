"""Particle settling velocity in a fluid.

The dynamic shape factor χ compares drag at equal volume and speed
(DeCarlo et al., 2004, https://doi.org/10.1080/027868290903907).
Supply χ for the appropriate flow regime. A fixed ratio at finite Reynolds
number is a modeling assumption. Orientation is unspecified.
"""

from math import log
from typing import Union

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, fminbound

from particula.gas.properties.dynamic_viscosity import _unobserved_viscosity
from particula.gas.properties.kinematic_viscosity import (
    _unobserved_conversion as get_kinematic_viscosity,
)
from particula.gas.properties.mean_free_path import (
    _unobserved_path,
)
from particula.particles._property_citations import (
    AIR,
    checked,
    observing,
    positive_intermediates,
    property_query,
    require_native,
    select,
)
from particula.particles.properties.knudsen_number_module import (
    get_knudsen_number,
)
from particula.particles.properties.reynolds_number import (
    get_particle_reynolds_number,
)
from particula.particles.properties.slip_correction_module import (
    get_cunningham_slip_correction,
)
from particula.util.constants import STANDARD_GRAVITY
from particula.util.validate_inputs import validate_inputs

ShapeFactor = float | NDArray[np.float64]


def _shape_factor(
    value: ShapeFactor, *, bins: int | None = None
) -> ShapeFactor:
    """Check dimensionless drag ratios before and after conversion to fp64."""
    if type(value) is float and 1 <= value < float("inf"):
        return value
    raw = np.asarray(value)
    if (
        np.ma.is_masked(value)
        or raw.dtype.kind not in "iuf"
        or raw.ndim > 1
        or not np.all(raw >= 1)
    ):
        raise ValueError(
            "shape_factor must be a finite real scalar or vector >= 1"
        )
    with np.errstate(over="ignore"):
        factor = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(factor)):
        raise ValueError("shape_factor must be finite in float64")
    if factor.ndim == 0:
        return float(factor)
    if bins is not None and factor.size != bins:
        raise ValueError("shape_factor must have one value per bin")
    return factor


def _bin_factor(value: ShapeFactor, shape: tuple[int, ...]) -> ShapeFactor:
    """Match the last axis without creating new broadcast dimensions."""
    factor = checked(_shape_factor, _SHAPE)(
        value, bins=shape[-1] if shape else 1
    )
    if isinstance(factor, np.ndarray) and not shape:
        return float(factor[0])
    return factor


def _scale_stokes(speed, shape_factor: ShapeFactor):
    """Retain the spherical calculation, including its dtype, at unity."""
    if type(shape_factor) is float and shape_factor == 1.0:
        return speed
    factor = checked(_bin_factor, _BIN)(shape_factor, np.shape(speed))
    if np.all(factor == 1):
        return speed
    return speed / factor


@property_query("particle.transport.stokes")
@validate_inputs(
    {
        "particle_radius": "nonnegative",
        "particle_density": "positive",
        "slip_correction_factor": "positive",
        "dynamic_viscosity": "nonnegative",
    }
)
def get_particle_settling_velocity(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_density: Union[float, NDArray[np.float64]],
    slip_correction_factor: Union[float, NDArray[np.float64]],
    dynamic_viscosity: float,
    gravitational_acceleration: float = STANDARD_GRAVITY,
    fluid_density: float = 0.0,
    *,
    shape_factor: ShapeFactor = 1.0,
) -> Union[float, NDArray[np.float64]]:
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    """Calculate particle settling velocity using Stokes' law.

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

    Args:
        particle_radius: The radius of the particle in meters.
        particle_density: The density of the particle in kg/m³.
        slip_correction_factor: Account for non-continuum effects
            (dimensionless).
        dynamic_viscosity: Dynamic viscosity of the fluid in Pa·s.
        gravitational_acceleration: Gravitational acceleration in m/s².
        fluid_density: The fluid density in kg/m³. Defaults to 0.0.
        shape_factor: Dynamic drag ratio χ relative to a sphere of equal
            volume at the same speed. Finite scalar ≥ 1 or one value per
            bin. Use volume-equivalent radii and slip corrections.

    Returns:
        Settling velocity of the particle in m/s.

    Examples:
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

    References:
        - Cimbala, J. M., ME 433, Lesson 10 C, Stokes Particle Settling,
          p. 3 (approximate Reynolds number limit), Penn State.
        - "Stokes' Law," Wikipedia,
          https://en.wikipedia.org/wiki/Stokes%27_law
    """
    # Calculate the settling velocity using the given formula
    settling_velocity = (
        (2 * particle_radius) ** 2
        * (particle_density - fluid_density)
        * slip_correction_factor
        * gravitational_acceleration
        / (18 * dynamic_viscosity)
    )

    return checked(_scale_stokes, _SCALE)(settling_velocity, shape_factor)


@property_query(
    "particle.transport.supplied_inertia",
    "particle.transport.reynolds",
    "particle.transport.schiller_naumann",
)
@validate_inputs(
    {
        "particle_inertia_time": "positive",
        "gravitational_acceleration": "positive",
        "slip_correction_factor": "positive",
    }
)
def get_particle_settling_velocity_via_inertia(
    particle_inertia_time: Union[float, NDArray[np.float64]],
    particle_radius: Union[float, NDArray[np.float64]],
    relative_velocity: Union[float, NDArray[np.float64]],
    slip_correction_factor: Union[float, NDArray[np.float64]],
    gravitational_acceleration: float,
    kinematic_viscosity: float,
    *,
    shape_factor: ShapeFactor = 1.0,
) -> Union[float, NDArray[np.float64]]:
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    """Calculate gravitational settling velocity using particle inertia time.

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

    Args:
        particle_inertia_time: No-slip sphere time (s) from
            `get_particle_inertia_time`, before any shape correction.
            This function multiplies by `slip_correction_factor`, so
            passing a slip-corrected time counts slip twice.
        particle_radius: Particle radius in meters (m).
        relative_velocity: Prescribed positive particle–fluid speed (m/s)
            for the Reynolds number.
            This helper does not solve for the terminal speed.
        slip_correction_factor: Cunningham slip correction factor
            (dimensionless).
        gravitational_acceleration: Gravitational acceleration (m/s²).
        kinematic_viscosity: Kinematic viscosity of the fluid (m²/s).
        shape_factor: Dynamic drag ratio χ relative to a sphere of equal
            volume at the same speed. Finite scalar ≥ 1 or one value per
            bin. Use volume-equivalent radii and slip corrections.

    Returns:
        Particle settling velocity in m/s.

    Examples:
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

    References:
        - Ayala, O., Rosa, B., Wang, L. P., & Grabowski, W. W. (2008).
          "Effects of turbulence on the geometric collision rate of
          sedimenting droplets. Part 1. Results from direct numerical
          simulation." New Journal of Physics, 10.
          https://doi.org/10.1088/1367-2630/10/7/075015
    """
    re_p = checked(get_particle_reynolds_number, _REYNOLDS)(
        particle_radius=particle_radius,
        particle_velocity=relative_velocity,
        kinematic_viscosity=kinematic_viscosity,
    )
    positive_intermediates(re_p)
    drag_correction = 1 + 0.15 * re_p**0.687
    speed = (
        gravitational_acceleration
        * particle_inertia_time
        * slip_correction_factor
        / drag_correction
    )
    return checked(_scale_stokes, _SCALE)(speed, shape_factor)


def _stokes_method():
    """Check the shape helpers before entering the masked Stokes query."""
    checked(_shape_factor, _SHAPE)
    checked(_bin_factor, _BIN)
    checked(_scale_stokes, _SCALE)
    return checked(get_particle_settling_velocity, _STOKES)


@property_query("particle.transport.stokes", *AIR)
def get_particle_settling_velocity_via_system_state(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_density: Union[float, NDArray[np.float64]],
    temperature: float,
    pressure: float,
    *,
    shape_factor: ShapeFactor = 1.0,
) -> Union[float, NDArray[np.float64]]:
    """Compute the particle settling velocity based on system state parameters.

    This function calculates the dynamic viscosity from temperature, the mean
    free path from the same system state, and the Knudsen number of the
    particle, then applies the slip correction factor. Finally, it returns
    the settling velocity from Stokes' law with slip correction.

    Args:
        particle_radius: Particle radius in meters (m).
        particle_density: Particle density in kg/m³.
        temperature: Temperature of the system in Kelvin (K).
        pressure: Pressure of the system in Pascals (Pa).
        shape_factor: Dynamic drag ratio χ relative to a sphere of equal
            volume at the same speed. Finite scalar ≥ 1 or one value per
            bin. Use volume-equivalent radii and slip corrections.

    Returns:
        Settling velocity of the particle in m/s.

    Examples:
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

    References:
        - Gas viscosity property estimation:
          https://en.wikipedia.org/wiki/Viscosity#Gases
        - Slip correction and Knudsen number relations from:
          Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric
          Chemistry and Physics. Wiley-Interscience.
    """
    # Step 1: Calculate the dynamic viscosity of the gas
    dynamic_viscosity = checked(_unobserved_viscosity, _VISCOSITY)(
        temperature=temperature
    )

    # Step 2: Calculate the mean free path of the gas molecules
    mean_free_path = checked(_unobserved_path, _PATH)(
        temperature=temperature,
        pressure=pressure,
        dynamic_viscosity=dynamic_viscosity,
    )

    # Step 3: Calculate the Knudsen number (characterizes flow regime)
    knudsen_number = checked(get_knudsen_number, _KNUDSEN)(
        mean_free_path=mean_free_path, particle_radius=particle_radius
    )

    # Step 4: Calculate the slip correction factor (Cunningham correction)
    slip_correction_factor = checked(get_cunningham_slip_correction, _SLIP)(
        knudsen_number=knudsen_number,
    )

    positive_intermediates(
        dynamic_viscosity,
        mean_free_path,
        knudsen_number,
        slip_correction_factor,
    )
    # Step 5: Calculate the particle settling velocity
    return checked(_stokes_method, _STOKES_METHOD)()(
        particle_radius=particle_radius,
        particle_density=particle_density,
        slip_correction_factor=slip_correction_factor,
        dynamic_viscosity=dynamic_viscosity,
        shape_factor=shape_factor,
    )


@property_query(
    "particle.transport.stokes",
    "particle.transport.reynolds",
    "gas.viscosity.kinematic",
)
@validate_inputs(
    {
        "particle_radius": "positive",
        "particle_density": "positive",
        "fluid_density": "positive",
        "dynamic_viscosity": "nonnegative",
    }
)
def get_particle_settling_velocity_with_drag(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_density: Union[float, NDArray[np.float64]],
    fluid_density: float,
    dynamic_viscosity: float,
    slip_correction_factor: Union[float, NDArray[np.float64]],
    gravitational_acceleration: float = STANDARD_GRAVITY,
    re_threshold: float = 0.1,
    tol: float = 1e-6,
    max_iter: int = 100,
    *,
    shape_factor: ShapeFactor = 1.0,
    drag_model: str = "standard",
) -> Union[float, NDArray[np.float64]]:
    # pylint: disable=too-many-arguments, too-many-locals, too-many-positional-arguments
    """Calculate terminal speed for particles denser than the fluid.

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

    Args:
        particle_radius: Particle radius (m).
        particle_density: Particle density (kg/m³).
        fluid_density: Fluid density (kg/m³).
        dynamic_viscosity: Fluid dynamic viscosity (Pa·s).
        slip_correction_factor: Slip correction factor, dimensionless.
        gravitational_acceleration: Gravitational acceleration (m/s²),
            default is 9.80665.
        re_threshold: Reynolds number threshold (dimensionless),
            default is 0.1. Applies only to the standard law.
        tol: Absolute speed tolerance (m/s), default 1e-6. The dense
            solver further limits the tolerance to 1e-13 times the
            shape-adjusted Stokes speed for fine particles.
        max_iter: Maximum evaluations for the standard minimizer or
            iterations for the dense-particle root solver (default 100).
        shape_factor: Dynamic drag ratio χ relative to a sphere of equal
            volume at the same speed. Finite scalar ≥ 1 or one value per
            bin. Use volume-equivalent radii and slip corrections.
        drag_model: "standard" (piecewise sphere law) or
            "schiller_naumann_dense" (dense particles in dilute suspension).

    Returns:
        Terminal settling velocity (m/s). Scalar or NDArray.

    Examples:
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

    References:
        - Imai, I. (1950). On the Velocity of Falling Raindrops.
          https://doi.org/10.2151/jmsj1923.28.4_113
        - Holdich, R. G., Fundamentals of Particle Technology, ch. 5,
          p. 46, exercise 5.1 (approximate Stokes limit).
          https://particles.org.uk/particle_technology_book/chapter_5.pdf
        - Schiller, L. and Naumann, A. (1933), VDI-Zeitschrift 77,
          318–320 (finite-Re sphere drag).
        - Seinfeld, J. H., & Pandis, S. N. (2016). *Atmospheric Chemistry
          and Physics*, 3rd ed., John Wiley & Sons.
    """
    # --- Step 1: Broadcast inputs to matching shapes if arrays are passed. ---
    if not isinstance(drag_model, str) or drag_model not in (
        "standard",
        "schiller_naumann_dense",
    ):
        raise ValueError(
            "drag_model must be 'standard' or 'schiller_naumann_dense'"
        )
    dense = drag_model == "schiller_naumann_dense"
    (particle_radius_arr, particle_density_arr, slip_corr_arr) = (
        np.broadcast_arrays(
            particle_radius, particle_density, slip_correction_factor
        )
    )

    # Prepare output array (same shape as the broadcast arrays).
    factor = checked(_bin_factor, _BIN)(shape_factor, particle_radius_arr.shape)
    velocities = np.zeros_like(particle_radius_arr, dtype=float)

    # --- Main loop: handle each element individually. ---
    it = np.nditer(
        [particle_radius_arr, particle_density_arr, slip_corr_arr, factor],
        flags=["multi_index"],
    )
    while not it.finished:
        radius = it[0].item()
        rho_p = it[1].item()
        ccf = it[2].item()
        chi = it[3].item()
        idx = it.multi_index
        if dense and rho_p <= fluid_density:
            raise ValueError("dense particles must be denser than the fluid")

        # Step 2: Compute the Stokes velocity guess (with slip correction).
        v_stokes = checked(_stokes_method, _STOKES_METHOD)()(
            particle_radius=radius,
            particle_density=rho_p,
            slip_correction_factor=ccf,
            dynamic_viscosity=dynamic_viscosity,
            gravitational_acceleration=gravitational_acceleration,
            fluid_density=0.0 if dense else fluid_density,
            shape_factor=chi,
        )

        # -- Step 3: Check the Reynolds number for that Stokes guess. --
        kinematic_viscosity = checked(get_kinematic_viscosity, _KINEMATIC)(
            dynamic_viscosity=dynamic_viscosity, fluid_density=fluid_density
        )
        re_stokes = checked(get_particle_reynolds_number, _REYNOLDS)(
            particle_radius=radius,
            particle_velocity=v_stokes,
            kinematic_viscosity=kinematic_viscosity,
        )

        positive_intermediates(v_stokes, kinematic_viscosity, re_stokes)
        if dense:
            # Solve in units of the slip-corrected Stokes speed. This
            # keeps the root bracket well scaled even for fine dust.
            ratio = checked(brentq, _BRENT)(
                lambda x, re: x * (1 + 0.15 * (re * x) ** 0.687) - 1,
                0.0,
                1.0,
                args=(re_stokes,),
                xtol=min(tol / v_stokes, 1e-13),
                maxiter=max_iter,
            )
            if ratio * re_stokes > 1000:
                raise ValueError("schiller_naumann_dense requires Re <= 1000")
            select(
                "particle.transport.dense",
                "particle.transport.schiller_naumann",
            )
            velocities[idx] = v_stokes * ratio
            it.iternext()
            continue
        if abs(re_stokes) < re_threshold:
            velocities[idx] = v_stokes
            it.iternext()
            continue

        # -- Step 4: Otherwise solve for velocity using fminbound. --
        # Form a bracket for velocity. We use the magnitude of v_stokes
        # to guess an lower and upper bound for the numeric solver.
        v_upper = max(abs(v_stokes) / 10, abs(v_stokes))

        # Minimize mismatch in [0, v_upper]
        # Request the status only when observing the native search. Keep
        # replaced callables and unobserved calls on the original signature.
        status_requested = observing() and fminbound is _MINIMIZE
        v_solution = checked(fminbound, _MINIMIZE)(
            checked(_velocity_mismatch, _MISMATCH),
            0.0,
            v_upper,
            args=(
                radius,
                rho_p,
                fluid_density,
                kinematic_viscosity,
                gravitational_acceleration,
                chi,
            ),
            xtol=tol,
            maxfun=max_iter,
            **({"full_output": True} if status_requested else {}),
        )
        if status_requested:
            v_solution, _, flag, _ = v_solution
            require_native(flag == 0)
        if observing():
            # Attribute the returned speed, never a discarded search probe.
            re = (2 * radius * v_solution) / kinematic_viscosity
            _select_standard_drag(re)
        velocities[idx] = v_solution

        it.iternext()

    # If inputs were scalars, return a scalar. Else return the array.
    if velocities.size == 1:
        return float(velocities.item())
    return velocities


def _select_standard_drag(re):
    """Select only the returned speed's branch of the piecewise fit."""
    select("particle.transport.drag_balance")
    if re <= 0.2:
        select("particle.transport.creeping_drag")
    elif re < 1:
        select("particle.transport.drag_transition")
    elif re < 1000:
        select("particle.transport.schiller_naumann")
    else:
        select("particle.transport.drag_plateau")


def _drag_coefficient(reynolds_number: float) -> float:
    """Return drag coefficient c_d given a Reynolds number Re.

    Args:
        reynolds_number: Reynolds number [-].

    Returns:
        Drag coefficient c_d [-].
    """
    if reynolds_number <= 0.2:
        # Guard against re = 0 => use a large number for drag_coefficient
        return 24.0 / reynolds_number if reynolds_number > 0 else np.inf
    if reynolds_number < 1.0:
        # Match both endpoint forces. Drag grows as speed^(1 + exponent)
        # and terminal speed as diameter^((2 - exponent) / (1 + exponent)).
        exponent = log(1.15) / log(1.0 / 0.2)
        return (24.0 / reynolds_number) * (reynolds_number / 0.2) ** exponent
    if reynolds_number < 1000.0:
        return (24.0 / reynolds_number) * (
            1.0 + 0.15 * (reynolds_number**0.687)
        )
    return 0.44


# pylint: disable=too-many-arguments, too-many-positional-arguments
def _velocity_mismatch(
    velocity: float,
    radius: float,
    rho_p: float,
    fluid_density: float,
    kinematic_viscosity: float,
    gravitational_acceleration: float,
    shape_factor: float = 1.0,
) -> float:
    """Calculate the mismatch between predicted and actual velocities.

    Args:
        velocity: Current estimate of particle velocity [m/s].
        radius: Particle radius [m].
        rho_p: Particle density [kg/m³].
        fluid_density: Fluid density [kg/m³].
        kinematic_viscosity: Kinematic viscosity of the fluid [m²/s].
        gravitational_acceleration: Gravitational acceleration [m/s²].
        shape_factor: Drag ratio at the volume-equivalent radius.

    Returns:
        Squared difference between predicted and actual velocities.
    """
    # Compute Reynolds number at velocity v
    reynolds = checked(get_particle_reynolds_number, _REYNOLDS)(
        particle_radius=radius,
        particle_velocity=velocity,
        kinematic_viscosity=kinematic_viscosity,
    )
    c_d = (
        checked(_drag_coefficient, _DRAG)(reynolds_number=reynolds)
        * shape_factor
    )
    # Predicted velocity from force balance:
    velocity_pred = np.sqrt(
        (8.0 * radius * (rho_p - fluid_density) * gravitational_acceleration)
        / (3.0 * fluid_density * c_d)
    )
    return (velocity_pred - velocity) ** 2


# Compare the functions actually dispatched during a direct query.
_VISCOSITY = _unobserved_viscosity
_PATH = _unobserved_path
_KNUDSEN = get_knudsen_number
_SLIP = get_cunningham_slip_correction
_STOKES = get_particle_settling_velocity
_STOKES_METHOD = _stokes_method
_KINEMATIC = get_kinematic_viscosity
_REYNOLDS = get_particle_reynolds_number
_BRENT = brentq
_MINIMIZE = fminbound
_DRAG = _drag_coefficient
_SHAPE = _shape_factor
_BIN = _bin_factor
_SCALE = _scale_stokes
_MISMATCH = _velocity_mismatch
