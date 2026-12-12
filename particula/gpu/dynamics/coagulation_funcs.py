# mypy: disable-error-code="operator"
"""Warp device functions for Brownian, sedimentation, and charged coagulation.

The Brownian helpers mirror ``particula.dynamics.coagulation.brownian_kernel``.
The internal sedimentation helpers calculate mixture effective density, Stokes
settling velocity with Cunningham slip, and the unit-efficiency SP2016 pair
rate using fp64 scalar device inputs.
The concrete-module-only charged hard-sphere helper supports the low-level,
charged-only and canonical Brownian-plus-charged particle-resolved GPU paths.
It does not add public exports or higher-level charged coagulation APIs.
"""

import warp as wp

from particula.gpu.properties.gas_properties import (
    dynamic_viscosity_wp,
    molecule_mean_free_path_wp,
)
from particula.gpu.properties.particle_properties import (
    cunningham_slip_correction_wp,
    friction_factor_wp,
    knudsen_number_wp,
)

_PI = wp.constant(wp.float64(3.141592653589793))
_SQRT_PI = wp.constant(wp.float64(1.7724538509055159))
_SQRT_2PI = wp.constant(wp.float64(2.5066282746310002))
_SQRT_8PI = wp.constant(wp.float64(5.0132565492620005))
_SQRT_8_OVER_PI = wp.constant(wp.float64(1.5957691216057308))
_SQRT_PI_OVER_8 = wp.constant(wp.float64(0.6266570686577501))
_MIN_NORMAL_FLOAT64 = wp.constant(wp.float64(2.2250738585072014e-308))
_COULOMB_SERIES_THRESHOLD = wp.constant(wp.float64(1.0e-5))
_KINETIC_LIMIT_CUTOFF = wp.constant(wp.float64(1.0e-80))
_HARD_SPHERE_LINEAR = wp.constant(wp.float64(25.836))
_HARD_SPHERE_QUARTIC = wp.constant(wp.float64(11.211))
_SQRT_8PI_QUARTIC = wp.constant(wp.float64(5.0132565492620005 * 11.211))
_HARD_SPHERE_DENOMINATOR_LINEAR = wp.constant(wp.float64(3.502))
_HARD_SPHERE_DENOMINATOR_QUADRATIC = wp.constant(wp.float64(7.211))
_GATTI_ZERO_COEFF = wp.constant(
    wp.float64(
        1.7724538509055159
        * (1.0 + 0.5e-16)
        * 1.0e-16
        * 1.22
        / (2.0 * (1.0 + 1.0e-16))
    )
)
_QUALIFIED_RADIUS_MIN = wp.constant(wp.float64(1.0e-30))
_QUALIFIED_RADIUS_MAX = wp.constant(wp.float64(1.0e30))
_QUALIFIED_SCALE_MIN = wp.constant(wp.float64(1.0e-100))
_QUALIFIED_SCALE_MAX = wp.constant(wp.float64(1.0e100))


@wp.func
def sedimentation_sp2016_pair_rate_wp(
    radius_i: wp.float64,
    radius_j: wp.float64,
    velocity_i: wp.float64,
    velocity_j: wp.float64,
) -> wp.float64:
    """Calculate the fp64 SP2016 Eq. 13A.4 sedimentation pair rate.

    This device-only helper applies unit collision efficiency to
    ``K = π (r_i + r_j)² |v_i - v_j|``. Non-finite or negative inputs and
    non-finite, overflowed, or underflowed intermediates and results return
    exact ``0.0``. Equal finite velocities also return exact ``0.0``.

    Args:
        radius_i: Particle i radius [m].
        radius_j: Particle j radius [m].
        velocity_i: Particle i settling velocity [m/s].
        velocity_j: Particle j settling velocity [m/s].

    Returns:
        Sedimentation pair rate [m³/s], or exact safe zero for an invalid or
        zero-rate calculation.

    References:
        Seinfeld, J. H., & Pandis, S. N. (2016). *Atmospheric Chemistry and
        Physics* (3rd ed.), Eq. 13A.4.
    """
    zero = wp.float64(0.0)
    if (
        not wp.isfinite(radius_i)
        or radius_i <= zero
        or not wp.isfinite(radius_j)
        or radius_j <= zero
        or not wp.isfinite(velocity_i)
        or velocity_i < zero
        or not wp.isfinite(velocity_j)
        or velocity_j < zero
    ):
        return zero
    radius_sum = radius_i + radius_j
    if not wp.isfinite(radius_sum) or radius_sum <= zero:
        return zero
    area = _PI * radius_sum * radius_sum
    if not wp.isfinite(area) or area <= zero:
        return zero
    relative_velocity = wp.abs(velocity_i - velocity_j)
    if not wp.isfinite(relative_velocity):
        return zero
    rate = area * relative_velocity
    if not wp.isfinite(rate) or rate <= zero or rate < _MIN_NORMAL_FLOAT64:
        return zero
    return rate


@wp.func
def kinematic_viscosity_wp(
    dynamic_viscosity: wp.float64,
    fluid_density: wp.float64,
) -> wp.float64:
    """Calculate kinematic viscosity from device-native SI transport inputs.

    This device-only helper applies ``nu = mu / rho`` for positive finite
    dynamic viscosity ``mu`` [Pa s] and fluid density ``rho`` [kg/m³].
    Public-input validation is intentionally deferred to the calling boundary.

    Args:
        dynamic_viscosity: Dynamic viscosity ``mu`` [Pa s].
        fluid_density: Fluid density ``rho`` [kg/m³].

    Returns:
        Kinematic viscosity ``nu`` [m²/s].
    """
    return dynamic_viscosity / fluid_density


@wp.func
def turbulent_shear_st1956_pair_rate_wp(
    radius_i: wp.float64,
    radius_j: wp.float64,
    turbulent_dissipation: wp.float64,
    kinematic_viscosity: wp.float64,
) -> wp.float64:
    """Calculate the ST1956 turbulent-shear pair rate in SI units.

    This device-only helper applies
    ``K = sqrt(pi * epsilon / (120 * nu)) * (2 r_i + 2 r_j)**3`` for finite
    positive radii ``r`` [m] and kinematic viscosity ``nu`` [m²/s], with finite
    non-negative turbulent dissipation ``epsilon`` [m²/s³]. Zero dissipation
    returns exact ``0.0`` before the diameter sum, preventing ``0 * inf`` for
    finite extreme radii. Callers must preflight derived transport and radius
    state; they must not use rate sanitization to conceal invalid physics.

    Args:
        radius_i: Particle i radius [m].
        radius_j: Particle j radius [m].
        turbulent_dissipation: Turbulent energy dissipation ``epsilon`` [m²/s³].
        kinematic_viscosity: Fluid kinematic viscosity ``nu`` [m²/s].

    Returns:
        Turbulent-shear pair rate [m³/s].

    References:
        Saffman, P. G., & Turner, J. S. (1956). On the collision of drops in
        turbulent clouds. *Journal of Fluid Mechanics*, 1(1), 16-30.
        Seinfeld, J. H., & Pandis, S. N. (2016). *Atmospheric Chemistry and
        Physics* (3rd ed.), Eq. 13A.2.
    """
    zero = wp.float64(0.0)
    if turbulent_dissipation == zero:
        return zero
    return wp.sqrt(
        _PI * turbulent_dissipation / (wp.float64(120.0) * kinematic_viscosity)
    ) * wp.pow(
        wp.float64(2.0) * radius_i + wp.float64(2.0) * radius_j,
        wp.float64(3.0),
    )


@wp.func
def brownian_diffusivity_wp(
    temperature: wp.float64,
    aerodynamic_mobility: wp.float64,
    boltzmann_constant: wp.float64,
) -> wp.float64:
    """Calculate Brownian diffusivity via Stokes-Einstein scaling.

    Port of
    ``particula.dynamics.coagulation.brownian_kernel._brownian_diffusivity``
    using ``D = boltzmann_constant * temperature * aerodynamic_mobility``.

    Args:
        temperature: Gas temperature in kelvin.
        aerodynamic_mobility: Aerodynamic mobility with units consistent
            with the Stokes-Einstein relation.
        boltzmann_constant: Boltzmann constant in joules per kelvin.

    Returns:
        Brownian diffusivity in square meters per second.
    """
    return boltzmann_constant * temperature * aerodynamic_mobility


@wp.func
def particle_mean_free_path_wp(
    diffusivity_particle: wp.float64,
    mean_thermal_speed_particle: wp.float64,
) -> wp.float64:
    """Calculate the particle mean free path for coagulation.

    Port of ``particula.dynamics.coagulation.brownian_kernel._mean_free_path_l``
    using ``lambda = 8 * diffusivity_particle / (pi * mean_thermal_speed)``.

    Args:
        diffusivity_particle: Particle diffusivity in square meters per second.
        mean_thermal_speed_particle: Particle mean thermal speed in meters per
            second.

    Returns:
        Particle mean free path in meters.
    """
    pi_value = _PI
    return (
        wp.float64(8.0)
        * diffusivity_particle
        / (pi_value * mean_thermal_speed_particle)
    )


@wp.func
def g_collection_term_wp(
    mean_free_path_particle: wp.float64,
    particle_radius: wp.float64,
) -> wp.float64:
    """Calculate the Brownian coagulation collection term ``g``.

    Port of
    ``particula.dynamics.coagulation.brownian_kernel._g_collection_term`` using
    the Fuchs form for the collection enhancement term.

    Args:
        mean_free_path_particle: Particle mean free path in meters.
        particle_radius: Particle radius in meters.

    Returns:
        Collection term ``g`` as a dimensionless quantity.
    """
    two_radius = wp.float64(2.0) * particle_radius
    numerator = wp.pow(
        two_radius + mean_free_path_particle,
        wp.float64(3.0),
    ) - wp.pow(
        wp.float64(4.0) * wp.pow(particle_radius, wp.float64(2.0))
        + wp.pow(mean_free_path_particle, wp.float64(2.0)),
        wp.float64(1.5),
    )
    denominator = wp.float64(6.0) * particle_radius * mean_free_path_particle
    return numerator / denominator - wp.float64(2.0) * particle_radius


@wp.func
def brownian_kernel_pair_wp(
    radius_i: wp.float64,
    radius_j: wp.float64,
    diff_i: wp.float64,
    diff_j: wp.float64,
    g_i: wp.float64,
    g_j: wp.float64,
    speed_i: wp.float64,
    speed_j: wp.float64,
    alpha: wp.float64,
) -> wp.float64:
    """Calculate the scalar Brownian coagulation kernel for a pair.

    Port of
    ``particula.dynamics.coagulation.brownian_kernel.get_brownian_kernel`` for
    a scalar particle pair using the Fuchs correction to the continuum kernel.

    Args:
        radius_i: Particle radius for particle i in meters.
        radius_j: Particle radius for particle j in meters.
        diff_i: Particle diffusivity for particle i in square meters per second.
        diff_j: Particle diffusivity for particle j in square meters per second.
        g_i: Collection term for particle i (dimensionless).
        g_j: Collection term for particle j (dimensionless).
        speed_i: Mean thermal speed for particle i in meters per second.
        speed_j: Mean thermal speed for particle j in meters per second.
        alpha: Collision efficiency (dimensionless).

    Returns:
        Brownian coagulation kernel for the pair in cubic meters per second.
    """
    pi_value = _PI
    sum_radius = radius_i + radius_j
    sum_diffusivity = diff_i + diff_j
    g_term_sqrt = wp.sqrt(g_i * g_i + g_j * g_j)
    speed_sqrt = wp.sqrt(speed_i * speed_i + speed_j * speed_j)
    return (
        wp.float64(4.0)
        * pi_value
        * sum_diffusivity
        * sum_radius
        / (
            sum_radius / (sum_radius + g_term_sqrt)
            + wp.float64(4.0)
            * sum_diffusivity
            / (sum_radius * speed_sqrt * alpha)
        )
    )


@wp.func
def coulomb_potential_ratio_wp(
    radius_i: wp.float64,
    radius_j: wp.float64,
    charge_i: wp.float64,
    charge_j: wp.float64,
    temperature: wp.float64,
    boltzmann_constant: wp.float64,
    elementary_charge_value: wp.float64,
    electric_permittivity: wp.float64,
) -> wp.float64:
    """Calculate the dimensionless pair Coulomb potential ratio.

    Computes ``-(q_i * q_j * e**2) / (4 * pi * epsilon_0 * (r_i + r_j)
    * k_B * T)``. A non-positive radius sum or temperature, or a non-finite
    intermediate from finite extreme inputs, safely returns ``0.0``. Repulsion
    is lower-clipped at ``-200.0``.

    Args:
        radius_i: Particle i radius in meters.
        radius_j: Particle j radius in meters.
        charge_i: Particle i charge as an elementary-charge count.
        charge_j: Particle j charge as an elementary-charge count.
        temperature: Gas temperature in kelvin.
        boltzmann_constant: Boltzmann constant in joules per kelvin.
        elementary_charge_value: Elementary charge magnitude in coulombs.
        electric_permittivity: Vacuum electric permittivity in farads per
            meter.

    Returns:
        Dimensionless Coulomb potential ratio, or ``0.0`` for an invalid
        radius sum, temperature, or non-finite intermediate.

    References:
        Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
        collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
        https://doi.org/10.1103/PhysRevE.85.026410
    """
    sum_radius = radius_i + radius_j
    if sum_radius <= wp.float64(0.0) or temperature <= wp.float64(0.0):
        return wp.float64(0.0)

    pi_value = _PI
    charge_product = charge_i * charge_j
    if (
        not wp.isfinite(charge_i)
        or not wp.isfinite(charge_j)
        or not wp.isfinite(charge_product)
    ):
        # The hard-sphere limits only need the bounded potential ratio. Preserve
        # the finite-input sign when the intermediate product overflows.
        if wp.isfinite(charge_i) and wp.isfinite(charge_j):
            if charge_i * charge_j < wp.float64(0.0):
                return wp.float64(200.0)
            return wp.float64(-200.0)
        return wp.float64(0.0)
    charge_scale = elementary_charge_value * elementary_charge_value
    numerator = -charge_product * charge_scale
    denominator = wp.float64(4.0) * pi_value * electric_permittivity
    denominator = denominator * sum_radius
    denominator = denominator * boltzmann_constant
    denominator = denominator * temperature
    if (
        not wp.isfinite(numerator)
        or not wp.isfinite(denominator)
        or denominator <= wp.float64(0.0)
    ):
        return wp.float64(0.0)
    potential_ratio = numerator / denominator
    if not wp.isfinite(potential_ratio):
        if charge_product < wp.float64(0.0):
            return wp.float64(200.0)
        return wp.float64(-200.0)
    return wp.max(
        wp.min(potential_ratio, wp.float64(200.0)), wp.float64(-200.0)
    )


@wp.func
def reduced_value_wp(left: wp.float64, right: wp.float64) -> wp.float64:
    """Calculate a scalar reduced value for mass or friction inputs.

    Computes ``(left * right) / (left + right)``. Inputs retain their supplied
    units. A non-positive input sum safely returns ``0.0``.

    Args:
        left: First mass in kilograms or friction coefficient in kilograms per
            second.
        right: Second mass in kilograms or friction coefficient in kilograms
            per second.

    Returns:
        Reduced value in the input units, or ``0.0`` when the input sum is
        non-positive.

    References:
        Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
        molecular regime Coulombic collisions in aerosols and dusty plasmas.
        *Aerosol Science and Technology*, 53(8), 933-957.
        https://doi.org/10.1080/02786826.2019.1614522
    """
    denominator = left + right
    if denominator <= wp.float64(0.0):
        return wp.float64(0.0)
    return left * right / denominator


@wp.func
def coulomb_kinetic_limit_wp(
    coulomb_potential_ratio: wp.float64,
) -> wp.float64:
    """Calculate the dimensionless kinetic Coulomb enhancement factor.

    Computes ``1 + phi`` for ``phi >= 0`` and ``exp(phi)`` otherwise. Finite
    scalar inputs have no fallback condition.

    Args:
        coulomb_potential_ratio: Dimensionless Coulomb potential ratio.

    Returns:
        Dimensionless kinetic-limit Coulomb enhancement factor.

    References:
        Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
        collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
        https://doi.org/10.1103/PhysRevE.85.026410
    """
    if coulomb_potential_ratio >= wp.float64(0.0):
        return wp.float64(1.0) + coulomb_potential_ratio
    return wp.exp(coulomb_potential_ratio)


@wp.func
def coulomb_continuum_limit_wp(
    coulomb_potential_ratio: wp.float64,
) -> wp.float64:
    """Calculate the dimensionless continuum Coulomb enhancement factor.

    Computes ``phi / (1 - exp(-phi))``. A neutral potential safely returns the
    limiting value ``1.0``.

    Args:
        coulomb_potential_ratio: Dimensionless Coulomb potential ratio.

    Returns:
        Dimensionless continuum-limit Coulomb enhancement factor.

    References:
        Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
        collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
        https://doi.org/10.1103/PhysRevE.85.026410
    """
    if coulomb_potential_ratio == wp.float64(0.0):
        return wp.float64(1.0)
    if (
        coulomb_potential_ratio > -_COULOMB_SERIES_THRESHOLD
        and coulomb_potential_ratio < _COULOMB_SERIES_THRESHOLD
    ):
        potential_squared = coulomb_potential_ratio * coulomb_potential_ratio
        return (
            wp.float64(1.0)
            + coulomb_potential_ratio / wp.float64(2.0)
            + potential_squared / wp.float64(12.0)
        )
    return coulomb_potential_ratio / (
        wp.float64(1.0) - wp.exp(-coulomb_potential_ratio)
    )


@wp.func
def diffusive_knudsen_number_wp(
    radius_i: wp.float64,
    radius_j: wp.float64,
    mass_i: wp.float64,
    mass_j: wp.float64,
    friction_i: wp.float64,
    friction_j: wp.float64,
    coulomb_potential_ratio: wp.float64,
    temperature: wp.float64,
    boltzmann_constant: wp.float64,
) -> wp.float64:
    """Calculate the dimensionless pair diffusive Knudsen number.

    Computes ``[sqrt(k_B * T * m_red) / f_red] / [(r_i + r_j) * Gamma_c /
    Gamma_k]``. A non-positive radius sum, temperature, reduced mass, or
    reduced friction safely returns ``0.0``. A kinetic enhancement below
    ``1e-80`` also returns ``0.0`` for extreme repulsion.

    Args:
        radius_i: Particle i radius in meters.
        radius_j: Particle j radius in meters.
        mass_i: Particle i mass in kilograms.
        mass_j: Particle j mass in kilograms.
        friction_i: Particle i friction coefficient in kilograms per second.
        friction_j: Particle j friction coefficient in kilograms per second.
        coulomb_potential_ratio: Dimensionless Coulomb potential ratio.
        temperature: Gas temperature in kelvin.
        boltzmann_constant: Boltzmann constant in joules per kelvin.

    Returns:
        Dimensionless diffusive Knudsen number, or ``0.0`` for an invalid
        scalar domain or a kinetic enhancement below ``1e-80``.

    References:
        Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
        molecular regime Coulombic collisions in aerosols and dusty plasmas.
        *Aerosol Science and Technology*, 53(8), 933-957.
        https://doi.org/10.1080/02786826.2019.1614522
        Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
        collisions in aerosols and dusty plasmas. *Physical Review E*, 85(2).
        https://doi.org/10.1103/PhysRevE.85.026410
    """
    sum_radius = radius_i + radius_j
    if sum_radius <= wp.float64(0.0) or temperature <= wp.float64(0.0):
        return wp.float64(0.0)

    reduced_mass = reduced_value_wp(mass_i, mass_j)
    reduced_friction = reduced_value_wp(friction_i, friction_j)
    if reduced_mass <= wp.float64(0.0) or reduced_friction <= wp.float64(0.0):
        return wp.float64(0.0)

    kinetic_limit = coulomb_kinetic_limit_wp(coulomb_potential_ratio)
    if kinetic_limit < _KINETIC_LIMIT_CUTOFF:
        return wp.float64(0.0)

    continuum_limit = coulomb_continuum_limit_wp(coulomb_potential_ratio)
    numerator = (
        wp.sqrt(boltzmann_constant * temperature * reduced_mass)
        / reduced_friction
    )
    denominator = sum_radius * kinetic_limit / continuum_limit
    return numerator / denominator


_MIN_ATTRACTIVE_POTENTIAL = wp.constant(wp.float64(1e-16))
_FIT_SERIES_THRESHOLD = wp.constant(wp.float64(1e-5))
_GATTI_FACTOR = wp.constant(wp.float64(1.22))
_GATTI_FACTOR_CUBED = wp.constant(wp.float64(1.815848))
_GOPAL_POTENTIAL_THRESHOLD = wp.constant(wp.float64(0.5))
_FIT_TRANSITION_SCALE = wp.constant(wp.float64(2.5))
_GOPAL_COEFFICIENT = wp.constant(wp.float64(1.598))
_GOPAL_EXPONENT = wp.constant(wp.float64(1.1709))
_MIN_CHAHL_POTENTIAL = wp.constant(wp.float64(1e-12))
_CHAHL_EXP_COEFFICIENT = wp.constant(wp.float64(4.528))
_CHAHL_EXP_DECAY = wp.constant(wp.float64(1.088))
_CHAHL_LOG_COEFFICIENT = wp.constant(wp.float64(0.7091))
_CHAHL_LOG_FACTOR = wp.constant(wp.float64(1.527))
_CHAHL_POWER_COEFFICIENT = wp.constant(wp.float64(11.36))
_CHAHL_POWER_EXPONENT = wp.constant(wp.float64(0.272))
_CHAHL_SHAPE_SLOPE = wp.constant(wp.float64(0.003533))
_CHAHL_OFFSET = wp.constant(wp.float64(10.33))
_CHAHL_SHAPE_INTERCEPT = wp.constant(wp.float64(0.05971))


@wp.func
def hard_sphere_transition_wp(diffusive_knudsen: wp.float64):
    """Dimensionless hard-sphere transition kernel H(Kn_D)."""
    pi_value = _PI
    continuum = (
        wp.float64(4.0) * pi_value * diffusive_knudsen * diffusive_knudsen
    )
    numerator = (
        continuum
        + _HARD_SPHERE_LINEAR * wp.pow(diffusive_knudsen, wp.float64(3.0))
        + wp.sqrt(wp.float64(8.0) * pi_value)
        * _HARD_SPHERE_QUARTIC
        * wp.pow(diffusive_knudsen, wp.float64(4.0))
    )
    denominator = (
        wp.float64(1.0)
        + _HARD_SPHERE_DENOMINATOR_LINEAR * diffusive_knudsen
        + _HARD_SPHERE_DENOMINATOR_QUADRATIC
        * diffusive_knudsen
        * diffusive_knudsen
        + _HARD_SPHERE_QUARTIC * wp.pow(diffusive_knudsen, wp.float64(3.0))
    )
    if not wp.isfinite(numerator) or not wp.isfinite(denominator):
        return wp.float64(-1.0)
    return numerator / denominator


@wp.func
def charged_dimensionless_wp(
    model: wp.int32,
    kn: wp.float64,
    phi: wp.float64,
    hard_sphere: wp.float64,
) -> wp.float64:
    """Evaluate dimensionless CPU strategy formulas (model IDs 0 through 4).

    IDs: hard sphere, Dyachkov 2007, Gatti 2008, Gopalakrishnan 2012,
    Chahl 2019. The dimensional Coulomb enhancement is applied by the caller.
    References and fitted domains follow charged_dimensionless_kernel.py.
    """
    one = wp.float64(1.0)
    continuum = wp.float64(4.0) * _PI * kn * kn
    if model == 1:
        potential = wp.max(phi, _MIN_ATTRACTIVE_POTENTIAL)
        kinetic = coulomb_kinetic_limit_wp(potential)
        cont = coulomb_continuum_limit_wp(potential)
        ratio = kn * kinetic / cont
        adjustment = one + ratio
        decay = wp.exp(-potential / adjustment)
        term1 = wp.sqrt(wp.float64(2.0) * _PI) * kn * kinetic * decay
        # Stable differences are essential near the neutral limit.
        x = potential / (adjustment * (wp.float64(2.0) + ratio))
        diff = one - wp.exp(-x)
        if x < _FIT_SERIES_THRESHOLD:
            diff = x * (one - x / wp.float64(2.0) + x * x / wp.float64(6.0))
        term2 = one + (wp.float64(2.0) + ratio) * ratio * diff
        numerator = one - decay
        denominator = one - wp.exp(-potential)
        if potential < _FIT_SERIES_THRESHOLD:
            y = potential / adjustment
            numerator = y * (
                one - y / wp.float64(2.0) + y * y / wp.float64(6.0)
            )
            denominator = potential * (
                one
                - potential / wp.float64(2.0)
                + potential * potential / wp.float64(6.0)
            )
        return continuum / (term1 / term2 + numerator / denominator)
    if model == 2 and phi >= wp.float64(0.0):
        potential = wp.max(phi, _MIN_ATTRACTIVE_POTENTIAL)
        kinetic = coulomb_kinetic_limit_wp(potential)
        cont = coulomb_continuum_limit_wp(potential)
        x = (
            wp.sqrt(_PI)
            * cont
            * potential
            * _GATTI_FACTOR
            / (wp.float64(2.0) * kinetic * kn)
        )
        decay = wp.exp(-x)
        first = continuum * (one - (one + x) * decay)
        second = (
            wp.sqrt(wp.float64(8.0) * _PI)
            * kn
            * (
                one
                + wp.float64(2.0)
                * wp.sqrt(_PI)
                * _GATTI_FACTOR_CUBED
                * cont
                * potential ** wp.float64(3.0)
                / (wp.float64(9.0) * kinetic * kinetic * kn)
            )
            * decay
        )
        return first + second
    if model == 3 and phi > _GOPAL_POTENTIAL_THRESHOLD:
        minimum = wp.max(
            wp.min(kn, wp.float64(3.0) * kn / (wp.float64(2.0) * phi)),
            _MIN_ATTRACTIVE_POTENTIAL,
        )
        if minimum < _FIT_TRANSITION_SCALE:
            return continuum / (
                one + _GOPAL_COEFFICIENT * minimum**_GOPAL_EXPONENT
            )
    if model == 4 and phi > wp.float64(0.0):
        potential = wp.max(phi, _MIN_CHAHL_POTENTIAL)
        c1 = _CHAHL_EXP_COEFFICIENT * wp.exp(
            -(_CHAHL_EXP_DECAY * potential)
        ) + _CHAHL_LOG_COEFFICIENT * wp.log(one + _CHAHL_LOG_FACTOR * potential)
        c2 = (
            _CHAHL_POWER_COEFFICIENT * potential**_CHAHL_POWER_EXPONENT
            - _CHAHL_OFFSET
        )
        c3 = -(_CHAHL_SHAPE_SLOPE * potential) + _CHAHL_SHAPE_INTERCEPT
        base = one + c3 * (wp.log(kn) - c1) / _FIT_TRANSITION_SCALE
        correction = (
            (c2 / _FIT_TRANSITION_SCALE)
            * base ** (-one / c3 - one)
            * wp.exp(-(base ** (-one / c3)))
        )
        return wp.exp(correction) * hard_sphere
    return hard_sphere


@wp.func
def charged_kernel_wp(  # noqa: C901
    model: wp.int32,
    radius_i: wp.float64,
    radius_j: wp.float64,
    mass_i: wp.float64,
    mass_j: wp.float64,
    charge_i: wp.float64,
    charge_j: wp.float64,
    temperature: wp.float64,
    pressure: wp.float64,
    boltzmann_constant: wp.float64,
    elementary_charge_value: wp.float64,
    electric_permittivity: wp.float64,
    gas_constant: wp.float64,
    molecular_weight_air: wp.float64,
    ref_viscosity: wp.float64,
    ref_temperature: wp.float64,
    sutherland_constant: wp.float64,
) -> wp.float64:
    """Calculate a selected charged Brownian pair rate in SI units.

    This device-only, concrete-module-only helper is the pair-rate primitive for
    charged-only and canonical Brownian-plus-charged particle-resolved low-level
    GPU coagulation. It receives each particle's total mass across species and
    is used for candidate rates and compact-active majorants. It ports the
    charged CPU calculation from
    ``particula.dynamics.coagulation.charged_dimensional_kernel`` and the
    hard-sphere fit from
    ``particula.dynamics.coagulation.charged_dimensionless_kernel``. It does
    not change public exports.

    Aerosol-pair electrostatics enter through the charge product. No separate
    image or polarization interaction is included. At fixed masses and radii,
    setting either charge to zero removes the Coulomb correction.

    Non-finite or non-positive radii, masses, thermodynamic state, or physical
    constants return exact safe zero. Charges must be finite but may be signed
    or zero. Invalid intermediates, finite-input intermediate overflow,
    overflow-derived signed zero, and underflow return exact safe zero rather
    than a non-finite or negative rate. Finite extreme repulsion is clipped at
    a potential ratio of ``-200.0`` and returns safe zero through the kinetic
    cutoff when its enhancement is below ``1e-80``.

    Args:
        model: Fit identifier, 0=hard sphere, 1=Dyachkov, 2=Gatti,
            3=Gopalakrishnan, 4=Chahl.
        radius_i: Radius of particle i [m]. Must be finite and positive.
        radius_j: Radius of particle j [m]. Must be finite and positive.
        mass_i: Mass of particle i [kg]. Must be finite and positive.
        mass_j: Mass of particle j [kg]. Must be finite and positive.
        charge_i: Signed charge of particle i in elementary-charge counts.
        charge_j: Signed charge of particle j in elementary-charge counts.
        temperature: Gas temperature [K]. Must be finite and positive.
        pressure: Gas pressure [Pa]. Must be finite and positive.
        boltzmann_constant: Boltzmann constant [J/K]. Must be finite and
            positive.
        elementary_charge_value: Elementary-charge magnitude [C]. Must be
            finite and positive.
        electric_permittivity: Vacuum electric permittivity [F/m]. Must be
            finite and positive.
        gas_constant: Universal gas constant [J/(mol K)]. Must be finite and
            positive.
        molecular_weight_air: Molar mass of air [kg/mol]. Must be finite and
            positive.
        ref_viscosity: Reference gas dynamic viscosity [Pa s]. Must be finite
            and positive.
        ref_temperature: Reference temperature for Sutherland viscosity [K].
            Must be finite and positive.
        sutherland_constant: Sutherland temperature constant [K]. Must be
            finite and positive.

    Returns:
        Finite, non-negative selected charged pair rate [m³/s], or exact
        ``0.0`` for invalid inputs, invalid or overflowed intermediates,
        finite extreme-repulsion clipping, or the kinetic cutoff.

    References:
        Gopalakrishnan, R., & Hogan, C. J., Jr. (2012). Coulomb-influenced
        collisions in aerosols and dusty plasmas. *Physical Review E*, 85,
        026410. https://doi.org/10.1103/PhysRevE.85.026410

        D'yachkov, L. G., Khrapak, A. G., Khrapak, S. A., & Morfill, G. E.
        (2007). Model of grain charging in collisional plasmas accounting for
        collisionless layer. *Physics of Plasmas*, 14, 042102.
        https://doi.org/10.1063/1.2713719

        Gatti, M., & Kortshagen, U. (2008). Analytical model of particle
        charging in plasmas over a wide range of collisionality.
        *Physical Review E*, 78, 046402.
        https://doi.org/10.1103/PhysRevE.78.046402

        Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
        molecular regime Coulombic collisions in aerosols and dusty plasmas.
        *Aerosol Science and Technology*, 53, 933-957.
        https://doi.org/10.1080/02786826.2019.1614522
    """
    zero = wp.float64(0.0)
    if (
        not wp.isfinite(radius_i)
        or radius_i <= zero
        or not wp.isfinite(radius_j)
        or radius_j <= zero
        or not wp.isfinite(mass_i)
        or mass_i <= zero
        or not wp.isfinite(mass_j)
        or mass_j <= zero
        or not wp.isfinite(charge_i)
        or not wp.isfinite(charge_j)
        or not wp.isfinite(temperature)
        or temperature <= zero
        or not wp.isfinite(pressure)
        or pressure <= zero
        or not wp.isfinite(boltzmann_constant)
        or boltzmann_constant <= zero
        or not wp.isfinite(elementary_charge_value)
        or elementary_charge_value <= zero
        or not wp.isfinite(electric_permittivity)
        or electric_permittivity <= zero
        or not wp.isfinite(gas_constant)
        or gas_constant <= zero
        or not wp.isfinite(molecular_weight_air)
        or molecular_weight_air <= zero
        or not wp.isfinite(ref_viscosity)
        or ref_viscosity <= zero
        or not wp.isfinite(ref_temperature)
        or ref_temperature <= zero
        or not wp.isfinite(sutherland_constant)
        or sutherland_constant <= zero
    ):
        return zero

    dynamic_viscosity = dynamic_viscosity_wp(
        temperature,
        ref_viscosity,
        ref_temperature,
        sutherland_constant,
    )
    if not wp.isfinite(dynamic_viscosity) or dynamic_viscosity <= zero:
        return zero

    mean_free_path = molecule_mean_free_path_wp(
        molecular_weight_air,
        temperature,
        pressure,
        dynamic_viscosity,
        gas_constant,
    )
    if not wp.isfinite(mean_free_path) or mean_free_path <= zero:
        return zero

    knudsen_i = knudsen_number_wp(mean_free_path, radius_i)
    knudsen_j = knudsen_number_wp(mean_free_path, radius_j)
    if (
        not wp.isfinite(knudsen_i)
        or knudsen_i <= zero
        or not wp.isfinite(knudsen_j)
        or knudsen_j <= zero
    ):
        return zero

    slip_i = cunningham_slip_correction_wp(knudsen_i)
    slip_j = cunningham_slip_correction_wp(knudsen_j)
    if (
        not wp.isfinite(slip_i)
        or slip_i <= zero
        or not wp.isfinite(slip_j)
        or slip_j <= zero
    ):
        return zero

    friction_i = friction_factor_wp(radius_i, dynamic_viscosity, slip_i)
    friction_j = friction_factor_wp(radius_j, dynamic_viscosity, slip_j)
    if (
        not wp.isfinite(friction_i)
        or friction_i <= zero
        or not wp.isfinite(friction_j)
        or friction_j <= zero
    ):
        return zero

    sum_radius = radius_i + radius_j
    if not wp.isfinite(sum_radius) or sum_radius <= zero:
        return zero
    potential_ratio = coulomb_potential_ratio_wp(
        radius_i,
        radius_j,
        charge_i,
        charge_j,
        temperature,
        boltzmann_constant,
        elementary_charge_value,
        electric_permittivity,
    )
    if not wp.isfinite(potential_ratio):
        return zero

    reduced_mass = reduced_value_wp(mass_i, mass_j)
    reduced_friction = reduced_value_wp(friction_i, friction_j)
    if (
        not wp.isfinite(reduced_mass)
        or reduced_mass <= zero
        or not wp.isfinite(reduced_friction)
        or reduced_friction <= zero
    ):
        return zero
    thermal_mass_product = boltzmann_constant * temperature * reduced_mass
    if not wp.isfinite(thermal_mass_product) or thermal_mass_product <= zero:
        return zero

    kinetic_limit = coulomb_kinetic_limit_wp(potential_ratio)
    if not wp.isfinite(kinetic_limit) or kinetic_limit < _KINETIC_LIMIT_CUTOFF:
        return zero
    continuum_limit = coulomb_continuum_limit_wp(potential_ratio)
    if not wp.isfinite(continuum_limit) or continuum_limit <= zero:
        return zero
    diffusive_denominator = sum_radius * kinetic_limit / continuum_limit
    if not wp.isfinite(diffusive_denominator) or diffusive_denominator <= zero:
        return zero

    diffusive_knudsen = diffusive_knudsen_number_wp(
        radius_i,
        radius_j,
        mass_i,
        mass_j,
        friction_i,
        friction_j,
        potential_ratio,
        temperature,
        boltzmann_constant,
    )
    if not wp.isfinite(diffusive_knudsen) or diffusive_knudsen < zero:
        return zero

    hard_sphere = hard_sphere_transition_wp(diffusive_knudsen)
    if hard_sphere < zero:
        return zero
    dimensionless_kernel = charged_dimensionless_wp(
        model,
        diffusive_knudsen,
        potential_ratio,
        hard_sphere,
    )
    if not wp.isfinite(dimensionless_kernel) or dimensionless_kernel < zero:
        return zero

    result = (
        dimensionless_kernel
        * reduced_friction
        * wp.pow(sum_radius, wp.float64(3.0))
        * kinetic_limit
        * kinetic_limit
        / (reduced_mass * continuum_limit)
    )
    if not wp.isfinite(result) or result <= zero:
        return zero
    return result


@wp.func
def charged_hard_sphere_wp(  # noqa: C901
    radius_i: wp.float64,
    radius_j: wp.float64,
    mass_i: wp.float64,
    mass_j: wp.float64,
    charge_i: wp.float64,
    charge_j: wp.float64,
    temperature: wp.float64,
    pressure: wp.float64,
    boltzmann_constant: wp.float64,
    elementary_charge_value: wp.float64,
    electric_permittivity: wp.float64,
    gas_constant: wp.float64,
    molecular_weight_air: wp.float64,
    ref_viscosity: wp.float64,
    ref_temperature: wp.float64,
    sutherland_constant: wp.float64,
) -> wp.float64:
    """Evaluate the backwards-compatible charged hard-sphere pair rate."""
    return charged_kernel_wp(
        wp.int32(0),
        radius_i,
        radius_j,
        mass_i,
        mass_j,
        charge_i,
        charge_j,
        temperature,
        pressure,
        boltzmann_constant,
        elementary_charge_value,
        electric_permittivity,
        gas_constant,
        molecular_weight_air,
        ref_viscosity,
        ref_temperature,
        sutherland_constant,
    )


@wp.func
def _hard_sphere_over_kn_wp(diffusive_knudsen: wp.float64) -> wp.float64:
    """Evaluate ``H(Kn_D) / Kn_D`` using multiplications with overflow guard.

    Preserves the quartic-term overflow boundary of
    ``hard_sphere_transition_wp`` by returning ``-1.0`` when ``Kn_D > 1e76``
    or when the rational terms are non-finite.
    """
    if diffusive_knudsen > wp.float64(1.0e76):
        return wp.float64(-1.0)
    kn2 = diffusive_knudsen * diffusive_knudsen
    kn3 = kn2 * diffusive_knudsen
    numerator = (
        wp.float64(4.0) * _PI * diffusive_knudsen
        + _HARD_SPHERE_LINEAR * kn2
        + _SQRT_8PI_QUARTIC * kn3
    )
    denominator = (
        wp.float64(1.0)
        + _HARD_SPHERE_DENOMINATOR_LINEAR * diffusive_knudsen
        + _HARD_SPHERE_DENOMINATOR_QUADRATIC * kn2
        + _HARD_SPHERE_QUARTIC * kn3
    )
    if not wp.isfinite(numerator) or not wp.isfinite(denominator):
        return wp.float64(-1.0)
    return numerator / denominator


@wp.func
def _charged_dimensionless_over_kn_zero_phi_wp(
    model: wp.int32,
    kn: wp.float64,
    h_over_kn: wp.float64,
) -> wp.float64:
    """Evaluate ``H_model(Kn_D, phi=0) / Kn_D`` for models 0 through 4.

    Models 0 (hard sphere), 3 (Gopalakrishnan 2012), and 4 (Chahl 2019) reduce
    identically to the hard-sphere transition fit at ``phi == 0``. Model 1
    (Dyachkov 2007) evaluates its exact ``phi -> 0+`` analytic limit
    ``4*pi*Kn_D / (sqrt(2*pi)*Kn_D + 1/(1 + Kn_D))``. Model 2 (Gatti 2008)
    evaluates its exact ``phi == 0`` expression at the minimum attractive
    potential clamp ``1e-16``.
    """
    if model == 0 or model == 3 or model == 4:
        return h_over_kn
    one = wp.float64(1.0)
    if model == 1:
        return (wp.float64(4.0) * _PI * kn) / (
            _SQRT_2PI * kn + one / (one + kn)
        )
    if model == 2:
        x = _GATTI_ZERO_COEFF / kn
        decay = wp.exp(-x)
        first = wp.float64(4.0) * _PI * kn * (one - (one + x) * decay)
        second = _SQRT_8PI * decay
        return first + second
    return h_over_kn


@wp.func
def _charged_dimensionless_over_kn_wp(  # noqa: C901
    model: wp.int32,
    kn: wp.float64,
    phi: wp.float64,
    kinetic: wp.float64,
    continuum: wp.float64,
    h_over_kn: wp.float64,
) -> wp.float64:
    """Evaluate ``H_model(Kn_D, phi) / Kn_D`` reusing Coulomb limits.

    Algebraically equivalent to
    ``charged_dimensionless_wp(model, kn, phi, h_over_kn * kn) / kn`` while
    reusing the caller's ``kinetic`` and ``continuum`` limits and avoiding
    redundant exponential and power evaluations.
    """
    if model == 0:
        return h_over_kn
    one = wp.float64(1.0)
    if model == 1:
        if phi <= wp.float64(0.0):
            return (wp.float64(4.0) * _PI * kn) / (
                _SQRT_2PI * kn + one / (one + kn)
            )
        potential = wp.max(phi, _MIN_ATTRACTIVE_POTENTIAL)
        kin = kinetic
        cont = continuum
        if phi < _MIN_ATTRACTIVE_POTENTIAL:
            kin = coulomb_kinetic_limit_wp(potential)
            cont = coulomb_continuum_limit_wp(potential)
        ratio = kn * kin / cont
        adjustment = one + ratio
        decay = wp.exp(-potential / adjustment)
        term1 = _SQRT_2PI * kn * kin * decay
        x = potential / (adjustment * (wp.float64(2.0) + ratio))
        if x < _FIT_SERIES_THRESHOLD:
            diff = x * (one - x * wp.float64(0.5) + x * x / wp.float64(6.0))
        else:
            diff = one - wp.exp(-x)
        term2 = one + (wp.float64(2.0) + ratio) * ratio * diff
        if potential < _FIT_SERIES_THRESHOLD:
            y = potential / adjustment
            numerator = y * (
                one - y * wp.float64(0.5) + y * y / wp.float64(6.0)
            )
            denominator = potential * (
                one
                - potential * wp.float64(0.5)
                + potential * potential / wp.float64(6.0)
            )
        else:
            numerator = one - decay
            denominator = one - wp.exp(-potential)
        return (wp.float64(4.0) * _PI * kn) / (
            term1 / term2 + numerator / denominator
        )
    if model == 2 and phi >= wp.float64(0.0):
        potential = wp.max(phi, _MIN_ATTRACTIVE_POTENTIAL)
        kin = kinetic
        cont = continuum
        if phi < _MIN_ATTRACTIVE_POTENTIAL:
            kin = coulomb_kinetic_limit_wp(potential)
            cont = coulomb_continuum_limit_wp(potential)
        x = (
            _SQRT_PI
            * cont
            * potential
            * _GATTI_FACTOR
            / (wp.float64(2.0) * kin * kn)
        )
        decay = wp.exp(-x)
        first = wp.float64(4.0) * _PI * kn * (one - (one + x) * decay)
        pot3 = potential * potential * potential
        second = (
            _SQRT_8PI
            * (
                one
                + wp.float64(2.0)
                * _SQRT_PI
                * _GATTI_FACTOR_CUBED
                * cont
                * pot3
                / (wp.float64(9.0) * kin * kin * kn)
            )
            * decay
        )
        return first + second
    if model == 3 and phi > _GOPAL_POTENTIAL_THRESHOLD:
        minimum = wp.max(
            wp.min(kn, wp.float64(1.5) * kn / phi),
            _MIN_ATTRACTIVE_POTENTIAL,
        )
        if minimum < _FIT_TRANSITION_SCALE:
            return (wp.float64(4.0) * _PI * kn) / (
                one + _GOPAL_COEFFICIENT * wp.pow(minimum, _GOPAL_EXPONENT)
            )
    if model == 4 and phi > wp.float64(0.0):
        potential = wp.max(phi, _MIN_CHAHL_POTENTIAL)
        c1 = _CHAHL_EXP_COEFFICIENT * wp.exp(
            -(_CHAHL_EXP_DECAY * potential)
        ) + _CHAHL_LOG_COEFFICIENT * wp.log(one + _CHAHL_LOG_FACTOR * potential)
        c2 = (
            _CHAHL_POWER_COEFFICIENT * wp.pow(potential, _CHAHL_POWER_EXPONENT)
            - _CHAHL_OFFSET
        )
        c3 = -(_CHAHL_SHAPE_SLOPE * potential) + _CHAHL_SHAPE_INTERCEPT
        base = one + c3 * (wp.log(kn) - c1) / _FIT_TRANSITION_SCALE
        power = wp.pow(base, -one / c3)
        correction = (
            (c2 / _FIT_TRANSITION_SCALE) * (power / base) * wp.exp(-power)
        )
        return wp.exp(correction) * h_over_kn
    return h_over_kn


@wp.func
def charged_kernel_from_gas_wp(  # noqa: C901
    model: wp.int32,
    radius_i: wp.float64,
    radius_j: wp.float64,
    mass_i: wp.float64,
    mass_j: wp.float64,
    charge_i: wp.float64,
    charge_j: wp.float64,
    temperature: wp.float64,
    dynamic_viscosity: wp.float64,
    mean_free_path: wp.float64,
    boltzmann_constant: wp.float64,
    elementary_charge_value: wp.float64,
    electric_permittivity: wp.float64,
) -> wp.float64:
    """Calculate a charged Brownian pair rate reusing per-parcel gas properties.

    This algebraically equivalent device helper accepts precomputed per-box
    ``dynamic_viscosity`` [Pa s] and ``mean_free_path`` [m], evaluates particle
    friction inline, takes the exact zero-charge-product branch when
    ``charge_i * charge_j == 0``, and avoids redundant diffusive-Knudsen and
    power evaluations. Invalid, non-finite, non-positive, or overflowed inputs
    and intermediates return exact ``0.0`` matching ``charged_kernel_wp``.

    Args:
        model: Fit identifier, 0=hard sphere, 1=Dyachkov, 2=Gatti,
            3=Gopalakrishnan, 4=Chahl.
        radius_i: Radius of particle i [m]. Must be finite and positive.
        radius_j: Radius of particle j [m]. Must be finite and positive.
        mass_i: Mass of particle i [kg]. Must be finite and positive.
        mass_j: Mass of particle j [kg]. Must be finite and positive.
        charge_i: Signed elementary-charge count of particle i.
        charge_j: Signed elementary-charge count of particle j.
        temperature: Gas temperature [K]. Must be finite and positive.
        dynamic_viscosity: Precomputed gas dynamic viscosity [Pa s].
        mean_free_path: Precomputed gas molecular mean free path [m].
        boltzmann_constant: Boltzmann constant [J/K].
        elementary_charge_value: Elementary-charge magnitude [C].
        electric_permittivity: Vacuum electric permittivity [F/m].

    Returns:
        Finite, non-negative charged pair rate [m³/s], or exact ``0.0`` for
        invalid inputs, overflowed intermediates, or the repulsion cutoff.
    """
    zero = wp.float64(0.0)
    if (
        not wp.isfinite(radius_i)
        or radius_i <= zero
        or not wp.isfinite(radius_j)
        or radius_j <= zero
        or not wp.isfinite(mass_i)
        or mass_i <= zero
        or not wp.isfinite(mass_j)
        or mass_j <= zero
        or not wp.isfinite(charge_i)
        or not wp.isfinite(charge_j)
        or not wp.isfinite(temperature)
        or temperature <= zero
        or not wp.isfinite(dynamic_viscosity)
        or dynamic_viscosity <= zero
        or not wp.isfinite(mean_free_path)
        or mean_free_path <= zero
        or not wp.isfinite(boltzmann_constant)
        or boltzmann_constant <= zero
        or not wp.isfinite(elementary_charge_value)
        or elementary_charge_value <= zero
        or not wp.isfinite(electric_permittivity)
        or electric_permittivity <= zero
    ):
        return zero

    knudsen_i = knudsen_number_wp(mean_free_path, radius_i)
    knudsen_j = knudsen_number_wp(mean_free_path, radius_j)
    if (
        not wp.isfinite(knudsen_i)
        or knudsen_i <= zero
        or not wp.isfinite(knudsen_j)
        or knudsen_j <= zero
    ):
        return zero

    slip_i = cunningham_slip_correction_wp(knudsen_i)
    slip_j = cunningham_slip_correction_wp(knudsen_j)
    if (
        not wp.isfinite(slip_i)
        or slip_i <= zero
        or not wp.isfinite(slip_j)
        or slip_j <= zero
    ):
        return zero

    friction_i = friction_factor_wp(radius_i, dynamic_viscosity, slip_i)
    friction_j = friction_factor_wp(radius_j, dynamic_viscosity, slip_j)
    if (
        not wp.isfinite(friction_i)
        or friction_i <= zero
        or not wp.isfinite(friction_j)
        or friction_j <= zero
    ):
        return zero

    sum_radius = radius_i + radius_j
    if not wp.isfinite(sum_radius) or sum_radius <= zero:
        return zero

    reduced_mass = reduced_value_wp(mass_i, mass_j)
    reduced_friction = reduced_value_wp(friction_i, friction_j)
    if (
        not wp.isfinite(reduced_mass)
        or reduced_mass <= zero
        or not wp.isfinite(reduced_friction)
        or reduced_friction <= zero
    ):
        return zero

    thermal_mass_product = boltzmann_constant * temperature * reduced_mass
    if not wp.isfinite(thermal_mass_product) or thermal_mass_product <= zero:
        return zero

    sum_radius_cubed = sum_radius * sum_radius * sum_radius
    if not wp.isfinite(sum_radius_cubed) or sum_radius_cubed <= zero:
        return zero

    charge_product = charge_i * charge_j
    if charge_product == zero:
        diffusive_knudsen = (
            wp.sqrt(thermal_mass_product) / reduced_friction
        ) / sum_radius
        if not wp.isfinite(diffusive_knudsen) or diffusive_knudsen <= zero:
            return zero
        h_over_kn = _hard_sphere_over_kn_wp(diffusive_knudsen)
        if h_over_kn < zero:
            return zero
        dim_over_kn = _charged_dimensionless_over_kn_zero_phi_wp(
            model, diffusive_knudsen, h_over_kn
        )
        dimensionless_kernel = dim_over_kn * diffusive_knudsen
        if not wp.isfinite(dimensionless_kernel) or dimensionless_kernel < zero:
            return zero
        result = (
            dimensionless_kernel
            * reduced_friction
            * sum_radius_cubed
            / reduced_mass
        )
        if not wp.isfinite(result) or result <= zero:
            return zero
        return result

    potential_ratio = coulomb_potential_ratio_wp(
        radius_i,
        radius_j,
        charge_i,
        charge_j,
        temperature,
        boltzmann_constant,
        elementary_charge_value,
        electric_permittivity,
    )
    if not wp.isfinite(potential_ratio):
        return zero

    kinetic_limit = coulomb_kinetic_limit_wp(potential_ratio)
    if not wp.isfinite(kinetic_limit) or kinetic_limit < _KINETIC_LIMIT_CUTOFF:
        return zero
    continuum_limit = coulomb_continuum_limit_wp(potential_ratio)
    if not wp.isfinite(continuum_limit) or continuum_limit <= zero:
        return zero
    diffusive_denominator = sum_radius * kinetic_limit / continuum_limit
    if not wp.isfinite(diffusive_denominator) or diffusive_denominator <= zero:
        return zero

    diffusive_knudsen = (
        wp.sqrt(thermal_mass_product) / reduced_friction
    ) / diffusive_denominator
    if not wp.isfinite(diffusive_knudsen) or diffusive_knudsen <= zero:
        return zero

    h_over_kn = _hard_sphere_over_kn_wp(diffusive_knudsen)
    if h_over_kn < zero:
        return zero
    dim_over_kn = _charged_dimensionless_over_kn_wp(
        model,
        diffusive_knudsen,
        potential_ratio,
        kinetic_limit,
        continuum_limit,
        h_over_kn,
    )
    dimensionless_kernel = dim_over_kn * diffusive_knudsen
    if not wp.isfinite(dimensionless_kernel) or dimensionless_kernel < zero:
        return zero

    result = (
        dimensionless_kernel
        * reduced_friction
        * sum_radius_cubed
        * kinetic_limit
        * kinetic_limit
        / (reduced_mass * continuum_limit)
    )
    if not wp.isfinite(result) or result <= zero:
        return zero
    return result


@wp.func
def charged_kernel_from_transport_wp(  # noqa: C901
    model: wp.int32,
    radius_i: wp.float64,
    radius_j: wp.float64,
    diffusivity_i: wp.float64,
    diffusivity_j: wp.float64,
    speed_i: wp.float64,
    speed_j: wp.float64,
    charge_i: wp.float64,
    charge_j: wp.float64,
    coulomb_denom_scale: wp.float64,
    charge_scale: wp.float64,
) -> wp.float64:
    """Calculate a charged Brownian pair rate from precomputed slot transport.

    Reuses per-slot ``radius`` [m], Stokes-Einstein ``diffusivity`` [m²/s], and
    mean thermal ``speed`` [m/s] alongside per-box ``coulomb_denom_scale =
    4 * pi * epsilon_0 * k_B * T`` [F J/m] and ``charge_scale = e**2`` [C²].
    Because ``D_i + D_j = k_B T / f_red`` and
    ``c_i**2 + c_j**2 = 8 k_B T / (pi m_red)``, the pair diffusive Knudsen
    number and dimensional kernel satisfy the exact algebraic identities:

    - ``Kn_D = sqrt(8/pi) * (D_i + D_j) / ((r_i + r_j) * sqrt(c_i**2 + c_j**2))
      * (Gamma_c / Gamma_k)``
    - ``K = (H(Kn_D, phi) / Kn_D) * sqrt(pi/8) * (r_i + r_j)**2
      * sqrt(c_i**2 + c_j**2) * Gamma_k``

    Zero charge product (``charge_i * charge_j == 0``) skips Coulomb ratio and
    enhancement evaluations and applies the exact ``phi == 0`` limit for the
    selected model. Outside the qualified normal finite range or on any
    overflow/underflow boundary, returns negative sentinel ``-1.0`` so callers
    fall back to ``charged_kernel_from_gas_wp`` or ``charged_kernel_wp``.

    Args:
        model: Fit identifier, 0=hard sphere, 1=Dyachkov, 2=Gatti,
            3=Gopalakrishnan, 4=Chahl.
        radius_i: Particle i radius [m].
        radius_j: Particle j radius [m].
        diffusivity_i: Particle i Brownian diffusivity [m²/s].
        diffusivity_j: Particle j Brownian diffusivity [m²/s].
        speed_i: Particle i mean thermal speed [m/s].
        speed_j: Particle j mean thermal speed [m/s].
        charge_i: Signed elementary-charge count of particle i.
        charge_j: Signed elementary-charge count of particle j.
        coulomb_denom_scale: Precomputed ``4 * pi * epsilon_0 * k_B * T``.
        charge_scale: Precomputed ``e**2`` [C²].

    Returns:
        Finite non-negative charged pair rate [m³/s], exact ``0.0`` when the
        kinetic repulsion cutoff applies, or ``-1.0`` when the caller must fall
        back to the general pair-rate helper.
    """
    zero = wp.float64(0.0)
    fallback = wp.float64(-1.0)
    sum_r = radius_i + radius_j
    sum_d = diffusivity_i + diffusivity_j
    speed_sq = speed_i * speed_i + speed_j * speed_j
    if (
        not (
            wp.min(radius_i, radius_j) > _QUALIFIED_RADIUS_MIN
            and sum_r < _QUALIFIED_RADIUS_MAX
            and wp.min(diffusivity_i, diffusivity_j) > _QUALIFIED_SCALE_MIN
            and sum_d < _QUALIFIED_SCALE_MAX
            and wp.min(speed_i, speed_j) > wp.float64(1.0e-50)
            and speed_sq < _QUALIFIED_SCALE_MAX
            and coulomb_denom_scale > zero
            and charge_scale > zero
        )
        or not wp.isfinite(charge_i)
        or not wp.isfinite(charge_j)
    ):
        return fallback

    speed_rel = wp.sqrt(speed_sq)
    sum_r_sq = sum_r * sum_r
    charge_product = charge_i * charge_j

    if charge_product == zero:
        kn = _SQRT_8_OVER_PI * sum_d / (sum_r * speed_rel)
        if not wp.isfinite(kn) or kn <= zero:
            return fallback
        h_over_kn = _hard_sphere_over_kn_wp(kn)
        if h_over_kn < zero:
            return fallback
        dim_over_kn = _charged_dimensionless_over_kn_zero_phi_wp(
            model, kn, h_over_kn
        )
        if not wp.isfinite(dim_over_kn) or dim_over_kn < zero:
            return fallback
        result = dim_over_kn * _SQRT_PI_OVER_8 * sum_r_sq * speed_rel
        if not wp.isfinite(result) or result <= zero:
            return fallback
        return result

    if not wp.isfinite(charge_product):
        phi = (
            wp.float64(200.0)
            if charge_i * charge_j < zero
            else wp.float64(-200.0)
        )
    else:
        numerator = -charge_product * charge_scale
        denominator = coulomb_denom_scale * sum_r
        if (
            not wp.isfinite(numerator)
            or not wp.isfinite(denominator)
            or denominator <= zero
        ):
            return fallback
        phi = numerator / denominator
        if not wp.isfinite(phi):
            phi = (
                wp.float64(200.0)
                if charge_product < zero
                else wp.float64(-200.0)
            )
        else:
            phi = wp.max(wp.min(phi, wp.float64(200.0)), wp.float64(-200.0))

    kinetic_limit = coulomb_kinetic_limit_wp(phi)
    if not wp.isfinite(kinetic_limit) or kinetic_limit < _KINETIC_LIMIT_CUTOFF:
        return zero
    continuum_limit = coulomb_continuum_limit_wp(phi)
    if not wp.isfinite(continuum_limit) or continuum_limit <= zero:
        return fallback

    denom = sum_r * speed_rel * kinetic_limit
    if not wp.isfinite(denom) or denom <= zero:
        return fallback
    kn = _SQRT_8_OVER_PI * sum_d * continuum_limit / denom
    if not wp.isfinite(kn) or kn <= zero:
        return fallback

    h_over_kn = _hard_sphere_over_kn_wp(kn)
    if h_over_kn < zero:
        return fallback
    dim_over_kn = _charged_dimensionless_over_kn_wp(
        model, kn, phi, kinetic_limit, continuum_limit, h_over_kn
    )
    if not wp.isfinite(dim_over_kn) or dim_over_kn < zero:
        return fallback

    result = (
        dim_over_kn * _SQRT_PI_OVER_8 * sum_r_sq * speed_rel * kinetic_limit
    )
    if not wp.isfinite(result) or result <= zero:
        return fallback
    return result
