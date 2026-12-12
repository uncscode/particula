"""Native device encounter rates for two wet statistical quadrature members."""

from typing import no_type_check

import warp as wp

from particula.gpu.dynamics.coagulation_funcs import (
    brownian_diffusivity_wp,
    brownian_kernel_pair_wp,
    charged_kernel_from_gas_wp,
    g_collection_term_wp,
    kinematic_viscosity_wp,
    particle_mean_free_path_wp,
    sedimentation_sp2016_pair_rate_wp,
    turbulent_shear_st1956_pair_rate_wp,
)
from particula.gpu.dynamics.van_der_waals import CaptureData, capture_pair_wp
from particula.gpu.kernels._coagulation_config import (
    BROWNIAN_MECHANISM_FLAG,
    CHARGED_HARD_SPHERE_MECHANISM_FLAG,
    SEDIMENTATION_SP2016_MECHANISM_FLAG,
    TURBULENT_SHEAR_ST1956_MECHANISM_FLAG,
    VAN_DER_WAALS_MECHANISM_FLAG,
)
from particula.gpu.kernels.coagulation import (
    _checked_positive_finite_add,
    _sanitize_positive_finite,
    _total_pair_rate,
)
from particula.gpu.properties.gas_properties import (
    dynamic_viscosity_wp,
    molecule_mean_free_path_wp,
)
from particula.gpu.properties.particle_properties import (
    aerodynamic_mobility_wp,
    cunningham_slip_correction_wp,
    knudsen_number_wp,
    mean_thermal_speed_wp,
    settling_velocity_stokes_from_transport_wp,
)
from particula.util import constants

_GAS_CONSTANT = wp.constant(wp.float64(constants.GAS_CONSTANT))
_BOLTZMANN = wp.constant(wp.float64(constants.BOLTZMANN_CONSTANT))
_AIR_MOLAR_MASS = wp.constant(wp.float64(constants.MOLECULAR_WEIGHT_AIR))
_REF_VISCOSITY = wp.constant(wp.float64(constants.REF_VISCOSITY_AIR_STP))
_REF_TEMPERATURE = wp.constant(wp.float64(constants.REF_TEMPERATURE_STP))
_SUTHERLAND = wp.constant(wp.float64(constants.SUTHERLAND_CONSTANT))
_CHARGE = wp.constant(wp.float64(constants.ELEMENTARY_CHARGE_VALUE))
_PERMITTIVITY = wp.constant(wp.float64(constants.ELECTRIC_PERMITTIVITY))
_SPHERE_VOLUME = wp.constant(wp.float64(4.1887902047863905))


@no_type_check
@wp.func
def _member_transport(
    mechanism_mask: wp.int32,
    radius: wp.float64,
    mass: wp.float64,
    temperature: wp.float64,
    viscosity: wp.float64,
    mean_free_path: wp.float64,
    settling_density: wp.float64,
):
    """Return diffusivity, collection length, thermal and settling speeds."""
    diffusivity = wp.float64(0.0)
    collection_length = wp.float64(0.0)
    thermal_speed = wp.float64(0.0)
    settling_speed = wp.float64(0.0)
    if mechanism_mask & (
        BROWNIAN_MECHANISM_FLAG | VAN_DER_WAALS_MECHANISM_FLAG
    ):
        slip = cunningham_slip_correction_wp(
            knudsen_number_wp(mean_free_path, radius)
        )
        mobility = aerodynamic_mobility_wp(radius, slip, viscosity)
        diffusivity = brownian_diffusivity_wp(temperature, mobility, _BOLTZMANN)
        if mechanism_mask & BROWNIAN_MECHANISM_FLAG:
            thermal_speed = mean_thermal_speed_wp(mass, temperature, _BOLTZMANN)
            flight_length = particle_mean_free_path_wp(
                diffusivity, thermal_speed
            )
            collection_length = g_collection_term_wp(flight_length, radius)
    if mechanism_mask & SEDIMENTATION_SP2016_MECHANISM_FLAG:
        density = settling_density
        if density == wp.float64(0.0):
            density = mass / (_SPHERE_VOLUME * radius * radius * radius)
        settling_speed = settling_velocity_stokes_from_transport_wp(
            radius, density, viscosity, mean_free_path
        )
    return diffusivity, collection_length, thermal_speed, settling_speed


@no_type_check
@wp.func
def pair_statistical_rate(
    mechanism_mask: wp.int32,
    radius_first: wp.float64,
    radius_second: wp.float64,
    mass_first: wp.float64,
    mass_second: wp.float64,
    charge_first: wp.float64,
    charge_second: wp.float64,
    temperature: wp.float64,
    pressure: wp.float64,
    turbulent_dissipation: wp.float64,
    fluid_density: wp.float64,
    settling_density: wp.float64,
    capture: CaptureData,
):
    """Evaluate a native encounter rate (m³/s) for two occupied wet members.

    Radii (m), masses (kg) and charges (elementary units) come from the same
    jointly sampled states. The mask encodes the charged model above bit 7.
    Temperature (K), pressure (Pa), dissipation (m²/s³) and air density
    (kg/m³) belong to the parcel. Zero settling density selects each member's
    effective density. A positive value supplies the box mean (kg/m³).
    Dispersion uses the bound material table and returns a negative sentinel
    outside its domain. The event owner must reject that trial. Pair counts
    and air volume are applied by the event sampler.
    """
    viscosity = dynamic_viscosity_wp(
        temperature, _REF_VISCOSITY, _REF_TEMPERATURE, _SUTHERLAND
    )
    mean_free_path = molecule_mean_free_path_wp(
        _AIR_MOLAR_MASS, temperature, pressure, viscosity, _GAS_CONSTANT
    )
    diffusion_first, collection_first, speed_first, settling_first = (
        _member_transport(
            mechanism_mask,
            radius_first,
            mass_first,
            temperature,
            viscosity,
            mean_free_path,
            settling_density,
        )
    )
    diffusion_second, collection_second, speed_second, settling_second = (
        _member_transport(
            mechanism_mask,
            radius_second,
            mass_second,
            temperature,
            viscosity,
            mean_free_path,
            settling_density,
        )
    )
    rate = _total_pair_rate(
        mechanism_mask,
        radius_first,
        radius_second,
        diffusion_first,
        diffusion_second,
        collection_first,
        collection_second,
        speed_first,
        speed_second,
        settling_first,
        settling_second,
        turbulent_dissipation,
        kinematic_viscosity_wp(viscosity, fluid_density),
        mass_first,
        mass_second,
        charge_first,
        charge_second,
        temperature,
        pressure,
        _BOLTZMANN,
        _CHARGE,
        _PERMITTIVITY,
        _GAS_CONSTANT,
        _AIR_MOLAR_MASS,
        _REF_VISCOSITY,
        _REF_TEMPERATURE,
        _SUTHERLAND,
    )
    if mechanism_mask & VAN_DER_WAALS_MECHANISM_FLAG:
        dispersion = capture_pair_wp(
            capture,
            radius_first,
            radius_second,
            mass_first,
            mass_second,
            charge_first,
            charge_second,
            diffusion_first + diffusion_second,
            temperature,
        )
        if dispersion < wp.float64(0.0):
            return wp.float64(-1.0)
        rate += dispersion
    return rate


@no_type_check
@wp.func
def pair_statistical_rate_for_mode(  # noqa: C901
    mechanism_mask: wp.int32,
    radius_first: wp.float64,
    radius_second: wp.float64,
    mass_first: wp.float64,
    mass_second: wp.float64,
    charge_first: wp.float64,
    charge_second: wp.float64,
    temperature: wp.float64,
    pressure: wp.float64,
    turbulent_dissipation: wp.float64,
    fluid_density: wp.float64,
    settling_density: wp.float64,
    capture: CaptureData,
    use_optimized: wp.int32,
):
    """Evaluate a statistical pair encounter rate for the requested mode.

    When ``use_optimized == 0``, delegates verbatim to ``pair_statistical_rate``
    (textbook reference path). When ``use_optimized != 0``, reuses the parcel's
    dynamic viscosity and molecular mean free path inside
    ``charged_kernel_from_gas_wp`` with exact per-model zero-charge-product
    limits.
    """
    if use_optimized == wp.int32(0):
        return pair_statistical_rate(
            mechanism_mask,
            radius_first,
            radius_second,
            mass_first,
            mass_second,
            charge_first,
            charge_second,
            temperature,
            pressure,
            turbulent_dissipation,
            fluid_density,
            settling_density,
            capture,
        )
    viscosity = dynamic_viscosity_wp(
        temperature, _REF_VISCOSITY, _REF_TEMPERATURE, _SUTHERLAND
    )
    mean_free_path = molecule_mean_free_path_wp(
        _AIR_MOLAR_MASS, temperature, pressure, viscosity, _GAS_CONSTANT
    )
    diffusion_first, collection_first, speed_first, settling_first = (
        _member_transport(
            mechanism_mask,
            radius_first,
            mass_first,
            temperature,
            viscosity,
            mean_free_path,
            settling_density,
        )
    )
    diffusion_second, collection_second, speed_second, settling_second = (
        _member_transport(
            mechanism_mask,
            radius_second,
            mass_second,
            temperature,
            viscosity,
            mean_free_path,
            settling_density,
        )
    )
    rate = wp.float64(0.0)
    if mechanism_mask & wp.int32(BROWNIAN_MECHANISM_FLAG):
        component_rate = _sanitize_positive_finite(
            brownian_kernel_pair_wp(
                radius_first,
                radius_second,
                diffusion_first,
                diffusion_second,
                collection_first,
                collection_second,
                speed_first,
                speed_second,
                wp.float64(1.0),
            )
        )
        accumulated = _checked_positive_finite_add(rate, component_rate)
        if (
            rate > wp.float64(0.0)
            and component_rate > wp.float64(0.0)
            and accumulated <= wp.float64(0.0)
        ):
            rate = wp.float64(0.0)
        else:
            rate = accumulated
    if mechanism_mask & wp.int32(CHARGED_HARD_SPHERE_MECHANISM_FLAG):
        component_rate = _sanitize_positive_finite(
            charged_kernel_from_gas_wp(
                wp.int32(mechanism_mask) >> wp.int32(8),
                radius_first,
                radius_second,
                mass_first,
                mass_second,
                charge_first,
                charge_second,
                temperature,
                viscosity,
                mean_free_path,
                _BOLTZMANN,
                _CHARGE,
                _PERMITTIVITY,
            )
        )
        accumulated = _checked_positive_finite_add(rate, component_rate)
        if (
            rate > wp.float64(0.0)
            and component_rate > wp.float64(0.0)
            and accumulated <= wp.float64(0.0)
        ):
            return wp.float64(0.0)
        rate = accumulated
    if mechanism_mask & wp.int32(SEDIMENTATION_SP2016_MECHANISM_FLAG):
        component_rate = _sanitize_positive_finite(
            sedimentation_sp2016_pair_rate_wp(
                radius_first,
                radius_second,
                settling_first,
                settling_second,
            )
        )
        accumulated = _checked_positive_finite_add(rate, component_rate)
        if (
            rate > wp.float64(0.0)
            and component_rate > wp.float64(0.0)
            and accumulated <= wp.float64(0.0)
        ):
            return wp.float64(0.0)
        rate = accumulated
    if mechanism_mask & wp.int32(TURBULENT_SHEAR_ST1956_MECHANISM_FLAG):
        component_rate = _sanitize_positive_finite(
            turbulent_shear_st1956_pair_rate_wp(
                radius_first,
                radius_second,
                turbulent_dissipation,
                kinematic_viscosity_wp(viscosity, fluid_density),
            )
        )
        accumulated = _checked_positive_finite_add(rate, component_rate)
        if (
            rate > wp.float64(0.0)
            and component_rate > wp.float64(0.0)
            and accumulated <= wp.float64(0.0)
        ):
            return wp.float64(0.0)
        rate = accumulated
    if mechanism_mask & VAN_DER_WAALS_MECHANISM_FLAG:
        dispersion = capture_pair_wp(
            capture,
            radius_first,
            radius_second,
            mass_first,
            mass_second,
            charge_first,
            charge_second,
            diffusion_first + diffusion_second,
            temperature,
        )
        if dispersion < wp.float64(0.0):
            return wp.float64(-1.0)
        rate += dispersion
    return rate
