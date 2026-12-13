"""Optimized fused and tiled kernels for fixed-step GPU condensation.

Implements ``algorithm_mode="optimized"`` for discrete, particle-resolved,
and statistical-node condensation while preserving the four-substep physical
model, inventory conservation, rounded-transfer reconciliation, and CUDA graph
capture compatibility.
"""

# mypy: disable-error-code="valid-type"

import math
from typing import Any, no_type_check

import warp as wp

import particula.util.constants as constants
from particula.gpu.dynamics.condensation_funcs import (
    _mass_transfer_rate_latent_heat_wp,
    _thermal_conductivity_wp,
    first_order_mass_transport_k_wp,
    mass_transfer_rate_wp,
    water_activity_ideal_wp,
    water_activity_kappa_wp,
)
from particula.gpu.kernels._population_validation import native_slot_density
from particula.gpu.kernels.condensation import (
    _MIN_NATIVE_RADIUS,
    _MOLECULAR_WEIGHT_AIR,
    ACTIVITY_MODE_BAT,
    ACTIVITY_MODE_IDEAL,
    SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED,
    binary_activity_wp,
)
from particula.gpu.properties.particle_properties import (
    aerodynamic_mobility_wp,
    cunningham_slip_correction_wp,
    diffusion_coefficient_wp,
    kelvin_term_wp,
    knudsen_number_wp,
    vapor_transition_correction_wp,
)

wp.set_module_options({"enable_backward": False})

BLOCK_DIM = 256
_GAS_R = wp.constant(wp.float64(constants.GAS_CONSTANT))
_KB = wp.constant(wp.float64(constants.BOLTZMANN_CONSTANT))
_INV_SPHERE = wp.constant(wp.float64(3.0 / (4.0 * math.pi)))


@no_type_check
@wp.kernel
def _prepare_sqrt_air_molar_kernel(
    molar_mass: wp.array(dtype=wp.float64),
    sqrt_air_over_molar_mass: wp.array(dtype=wp.float64),
):
    """Precompute sqrt(M_air / M_g) once per gas species at setup."""
    g = wp.tid()
    mm = molar_mass[g]
    sqrt_air_over_molar_mass[g] = (
        wp.sqrt(_MOLECULAR_WEIGHT_AIR / mm)
        if mm > wp.float64(0.0)
        else wp.float64(0.0)
    )


@no_type_check
@wp.kernel
def _fused_proposal_isothermal_kernel(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    vapor_pressure: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    sqrt_air_over_molar_mass: wp.array(dtype=wp.float64),
    surface_tension: wp.array(dtype=wp.float64),
    activity_parameters: wp.array(dtype=wp.float64),
    molar_mass_reference: wp.array(dtype=wp.float64),
    effective_surface_tension: wp.array2d(dtype=wp.float64),
    activity_enabled: wp.int32,
    activity_mode: wp.int32,
    surface_tension_mode: wp.int32,
    water_species_index: wp.int32,
    mass_accommodation: wp.array(dtype=wp.float64),
    diffusion_coefficient_vapor: wp.array(dtype=wp.float64),
    dynamic_viscosity: wp.array(dtype=wp.float64),
    mean_free_path: wp.array(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    time_step: wp.float64,
    work_mass_transfer: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    gas_partitioning: wp.array2d(dtype=wp.int32),
    particle_to_gas: wp.array(dtype=wp.int32),
    kelvin_density: wp.float64,
):
    """Register-lean isothermal proposal with wp.cbrt and single-pass kappa."""
    box_idx, particle_idx = wp.tid()
    n_species = masses.shape[2]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if concentration[box_idx, particle_idx] == zero:
        for p in range(n_species):
            work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    total_volume = zero
    total_mass = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    is_kappa = (
        activity_enabled == wp.int32(1)
        and activity_mode != wp.int32(3)
        and activity_mode != ACTIVITY_MODE_IDEAL
    )
    wi = int(water_species_index)
    for p in range(n_species):
        sm = masses[box_idx, particle_idx, p]
        sv = sm / density[p]
        total_mass += sm
        total_volume += sv
        if is_kappa:
            if p == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += activity_parameters[p] * sv
    if total_volume <= zero:
        for p in range(n_species):
            work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    radius = wp.max(wp.cbrt(total_volume * _INV_SPHERE), _MIN_NATIVE_RADIUS)
    effective_density = total_mass / total_volume
    if effective_density <= zero:
        effective_density = density[0]
    if kelvin_density > zero:
        effective_density = kelvin_density

    temperature_value = temperature[box_idx]
    mean_free_path_value = mean_free_path[box_idx]
    knudsen_number = knudsen_number_wp(mean_free_path_value, radius)
    rt = _GAS_R * temperature_value
    inv_rt = one / rt
    inv_rho_rt = (wp.float64(2.0) * inv_rt) / effective_density

    water_act = zero
    if is_kappa and water_vol > zero:
        water_act = (
            one if solute_vol == zero else one / (one + kappa_vol / water_vol)
        )

    particle_diff_computed = int(0)
    diffusion_coefficient_particle = zero

    for species_idx in range(n_species):
        gas_idx = int(particle_to_gas[species_idx])
        if gas_idx < 0 or gas_partitioning[box_idx, gas_idx] != wp.int32(1):
            work_mass_transfer[box_idx, particle_idx, species_idx] = zero
            candidate[box_idx, particle_idx, species_idx] = zero
            continue
        mm = molar_mass[gas_idx]
        vapor_knudsen = knudsen_number * sqrt_air_over_molar_mass[gas_idx]
        transition = vapor_transition_correction_wp(
            vapor_knudsen, mass_accommodation[gas_idx]
        )
        diffusion_value = diffusion_coefficient_vapor[gas_idx]
        if diffusion_value <= zero:
            if particle_diff_computed == 0:
                slip = cunningham_slip_correction_wp(knudsen_number)
                mob = aerodynamic_mobility_wp(
                    radius, slip, dynamic_viscosity[box_idx]
                )
                diffusion_coefficient_particle = diffusion_coefficient_wp(
                    temperature_value, mob, _KB
                )
                particle_diff_computed = int(1)
            diffusion_value = diffusion_coefficient_particle
        mass_transport = first_order_mass_transport_k_wp(
            radius, transition, diffusion_value
        )
        tension = surface_tension[species_idx]
        if surface_tension_mode == SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED:
            tension = effective_surface_tension[box_idx, particle_idx]
        kelvin_radius = tension * mm * inv_rho_rt
        kelvin_term = kelvin_term_wp(radius, kelvin_radius)
        partial_pressure_gas = gas_concentration[box_idx, gas_idx] * (rt / mm)
        activity_factor = one
        if activity_enabled == wp.int32(1):
            if activity_mode == wp.int32(3):
                activity_factor = activity_parameters[
                    (box_idx * masses.shape[1] + particle_idx) * n_species
                    + species_idx
                ]
            elif species_idx == water_species_index:
                if activity_mode == ACTIVITY_MODE_IDEAL:
                    activity_factor = water_activity_ideal_wp(
                        masses,
                        molar_mass_reference,
                        box_idx,
                        particle_idx,
                        wi,
                    )
                else:
                    activity_factor = water_act
        surface_vapor_pressure = (
            activity_factor * vapor_pressure[box_idx, gas_idx] * kelvin_term
        )
        pressure_delta = partial_pressure_gas - surface_vapor_pressure
        mass_rate = (mass_transport * pressure_delta * mm) * inv_rt
        val = mass_rate * time_step
        work_mass_transfer[box_idx, particle_idx, species_idx] = val
        if val < zero:
            mass = masses[box_idx, particle_idx, species_idx]
            if -val > mass:
                val = -mass
        candidate[box_idx, particle_idx, species_idx] = val


@no_type_check
@wp.kernel
def _fused_proposal_gate_bound_kernel(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    vapor_pressure: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    sqrt_air_over_molar_mass: wp.array(dtype=wp.float64),
    surface_tension: wp.array(dtype=wp.float64),
    activity_parameters: wp.array(dtype=wp.float64),
    molar_mass_reference: wp.array(dtype=wp.float64),
    effective_surface_tension: wp.array2d(dtype=wp.float64),
    activity_enabled: wp.int32,
    activity_mode: wp.int32,
    surface_tension_mode: wp.int32,
    water_species_index: wp.int32,
    mass_accommodation: wp.array(dtype=wp.float64),
    diffusion_coefficient_vapor: wp.array(dtype=wp.float64),
    latent_heat: wp.array(dtype=wp.float64),
    latent_heat_enabled: wp.int32,
    dynamic_viscosity: wp.array(dtype=wp.float64),
    mean_free_path: wp.array(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    time_step: wp.float64,
    work_mass_transfer: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    gas_partitioning: wp.array2d(dtype=wp.int32),
    particle_to_gas: wp.array(dtype=wp.int32),
    kelvin_density: wp.float64,
):
    """Evaluate raw proposal, gate disabled lanes, and bound evaporation.

    Skips particle slip/mobility/diffusivity when vapor diffusivity is positive,
    skips unmapped or non-partitioning species before transcendental Kelvin and
    activity evaluations, and hoists ``1 / (R * T)`` per particle.
    """
    box_idx, particle_idx = wp.tid()
    n_species = masses.shape[2]
    zero = wp.float64(0.0)
    if concentration[box_idx, particle_idx] == zero:
        for p in range(n_species):
            work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    total_volume = zero
    total_mass = zero
    for p in range(n_species):
        sm = masses[box_idx, particle_idx, p]
        total_mass += sm
        total_volume += sm / density[p]
    if total_volume <= zero:
        for p in range(n_species):
            work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    radius = wp.max(wp.cbrt(total_volume * _INV_SPHERE), _MIN_NATIVE_RADIUS)
    effective_density = total_mass / total_volume
    if effective_density <= zero:
        effective_density = density[0]
    if kelvin_density > zero:
        effective_density = kelvin_density

    temperature_value = temperature[box_idx]
    mean_free_path_value = mean_free_path[box_idx]
    knudsen_number = knudsen_number_wp(mean_free_path_value, radius)
    rt = _GAS_R * temperature_value
    inv_rho_rt = wp.float64(2.0) / (effective_density * rt)

    particle_diff_computed = int(0)
    diffusion_coefficient_particle = zero
    thermal_conductivity = zero
    if latent_heat_enabled == wp.int32(1):
        thermal_conductivity = _thermal_conductivity_wp(temperature_value)

    for species_idx in range(n_species):
        gas_idx = int(particle_to_gas[species_idx])
        if gas_idx < 0 or gas_partitioning[box_idx, gas_idx] != wp.int32(1):
            work_mass_transfer[box_idx, particle_idx, species_idx] = zero
            candidate[box_idx, particle_idx, species_idx] = zero
            continue
        mm = molar_mass[gas_idx]
        vapor_knudsen = knudsen_number * sqrt_air_over_molar_mass[gas_idx]
        transition = vapor_transition_correction_wp(
            vapor_knudsen, mass_accommodation[gas_idx]
        )
        diffusion_value = diffusion_coefficient_vapor[gas_idx]
        if diffusion_value <= zero:
            if particle_diff_computed == 0:
                slip = cunningham_slip_correction_wp(knudsen_number)
                mob = aerodynamic_mobility_wp(
                    radius, slip, dynamic_viscosity[box_idx]
                )
                diffusion_coefficient_particle = diffusion_coefficient_wp(
                    temperature_value, mob, _KB
                )
                particle_diff_computed = int(1)
            diffusion_value = diffusion_coefficient_particle
        mass_transport = first_order_mass_transport_k_wp(
            radius, transition, diffusion_value
        )
        tension = surface_tension[species_idx]
        if surface_tension_mode == SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED:
            tension = effective_surface_tension[box_idx, particle_idx]
        kelvin_radius = tension * mm * inv_rho_rt
        kelvin_term = kelvin_term_wp(radius, kelvin_radius)
        partial_pressure_gas = gas_concentration[box_idx, gas_idx] * (rt / mm)
        activity_factor = wp.float64(1.0)
        if activity_enabled == wp.int32(1):
            if activity_mode == wp.int32(3):
                activity_factor = activity_parameters[
                    (box_idx * masses.shape[1] + particle_idx) * n_species
                    + species_idx
                ]
            elif activity_mode == ACTIVITY_MODE_BAT:
                organic = (
                    masses[box_idx, particle_idx, 1] / molar_mass_reference[1]
                )
                water = (
                    masses[box_idx, particle_idx, 0] / molar_mass_reference[0]
                )
                activity_factor = binary_activity_wp(
                    activity_parameters,
                    organic / (water + organic),
                    species_idx,
                )
            elif species_idx == water_species_index:
                water_idx_int = int(water_species_index)
                if activity_mode == ACTIVITY_MODE_IDEAL:
                    activity_factor = water_activity_ideal_wp(
                        masses,
                        molar_mass_reference,
                        box_idx,
                        particle_idx,
                        water_idx_int,
                    )
                else:
                    activity_factor = water_activity_kappa_wp(
                        masses,
                        density,
                        activity_parameters,
                        box_idx,
                        particle_idx,
                        water_idx_int,
                    )
        surface_vapor_pressure = (
            activity_factor * vapor_pressure[box_idx, gas_idx] * kelvin_term
        )
        pressure_delta = partial_pressure_gas - surface_vapor_pressure
        species_latent_heat = zero
        if latent_heat_enabled == wp.int32(1):
            species_latent_heat = latent_heat[gas_idx]
        if species_latent_heat == zero:
            mass_rate = mass_transfer_rate_wp(
                pressure_delta,
                mass_transport,
                temperature_value,
                mm,
                _GAS_R,
            )
        else:
            mass_rate = _mass_transfer_rate_latent_heat_wp(
                pressure_delta,
                mass_transport,
                temperature_value,
                mm,
                species_latent_heat,
                thermal_conductivity,
                surface_vapor_pressure,
                diffusion_value,
                _GAS_R,
            )
        val = mass_rate * time_step
        work_mass_transfer[box_idx, particle_idx, species_idx] = val
        if val < zero:
            mass = masses[box_idx, particle_idx, species_idx]
            if -val > mass:
                val = -mass
        candidate[box_idx, particle_idx, species_idx] = val


@no_type_check
@wp.kernel
def _tiled_scale_finalize_apply_couple(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float64),
    demand: wp.array2d(dtype=wp.float64),
    release: wp.array2d(dtype=wp.float64),
    scale: wp.array2d(dtype=wp.float64),
    finalized: wp.array3d(dtype=wp.float64),
    total_mass_transfer: wp.array3d(dtype=wp.float64),
    gas_delta: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Fused reduce, scale, finalize, reconcile, apply, and gas coupling."""
    box, g, tid = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    bdim = wp.block_dim()
    p = gas_to_particle[g]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if p < 0:
        if tid == 0:
            demand[box, g] = zero
            release[box, g] = zero
            scale[box, g] = one
            gas_delta[box, g] = zero
        return

    inv_vol = one / volume[box]
    n = masses.shape[1]
    gas_avail = gas_concentration[box, g]

    # Pass 1: reduce positive demand, negative release, and unscaled rounded
    # net delta in a single sweep (fast path when scale == 1.0!).
    pos = zero
    neg = zero
    unscaled_delta_loc = zero
    slot = tid
    while slot < n:
        tr = candidate[box, slot, p]
        mass = masses[box, slot, p]
        w_slot = concentration[box, slot] * inv_vol
        rounded = (mass + tr) - mass
        if tr > zero:
            pos += tr * w_slot
        else:
            neg -= rounded * w_slot
        unscaled_delta_loc += rounded * w_slot
        slot += bdim

    uptake = wp.tile_sum(wp.tile(pos))[0]
    evap = wp.tile_sum(wp.tile(neg))[0]
    unscaled_delta = wp.tile_sum(wp.tile(unscaled_delta_loc))[0]

    avail = gas_avail + evap
    sc = one
    if uptake > zero:
        if avail <= zero:
            sc = zero
        elif uptake > avail:
            sc = avail / uptake
    if tid == 0:
        demand[box, g] = uptake
        release[box, g] = evap
        scale[box, g] = sc

    # Fast path: scale == 1.0 and rounded net delta fits within gas_avail!
    if (
        sc == one
        and wp.isfinite(unscaled_delta)
        and unscaled_delta <= gas_avail
    ):
        slot = tid
        while slot < n:
            tr = candidate[box, slot, p]
            mass = masses[box, slot, p]
            rounded = (mass + tr) - mass
            finalized[box, slot, p] = rounded
            masses[box, slot, p] = mass + rounded
            total_mass_transfer[box, slot, p] = (
                total_mass_transfer[box, slot, p] + rounded
            )
            slot += bdim
        if tid == 0:
            gas_delta[box, g] = unscaled_delta
            gas_concentration[box, g] = wp.max(zero, gas_avail - unscaled_delta)
        return

    # General scaled / reconciliation path
    local_delta = zero
    slot = tid
    while slot < n:
        transfer = candidate[box, slot, p]
        if transfer > zero:
            transfer *= sc
        mass = masses[box, slot, p]
        transfer = (mass + transfer) - mass
        finalized[box, slot, p] = transfer
        local_delta += transfer * (concentration[box, slot] * inv_vol)
        slot += bdim
    delta = wp.tile_sum(wp.tile(local_delta))[0]

    needs_fix = int(0)
    if not (wp.isfinite(delta) and delta <= gas_avail):
        needs_fix = int(1)
    if needs_fix != 0:
        attempt = int(0)
        while attempt < 5 and needs_fix != 0:
            local_delta = zero
            slot = tid
            while slot < n:
                transfer = finalized[box, slot, p]
                if not wp.isfinite(delta):
                    transfer = zero
                    finalized[box, slot, p] = zero
                elif transfer > zero:
                    mass = masses[box, slot, p]
                    updated = mass + transfer
                    dec = wp.max(
                        updated * wp.float64(2.220446049250313e-16),
                        wp.float64(4.9406564584124654e-324),
                    )
                    updated = wp.max(mass, updated - dec)
                    if attempt == 4:
                        updated = mass
                    transfer = updated - mass
                    finalized[box, slot, p] = transfer
                local_delta += transfer * (concentration[box, slot] * inv_vol)
                slot += bdim
            delta = wp.tile_sum(wp.tile(local_delta))[0]
            if wp.isfinite(delta) and delta <= gas_avail:
                needs_fix = int(0)
            attempt += 1

    slot = tid
    while slot < n:
        tr = finalized[box, slot, p]
        masses[box, slot, p] = masses[box, slot, p] + tr
        total_mass_transfer[box, slot, p] = (
            total_mass_transfer[box, slot, p] + tr
        )
        slot += bdim
    if tid == 0:
        gas_delta[box, g] = delta
        gas_concentration[box, g] = wp.max(zero, gas_avail - delta)


@no_type_check
@wp.kernel
def _tiled_reduce_candidates_and_scale(
    candidate: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    masses: wp.array3d(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float64),
    demand: wp.array2d(dtype=wp.float64),
    release: wp.array2d(dtype=wp.float64),
    scale: wp.array2d(dtype=wp.float64),
):
    """Block-cooperative demand/release reduction and uptake scaling."""
    box, g, tid = wp.tid()
    bdim = wp.block_dim()
    p = gas_to_particle[g]
    pos = wp.float64(0.0)
    neg = wp.float64(0.0)
    if p >= 0:
        inv_vol = wp.float64(1.0) / volume[box]
        n = candidate.shape[1]
        slot = tid
        while slot < n:
            transfer = candidate[box, slot, p]
            if transfer < wp.float64(0.0):
                mass = masses[box, slot, p]
                transfer = (mass + transfer) - mass
            weighted = transfer * (concentration[box, slot] * inv_vol)
            if transfer > wp.float64(0.0):
                pos += weighted
            else:
                neg -= weighted
            slot += bdim
    uptake = wp.tile_sum(wp.tile(pos))[0]
    evap = wp.tile_sum(wp.tile(neg))[0]
    if tid == 0:
        demand[box, g] = uptake
        release[box, g] = evap
        avail = gas_concentration[box, g] + evap
        s = wp.float64(1.0)
        if uptake > wp.float64(0.0):
            if avail <= wp.float64(0.0):
                s = wp.float64(0.0)
            elif uptake > avail:
                s = avail / uptake
        scale[box, g] = s


@no_type_check
@wp.kernel
def _tiled_finalize_apply_couple(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    scale: wp.array2d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float64),
    finalized: wp.array3d(dtype=wp.float64),
    total_mass_transfer: wp.array3d(dtype=wp.float64),
    gas_delta: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Fused finalize, reconciliation, mass update, and gas coupling."""
    box, g, tid = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    bdim = wp.block_dim()
    p = gas_to_particle[g]
    if p < 0:
        if tid == 0:
            gas_delta[box, g] = wp.float64(0.0)
        return
    inv_vol = wp.float64(1.0) / volume[box]
    sc = scale[box, g]
    n = masses.shape[1]
    gas_avail = gas_concentration[box, g]
    local_delta = wp.float64(0.0)
    slot = tid
    while slot < n:
        transfer = candidate[box, slot, p]
        if transfer > wp.float64(0.0):
            transfer *= sc
        mass = masses[box, slot, p]
        transfer = (mass + transfer) - mass
        finalized[box, slot, p] = transfer
        local_delta += transfer * (concentration[box, slot] * inv_vol)
        slot += bdim
    delta = wp.tile_sum(wp.tile(local_delta))[0]

    needs_fix = int(0)
    if not (wp.isfinite(delta) and delta <= gas_avail):
        needs_fix = int(1)
    if needs_fix != 0:
        attempt = int(0)
        while attempt < 5 and needs_fix != 0:
            local_delta = wp.float64(0.0)
            slot = tid
            while slot < n:
                transfer = finalized[box, slot, p]
                if not wp.isfinite(delta):
                    transfer = wp.float64(0.0)
                    finalized[box, slot, p] = transfer
                elif transfer > wp.float64(0.0):
                    mass = masses[box, slot, p]
                    updated = mass + transfer
                    dec = wp.max(
                        updated * wp.float64(2.220446049250313e-16),
                        wp.float64(4.9406564584124654e-324),
                    )
                    updated = wp.max(mass, updated - dec)
                    if attempt == 4:
                        updated = mass
                    transfer = updated - mass
                    finalized[box, slot, p] = transfer
                local_delta += transfer * (concentration[box, slot] * inv_vol)
                slot += bdim
            delta = wp.tile_sum(wp.tile(local_delta))[0]
            if wp.isfinite(delta) and delta <= gas_avail:
                needs_fix = int(0)
            attempt += 1

    slot = tid
    while slot < n:
        tr = finalized[box, slot, p]
        masses[box, slot, p] = masses[box, slot, p] + tr
        total_mass_transfer[box, slot, p] = (
            total_mass_transfer[box, slot, p] + tr
        )
        slot += bdim
    if tid == 0:
        gas_delta[box, g] = delta
        gas_concentration[box, g] = wp.max(wp.float64(0.0), gas_avail - delta)


@no_type_check
@wp.kernel
def _tiled_energy_transfer(
    total: wp.array3d(dtype=wp.float64),
    latent_heat: wp.array(dtype=wp.float64),
    energy: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    concentration: wp.array2d(dtype=wp.float64),
):
    """Block-cooperative extensive latent energy transfer (J) in gas order."""
    box, g, tid = wp.tid()
    bdim = wp.block_dim()
    p = gas_to_particle[g]
    loc = wp.float64(0.0)
    if p >= 0:
        n = total.shape[1]
        slot = tid
        while slot < n:
            loc += total[box, slot, p] * concentration[box, slot]
            slot += bdim
    delta = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        energy[box, g] = delta * latent_heat[g]


@no_type_check
@wp.kernel
def _serial_reduce_candidates_and_scale(
    candidate: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    masses: wp.array3d(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float64),
    demand: wp.array2d(dtype=wp.float64),
    release: wp.array2d(dtype=wp.float64),
    scale: wp.array2d(dtype=wp.float64),
):
    """Fused Kahan-order serial reduction and uptake scaling."""
    box, g = wp.tid()
    p = gas_to_particle[g]
    uptake = wp.float64(0.0)
    evaporation = wp.float64(0.0)
    uptake_correction = wp.float64(0.0)
    evaporation_correction = wp.float64(0.0)
    if p >= 0:
        vol = volume[box]
        for slot in range(candidate.shape[1]):
            transfer = candidate[box, slot, p]
            if transfer < wp.float64(0.0):
                mass = masses[box, slot, p]
                transfer = (mass + transfer) - mass
            weighted = transfer * native_slot_density(
                concentration[box, slot], vol
            )
            if transfer > wp.float64(0.0):
                corrected = weighted - uptake_correction
                updated = uptake + corrected
                uptake_correction = (updated - uptake) - corrected
                uptake = updated
            else:
                corrected = -weighted - evaporation_correction
                updated = evaporation + corrected
                evaporation_correction = (updated - evaporation) - corrected
                evaporation = updated
    demand[box, g] = uptake
    release[box, g] = evaporation
    avail = gas_concentration[box, g] + evaporation
    s = wp.float64(1.0)
    if uptake > wp.float64(0.0):
        if avail <= wp.float64(0.0):
            s = wp.float64(0.0)
        elif uptake > avail:
            s = avail / uptake
    scale[box, g] = s


@no_type_check
@wp.kernel
def _fused_apply_accumulate_kernel(
    masses: wp.array3d(dtype=wp.float64),
    finalized: wp.array3d(dtype=wp.float64),
    total_mass_transfer: wp.array3d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Apply finalized transfer to particle masses and accumulate step total."""
    if failure:
        if failure[0] != 0:
            return
    box, slot = wp.tid()
    for p in range(masses.shape[2]):
        tr = finalized[box, slot, p]
        masses[box, slot, p] = masses[box, slot, p] + tr
        total_mass_transfer[box, slot, p] = (
            total_mass_transfer[box, slot, p] + tr
        )


def advance_fixed_substeps_optimized(  # noqa: C901
    prepared: Any,
) -> tuple[Any, Any]:
    """Execute the four-substep condensation sequence with fused kernels."""
    from particula.gpu.kernels import _condensation_native as native_kernels
    from particula.gpu.kernels import condensation as ck
    from particula.gpu.kernels.ion_condensation import gate_ion_condensation
    from particula.gpu.kernels.thermodynamics import (
        _refresh_vapor_pressure_kernel,
        _refresh_vapor_pressure_kernel_guarded,
    )

    p = prepared
    n_boxes, n_particles, _ = p.dimensions
    n_gas = p.gas_species_count
    wp.launch(
        ck._clear_mass_transfer_kernel,
        dim=(n_boxes, n_particles),
        inputs=[p.total_mass_transfer],
        device=p.device,
    )
    if p.energy_transfer is not None:
        wp.launch(
            ck._clear_energy_transfer_kernel,
            dim=n_boxes,
            inputs=[p.energy_transfer],
            device=p.device,
        )
    if n_gas == 0:
        wp.launch(
            ck._clear_mass_transfer_kernel,
            dim=(n_boxes, n_particles),
            inputs=[p.work_mass_transfer],
            device=p.device,
        )
        return p.particles, p.total_mass_transfer

    # Temperature and pressure are constant across the four substeps, so refresh
    # vapor pressure and carrier gas transport once before the substep loop.
    wp.launch(
        _refresh_vapor_pressure_kernel
        if p.failure is None
        else _refresh_vapor_pressure_kernel_guarded,
        dim=(n_boxes, n_gas),
        inputs=(
            [
                p.thermodynamics_modes,
                p.thermodynamics_parameters,
                p.refresh_temperature,
                p.gas_vapor_pressure,
            ]
        )
        + ([] if p.failure is None else [p.failure]),
        device=p.device,
    )
    wp.launch(
        ck._prepare_environment_properties_kernel,
        dim=n_boxes,
        inputs=[
            p.refresh_temperature,
            p.kernel_pressure,
            p.dynamic_viscosity,
            p.mean_free_path,
        ],
        device=p.device,
    )

    use_tiled = p.parallel_reductions is not None
    for substep in range(4):
        if p.provider is not None:
            p.provider.evaluate(
                p.particle_masses,
                p.particle_concentration,
                p.refresh_temperature,
                p.failure,
                substep,
            )
        if int(p.surface_tension_mode) == int(
            ck.SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED
        ):
            wp.launch(
                ck._effective_surface_tension_kernel,
                dim=(n_boxes, n_particles),
                inputs=[
                    p.particle_masses,
                    p.particle_density,
                    p.surface_tension,
                    p.effective_surface_tension,
                ],
                device=p.device,
            )
        if int(p.latent_heat_enabled) == 0 and int(p.activity_mode) != int(
            ck.ACTIVITY_MODE_BAT
        ):
            wp.launch(
                _fused_proposal_isothermal_kernel,
                dim=(n_boxes, n_particles),
                inputs=[
                    p.particle_masses,
                    p.particle_concentration,
                    p.particle_density,
                    p.gas_concentration,
                    p.gas_vapor_pressure,
                    p.gas_molar_mass,
                    p.sqrt_air_over_molar_mass,
                    p.surface_tension,
                    p.kappas,
                    p.molar_mass_reference,
                    p.effective_surface_tension,
                    p.activity_enabled,
                    p.activity_mode,
                    p.surface_tension_mode,
                    p.water_species_index,
                    p.mass_accommodation,
                    p.diffusion_coefficient_vapor,
                    p.dynamic_viscosity,
                    p.mean_free_path,
                    p.refresh_temperature,
                    p.substep_time_step,
                    p.work_mass_transfer,
                    p.candidate,
                    p.gas_partitioning,
                    p.particle_to_gas,
                    wp.float64(p.kelvin_density),
                ],
                device=p.device,
            )
        else:
            wp.launch(
                _fused_proposal_gate_bound_kernel,
                dim=(n_boxes, n_particles),
                inputs=[
                    p.particle_masses,
                    p.particle_concentration,
                    p.particle_density,
                    p.gas_concentration,
                    p.gas_vapor_pressure,
                    p.gas_molar_mass,
                    p.sqrt_air_over_molar_mass,
                    p.surface_tension,
                    p.kappas,
                    p.molar_mass_reference,
                    p.effective_surface_tension,
                    p.activity_enabled,
                    p.activity_mode,
                    p.surface_tension_mode,
                    p.water_species_index,
                    p.mass_accommodation,
                    p.diffusion_coefficient_vapor,
                    p.latent_heat_values,
                    p.latent_heat_enabled,
                    p.dynamic_viscosity,
                    p.mean_free_path,
                    p.refresh_temperature,
                    p.substep_time_step,
                    p.work_mass_transfer,
                    p.candidate,
                    p.gas_partitioning,
                    p.particle_to_gas,
                    wp.float64(p.kelvin_density),
                ],
                device=p.device,
            )
        gate_ion_condensation(p)
        if use_tiled:
            wp.launch_tiled(
                _tiled_scale_finalize_apply_couple,
                dim=[n_boxes, n_gas],
                inputs=[
                    p.particle_masses,
                    p.candidate,
                    p.particle_concentration,
                    p.gas_concentration,
                    p.gas_to_particle,
                    p.particle_volume,
                    p.demand,
                    p.release,
                    p.scale,
                    p.finalized,
                    p.total_mass_transfer,
                    p.gas_delta,
                    p.failure,
                ],
                block_dim=BLOCK_DIM,
                device=p.device,
            )
        else:
            wp.launch(
                _serial_reduce_candidates_and_scale,
                dim=(n_boxes, n_gas),
                inputs=[
                    p.candidate,
                    p.particle_concentration,
                    p.particle_masses,
                    p.gas_concentration,
                    p.gas_to_particle,
                    p.particle_volume,
                    p.demand,
                    p.release,
                    p.scale,
                ],
                device=p.device,
            )
            wp.launch(
                native_kernels.finalize_transfer,
                dim=(n_boxes, n_particles),
                inputs=[
                    p.particle_masses,
                    p.candidate,
                    p.scale,
                    p.finalized,
                    p.particle_to_gas,
                ],
                device=p.device,
            )
            wp.launch(
                native_kernels.reduce_finalized,
                dim=(n_boxes, n_gas),
                inputs=[
                    p.finalized,
                    p.particle_concentration,
                    p.gas_delta,
                    p.gas_to_particle,
                    p.particle_volume,
                    wp.int32(p.distribution_kind),
                    p.particle_masses,
                    p.gas_concentration,
                ],
                device=p.device,
            )
            wp.launch(
                _fused_apply_accumulate_kernel,
                dim=(n_boxes, n_particles),
                inputs=[
                    p.particle_masses,
                    p.finalized,
                    p.total_mass_transfer,
                    p.failure,
                ],
                device=p.device,
            )
            wp.launch(
                ck._couple_finalized_transfer_to_gas_kernel
                if p.failure is None
                else ck._couple_finalized_transfer_to_gas_kernel_guarded,
                dim=(n_boxes, n_gas),
                inputs=([p.gas_delta, p.gas_concentration])
                + ([] if p.failure is None else [p.failure]),
                device=p.device,
            )
        if p.after_substep is not None:
            p.after_substep()

    if p.energy_transfer is not None:
        if use_tiled:
            wp.launch_tiled(
                _tiled_energy_transfer,
                dim=[n_boxes, n_gas],
                inputs=[
                    p.total_mass_transfer,
                    p.latent_heat,
                    p.energy_transfer,
                    p.gas_to_particle,
                    p.particle_concentration,
                ],
                block_dim=BLOCK_DIM,
                device=p.device,
            )
        else:
            wp.launch(
                native_kernels.energy_transfer,
                dim=(n_boxes, n_gas),
                inputs=[
                    p.total_mass_transfer,
                    p.latent_heat,
                    p.energy_transfer,
                    p.gas_to_particle,
                    p.particle_concentration,
                    p.particle_volume,
                    wp.int32(p.distribution_kind),
                ],
                device=p.device,
            )
    if p.distribution_kind == 3:
        wp.launch(
            native_kernels.retire_evaporated_slots
            if p.failure is None
            else native_kernels.retire_evaporated_slots_guarded,
            dim=(n_boxes, n_particles),
            inputs=(
                [
                    p.particle_masses,
                    p.particle_concentration,
                    p.particle_charge,
                ]
            )
            + ([] if p.failure is None else [p.failure]),
            device=p.device,
        )
    return p.particles, p.total_mass_transfer
