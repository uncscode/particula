"""Optimized fused and tiled kernels for fixed-step GPU condensation.

Implements ``algorithm_mode="optimized"`` (algebraically equivalent FP64) and
opt-in ``algorithm_mode="mixed_precision"`` (FP32 geometry/transport/Kelvin
with exact FP64 composition, pressure difference, and conservative inventory
updates) for discrete, particle-resolved, and statistical-node condensation
while preserving the four-substep physical model, inventory conservation,
rounded-transfer reconciliation, and CUDA graph capture compatibility.
"""

# mypy: disable-error-code="valid-type"

import math
from dataclasses import dataclass
from typing import Any, no_type_check

import numpy as np
import warp as wp

import particula.util.constants as constants
from particula.gpu.dynamics.condensation_funcs import (
    _thermal_conductivity_wp,
    _transition_rate_wp,
    first_order_mass_transport_k_wp,
    mass_transfer_rate_wp,
)
from particula.gpu.kernels._population_validation import native_slot_density
from particula.gpu.kernels.condensation import (
    _MIN_NATIVE_RADIUS,
    ACTIVITY_MODE_BAT,
    ACTIVITY_MODE_IDEAL,
    SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED,
    _vapor_path_factor_wp,
    binary_activity_wp,
)
from particula.gpu.properties.particle_properties import (
    aerodynamic_mobility_wp,
    cunningham_slip_correction_wp,
    diffusion_coefficient_wp,
)

wp.set_module_options({"enable_backward": False})

BLOCK_DIM = 256
_GAS_R = wp.constant(wp.float64(constants.GAS_CONSTANT))
_KB = wp.constant(wp.float64(constants.BOLTZMANN_CONSTANT))
_INV_SPHERE = wp.constant(wp.float64(3.0 / (4.0 * math.pi)))
_INV_SPHERE_F32 = wp.constant(wp.float32(3.0 / (4.0 * math.pi)))
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
_FS_NUM = wp.constant(wp.float64(0.75))
_FS_DEN = wp.constant(wp.float64(0.283))
_FS_NUM_F32 = wp.constant(wp.float32(0.75))
_FS_DEN_F32 = wp.constant(wp.float32(0.283))
_KELVIN_CAP = wp.constant(wp.float64(100.0))
_KELVIN_F32_LIMIT = wp.constant(wp.float32(80.0))
_MIN_RADIUS_F32 = wp.constant(wp.float32(1e-10))
_MASS_SCALE_UP = wp.constant(wp.float64(1.0e18))
_RADIUS_SCALE_DOWN = wp.constant(wp.float32(1.0e-6))


@dataclass(frozen=True)
class _OptFixedScratch:
    """Compact O(S + G + B*G) scratch retained by prepared optimized calls."""

    path_factor: Any
    inv_density: Any
    inv_molar_mass_reference: Any
    partial_pressure: Any
    rate_prefactor: Any
    fs_a_num: Any
    fs_a_lin: Any
    sigma_molar: Any
    # Compact FP32 buffers allocated only for algorithm_mode="mixed_precision".
    inv_density_f32: Any = None
    molar_mass_f32: Any = None
    fs_a_num_f32: Any = None
    fs_a_lin_f32: Any = None
    sigma_molar_f32: Any = None
    mean_free_path_f32: Any = None
    inv_rt_f32: Any = None
    rate_prefactor_f32: Any = None
    # Compact O(B * G * mb_blocks) multi-block reduction scratch for low-box,
    # high-slot CUDA workloads so all SMs participate instead of 1 block.
    mb_blocks: int = 0
    mb_pos: Any = None
    mb_neg: Any = None
    mb_unscaled: Any = None
    mb_delta: Any = None
    mb_fast_ok: Any = None
    all_positive_vapor_diff: bool = False


@no_type_check
@wp.kernel
def _prepare_reciprocals_kernel(
    values: wp.array(dtype=wp.float64),
    reciprocals: wp.array(dtype=wp.float64),
):
    """Precompute 1 / values[i] once per material at setup."""
    idx = wp.tid()
    val = values[idx]
    reciprocals[idx] = (
        wp.float64(1.0) / val if val > wp.float64(0.0) else wp.float64(0.0)
    )


@no_type_check
@wp.kernel
def _cast_vector_f64_to_f32_kernel(
    src: wp.array(dtype=wp.float64),
    dst: wp.array(dtype=wp.float32),
):
    """Cast a 1D float64 parameter vector to float32 on device."""
    idx = wp.tid()
    dst[idx] = wp.float32(src[idx])


@no_type_check
@wp.kernel
def _prepare_box_gas_factors_kernel(
    gas_concentration: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    diffusion_coefficient_vapor: wp.array(dtype=wp.float64),
    mass_accommodation: wp.array(dtype=wp.float64),
    surface_tension: wp.array(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    temperature: wp.array(dtype=wp.float64),
    substep_time_step: wp.float64,
    partial_pressure: wp.array2d(dtype=wp.float64),
    path_factor: wp.array2d(dtype=wp.float64),
    rate_prefactor: wp.array2d(dtype=wp.float64),
    fs_a_num: wp.array(dtype=wp.float64),
    fs_a_lin: wp.array(dtype=wp.float64),
    sigma_molar: wp.array(dtype=wp.float64),
):
    """Precompute per-(box, gas) partial pressure, prefactors, and FS/Kelvin."""
    box, g = wp.tid()
    rt = _GAS_R * temperature[box]
    mm = molar_mass[g]
    partial_pressure[box, g] = gas_concentration[box, g] * (rt / mm)
    path_factor[box, g] = _vapor_path_factor_wp(mm, rt)
    diff = diffusion_coefficient_vapor[g]
    if diff > wp.float64(0.0):
        rate_prefactor[box, g] = (
            (_FOUR_PI * diff * mm) / rt
        ) * substep_time_step
    else:
        rate_prefactor[box, g] = wp.float64(0.0)
    if box == 0:
        alpha = mass_accommodation[g]
        fs_a_num[g] = _FS_NUM * alpha
        fs_a_lin[g] = wp.float64(1.0) + _FS_DEN * alpha
        p_idx = gas_to_particle[g]
        if p_idx >= 0:
            sigma_molar[p_idx] = surface_tension[p_idx] * mm


@no_type_check
@wp.kernel
def _prepare_box_gas_factors_mp_kernel(
    gas_concentration: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    diffusion_coefficient_vapor: wp.array(dtype=wp.float64),
    mass_accommodation: wp.array(dtype=wp.float64),
    surface_tension: wp.array(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    temperature: wp.array(dtype=wp.float64),
    mean_free_path: wp.array(dtype=wp.float64),
    substep_time_step: wp.float64,
    partial_pressure: wp.array2d(dtype=wp.float64),
    path_factor: wp.array2d(dtype=wp.float64),
    rate_prefactor: wp.array2d(dtype=wp.float64),
    rate_prefactor_f32: wp.array2d(dtype=wp.float32),
    fs_a_num_f32: wp.array(dtype=wp.float32),
    fs_a_lin_f32: wp.array(dtype=wp.float32),
    sigma_molar_f32: wp.array(dtype=wp.float32),
    mean_free_path_f32: wp.array(dtype=wp.float32),
    inv_rt_f32: wp.array(dtype=wp.float32),
):
    """Refresh FP64 partial pressures and compact FP32 box/gas factors."""
    box, g = wp.tid()
    rt = _GAS_R * temperature[box]
    mm = molar_mass[g]
    partial_pressure[box, g] = gas_concentration[box, g] * (rt / mm)
    path_factor[box, g] = _vapor_path_factor_wp(mm, rt)
    diff = diffusion_coefficient_vapor[g]
    if diff > wp.float64(0.0):
        pref = ((_FOUR_PI * diff * mm) / rt) * substep_time_step
        rate_prefactor[box, g] = pref
        rate_prefactor_f32[box, g] = wp.float32(pref)
    else:
        rate_prefactor[box, g] = wp.float64(0.0)
        rate_prefactor_f32[box, g] = wp.float32(0.0)
    if box == 0:
        alpha32 = wp.float32(mass_accommodation[g])
        fs_a_num_f32[g] = _FS_NUM_F32 * alpha32
        fs_a_lin_f32[g] = wp.float32(1.0) + _FS_DEN_F32 * alpha32
        p_idx = gas_to_particle[g]
        if p_idx >= 0:
            sigma_molar_f32[p_idx] = wp.float32(surface_tension[p_idx] * mm)
    if g == 0:
        mean_free_path_f32[box] = wp.float32(mean_free_path[box])
        inv_rt_f32[box] = wp.float32(wp.float64(1.0) / rt)


def prepare_opt_scratch(
    *,
    n_boxes: int,
    n_particles: int,
    n_species: int,
    n_gas: int,
    density: Any,
    molar_mass_reference: Any,
    gas_molar_mass: Any,
    surface_tension: Any,
    mass_accommodation: Any,
    diffusion_coefficient_vapor: Any,
    algorithm_mode: str,
    device: Any,
) -> _OptFixedScratch:
    """Allocate compact per-species and per-(box, gas) device constants."""
    all_pos_diff = bool(
        np.all(
            np.asarray(diffusion_coefficient_vapor.numpy(), dtype=np.float64)
            > 0.0
        )
    )
    path_factor = wp.empty((n_boxes, n_gas), dtype=wp.float64, device=device)
    inv_density = wp.empty(n_species, dtype=wp.float64, device=device)
    wp.launch(
        _prepare_reciprocals_kernel,
        dim=n_species,
        inputs=[density, inv_density],
        device=device,
    )
    inv_molar_ref = wp.empty(n_species, dtype=wp.float64, device=device)
    wp.launch(
        _prepare_reciprocals_kernel,
        dim=n_species,
        inputs=[molar_mass_reference, inv_molar_ref],
        device=device,
    )
    partial_pressure = wp.empty(
        (n_boxes, n_gas), dtype=wp.float64, device=device
    )
    rate_prefactor = wp.empty((n_boxes, n_gas), dtype=wp.float64, device=device)
    fs_a_num = wp.empty(n_gas, dtype=wp.float64, device=device)
    fs_a_lin = wp.empty(n_gas, dtype=wp.float64, device=device)
    sigma_molar = wp.zeros(n_species, dtype=wp.float64, device=device)
    mb_blocks = 0
    mb_pos = None
    mb_neg = None
    mb_unscaled = None
    mb_delta = None
    mb_fast_ok = None
    if (
        wp.get_device(device).is_cuda
        and n_boxes * n_gas < 32
        and n_particles >= 16384
    ):
        mb_blocks = min(64, max(4, (n_particles + 1023) // 1024))
        mb_shape = (n_boxes, n_gas, mb_blocks)
        mb_pos = wp.empty(mb_shape, dtype=wp.float64, device=device)
        mb_neg = wp.empty(mb_shape, dtype=wp.float64, device=device)
        mb_unscaled = wp.empty(mb_shape, dtype=wp.float64, device=device)
        mb_delta = wp.empty(mb_shape, dtype=wp.float64, device=device)
        mb_fast_ok = wp.empty((n_boxes, n_gas), dtype=wp.int32, device=device)
    if algorithm_mode != "mixed_precision":
        return _OptFixedScratch(
            path_factor=path_factor,
            inv_density=inv_density,
            inv_molar_mass_reference=inv_molar_ref,
            partial_pressure=partial_pressure,
            rate_prefactor=rate_prefactor,
            fs_a_num=fs_a_num,
            fs_a_lin=fs_a_lin,
            sigma_molar=sigma_molar,
            mb_blocks=mb_blocks,
            mb_pos=mb_pos,
            mb_neg=mb_neg,
            mb_unscaled=mb_unscaled,
            mb_delta=mb_delta,
            mb_fast_ok=mb_fast_ok,
            all_positive_vapor_diff=all_pos_diff,
        )

    inv_density_f32 = wp.empty(n_species, dtype=wp.float32, device=device)
    molar_mass_f32 = wp.empty(n_gas, dtype=wp.float32, device=device)
    for src, dst, dim in (
        (inv_density, inv_density_f32, n_species),
        (gas_molar_mass, molar_mass_f32, n_gas),
    ):
        wp.launch(
            _cast_vector_f64_to_f32_kernel,
            dim=dim,
            inputs=[src, dst],
            device=device,
        )
    return _OptFixedScratch(
        path_factor=path_factor,
        inv_density=inv_density,
        inv_molar_mass_reference=inv_molar_ref,
        partial_pressure=partial_pressure,
        rate_prefactor=rate_prefactor,
        fs_a_num=fs_a_num,
        fs_a_lin=fs_a_lin,
        sigma_molar=sigma_molar,
        inv_density_f32=inv_density_f32,
        molar_mass_f32=molar_mass_f32,
        fs_a_num_f32=wp.empty(n_gas, dtype=wp.float32, device=device),
        fs_a_lin_f32=wp.empty(n_gas, dtype=wp.float32, device=device),
        sigma_molar_f32=wp.zeros(n_species, dtype=wp.float32, device=device),
        mean_free_path_f32=wp.empty(n_boxes, dtype=wp.float32, device=device),
        inv_rt_f32=wp.empty(n_boxes, dtype=wp.float32, device=device),
        rate_prefactor_f32=wp.empty(
            (n_boxes, n_gas), dtype=wp.float32, device=device
        ),
        mb_blocks=mb_blocks,
        mb_pos=mb_pos,
        mb_neg=mb_neg,
        mb_unscaled=mb_unscaled,
        mb_delta=mb_delta,
        mb_fast_ok=mb_fast_ok,
        all_positive_vapor_diff=all_pos_diff,
    )


@no_type_check
@wp.kernel
def _fused_proposal_isothermal_kernel(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    inv_density: wp.array(dtype=wp.float64),
    inv_molar_mass_reference: wp.array(dtype=wp.float64),
    partial_pressure: wp.array2d(dtype=wp.float64),
    rate_prefactor: wp.array2d(dtype=wp.float64),
    vapor_pressure: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    path_factor: wp.array2d(dtype=wp.float64),
    sigma_molar: wp.array(dtype=wp.float64),
    activity_parameters: wp.array(dtype=wp.float64),
    effective_surface_tension: wp.array2d(dtype=wp.float64),
    activity_enabled: wp.int32,
    activity_mode: wp.int32,
    surface_tension_mode: wp.int32,
    water_species_index: wp.int32,
    fs_a_num: wp.array(dtype=wp.float64),
    fs_a_lin: wp.array(dtype=wp.float64),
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
    write_work: wp.int32,
):
    """Evaluate exact FP64 isothermal proposal, gate, and evaporation bound.

    Reuses precomputed reciprocals, per-box-gas transport prefactors, particle
    inverse radius, and hoisted total moles or kappa volumes across species.
    """
    box_idx, particle_idx = wp.tid()
    n_species = masses.shape[2]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if concentration[box_idx, particle_idx] == zero:
        for p in range(n_species):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    total_volume = zero
    total_mass = zero
    total_moles = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    is_ideal = (
        activity_enabled == wp.int32(1) and activity_mode == ACTIVITY_MODE_IDEAL
    )
    is_kappa = (
        activity_enabled == wp.int32(1)
        and activity_mode != wp.int32(3)
        and activity_mode != ACTIVITY_MODE_IDEAL
    )
    wi = int(water_species_index)
    for p in range(n_species):
        sm = masses[box_idx, particle_idx, p]
        sv = sm * inv_density[p]
        total_mass += sm
        total_volume += sv
        if is_ideal:
            total_moles += sm * inv_molar_mass_reference[p]
        elif is_kappa:
            if p == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += activity_parameters[p] * sv
    if total_volume <= zero:
        for p in range(n_species):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    radius = wp.max(wp.cbrt(total_volume * _INV_SPHERE), _MIN_NATIVE_RADIUS)
    inv_radius = one / radius
    temperature_value = temperature[box_idx]
    rt = _GAS_R * temperature_value
    if kelvin_density > zero:
        kelvin_common = (wp.float64(2.0) * inv_radius) / (kelvin_density * rt)
    elif total_mass > zero:
        kelvin_common = (wp.float64(2.0) * total_volume * inv_radius) / (
            total_mass * rt
        )
    else:
        kelvin_common = (wp.float64(2.0) * inv_radius) / (density[0] * rt)

    knudsen_number = mean_free_path[box_idx] * inv_radius
    inv_total_moles = one / total_moles if total_moles > zero else zero

    water_act = zero
    if is_kappa and water_vol > zero:
        water_act = (
            one if solute_vol == zero else one / (one + kappa_vol / water_vol)
        )

    particle_diff_computed = int(0)
    diffusion_coefficient_particle = zero
    inv_rt = one / rt

    for species_idx in range(n_species):
        gas_idx = int(particle_to_gas[species_idx])
        if gas_idx < 0 or gas_partitioning[box_idx, gas_idx] != wp.int32(1):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, species_idx] = zero
            candidate[box_idx, particle_idx, species_idx] = zero
            continue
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
        vapor_knudsen = (
            diffusion_value * path_factor[box_idx, gas_idx] * inv_radius
        )
        a_num = fs_a_num[gas_idx]
        transition = (a_num * (one + vapor_knudsen)) / (
            vapor_knudsen * (vapor_knudsen + fs_a_lin[gas_idx]) + a_num
        )
        if surface_tension_mode == SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED:
            sig_mm = (
                effective_surface_tension[box_idx, particle_idx]
                * molar_mass[gas_idx]
            )
        else:
            sig_mm = sigma_molar[species_idx]
        kelvin_term = wp.exp(wp.min(sig_mm * kelvin_common, _KELVIN_CAP))
        activity_factor = one
        if activity_enabled == wp.int32(1):
            if activity_mode == wp.int32(3):
                activity_factor = activity_parameters[
                    (box_idx * masses.shape[1] + particle_idx) * n_species
                    + species_idx
                ]
            elif is_ideal:
                if wi < 0 or species_idx == wi:
                    activity_factor = (
                        masses[box_idx, particle_idx, species_idx]
                        * inv_molar_mass_reference[species_idx]
                    ) * inv_total_moles
            elif species_idx == wi:
                activity_factor = water_act
        surface_vapor_pressure = (
            activity_factor * vapor_pressure[box_idx, gas_idx] * kelvin_term
        )
        pressure_delta = (
            partial_pressure[box_idx, gas_idx] - surface_vapor_pressure
        )
        pref = rate_prefactor[box_idx, gas_idx]
        if pref > zero:
            val = (radius * transition * pref) * pressure_delta
        else:
            mass_transport = first_order_mass_transport_k_wp(
                radius, transition, diffusion_value
            )
            val = (
                (mass_transport * pressure_delta * molar_mass[gas_idx]) * inv_rt
            ) * time_step
        if write_work != 0:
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
    inv_density: wp.array(dtype=wp.float64),
    inv_molar_mass_reference: wp.array(dtype=wp.float64),
    partial_pressure: wp.array2d(dtype=wp.float64),
    rate_prefactor: wp.array2d(dtype=wp.float64),
    vapor_pressure: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    path_factor: wp.array2d(dtype=wp.float64),
    sigma_molar: wp.array(dtype=wp.float64),
    activity_parameters: wp.array(dtype=wp.float64),
    effective_surface_tension: wp.array2d(dtype=wp.float64),
    activity_enabled: wp.int32,
    activity_mode: wp.int32,
    surface_tension_mode: wp.int32,
    water_species_index: wp.int32,
    fs_a_num: wp.array(dtype=wp.float64),
    fs_a_lin: wp.array(dtype=wp.float64),
    diffusion_coefficient_vapor: wp.array(dtype=wp.float64),
    latent_heat: wp.array(dtype=wp.float64),
    latent_heat_enabled: wp.int32,
    heat_transition_factor: wp.array(dtype=wp.float64),
    independent_heat: wp.int32,
    failure: wp.array(dtype=wp.int32),
    dynamic_viscosity: wp.array(dtype=wp.float64),
    mean_free_path: wp.array(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    time_step: wp.float64,
    work_mass_transfer: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    gas_partitioning: wp.array2d(dtype=wp.int32),
    particle_to_gas: wp.array(dtype=wp.int32),
    kelvin_density: wp.float64,
    write_work: wp.int32,
):
    """Evaluate exact FP64 latent-heat/BAT proposal, gate, and evap bound."""
    box_idx, particle_idx = wp.tid()
    n_species = masses.shape[2]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if concentration[box_idx, particle_idx] == zero:
        for p in range(n_species):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    total_volume = zero
    total_mass = zero
    total_moles = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    is_ideal = (
        activity_enabled == wp.int32(1) and activity_mode == ACTIVITY_MODE_IDEAL
    )
    is_kappa = (
        activity_enabled == wp.int32(1)
        and activity_mode != wp.int32(3)
        and activity_mode != ACTIVITY_MODE_IDEAL
        and activity_mode != ACTIVITY_MODE_BAT
    )
    wi = int(water_species_index)
    for p in range(n_species):
        sm = masses[box_idx, particle_idx, p]
        sv = sm * inv_density[p]
        total_mass += sm
        total_volume += sv
        if is_ideal:
            total_moles += sm * inv_molar_mass_reference[p]
        elif is_kappa:
            if p == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += activity_parameters[p] * sv
    if total_volume <= zero:
        for p in range(n_species):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, p] = zero
            candidate[box_idx, particle_idx, p] = zero
        return

    radius = wp.max(wp.cbrt(total_volume * _INV_SPHERE), _MIN_NATIVE_RADIUS)
    inv_radius = one / radius
    temperature_value = temperature[box_idx]
    rt = _GAS_R * temperature_value
    if kelvin_density > zero:
        kelvin_common = (wp.float64(2.0) * inv_radius) / (kelvin_density * rt)
    elif total_mass > zero:
        kelvin_common = (wp.float64(2.0) * total_volume * inv_radius) / (
            total_mass * rt
        )
    else:
        kelvin_common = (wp.float64(2.0) * inv_radius) / (density[0] * rt)

    knudsen_number = mean_free_path[box_idx] * inv_radius
    inv_total_moles = one / total_moles if total_moles > zero else zero
    water_act = zero
    if is_kappa and water_vol > zero:
        water_act = (
            one if solute_vol == zero else one / (one + kappa_vol / water_vol)
        )

    bat_org_frac = zero
    if activity_enabled == wp.int32(1) and activity_mode == ACTIVITY_MODE_BAT:
        org = masses[box_idx, particle_idx, 1] * inv_molar_mass_reference[1]
        wat = masses[box_idx, particle_idx, 0] * inv_molar_mass_reference[0]
        bat_org_frac = org / (wat + org)

    particle_diff_computed = int(0)
    diffusion_coefficient_particle = zero
    thermal_conductivity = zero
    if latent_heat_enabled == wp.int32(1):
        thermal_conductivity = _thermal_conductivity_wp(temperature_value)

    for species_idx in range(n_species):
        gas_idx = int(particle_to_gas[species_idx])
        if gas_idx < 0 or gas_partitioning[box_idx, gas_idx] != wp.int32(1):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, species_idx] = zero
            candidate[box_idx, particle_idx, species_idx] = zero
            continue
        mm = molar_mass[gas_idx]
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
        vapor_knudsen = (
            diffusion_value * path_factor[box_idx, gas_idx] * inv_radius
        )
        a_num = fs_a_num[gas_idx]
        transition = (a_num * (one + vapor_knudsen)) / (
            vapor_knudsen * (vapor_knudsen + fs_a_lin[gas_idx]) + a_num
        )
        if surface_tension_mode == SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED:
            sig_mm = effective_surface_tension[box_idx, particle_idx] * mm
        else:
            sig_mm = sigma_molar[species_idx]
        kelvin_term = wp.exp(wp.min(sig_mm * kelvin_common, _KELVIN_CAP))
        activity_factor = one
        if activity_enabled == wp.int32(1):
            if activity_mode == wp.int32(3):
                activity_factor = activity_parameters[
                    (box_idx * masses.shape[1] + particle_idx) * n_species
                    + species_idx
                ]
            elif activity_mode == ACTIVITY_MODE_BAT:
                activity_factor = binary_activity_wp(
                    activity_parameters, bat_org_frac, species_idx
                )
            elif is_ideal:
                if wi < 0 or species_idx == wi:
                    activity_factor = (
                        masses[box_idx, particle_idx, species_idx]
                        * inv_molar_mass_reference[species_idx]
                    ) * inv_total_moles
            elif species_idx == wi:
                activity_factor = water_act
        surface_vapor_pressure = (
            activity_factor * vapor_pressure[box_idx, gas_idx] * kelvin_term
        )
        pressure_delta = (
            partial_pressure[box_idx, gas_idx] - surface_vapor_pressure
        )
        species_latent_heat = zero
        if latent_heat_enabled == wp.int32(1):
            species_latent_heat = latent_heat[gas_idx]
        if species_latent_heat == zero:
            pref = rate_prefactor[box_idx, gas_idx]
            if pref > zero:
                val = (radius * transition * pref) * pressure_delta
            else:
                mass_transport = first_order_mass_transport_k_wp(
                    radius, transition, diffusion_value
                )
                val = (
                    mass_transfer_rate_wp(
                        pressure_delta,
                        mass_transport,
                        temperature_value,
                        mm,
                        _GAS_R,
                    )
                    * time_step
                )
        else:
            mass_transport = first_order_mass_transport_k_wp(
                radius, transition, diffusion_value
            )
            val = (
                _transition_rate_wp(
                    pressure_delta,
                    mass_transport,
                    temperature_value,
                    mm,
                    species_latent_heat,
                    thermal_conductivity,
                    surface_vapor_pressure,
                    diffusion_value,
                    _GAS_R,
                    transition,
                    heat_transition_factor,
                    independent_heat,
                    gas_idx,
                )
                * time_step
            )
        if independent_heat != 0 and not wp.isfinite(val):
            wp.atomic_cas(failure, 0, 0, 15)
            val = wp.float64(0.0)
        if write_work != 0:
            work_mass_transfer[box_idx, particle_idx, species_idx] = val
        if val < zero:
            mass = masses[box_idx, particle_idx, species_idx]
            if -val > mass:
                val = -mass
        candidate[box_idx, particle_idx, species_idx] = val


@no_type_check
@wp.kernel
def _fused_proposal_mixed_precision_kernel(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    inv_density: wp.array(dtype=wp.float64),
    inv_density_f32: wp.array(dtype=wp.float32),
    inv_molar_mass_reference: wp.array(dtype=wp.float64),
    partial_pressure: wp.array2d(dtype=wp.float64),
    rate_prefactor_f32: wp.array2d(dtype=wp.float32),
    vapor_pressure: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    molar_mass_f32: wp.array(dtype=wp.float32),
    path_factor: wp.array2d(dtype=wp.float64),
    sigma_molar_f32: wp.array(dtype=wp.float32),
    activity_parameters: wp.array(dtype=wp.float64),
    effective_surface_tension: wp.array2d(dtype=wp.float64),
    activity_enabled: wp.int32,
    activity_mode: wp.int32,
    surface_tension_mode: wp.int32,
    water_species_index: wp.int32,
    fs_a_num_f32: wp.array(dtype=wp.float32),
    fs_a_lin_f32: wp.array(dtype=wp.float32),
    diffusion_coefficient_vapor: wp.array(dtype=wp.float64),
    latent_heat: wp.array(dtype=wp.float64),
    latent_heat_enabled: wp.int32,
    heat_transition_factor: wp.array(dtype=wp.float64),
    independent_heat: wp.int32,
    failure: wp.array(dtype=wp.int32),
    dynamic_viscosity: wp.array(dtype=wp.float64),
    mean_free_path_f32: wp.array(dtype=wp.float32),
    inv_rt_f32: wp.array(dtype=wp.float32),
    temperature: wp.array(dtype=wp.float64),
    time_step: wp.float64,
    work_mass_transfer: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    gas_partitioning: wp.array2d(dtype=wp.int32),
    particle_to_gas: wp.array(dtype=wp.int32),
    kelvin_density: wp.float64,
    write_work: wp.int32,
):
    """Evaluate mixed-precision proposal: FP32 geometry/transport/Kelvin,
    FP64 activity, pressure difference, latent heat, and evaporation bound.

    Rescales particle masses by 1e18 before FP32 volume summation to prevent
    subnormal underflow on sub-micron aerosol masses (~1e-18 kg). Falls back
    to FP64 exp when the Kelvin ratio exceeds 80 to avoid FP32 overflow.
    """
    box_idx, particle_idx = wp.tid()
    n_species = masses.shape[2]
    zero64 = wp.float64(0.0)
    one64 = wp.float64(1.0)
    zero32 = wp.float32(0.0)
    one32 = wp.float32(1.0)
    if concentration[box_idx, particle_idx] == zero64:
        for p in range(n_species):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, p] = zero64
            candidate[box_idx, particle_idx, p] = zero64
        return

    tv32 = zero32
    tm32 = zero32
    total_moles = zero64
    water_vol = zero64
    solute_vol = zero64
    kappa_vol = zero64
    is_ideal = (
        activity_enabled == wp.int32(1) and activity_mode == ACTIVITY_MODE_IDEAL
    )
    is_kappa = (
        activity_enabled == wp.int32(1)
        and activity_mode != wp.int32(3)
        and activity_mode != ACTIVITY_MODE_IDEAL
        and activity_mode != ACTIVITY_MODE_BAT
    )
    wi = int(water_species_index)
    for p in range(n_species):
        sm = masses[box_idx, particle_idx, p]
        m32 = wp.float32(sm * _MASS_SCALE_UP)
        tm32 += m32
        tv32 += m32 * inv_density_f32[p]
        if is_ideal:
            total_moles += sm * inv_molar_mass_reference[p]
        elif is_kappa:
            sv = sm * inv_density[p]
            if p == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += activity_parameters[p] * sv
    if tv32 <= zero32:
        for p in range(n_species):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, p] = zero64
            candidate[box_idx, particle_idx, p] = zero64
        return

    r32 = wp.max(
        wp.cbrt(tv32 * _INV_SPHERE_F32) * _RADIUS_SCALE_DOWN, _MIN_RADIUS_F32
    )
    inv_r32 = one32 / r32
    inv_rt32 = inv_rt_f32[box_idx]
    if kelvin_density > zero64:
        kelvin_common32 = (wp.float32(2.0) * inv_r32 * inv_rt32) / wp.float32(
            kelvin_density
        )
    elif tm32 > zero32:
        kelvin_common32 = (wp.float32(2.0) * tv32 * inv_r32 * inv_rt32) / tm32
    else:
        kelvin_common32 = (wp.float32(2.0) * inv_r32 * inv_rt32) / wp.float32(
            density[0]
        )

    kn32 = mean_free_path_f32[box_idx] * inv_r32
    inv_total_moles = one64 / total_moles if total_moles > zero64 else zero64
    water_act = zero64
    if is_kappa and water_vol > zero64:
        water_act = (
            one64
            if solute_vol == zero64
            else one64 / (one64 + kappa_vol / water_vol)
        )
    bat_org_frac = zero64
    if activity_enabled == wp.int32(1) and activity_mode == ACTIVITY_MODE_BAT:
        org = masses[box_idx, particle_idx, 1] * inv_molar_mass_reference[1]
        wat = masses[box_idx, particle_idx, 0] * inv_molar_mass_reference[0]
        bat_org_frac = org / (wat + org)

    temperature_value = temperature[box_idx]
    particle_diff_computed = int(0)
    diffusion_coefficient_particle = zero64
    thermal_conductivity = zero64
    if latent_heat_enabled == wp.int32(1):
        thermal_conductivity = _thermal_conductivity_wp(temperature_value)

    for species_idx in range(n_species):
        gas_idx = int(particle_to_gas[species_idx])
        if gas_idx < 0 or gas_partitioning[box_idx, gas_idx] != wp.int32(1):
            if write_work != 0:
                work_mass_transfer[box_idx, particle_idx, species_idx] = zero64
            candidate[box_idx, particle_idx, species_idx] = zero64
            continue
        diffusion_value = diffusion_coefficient_vapor[gas_idx]
        if diffusion_value <= zero64:
            if particle_diff_computed == 0:
                slip = cunningham_slip_correction_wp(wp.float64(kn32))
                mob = aerodynamic_mobility_wp(
                    wp.float64(r32), slip, dynamic_viscosity[box_idx]
                )
                diffusion_coefficient_particle = diffusion_coefficient_wp(
                    temperature_value, mob, _KB
                )
                particle_diff_computed = int(1)
            diffusion_value = diffusion_coefficient_particle
        vkn32 = (
            wp.float32(diffusion_value * path_factor[box_idx, gas_idx])
            * inv_r32
        )
        a_num32 = fs_a_num_f32[gas_idx]
        tr32 = (a_num32 * (one32 + vkn32)) / (
            vkn32 * (vkn32 + fs_a_lin_f32[gas_idx]) + a_num32
        )
        if surface_tension_mode == SURFACE_TENSION_MODE_COMPOSITION_WEIGHTED:
            sig_mm32 = (
                wp.float32(effective_surface_tension[box_idx, particle_idx])
                * molar_mass_f32[gas_idx]
            )
        else:
            sig_mm32 = sigma_molar_f32[species_idx]
        k_ratio32 = sig_mm32 * kelvin_common32
        if k_ratio32 <= _KELVIN_F32_LIMIT:
            kelvin_term = wp.float64(wp.exp(k_ratio32))
        else:
            kelvin_term = wp.exp(wp.min(wp.float64(k_ratio32), _KELVIN_CAP))
        activity_factor = one64
        if activity_enabled == wp.int32(1):
            if activity_mode == wp.int32(3):
                activity_factor = activity_parameters[
                    (box_idx * masses.shape[1] + particle_idx) * n_species
                    + species_idx
                ]
            elif activity_mode == ACTIVITY_MODE_BAT:
                activity_factor = binary_activity_wp(
                    activity_parameters, bat_org_frac, species_idx
                )
            elif is_ideal:
                if wi < 0 or species_idx == wi:
                    activity_factor = (
                        masses[box_idx, particle_idx, species_idx]
                        * inv_molar_mass_reference[species_idx]
                    ) * inv_total_moles
            elif species_idx == wi:
                activity_factor = water_act
        surface_vapor_pressure = (
            activity_factor * vapor_pressure[box_idx, gas_idx] * kelvin_term
        )
        pressure_delta = (
            partial_pressure[box_idx, gas_idx] - surface_vapor_pressure
        )
        species_latent_heat = zero64
        if latent_heat_enabled == wp.int32(1):
            species_latent_heat = latent_heat[gas_idx]
        if species_latent_heat == zero64:
            pref32 = rate_prefactor_f32[box_idx, gas_idx]
            if pref32 > zero32:
                val = wp.float64(r32 * tr32 * pref32) * pressure_delta
            else:
                mass_transport = first_order_mass_transport_k_wp(
                    wp.float64(r32),
                    wp.float64(tr32),
                    diffusion_value,
                )
                val = (
                    mass_transfer_rate_wp(
                        pressure_delta,
                        mass_transport,
                        temperature_value,
                        molar_mass[gas_idx],
                        _GAS_R,
                    )
                    * time_step
                )
        else:
            mass_transport = first_order_mass_transport_k_wp(
                wp.float64(r32), wp.float64(tr32), diffusion_value
            )
            val = (
                _transition_rate_wp(
                    pressure_delta,
                    mass_transport,
                    temperature_value,
                    molar_mass[gas_idx],
                    species_latent_heat,
                    thermal_conductivity,
                    surface_vapor_pressure,
                    diffusion_value,
                    _GAS_R,
                    wp.float64(tr32),
                    heat_transition_factor,
                    independent_heat,
                    gas_idx,
                )
                * time_step
            )
        if independent_heat != 0 and not wp.isfinite(val):
            wp.atomic_cas(failure, 0, 0, 15)
            val = wp.float64(0.0)
        if write_work != 0:
            work_mass_transfer[box_idx, particle_idx, species_idx] = val
        if val < zero64:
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
    substep: wp.int32,
):
    """Single-launch block-cooperative reduction, scaling, reconciliation,
    mass update, accumulation, and gas coupling.

    Skips dead ``finalized`` writes on the common unscaled fast path and
    overwrites ``total_mass_transfer`` on substep 0 to avoid read-modify-write.
    """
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

    # Fast path: scale == 1.0 and rounded net delta fits within gas_avail.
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
            masses[box, slot, p] = mass + rounded
            if substep == 0:
                total_mass_transfer[box, slot, p] = rounded
            else:
                total_mass_transfer[box, slot, p] = (
                    total_mass_transfer[box, slot, p] + rounded
                )
            slot += bdim
        if tid == 0:
            gas_delta[box, g] = unscaled_delta
            gas_concentration[box, g] = wp.max(zero, gas_avail - unscaled_delta)
        return

    # General scaled / reconciliation path.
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
        if substep == 0:
            total_mass_transfer[box, slot, p] = tr
        else:
            total_mass_transfer[box, slot, p] = (
                total_mass_transfer[box, slot, p] + tr
            )
        slot += bdim
    if tid == 0:
        gas_delta[box, g] = delta
        gas_concentration[box, g] = wp.max(zero, gas_avail - delta)


@no_type_check
@wp.kernel
def _serial_scale_finalize_apply_couple(  # noqa: C901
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
    substep: wp.int32,
):
    """Single-launch Kahan-order serial reduction, scaling, reconciliation,
    mass update, accumulation, and gas coupling.
    """
    box, g = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    p = gas_to_particle[g]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if p < 0:
        demand[box, g] = zero
        release[box, g] = zero
        scale[box, g] = one
        gas_delta[box, g] = zero
        return

    vol = volume[box]
    n = masses.shape[1]
    gas_avail = gas_concentration[box, g]

    uptake = zero
    evaporation = zero
    uptake_corr = zero
    evap_corr = zero
    unscaled_delta = zero
    delta_corr = zero
    for slot in range(n):
        tr = candidate[box, slot, p]
        mass = masses[box, slot, p]
        rounded = (mass + tr) - mass
        density_w = native_slot_density(concentration[box, slot], vol)
        if tr > zero:
            w = tr * density_w
            c_val = w - uptake_corr
            u_val = uptake + c_val
            uptake_corr = (u_val - uptake) - c_val
            uptake = u_val
        else:
            w = rounded * density_w
            c_val = -w - evap_corr
            u_val = evaporation + c_val
            evap_corr = (u_val - evaporation) - c_val
            evaporation = u_val
        dw = rounded * density_w
        dc = dw - delta_corr
        du = unscaled_delta + dc
        delta_corr = (du - unscaled_delta) - dc
        unscaled_delta = du

    avail = gas_avail + evaporation
    sc = one
    if uptake > zero:
        if avail <= zero:
            sc = zero
        elif uptake > avail:
            sc = avail / uptake
    demand[box, g] = uptake
    release[box, g] = evaporation
    scale[box, g] = sc

    if (
        sc == one
        and wp.isfinite(unscaled_delta)
        and unscaled_delta <= gas_avail
    ):
        for slot in range(n):
            tr = candidate[box, slot, p]
            mass = masses[box, slot, p]
            rounded = (mass + tr) - mass
            masses[box, slot, p] = mass + rounded
            if substep == 0:
                total_mass_transfer[box, slot, p] = rounded
            else:
                total_mass_transfer[box, slot, p] = (
                    total_mass_transfer[box, slot, p] + rounded
                )
        gas_delta[box, g] = unscaled_delta
        gas_concentration[box, g] = wp.max(zero, gas_avail - unscaled_delta)
        return

    delta = zero
    delta_corr = zero
    for slot in range(n):
        tr = candidate[box, slot, p]
        if tr > zero:
            tr *= sc
        mass = masses[box, slot, p]
        rounded = (mass + tr) - mass
        finalized[box, slot, p] = rounded
        dw = rounded * native_slot_density(concentration[box, slot], vol)
        dc = dw - delta_corr
        du = delta + dc
        delta_corr = (du - delta) - dc
        delta = du

    if not (wp.isfinite(delta) and delta <= gas_avail):
        attempt = int(0)
        while attempt < 5 and not (wp.isfinite(delta) and delta <= gas_avail):
            next_delta = zero
            next_corr = zero
            for slot in range(n):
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
                dw = transfer * native_slot_density(
                    concentration[box, slot], vol
                )
                dc = dw - next_corr
                du = next_delta + dc
                next_corr = (du - next_delta) - dc
                next_delta = du
            delta = next_delta
            attempt += 1

    for slot in range(n):
        tr = finalized[box, slot, p]
        masses[box, slot, p] = masses[box, slot, p] + tr
        if substep == 0:
            total_mass_transfer[box, slot, p] = tr
        else:
            total_mass_transfer[box, slot, p] = (
                total_mass_transfer[box, slot, p] + tr
            )
    gas_delta[box, g] = delta
    gas_concentration[box, g] = wp.max(zero, gas_avail - delta)


@no_type_check
@wp.kernel
def _multiblock_reduce_candidates(
    masses: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float64),
    part_pos: wp.array3d(dtype=wp.float64),
    part_neg: wp.array3d(dtype=wp.float64),
    part_unscaled: wp.array3d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Multi-block deterministic Pass-1 reduction across all SMs."""
    box, g, blk, tid = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    p = gas_to_particle[g]
    if p < 0:
        return
    n = masses.shape[1]
    n_blocks = part_pos.shape[2]
    bdim = wp.block_dim()
    zero = wp.float64(0.0)
    inv_vol = wp.float64(1.0) / volume[box]
    chunk = (n + n_blocks - 1) // n_blocks
    start = blk * chunk
    end = wp.min(start + chunk, n)

    pos = zero
    neg = zero
    unscaled = zero
    slot = start + tid
    while slot < end:
        tr = candidate[box, slot, p]
        mass = masses[box, slot, p]
        w_slot = concentration[box, slot] * inv_vol
        rounded = (mass + tr) - mass
        if tr > zero:
            pos += tr * w_slot
        else:
            neg -= rounded * w_slot
        unscaled += rounded * w_slot
        slot += bdim

    b_pos = wp.tile_sum(wp.tile(pos))[0]
    b_neg = wp.tile_sum(wp.tile(neg))[0]
    b_uns = wp.tile_sum(wp.tile(unscaled))[0]
    if tid == 0:
        part_pos[box, g, blk] = b_pos
        part_neg[box, g, blk] = b_neg
        part_unscaled[box, g, blk] = b_uns


@no_type_check
@wp.kernel
def _multiblock_finish_scale(  # noqa: C901
    gas_concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    part_pos: wp.array3d(dtype=wp.float64),
    part_neg: wp.array3d(dtype=wp.float64),
    part_unscaled: wp.array3d(dtype=wp.float64),
    demand: wp.array2d(dtype=wp.float64),
    release: wp.array2d(dtype=wp.float64),
    scale: wp.array2d(dtype=wp.float64),
    gas_delta: wp.array2d(dtype=wp.float64),
    fast_ok: wp.array2d(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Finish block sums, compute uptake scale, and latch fast-path flag."""
    box, g, tid = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    p = gas_to_particle[g]
    if p < 0:
        if tid == 0:
            demand[box, g] = zero
            release[box, g] = zero
            scale[box, g] = one
            gas_delta[box, g] = zero
            fast_ok[box, g] = wp.int32(1)
        return
    n_blocks = part_pos.shape[2]
    bdim = wp.block_dim()
    pos = zero
    neg = zero
    uns = zero
    idx = tid
    while idx < n_blocks:
        pos += part_pos[box, g, idx]
        neg += part_neg[box, g, idx]
        uns += part_unscaled[box, g, idx]
        idx += bdim
    uptake = wp.tile_sum(wp.tile(pos))[0]
    evap = wp.tile_sum(wp.tile(neg))[0]
    unscaled_delta = wp.tile_sum(wp.tile(uns))[0]
    if tid == 0:
        gas_avail = gas_concentration[box, g]
        avail = gas_avail + evap
        sc = one
        if uptake > zero:
            if avail <= zero:
                sc = zero
            elif uptake > avail:
                sc = avail / uptake
        demand[box, g] = uptake
        release[box, g] = evap
        scale[box, g] = sc
        if (
            sc == one
            and wp.isfinite(unscaled_delta)
            and unscaled_delta <= gas_avail
        ):
            gas_delta[box, g] = unscaled_delta
            gas_concentration[box, g] = wp.max(zero, gas_avail - unscaled_delta)
            fast_ok[box, g] = wp.int32(1)
        else:
            fast_ok[box, g] = wp.int32(0)


@no_type_check
@wp.kernel
def _multiblock_apply_fast_or_finalize(
    masses: wp.array3d(dtype=wp.float64),
    candidate: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float64),
    scale: wp.array2d(dtype=wp.float64),
    finalized: wp.array3d(dtype=wp.float64),
    total_mass_transfer: wp.array3d(dtype=wp.float64),
    part_delta: wp.array3d(dtype=wp.float64),
    fast_ok: wp.array2d(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
    substep: wp.int32,
):
    """Apply unscaled updates in parallel, or stage scaled transfer path."""
    box, g, blk, tid = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    p = gas_to_particle[g]
    if p < 0:
        return
    n = masses.shape[1]
    n_blocks = part_delta.shape[2]
    bdim = wp.block_dim()
    chunk = (n + n_blocks - 1) // n_blocks
    start = blk * chunk
    end = wp.min(start + chunk, n)
    if fast_ok[box, g] != 0:
        slot = start + tid
        while slot < end:
            tr = candidate[box, slot, p]
            mass = masses[box, slot, p]
            rounded = (mass + tr) - mass
            masses[box, slot, p] = mass + rounded
            if substep == 0:
                total_mass_transfer[box, slot, p] = rounded
            else:
                total_mass_transfer[box, slot, p] = (
                    total_mass_transfer[box, slot, p] + rounded
                )
            slot += bdim
        return

    zero = wp.float64(0.0)
    sc = scale[box, g]
    inv_vol = wp.float64(1.0) / volume[box]
    loc_delta = zero
    slot = start + tid
    while slot < end:
        tr = candidate[box, slot, p]
        if tr > zero:
            tr *= sc
        mass = masses[box, slot, p]
        rounded = (mass + tr) - mass
        finalized[box, slot, p] = rounded
        loc_delta += rounded * (concentration[box, slot] * inv_vol)
        slot += bdim
    b_delta = wp.tile_sum(wp.tile(loc_delta))[0]
    if tid == 0:
        part_delta[box, g, blk] = b_delta


@no_type_check
@wp.kernel
def _multiblock_reconcile_fallback(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    volume: wp.array(dtype=wp.float64),
    finalized: wp.array3d(dtype=wp.float64),
    total_mass_transfer: wp.array3d(dtype=wp.float64),
    gas_delta: wp.array2d(dtype=wp.float64),
    part_delta: wp.array3d(dtype=wp.float64),
    fast_ok: wp.array2d(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
    substep: wp.int32,
):
    """Scaled/reconciliation fallback; instant no-op when fast_ok == 1."""
    box, g, tid = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    if fast_ok[box, g] != 0:
        return
    p = gas_to_particle[g]
    if p < 0:
        return
    bdim = wp.block_dim()
    n = masses.shape[1]
    n_blocks = part_delta.shape[2]
    zero = wp.float64(0.0)
    inv_vol = wp.float64(1.0) / volume[box]
    gas_avail = gas_concentration[box, g]

    loc_b = zero
    idx = tid
    while idx < n_blocks:
        loc_b += part_delta[box, g, idx]
        idx += bdim
    delta = wp.tile_sum(wp.tile(loc_b))[0]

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
        if substep == 0:
            total_mass_transfer[box, slot, p] = tr
        else:
            total_mass_transfer[box, slot, p] = (
                total_mass_transfer[box, slot, p] + tr
            )
        slot += bdim
    if tid == 0:
        gas_delta[box, g] = delta
        gas_concentration[box, g] = wp.max(zero, gas_avail - delta)


@no_type_check
@wp.kernel
def _single_launch_4substep_isothermal_coop(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    inv_density: wp.array(dtype=wp.float64),
    inv_molar_ref: wp.array(dtype=wp.float64),
    gas_concentration: wp.array2d(dtype=wp.float64),
    vapor_pressure: wp.array2d(dtype=wp.float64),
    molar_mass: wp.array(dtype=wp.float64),
    surface_tension: wp.array(dtype=wp.float64),
    activity_parameters: wp.array(dtype=wp.float64),
    mass_accommodation: wp.array(dtype=wp.float64),
    diffusion_vapor: wp.array(dtype=wp.float64),
    latent_heat_values: wp.array(dtype=wp.float64),
    latent_heat_enabled: wp.int32,
    heat_transition_factor: wp.array(dtype=wp.float64),
    independent_heat: wp.int32,
    temperature: wp.array(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    substep_dt: wp.float64,
    candidate: wp.array3d(dtype=wp.float64),
    finalized: wp.array3d(dtype=wp.float64),
    total_mass_transfer: wp.array3d(dtype=wp.float64),
    demand: wp.array2d(dtype=wp.float64),
    release: wp.array2d(dtype=wp.float64),
    scale: wp.array2d(dtype=wp.float64),
    gas_delta: wp.array2d(dtype=wp.float64),
    energy_transfer: wp.array2d(dtype=wp.float64),
    gas_partitioning: wp.array2d(dtype=wp.int32),
    particle_to_gas: wp.array(dtype=wp.int32),
    gas_to_particle: wp.array(dtype=wp.int32),
    activity_enabled: wp.int32,
    activity_mode: wp.int32,
    water_species_index: wp.int32,
    kelvin_density: wp.float64,
    retire_resolved: wp.int32,
    has_energy: wp.int32,
    use_mixed: wp.int32,
    failure: wp.array(dtype=wp.int32),
):
    """Execute all 4 single-vapor substeps in one cooperative block launch."""
    box, tid = wp.tid()
    if failure:
        if failure[0] != 0:
            return
    bdim = wp.block_dim()
    n_slots = masses.shape[1]
    n_species = masses.shape[2]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    temp = temperature[box]
    rt = _GAS_R * temp
    inv_rt = one / rt
    inv_vol = one / volume[box]
    wi = int(water_species_index)
    is_ideal = (
        activity_enabled == wp.int32(1) and activity_mode == ACTIVITY_MODE_IDEAL
    )
    is_kappa = (
        activity_enabled == wp.int32(1) and activity_mode != ACTIVITY_MODE_IDEAL
    )
    p_gas = gas_to_particle[0]
    mm0 = molar_mass[0]
    diff0 = diffusion_vapor[0]
    pref0 = (_FOUR_PI * diff0 * mm0 * inv_rt) * substep_dt
    rt_over_mm0 = rt / mm0
    mfp = diff0 * _vapor_path_factor_wp(mm0, rt)
    alpha0 = mass_accommodation[0]
    a_num0 = _FS_NUM * alpha0
    a_lin0 = one + _FS_DEN * alpha0
    lh0 = zero
    tk0 = zero
    if latent_heat_enabled == wp.int32(1):
        lh0 = latent_heat_values[0]
        tk0 = _thermal_conductivity_wp(temp)
    mfp32 = wp.float32(mfp)
    a_num32 = wp.float32(a_num0)
    a_lin32 = wp.float32(a_lin0)
    mm32 = wp.float32(mm0)
    inv_rt32 = wp.float32(inv_rt)
    pref32 = wp.float32(pref0)
    st32 = wp.float32(surface_tension[p_gas]) if p_gas >= 0 else wp.float32(0.0)

    for substep in range(4):
        invalid_heat = int(0)
        gas_avail = gas_concentration[box, 0]
        part_flag = gas_partitioning[box, 0]
        pg0 = gas_avail * rt_over_mm0
        vp0 = vapor_pressure[box, 0]

        slot = tid
        while slot < n_slots:
            if (
                p_gas < 0
                or part_flag != wp.int32(1)
                or concentration[box, slot] == zero
            ):
                if p_gas >= 0:
                    candidate[box, slot, p_gas] = zero
            else:
                tv = zero
                tm = zero
                tot_moles = zero
                water_vol = zero
                solute_vol = zero
                kappa_vol = zero
                for p in range(n_species):
                    sm = masses[box, slot, p]
                    sv = sm * inv_density[p]
                    tm += sm
                    tv += sv
                    if is_ideal:
                        tot_moles += sm * inv_molar_ref[p]
                    elif is_kappa:
                        if p == wi:
                            water_vol = sv
                        else:
                            solute_vol += sv
                            kappa_vol += activity_parameters[p] * sv
                if tv <= zero:
                    candidate[box, slot, p_gas] = zero
                else:
                    if use_mixed != 0:
                        tv32 = wp.float32(tv * _MASS_SCALE_UP)
                        tm32 = wp.float32(tm * _MASS_SCALE_UP)
                        r32 = wp.max(
                            wp.cbrt(tv32 * _INV_SPHERE_F32)
                            * _RADIUS_SCALE_DOWN,
                            _MIN_RADIUS_F32,
                        )
                        inv_r32 = wp.float32(1.0) / r32
                        if kelvin_density > zero:
                            kc32 = (
                                wp.float32(2.0) * inv_r32 * inv_rt32
                            ) / wp.float32(kelvin_density)
                        elif tm32 > wp.float32(0.0):
                            kc32 = (
                                wp.float32(2.0) * tv32 * inv_r32 * inv_rt32
                            ) / tm32
                        else:
                            kc32 = (
                                wp.float32(2.0) * inv_r32 * inv_rt32
                            ) / wp.float32(density[0])
                        vkn32 = mfp32 * inv_r32
                        tr32 = (a_num32 * (wp.float32(1.0) + vkn32)) / (
                            vkn32 * (vkn32 + a_lin32) + a_num32
                        )
                        kr32 = st32 * mm32 * kc32
                        if kr32 <= _KELVIN_F32_LIMIT:
                            kt = wp.float64(wp.exp(kr32))
                        else:
                            kt = wp.exp(wp.min(wp.float64(kr32), _KELVIN_CAP))
                        r = wp.float64(r32)
                        tr = wp.float64(tr32)
                    else:
                        r = wp.max(
                            wp.cbrt(tv * _INV_SPHERE), _MIN_NATIVE_RADIUS
                        )
                        inv_r = one / r
                        if kelvin_density > zero:
                            k_common = (wp.float64(2.0) * inv_r) / (
                                kelvin_density * rt
                            )
                        elif tm > zero:
                            k_common = (wp.float64(2.0) * tv * inv_r) / (
                                tm * rt
                            )
                        else:
                            k_common = (wp.float64(2.0) * inv_r) / (
                                density[0] * rt
                            )
                        vkn = mfp * inv_r
                        tr = (a_num0 * (one + vkn)) / (
                            vkn * (vkn + a_lin0) + a_num0
                        )
                        kt = wp.exp(
                            wp.min(
                                surface_tension[p_gas] * mm0 * k_common,
                                _KELVIN_CAP,
                            )
                        )
                    act = one
                    if is_ideal and (wi < 0 or p_gas == wi):
                        inv_tm = one / tot_moles if tot_moles > zero else zero
                        act = (
                            masses[box, slot, p_gas] * inv_molar_ref[p_gas]
                        ) * inv_tm
                    elif is_kappa and p_gas == wi:
                        act = zero
                        if water_vol > zero:
                            act = (
                                one
                                if solute_vol == zero
                                else one / (one + kappa_vol / water_vol)
                            )
                    svp = act * vp0 * kt
                    dp = pg0 - svp
                    if lh0 == zero:
                        if use_mixed != 0:
                            val = (
                                wp.float64(
                                    wp.float32(r) * wp.float32(tr) * pref32
                                )
                                * dp
                            )
                        else:
                            val = (r * tr * pref0) * dp
                    else:
                        mass_transport = first_order_mass_transport_k_wp(
                            r, tr, diff0
                        )
                        val = (
                            _transition_rate_wp(
                                dp,
                                mass_transport,
                                temp,
                                mm0,
                                lh0,
                                tk0,
                                svp,
                                diff0,
                                _GAS_R,
                                tr,
                                heat_transition_factor,
                                independent_heat,
                                0,
                            )
                            * substep_dt
                        )
                    if independent_heat != 0 and not wp.isfinite(val):
                        invalid_heat = int(1)
                    if val < zero:
                        m_cur = masses[box, slot, p_gas]
                        if -val > m_cur:
                            val = -m_cur
                    candidate[box, slot, p_gas] = val
            slot += bdim

        if independent_heat != 0:
            if wp.tile_sum(wp.tile(invalid_heat))[0] != 0:
                if tid == 0:
                    wp.atomic_cas(failure, 0, 0, 15)
                return
        if p_gas < 0:
            if tid == 0:
                demand[box, 0] = zero
                release[box, 0] = zero
                scale[box, 0] = one
                gas_delta[box, 0] = zero
            _ = wp.tile_sum(wp.tile(zero))[0]
            continue

        pos = zero
        neg = zero
        ud_loc = zero
        slot = tid
        while slot < n_slots:
            tr = candidate[box, slot, p_gas]
            mass = masses[box, slot, p_gas]
            w_slot = concentration[box, slot] * inv_vol
            rd = (mass + tr) - mass
            if tr > zero:
                pos += tr * w_slot
            else:
                neg -= rd * w_slot
            ud_loc += rd * w_slot
            slot += bdim
        uptake = wp.tile_sum(wp.tile(pos))[0]
        evap = wp.tile_sum(wp.tile(neg))[0]
        unscaled_delta = wp.tile_sum(wp.tile(ud_loc))[0]

        avail = gas_avail + evap
        sc = one
        if uptake > zero:
            if avail <= zero:
                sc = zero
            elif uptake > avail:
                sc = avail / uptake
        if tid == 0:
            demand[box, 0] = uptake
            release[box, 0] = evap
            scale[box, 0] = sc

        if (
            sc == one
            and wp.isfinite(unscaled_delta)
            and unscaled_delta <= gas_avail
        ):
            slot = tid
            while slot < n_slots:
                tr = candidate[box, slot, p_gas]
                mass = masses[box, slot, p_gas]
                rd = (mass + tr) - mass
                masses[box, slot, p_gas] = mass + rd
                if substep == 0:
                    total_mass_transfer[box, slot, p_gas] = rd
                else:
                    total_mass_transfer[box, slot, p_gas] = (
                        total_mass_transfer[box, slot, p_gas] + rd
                    )
                slot += bdim
            if tid == 0:
                gas_delta[box, 0] = unscaled_delta
                gas_concentration[box, 0] = wp.max(
                    zero, gas_avail - unscaled_delta
                )
        else:
            loc_d = zero
            slot = tid
            while slot < n_slots:
                tr = candidate[box, slot, p_gas]
                if tr > zero:
                    tr *= sc
                mass = masses[box, slot, p_gas]
                rd = (mass + tr) - mass
                finalized[box, slot, p_gas] = rd
                loc_d += rd * (concentration[box, slot] * inv_vol)
                slot += bdim
            delta = wp.tile_sum(wp.tile(loc_d))[0]
            if not (wp.isfinite(delta) and delta <= gas_avail):
                attempt = int(0)
                while attempt < 5 and not (
                    wp.isfinite(delta) and delta <= gas_avail
                ):
                    loc_d = zero
                    slot = tid
                    while slot < n_slots:
                        tr = finalized[box, slot, p_gas]
                        if not wp.isfinite(delta):
                            tr = zero
                            finalized[box, slot, p_gas] = zero
                        elif tr > zero:
                            mass = masses[box, slot, p_gas]
                            upd = mass + tr
                            dec = wp.max(
                                upd * wp.float64(2.220446049250313e-16),
                                wp.float64(4.9406564584124654e-324),
                            )
                            upd = wp.max(mass, upd - dec)
                            if attempt == 4:
                                upd = mass
                            tr = upd - mass
                            finalized[box, slot, p_gas] = tr
                        loc_d += tr * (concentration[box, slot] * inv_vol)
                        slot += bdim
                    delta = wp.tile_sum(wp.tile(loc_d))[0]
                    attempt += 1
            slot = tid
            while slot < n_slots:
                tr = finalized[box, slot, p_gas]
                masses[box, slot, p_gas] = masses[box, slot, p_gas] + tr
                if substep == 0:
                    total_mass_transfer[box, slot, p_gas] = tr
                else:
                    total_mass_transfer[box, slot, p_gas] = (
                        total_mass_transfer[box, slot, p_gas] + tr
                    )
                slot += bdim
            if tid == 0:
                gas_delta[box, 0] = delta
                gas_concentration[box, 0] = wp.max(zero, gas_avail - delta)
        # Synchronize block so all threads see thread 0's updated gas value.
        _ = wp.tile_sum(wp.tile(zero))[0]

    if has_energy == wp.int32(1):
        e_loc = zero
        if p_gas >= 0:
            slot = tid
            while slot < n_slots:
                e_loc += (
                    total_mass_transfer[box, slot, p_gas]
                    * concentration[box, slot]
                )
                slot += bdim
        e_delta = wp.tile_sum(wp.tile(e_loc))[0]
        if tid == 0:
            energy_transfer[box, 0] = e_delta * lh0

    if retire_resolved == wp.int32(1):
        slot = tid
        while slot < n_slots:
            empty = int(1)
            for s in range(n_species):
                if masses[box, slot, s] != zero:
                    empty = int(0)
            if empty == 1 and concentration[box, slot] > zero:
                concentration[box, slot] = zero
                charge[box, slot] = zero
            slot += bdim


@no_type_check
@wp.kernel
def _tiled_energy_transfer(
    total: wp.array3d(dtype=wp.float64),
    latent_heat: wp.array(dtype=wp.float64),
    energy: wp.array2d(dtype=wp.float64),
    gas_to_particle: wp.array(dtype=wp.int32),
    concentration: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Block-cooperative extensive latent energy transfer (J) in gas order."""
    box, g, tid = wp.tid()
    # A failed first substep may leave the previous call's total in scratch.
    if failure:
        if failure[0] != 0:
            return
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
    opt = p.opt_scratch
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
            inputs=[p.total_mass_transfer],
            device=p.device,
        )
        wp.launch(
            ck._clear_mass_transfer_kernel,
            dim=(n_boxes, n_particles),
            inputs=[p.work_mass_transfer],
            device=p.device,
        )
        return p.particles, p.total_mass_transfer

    # Unmapped particle lanes are not visited by the gas-indexed update kernels.
    # Clear total_mass_transfer once when unmapped lanes exist; otherwise
    # substep 0 overwrites every mapped entry directly.
    if p.has_unmapped_species:
        wp.launch(
            ck._clear_mass_transfer_kernel,
            dim=(n_boxes, n_particles),
            inputs=[p.total_mass_transfer],
            device=p.device,
        )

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
    is_mixed = p.algorithm_mode == "mixed_precision"
    if (
        use_tiled
        and n_gas == 1
        # A cooperative block cannot guard another box's inventory if
        # heat fails. Use separate proposal and commit launches instead.
        and (n_boxes == 1 or not int(p.independent_heat))
        and n_particles <= 1024
        and p.provider is None
        and p.after_substep is None
        and p.ion_material_indices is None
        and not p.write_work_proposal
        and int(p.surface_tension_mode) == 0
        and int(p.activity_mode)
        in (int(ck.ACTIVITY_MODE_IDEAL), int(ck.ACTIVITY_MODE_KAPPA))
        and opt.all_positive_vapor_diff
        and wp.get_device(p.device).is_cuda
    ):
        energy_arg = (
            p.energy_transfer if p.energy_transfer is not None else p.gas_delta
        )
        wp.launch_tiled(
            _single_launch_4substep_isothermal_coop,
            dim=[n_boxes],
            inputs=[
                p.particle_masses,
                p.particle_concentration,
                p.particle_charge,
                p.particle_density,
                opt.inv_density,
                opt.inv_molar_mass_reference,
                p.gas_concentration,
                p.gas_vapor_pressure,
                p.gas_molar_mass,
                p.surface_tension,
                p.kappas,
                p.mass_accommodation,
                p.diffusion_coefficient_vapor,
                p.latent_heat_values,
                p.latent_heat_enabled,
                p.heat_transition_factor,
                p.independent_heat,
                p.refresh_temperature,
                p.particle_volume,
                p.substep_time_step,
                p.candidate,
                p.finalized,
                p.total_mass_transfer,
                p.demand,
                p.release,
                p.scale,
                p.gas_delta,
                energy_arg,
                p.gas_partitioning,
                p.particle_to_gas,
                p.gas_to_particle,
                p.activity_enabled,
                p.activity_mode,
                p.water_species_index,
                wp.float64(p.kelvin_density),
                wp.int32(1 if p.distribution_kind == 3 else 0),
                wp.int32(1 if p.energy_transfer is not None else 0),
                wp.int32(1 if is_mixed else 0),
                p.failure,
            ],
            block_dim=BLOCK_DIM,
            device=p.device,
        )
        return p.particles, p.total_mass_transfer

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
        if is_mixed:
            wp.launch(
                _prepare_box_gas_factors_mp_kernel,
                dim=(n_boxes, n_gas),
                inputs=[
                    p.gas_concentration,
                    p.gas_molar_mass,
                    p.diffusion_coefficient_vapor,
                    p.mass_accommodation,
                    p.surface_tension,
                    p.gas_to_particle,
                    p.refresh_temperature,
                    p.mean_free_path,
                    p.substep_time_step,
                    opt.partial_pressure,
                    opt.path_factor,
                    opt.rate_prefactor,
                    opt.rate_prefactor_f32,
                    opt.fs_a_num_f32,
                    opt.fs_a_lin_f32,
                    opt.sigma_molar_f32,
                    opt.mean_free_path_f32,
                    opt.inv_rt_f32,
                ],
                device=p.device,
            )
            wp.launch(
                _fused_proposal_mixed_precision_kernel,
                dim=(n_boxes, n_particles),
                inputs=[
                    p.particle_masses,
                    p.particle_concentration,
                    p.particle_density,
                    opt.inv_density,
                    opt.inv_density_f32,
                    opt.inv_molar_mass_reference,
                    opt.partial_pressure,
                    opt.rate_prefactor_f32,
                    p.gas_vapor_pressure,
                    p.gas_molar_mass,
                    opt.molar_mass_f32,
                    opt.path_factor,
                    opt.sigma_molar_f32,
                    p.kappas,
                    p.effective_surface_tension,
                    p.activity_enabled,
                    p.activity_mode,
                    p.surface_tension_mode,
                    p.water_species_index,
                    opt.fs_a_num_f32,
                    opt.fs_a_lin_f32,
                    p.diffusion_coefficient_vapor,
                    p.latent_heat_values,
                    p.latent_heat_enabled,
                    p.heat_transition_factor,
                    p.independent_heat,
                    p.failure,
                    p.dynamic_viscosity,
                    opt.mean_free_path_f32,
                    opt.inv_rt_f32,
                    p.refresh_temperature,
                    p.substep_time_step,
                    p.work_mass_transfer,
                    p.candidate,
                    p.gas_partitioning,
                    p.particle_to_gas,
                    wp.float64(p.kelvin_density),
                    wp.int32(
                        1 if (p.write_work_proposal and substep == 3) else 0
                    ),
                ],
                device=p.device,
            )
        else:
            wp.launch(
                _prepare_box_gas_factors_kernel,
                dim=(n_boxes, n_gas),
                inputs=[
                    p.gas_concentration,
                    p.gas_molar_mass,
                    p.diffusion_coefficient_vapor,
                    p.mass_accommodation,
                    p.surface_tension,
                    p.gas_to_particle,
                    p.refresh_temperature,
                    p.substep_time_step,
                    opt.partial_pressure,
                    opt.path_factor,
                    opt.rate_prefactor,
                    opt.fs_a_num,
                    opt.fs_a_lin,
                    opt.sigma_molar,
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
                        opt.inv_density,
                        opt.inv_molar_mass_reference,
                        opt.partial_pressure,
                        opt.rate_prefactor,
                        p.gas_vapor_pressure,
                        p.gas_molar_mass,
                        opt.path_factor,
                        opt.sigma_molar,
                        p.kappas,
                        p.effective_surface_tension,
                        p.activity_enabled,
                        p.activity_mode,
                        p.surface_tension_mode,
                        p.water_species_index,
                        opt.fs_a_num,
                        opt.fs_a_lin,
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
                        wp.int32(
                            1 if (p.write_work_proposal and substep == 3) else 0
                        ),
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
                        opt.inv_density,
                        opt.inv_molar_mass_reference,
                        opt.partial_pressure,
                        opt.rate_prefactor,
                        p.gas_vapor_pressure,
                        p.gas_molar_mass,
                        opt.path_factor,
                        opt.sigma_molar,
                        p.kappas,
                        p.effective_surface_tension,
                        p.activity_enabled,
                        p.activity_mode,
                        p.surface_tension_mode,
                        p.water_species_index,
                        opt.fs_a_num,
                        opt.fs_a_lin,
                        p.diffusion_coefficient_vapor,
                        p.latent_heat_values,
                        p.latent_heat_enabled,
                        p.heat_transition_factor,
                        p.independent_heat,
                        p.failure,
                        p.dynamic_viscosity,
                        p.mean_free_path,
                        p.refresh_temperature,
                        p.substep_time_step,
                        p.work_mass_transfer,
                        p.candidate,
                        p.gas_partitioning,
                        p.particle_to_gas,
                        wp.float64(p.kelvin_density),
                        wp.int32(
                            1 if (p.write_work_proposal and substep == 3) else 0
                        ),
                    ],
                    device=p.device,
                )
        gate_ion_condensation(p)
        if use_tiled and opt.mb_blocks > 0:
            wp.launch_tiled(
                _multiblock_reduce_candidates,
                dim=[n_boxes, n_gas, opt.mb_blocks],
                inputs=[
                    p.particle_masses,
                    p.candidate,
                    p.particle_concentration,
                    p.gas_to_particle,
                    p.particle_volume,
                    opt.mb_pos,
                    opt.mb_neg,
                    opt.mb_unscaled,
                    p.failure,
                ],
                block_dim=BLOCK_DIM,
                device=p.device,
            )
            wp.launch_tiled(
                _multiblock_finish_scale,
                dim=[n_boxes, n_gas],
                inputs=[
                    p.gas_concentration,
                    p.gas_to_particle,
                    opt.mb_pos,
                    opt.mb_neg,
                    opt.mb_unscaled,
                    p.demand,
                    p.release,
                    p.scale,
                    p.gas_delta,
                    opt.mb_fast_ok,
                    p.failure,
                ],
                block_dim=64,
                device=p.device,
            )
            wp.launch_tiled(
                _multiblock_apply_fast_or_finalize,
                dim=[n_boxes, n_gas, opt.mb_blocks],
                inputs=[
                    p.particle_masses,
                    p.candidate,
                    p.particle_concentration,
                    p.gas_to_particle,
                    p.particle_volume,
                    p.scale,
                    p.finalized,
                    p.total_mass_transfer,
                    opt.mb_delta,
                    opt.mb_fast_ok,
                    p.failure,
                    wp.int32(substep),
                ],
                block_dim=BLOCK_DIM,
                device=p.device,
            )
            wp.launch_tiled(
                _multiblock_reconcile_fallback,
                dim=[n_boxes, n_gas],
                inputs=[
                    p.particle_masses,
                    p.particle_concentration,
                    p.gas_concentration,
                    p.gas_to_particle,
                    p.particle_volume,
                    p.finalized,
                    p.total_mass_transfer,
                    p.gas_delta,
                    opt.mb_delta,
                    opt.mb_fast_ok,
                    p.failure,
                    wp.int32(substep),
                ],
                block_dim=BLOCK_DIM,
                device=p.device,
            )
        elif use_tiled:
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
                    wp.int32(substep),
                ],
                block_dim=BLOCK_DIM,
                device=p.device,
            )
        else:
            wp.launch(
                _serial_scale_finalize_apply_couple,
                dim=(n_boxes, n_gas),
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
                    wp.int32(substep),
                ],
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
                    p.failure,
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
                    p.failure,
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
