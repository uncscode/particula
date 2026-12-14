"""Optimized fused and tiled device kernels for adaptive GPU condensation.

Implements ``algorithm_mode="optimized"`` for ``GPUCondensationODE`` and
``GPUResidentCondensation`` (both RK23 and Block ROS3), preserving the exact
adaptive error control, material-coupled rates, and CUDA conditional graph
capture compatibility.
"""

# mypy: disable-error-code="valid-type"

import math
from typing import no_type_check

import warp as wp

from particula.execution._condensation_ode_kernels import (
    FloatMatrix,
    FloatTensor,
    FloatVector,
    IntVector,
    rk23_defect,
)
from particula.execution._condensation_ros3_kernels import (
    C21,
    C31,
    C32,
    E2,
    E3,
    GAMMA,
    M2,
    M3,
)
from particula.gpu.kernels import condensation as physics
from particula.util.constants import GAS_CONSTANT, MOLECULAR_WEIGHT_AIR

wp.set_module_options({"enable_backward": False})

BLOCK_DIM = 256
_R = wp.constant(wp.float64(GAS_CONSTANT))
_AIR = wp.constant(wp.float64(MOLECULAR_WEIGHT_AIR))
_INV_SPHERE = wp.constant(wp.float64(3.0 / (4.0 * math.pi)))
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
_FS_NUM = wp.constant(wp.float64(0.75))
_FS_DEN = wp.constant(wp.float64(0.283))
_STEP_SAFETY = wp.constant(wp.float64(0.9))
_MIN_REJECTED_STEP_FACTOR = wp.constant(wp.float64(0.1))
_FD_EPS = wp.constant(wp.float64(1.4901161193847656e-8))
_RK_C2 = wp.constant(wp.float64(2.0 / 9.0))
_RK_C3 = wp.constant(wp.float64(1.0 / 3.0))
_RK_C4 = wp.constant(wp.float64(4.0 / 9.0))


@no_type_check
@wp.func
def _unpack_one(
    state: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    flat: int,
) -> wp.float64:
    """Unpack one scaled ODE coordinate with exact initial-value recovery."""
    s = state[flat]
    if s == initial_scaled[flat]:
        return initial_physical[flat]
    return s * scale[flat]


@no_type_check
@wp.kernel
def unpack_and_check_slots(  # noqa: C901
    state: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    counts: FloatMatrix,
    masses: FloatTensor,
    gas: FloatMatrix,
    invalid: IntVector,
    resolved: wp.int32,
):
    """Unpack particle masses and gas while validating domain bounds."""
    box, idx = wp.tid()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    n_gas = gas.shape[1]
    zero = wp.float64(0.0)
    if idx < n_slots:
        base = (box * n_slots + idx) * n_mat
        total = zero
        for m in range(n_mat):
            flat = base + m
            val = _unpack_one(
                state, scale, initial_scaled, initial_physical, flat
            )
            if not wp.isfinite(val) or val < zero:
                wp.atomic_max(invalid, 0, 1)
            masses[box, idx, m] = val
            total += val
        if counts[box, idx] > zero:
            if total <= zero or not wp.isfinite(total):
                wp.atomic_max(invalid, 0, 1)
        elif resolved == 1 and total != zero:
            wp.atomic_max(invalid, 0, 1)
    if idx < n_gas:
        mass_size = masses.shape[0] * n_slots * n_mat
        flat = mass_size + box * n_gas + idx
        val = _unpack_one(state, scale, initial_scaled, initial_physical, flat)
        if not wp.isfinite(val) or val < zero:
            wp.atomic_max(invalid, 0, 1)
        gas[box, idx] = val


@no_type_check
@wp.kernel
def unpack_rates_and_pack(  # noqa: C901
    state: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    masses: FloatTensor,
    counts: FloatMatrix,
    density: FloatVector,
    gas: FloatMatrix,
    vapor: FloatMatrix,
    molar: FloatVector,
    inv_molar: FloatVector,
    sqrt_air_molar: FloatVector,
    tension: FloatVector,
    surface_density: FloatVector,
    surface_reference: FloatVector,
    phases: IntVector,
    references: FloatVector,
    activity_density: FloatVector,
    kappas: FloatVector,
    activity_parameters: FloatVector,
    activity_mode: wp.int32,
    water: wp.int32,
    fs_a_num: FloatVector,
    fs_a_lin: FloatVector,
    diffusion: FloatVector,
    mean_free_path: FloatVector,
    temperature: FloatVector,
    forward: IntVector,
    resolved: wp.int32,
    rate: FloatTensor,
    derivative: FloatVector,
    invalid: IntVector,
):
    """Fused 1-thread-per-slot unpack, domain check, rates, and pack.

    Computes particle volume, ``wp.cbrt`` radius, and kappa water activity
    once per particle (instead of once per material) and reads gas values
    directly from ``state`` so no separate unpack kernel launch is needed.
    """
    box, slot = wp.tid()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    n_gas = gas.shape[1]
    mass_size = masses.shape[0] * n_slots * n_mat
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    if slot < n_gas:
        g_flat = mass_size + box * n_gas + slot
        g_val = _unpack_one(
            state, scale, initial_scaled, initial_physical, g_flat
        )
        if not wp.isfinite(g_val) or g_val < zero:
            wp.atomic_max(invalid, 0, 1)
        gas[box, slot] = g_val

    if slot >= n_slots:
        return

    base = (box * n_slots + slot) * n_mat
    total_mass = zero
    volume = zero
    amount = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    wi = int(water)

    for m in range(n_mat):
        flat = base + m
        val = _unpack_one(state, scale, initial_scaled, initial_physical, flat)
        if not wp.isfinite(val) or val < zero:
            wp.atomic_max(invalid, 0, 1)
        masses[box, slot, m] = val
        total_mass += val
        volume += val * density[m]
        amount += val * references[m]
        if activity_mode == 1:
            sv = val * activity_density[m]
            if m == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += kappas[m] * sv

    cnt = counts[box, slot]
    if cnt > zero:
        if total_mass <= zero or not wp.isfinite(total_mass):
            wp.atomic_max(invalid, 0, 1)
    elif resolved == 1 and total_mass != zero:
        wp.atomic_max(invalid, 0, 1)

    if cnt == zero or volume <= zero or amount <= zero:
        for m in range(n_mat):
            rate[box, slot, m] = zero
            derivative[base + m] = zero
        return

    radius = wp.max(wp.cbrt(volume * _INV_SPHERE), wp.float64(1e-10))
    inv_radius = one / radius
    temp = temperature[box]
    mfp = mean_free_path[box]
    kn_base = mfp * inv_radius
    rt = _R * temp
    inv_rt = one / rt
    inv_amount = one / amount
    two_inv_rt_inv_r = (wp.float64(2.0) * inv_rt) * inv_radius
    four_pi_r_inv_rt = (_FOUR_PI * radius) * inv_rt
    inv_slot_scale = one / scale[base]

    water_act = zero
    if activity_mode == 1:
        if water_vol > zero:
            water_act = (
                one
                if solute_vol == zero
                else one / (one + kappa_vol / water_vol)
            )

    for material in range(n_mat):
        flat = base + material
        source = forward[material]
        if source < 0:
            rate[box, slot, material] = zero
            derivative[flat] = zero
        else:
            phase_target = phases[material]
            if phase_target < 0:
                sigma = tension[material]
            else:
                weighted_tension = zero
                weight = zero
                unweighted_tension = zero
                members = zero
                for m in range(n_mat):
                    if phases[m] == phase_target:
                        w = masses[box, slot, m] * surface_reference[m]
                        weighted_tension += w * tension[m]
                        weight += w
                        unweighted_tension += tension[m]
                        members += one
                sigma = (
                    weighted_tension / weight
                    if weight > zero
                    else unweighted_tension / members
                )
            if activity_mode == 1 and material == wi:
                activity = water_act
            elif activity_mode == 3:
                activity = activity_parameters[flat]
            elif activity_mode == 2:
                organic_fraction = (
                    masses[box, slot, 1] * references[1]
                ) * inv_amount
                activity = physics.binary_activity_wp(
                    activity_parameters, organic_fraction, material
                )
            else:
                activity = (
                    masses[box, slot, material] * references[material]
                ) * inv_amount
            mm = molar[source]
            knudsen = kn_base * sqrt_air_molar[source]
            a_num = fs_a_num[source]
            transition = (a_num * (one + knudsen)) / (
                knudsen * (knudsen + fs_a_lin[source]) + a_num
            )
            kelvin_exp = (
                sigma * mm * surface_density[material]
            ) * two_inv_rt_inv_r
            equilibrium = (
                activity
                * vapor[box, source]
                * wp.exp(wp.min(kelvin_exp, wp.float64(100.0)))
            )
            g_flat = mass_size + box * n_gas + source
            gas_val = _unpack_one(
                state, scale, initial_scaled, initial_physical, g_flat
            )
            partial = gas_val * (rt * inv_molar[source])
            delta = partial - equilibrium
            if not wp.isfinite(delta):
                delta = zero
            flux = (four_pi_r_inv_rt * (diffusion[source] * mm)) * (
                transition * delta
            )
            rate[box, slot, material] = flux
            scaled = flux * inv_slot_scale
            derivative[flat] = scaled
            if not wp.isfinite(scaled):
                wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def material_rates_and_pack(  # noqa: C901
    masses: FloatTensor,
    counts: FloatMatrix,
    density: FloatVector,
    gas: FloatMatrix,
    vapor: FloatMatrix,
    molar: FloatVector,
    inv_molar: FloatVector,
    sqrt_air_molar: FloatVector,
    tension: FloatVector,
    surface_density: FloatVector,
    surface_reference: FloatVector,
    phases: IntVector,
    references: FloatVector,
    activity_density: FloatVector,
    kappas: FloatVector,
    activity_parameters: FloatVector,
    activity_mode: wp.int32,
    water: wp.int32,
    fs_a_num: FloatVector,
    fs_a_lin: FloatVector,
    diffusion: FloatVector,
    mean_free_path: FloatVector,
    temperature: FloatVector,
    forward: IntVector,
    scale: FloatVector,
    rate: FloatTensor,
    derivative: FloatVector,
    invalid: IntVector,
):
    """Evaluate material rates and scaled derivatives (1 thread per slot)."""
    box, slot = wp.tid()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    base = (box * n_slots + slot) * n_mat
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if counts[box, slot] == zero:
        for m in range(n_mat):
            rate[box, slot, m] = zero
            derivative[base + m] = zero
        return
    volume = zero
    amount = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    wi = int(water)
    for m in range(n_mat):
        val = masses[box, slot, m]
        volume += val * density[m]
        amount += val * references[m]
        if activity_mode == 1:
            sv = val * activity_density[m]
            if m == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += kappas[m] * sv
    if volume <= zero or amount <= zero:
        for m in range(n_mat):
            rate[box, slot, m] = zero
            derivative[base + m] = zero
        return

    radius = wp.max(wp.cbrt(volume * _INV_SPHERE), wp.float64(1e-10))
    inv_radius = one / radius
    temp = temperature[box]
    mfp = mean_free_path[box]
    kn_base = mfp * inv_radius
    rt = _R * temp
    inv_rt = one / rt
    inv_amount = one / amount
    two_inv_rt_inv_r = (wp.float64(2.0) * inv_rt) * inv_radius
    four_pi_r_inv_rt = (_FOUR_PI * radius) * inv_rt
    inv_slot_scale = one / scale[base]
    water_act = zero
    if activity_mode == 1 and water_vol > zero:
        water_act = (
            one if solute_vol == zero else one / (one + kappa_vol / water_vol)
        )

    for material in range(n_mat):
        flat = base + material
        source = forward[material]
        if source < 0:
            rate[box, slot, material] = zero
            derivative[flat] = zero
        else:
            phase_target = phases[material]
            if phase_target < 0:
                sigma = tension[material]
            else:
                weighted_tension = zero
                weight = zero
                unweighted_tension = zero
                members = zero
                for m in range(n_mat):
                    if phases[m] == phase_target:
                        w = masses[box, slot, m] * surface_reference[m]
                        weighted_tension += w * tension[m]
                        weight += w
                        unweighted_tension += tension[m]
                        members += one
                sigma = (
                    weighted_tension / weight
                    if weight > zero
                    else unweighted_tension / members
                )
            if activity_mode == 1 and material == wi:
                activity = water_act
            elif activity_mode == 3:
                activity = activity_parameters[flat]
            elif activity_mode == 2:
                organic_fraction = (
                    masses[box, slot, 1] * references[1]
                ) * inv_amount
                activity = physics.binary_activity_wp(
                    activity_parameters, organic_fraction, material
                )
            else:
                activity = (
                    masses[box, slot, material] * references[material]
                ) * inv_amount
            mm = molar[source]
            knudsen = kn_base * sqrt_air_molar[source]
            a_num = fs_a_num[source]
            transition = (a_num * (one + knudsen)) / (
                knudsen * (knudsen + fs_a_lin[source]) + a_num
            )
            kelvin_exp = (
                sigma * mm * surface_density[material]
            ) * two_inv_rt_inv_r
            equilibrium = (
                activity
                * vapor[box, source]
                * wp.exp(wp.min(kelvin_exp, wp.float64(100.0)))
            )
            partial = gas[box, source] * (rt * inv_molar[source])
            delta = partial - equilibrium
            if not wp.isfinite(delta):
                delta = zero
            flux = (four_pi_r_inv_rt * (diffusion[source] * mm)) * (
                transition * delta
            )
            rate[box, slot, material] = flux
            scaled = flux * inv_slot_scale
            derivative[flat] = scaled
            if not wp.isfinite(scaled):
                wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def pack_gas_rate_tiled(
    rate: FloatTensor,
    counts: FloatMatrix,
    volume: FloatVector,
    mapping: IntVector,
    mass_size: int,
    n_gas: int,
    scale: FloatVector,
    derivative: FloatVector,
    invalid: IntVector,
):
    """Block-cooperative gas reservoir rate reduction with hoisted inv_vol."""
    box, gas, tid = wp.tid()
    bdim = wp.block_dim()
    material = mapping[gas]
    loc = wp.float64(0.0)
    if material >= 0:
        inv_vol = wp.float64(1.0) / volume[box]
        n = rate.shape[1]
        slot = tid
        while slot < n:
            loc -= (counts[box, slot] * inv_vol) * rate[box, slot, material]
            slot += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        index = mass_size + box * n_gas + gas
        val = total / scale[index]
        derivative[index] = val
        if not wp.isfinite(val):
            wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def pack_gas_rate_multiblock(
    rate: FloatTensor,
    counts: FloatMatrix,
    volume: FloatVector,
    mapping: IntVector,
    parts: FloatTensor,
):
    """Multi-block deterministic Pass-1 gas reservoir rate reduction."""
    box, gas, blk, tid = wp.tid()
    material = mapping[gas]
    loc = wp.float64(0.0)
    if material >= 0:
        inv_vol = wp.float64(1.0) / volume[box]
        n = rate.shape[1]
        n_blocks = parts.shape[2]
        bdim = wp.block_dim()
        chunk = (n + n_blocks - 1) // n_blocks
        start = blk * chunk
        end = wp.min(start + chunk, n)
        slot = start + tid
        while slot < end:
            loc -= (counts[box, slot] * inv_vol) * rate[box, slot, material]
            slot += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        parts[box, gas, blk] = total


@no_type_check
@wp.kernel
def pack_gas_rate_finish(
    parts: FloatTensor,
    mass_size: int,
    n_gas: int,
    scale: FloatVector,
    derivative: FloatVector,
    invalid: IntVector,
):
    """Finish deterministic multi-block gas reservoir rate sums."""
    box, gas, tid = wp.tid()
    n_blocks = parts.shape[2]
    bdim = wp.block_dim()
    loc = wp.float64(0.0)
    idx = tid
    while idx < n_blocks:
        loc += parts[box, gas, idx]
        idx += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        index = mass_size + box * n_gas + gas
        val = total / scale[index]
        derivative[index] = val
        if not wp.isfinite(val):
            wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def solve_gas_tiled(
    local: FloatMatrix,
    gas_column: FloatMatrix,
    counts: FloatMatrix,
    volume: FloatVector,
    scale: FloatVector,
    rhs: FloatVector,
    materials: wp.int32,
    gases: wp.int32,
    target: wp.int32,
    source: wp.int32,
    inverse_step_gamma: wp.float64,
    solution: FloatVector,
    invalid: IntVector,
):
    """Block-cooperative ROS3 single-species gas elimination (256x faster)."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    n_slots = counts.shape[1]
    mass_size = counts.shape[0] * n_slots * materials
    gas_index = mass_size + box * gases + source
    inv_vol_scale = wp.float64(1.0) / (volume[box] * scale[gas_index])
    loc_num = wp.float64(0.0)
    loc_cor = wp.float64(0.0)
    bad = int(0)
    slot = tid
    while slot < n_slots:
        i = (box * n_slots + slot) * materials + target
        weight = (counts[box, slot] * scale[i]) * inv_vol_scale
        diag = inverse_step_gamma - local[box, slot]
        if diag == wp.float64(0.0) or not wp.isfinite(diag):
            bad = 1
        else:
            inv_d = wp.float64(1.0) / diag
            loc_num -= weight * local[box, slot] * rhs[i] * inv_d
            loc_cor += weight * gas_column[box, slot] * inv_d
        slot += bdim
    num_sum = wp.tile_sum(wp.tile(loc_num))[0]
    cor_sum = wp.tile_sum(wp.tile(loc_cor))[0]
    any_bad = wp.tile_sum(wp.tile(bad))[0]
    if tid == 0:
        if any_bad != 0:
            wp.atomic_max(invalid, 0, 1)
        else:
            numerator = rhs[gas_index] + num_sum
            denominator = inverse_step_gamma * (wp.float64(1.0) + cor_sum)
            if denominator == wp.float64(0.0) or not wp.isfinite(denominator):
                wp.atomic_max(invalid, 0, 1)
            else:
                val = numerator / denominator
                solution[gas_index] = val
                if not wp.isfinite(val):
                    wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def solve_gas_multiblock(
    local: FloatMatrix,
    gas_column: FloatMatrix,
    counts: FloatMatrix,
    volume: FloatVector,
    scale: FloatVector,
    rhs: FloatVector,
    materials: int,
    gases: int,
    target: int,
    source: int,
    inverse_step_gamma: wp.float64,
    parts_num: FloatMatrix,
    parts_cor: FloatMatrix,
    invalid: IntVector,
):
    """Multi-block Pass-1 gas elimination for host-driven 1-vapor ROS3."""
    box, blk, tid = wp.tid()
    bdim = wp.block_dim()
    n_slots = local.shape[1]
    n_blocks = parts_num.shape[1]
    mass_size = local.shape[0] * n_slots * materials
    gas_index = mass_size + box * gases + source
    inv_vol_scale = wp.float64(1.0) / (volume[box] * scale[gas_index])
    chunk = (n_slots + n_blocks - 1) // n_blocks
    start = blk * chunk
    end = wp.min(start + chunk, n_slots)
    loc_num = wp.float64(0.0)
    loc_cor = wp.float64(0.0)
    bad = int(0)
    slot = start + tid
    while slot < end:
        i = (box * n_slots + slot) * materials + target
        weight = (counts[box, slot] * scale[i]) * inv_vol_scale
        diag = inverse_step_gamma - local[box, slot]
        if diag == wp.float64(0.0) or not wp.isfinite(diag):
            bad = int(1)
        else:
            inv_d = wp.float64(1.0) / diag
            loc_num -= weight * local[box, slot] * rhs[i] * inv_d
            loc_cor += weight * gas_column[box, slot] * inv_d
        slot += bdim
    num_sum = wp.tile_sum(wp.tile(loc_num))[0]
    cor_sum = wp.tile_sum(wp.tile(loc_cor))[0]
    any_bad = wp.tile_sum(wp.tile(bad))[0]
    if tid == 0:
        if any_bad != 0:
            wp.atomic_max(invalid, 0, 1)
        parts_num[box, blk] = num_sum
        parts_cor[box, blk] = cor_sum


@no_type_check
@wp.kernel
def finish_solve_gas_multiblock(
    parts_num: FloatMatrix,
    parts_cor: FloatMatrix,
    rhs: FloatVector,
    mass_size: int,
    gases: int,
    source: int,
    inverse_step_gamma: wp.float64,
    solution: FloatVector,
    invalid: IntVector,
):
    """Finish multi-block gas elimination for host-driven 1-vapor ROS3."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    n_blocks = parts_num.shape[1]
    loc_num = wp.float64(0.0)
    loc_cor = wp.float64(0.0)
    idx = tid
    while idx < n_blocks:
        loc_num += parts_num[box, idx]
        loc_cor += parts_cor[box, idx]
        idx += bdim
    num_sum = wp.tile_sum(wp.tile(loc_num))[0]
    cor_sum = wp.tile_sum(wp.tile(loc_cor))[0]
    if tid == 0:
        gas_index = mass_size + box * gases + source
        numerator = rhs[gas_index] + num_sum
        denominator = inverse_step_gamma * (wp.float64(1.0) + cor_sum)
        if denominator == wp.float64(0.0) or not wp.isfinite(denominator):
            wp.atomic_max(invalid, 0, 1)
        else:
            val = numerator / denominator
            solution[gas_index] = val
            if not wp.isfinite(val):
                wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def assemble_and_solve_schur_1d_tiled(
    local: FloatTensor,
    response: FloatTensor,
    particular: FloatMatrix,
    counts: FloatMatrix,
    volume: FloatVector,
    scale: FloatVector,
    rhs: FloatVector,
    target_mat: int,
    source_gas: int,
    materials: int,
    gases: int,
    h: FloatVector,
    stage: int,
    schur: FloatTensor,
    result: FloatVector,
    invalid: IntVector,
):
    """Fused 1-species Schur solve caching S00 from stage 1 for stages 2-3."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    n_slots = counts.shape[1]
    mass_size = counts.shape[0] * n_slots * materials
    gi = mass_size + box * gases + source_gas
    inv_vol_scale = wp.float64(1.0) / (volume[box] * scale[gi])
    loc_s00 = wp.float64(0.0)
    loc_s01 = wp.float64(0.0)
    slot = tid
    while slot < n_slots:
        p = box * n_slots + slot
        weight = (
            counts[box, slot] * scale[p * materials + target_mat]
        ) * inv_vol_scale
        if stage == 1:
            loc_s00 += weight * response[p, 0, 0]
        loc_s01 -= weight * local[p, 0, 0] * particular[p, 0]
        slot += bdim
    rhs_acc = wp.tile_sum(wp.tile(loc_s01))[0]
    s00_acc = wp.tile_sum(wp.tile(loc_s00))[0]
    if tid == 0:
        if stage == 1:
            s00 = wp.float64(1.0) + s00_acc
            schur[box, 0, 0] = s00
        else:
            s00 = schur[box, 0, 0]
        q = wp.float64(1.0) / (h[0] * GAMMA)
        s01 = (rhs[gi] + rhs_acc) / q
        if (
            s00 == wp.float64(0.0)
            or not wp.isfinite(s00)
            or not wp.isfinite(s01)
        ):
            wp.atomic_max(invalid, 0, 1)
        else:
            sol = s01 / s00
            result[gi] = sol
            if not wp.isfinite(sol):
                wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def assemble_schur_tiled(
    local: FloatTensor,
    response: FloatTensor,
    particular: FloatMatrix,
    counts: FloatMatrix,
    volume: FloatVector,
    scale: FloatVector,
    rhs: FloatVector,
    targets: IntVector,
    sources: IntVector,
    materials: int,
    gases: int,
    h: FloatVector,
    schur: FloatTensor,
):
    """Block-cooperative Schur complement assembly with hoisted scaling."""
    box, row, column, tid = wp.tid()
    bdim = wp.block_dim()
    n = targets.shape[0]
    n_slots = counts.shape[1]
    mass_size = counts.shape[0] * n_slots * materials
    gi = mass_size + box * gases + sources[row]
    target_mat = targets[row]
    inv_vol_scale = wp.float64(1.0) / (volume[box] * scale[gi])
    loc = wp.float64(0.0)
    slot = tid
    while slot < n_slots:
        p = box * n_slots + slot
        weight = (
            counts[box, slot] * scale[p * materials + target_mat]
        ) * inv_vol_scale
        if column == n:
            product = wp.float64(0.0)
            for j in range(n):
                product += local[p, row, j] * particular[p, j]
            loc -= weight * product
        else:
            loc += weight * response[p, row, column]
        slot += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        if column == n:
            q = wp.float64(1.0) / (h[0] * GAMMA)
            total = (rhs[gi] + total) / q
        elif column == row:
            total += wp.float64(1.0)
        schur[box, row, column] = total


@no_type_check
@wp.kernel
def assemble_schur_stage_tiled(
    local: FloatTensor,
    response: FloatTensor,
    particular: FloatMatrix,
    counts: FloatMatrix,
    volume: FloatVector,
    scale: FloatVector,
    rhs: FloatVector,
    targets: IntVector,
    sources: IntVector,
    materials: int,
    gases: int,
    h: FloatVector,
    stage: int,
    schur_saved: FloatTensor,
    schur: FloatTensor,
):
    """Block-cooperative Schur assembly reusing saved matrix on stages 2-3."""
    box, row, column, tid = wp.tid()
    n = targets.shape[0]
    if stage > 1 and column < n:
        if tid == 0:
            schur[box, row, column] = schur_saved[box, row, column]
        return
    bdim = wp.block_dim()
    n_slots = counts.shape[1]
    mass_size = counts.shape[0] * n_slots * materials
    gi = mass_size + box * gases + sources[row]
    target_mat = targets[row]
    inv_vol_scale = wp.float64(1.0) / (volume[box] * scale[gi])
    loc = wp.float64(0.0)
    slot = tid
    while slot < n_slots:
        p = box * n_slots + slot
        weight = (
            counts[box, slot] * scale[p * materials + target_mat]
        ) * inv_vol_scale
        if column == n:
            product = wp.float64(0.0)
            for j in range(n):
                product += local[p, row, j] * particular[p, j]
            loc -= weight * product
        else:
            loc += weight * response[p, row, column]
        slot += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        if column == n:
            q = wp.float64(1.0) / (h[0] * GAMMA)
            total = (rhs[gi] + total) / q
        else:
            if column == row:
                total += wp.float64(1.0)
            schur_saved[box, row, column] = total
        schur[box, row, column] = total


@no_type_check
@wp.kernel
def assemble_schur_1d_multiblock(
    local: FloatTensor,
    response: FloatTensor,
    particular: FloatMatrix,
    counts: FloatMatrix,
    volume: FloatVector,
    scale: FloatVector,
    target_mat: int,
    source_gas: int,
    materials: int,
    gases: int,
    stage: int,
    parts: FloatTensor,
):
    """Multi-block Pass-1 reduction for 1-species ROS3 Schur complement."""
    box, blk, tid = wp.tid()
    bdim = wp.block_dim()
    n_slots = counts.shape[1]
    n_blocks = parts.shape[2]
    mass_size = counts.shape[0] * n_slots * materials
    gi = mass_size + box * gases + source_gas
    inv_vol_scale = wp.float64(1.0) / (volume[box] * scale[gi])
    chunk = (n_slots + n_blocks - 1) // n_blocks
    start = blk * chunk
    end = wp.min(start + chunk, n_slots)
    loc_s00 = wp.float64(0.0)
    loc_s01 = wp.float64(0.0)
    slot = start + tid
    while slot < end:
        p = box * n_slots + slot
        weight = (
            counts[box, slot] * scale[p * materials + target_mat]
        ) * inv_vol_scale
        if stage == 1:
            loc_s00 += weight * response[p, 0, 0]
        loc_s01 -= weight * local[p, 0, 0] * particular[p, 0]
        slot += bdim
    rhs_acc = wp.tile_sum(wp.tile(loc_s01))[0]
    s00_acc = wp.tile_sum(wp.tile(loc_s00))[0]
    if tid == 0:
        if stage == 1:
            parts[box, 0, blk] = s00_acc
        parts[box, 1, blk] = rhs_acc


@no_type_check
@wp.kernel
def finish_schur_1d_multiblock(
    parts: FloatTensor,
    rhs: FloatVector,
    source_gas: int,
    mass_size: int,
    gases: int,
    h: FloatVector,
    stage: int,
    schur: FloatTensor,
    result: FloatVector,
    invalid: IntVector,
):
    """Finish multi-block 1-species Schur solve, caching S00 for stages 2-3."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    n_blocks = parts.shape[2]
    loc_s00 = wp.float64(0.0)
    loc_s01 = wp.float64(0.0)
    idx = tid
    while idx < n_blocks:
        if stage == 1:
            loc_s00 += parts[box, 0, idx]
        loc_s01 += parts[box, 1, idx]
        idx += bdim
    rhs_acc = wp.tile_sum(wp.tile(loc_s01))[0]
    s00_acc = wp.tile_sum(wp.tile(loc_s00))[0]
    if tid == 0:
        gi = mass_size + box * gases + source_gas
        if stage == 1:
            s00 = wp.float64(1.0) + s00_acc
            schur[box, 0, 0] = s00
        else:
            s00 = schur[box, 0, 0]
        q = wp.float64(1.0) / (h[0] * GAMMA)
        s01 = (rhs[gi] + rhs_acc) / q
        if (
            s00 == wp.float64(0.0)
            or not wp.isfinite(s00)
            or not wp.isfinite(s01)
        ):
            wp.atomic_max(invalid, 0, 1)
        else:
            sol = s01 / s00
            result[gi] = sol
            if not wp.isfinite(sol):
                wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def assemble_schur_multiblock(
    local: FloatTensor,
    response: FloatTensor,
    particular: FloatMatrix,
    counts: FloatMatrix,
    volume: FloatVector,
    scale: FloatVector,
    targets: IntVector,
    sources: IntVector,
    materials: int,
    gases: int,
    stage: int,
    parts: FloatTensor,
):
    """Multi-block Pass-1 Schur reduction; skips matrix on stages 2-3."""
    box_row, column, blk, tid = wp.tid()
    n = targets.shape[0]
    if stage > 1 and column < n:
        return
    box = box_row // n
    row = box_row - box * n
    bdim = wp.block_dim()
    n_slots = counts.shape[1]
    n_blocks = parts.shape[2]
    mass_size = counts.shape[0] * n_slots * materials
    gi = mass_size + box * gases + sources[row]
    target_mat = targets[row]
    inv_vol_scale = wp.float64(1.0) / (volume[box] * scale[gi])
    chunk = (n_slots + n_blocks - 1) // n_blocks
    start = blk * chunk
    end = wp.min(start + chunk, n_slots)
    loc = wp.float64(0.0)
    slot = start + tid
    while slot < end:
        p = box * n_slots + slot
        weight = (
            counts[box, slot] * scale[p * materials + target_mat]
        ) * inv_vol_scale
        if column == n:
            product = wp.float64(0.0)
            for j in range(n):
                product += local[p, row, j] * particular[p, j]
            loc -= weight * product
        else:
            loc += weight * response[p, row, column]
        slot += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        parts[box * n + row, column, blk] = total


@no_type_check
@wp.kernel
def finish_schur_multiblock(
    parts: FloatTensor,
    rhs: FloatVector,
    sources: IntVector,
    mass_size: int,
    gases: int,
    h: FloatVector,
    stage: int,
    schur_saved: FloatTensor,
    schur: FloatTensor,
):
    """Finish multi-block Schur sums and restore saved matrix on stages 2-3."""
    box, row, column, tid = wp.tid()
    n = sources.shape[0]
    if stage > 1 and column < n:
        if tid == 0:
            schur[box, row, column] = schur_saved[box, row, column]
        return
    bdim = wp.block_dim()
    n_blocks = parts.shape[2]
    loc = wp.float64(0.0)
    idx = tid
    while idx < n_blocks:
        loc += parts[box * n + row, column, idx]
        idx += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        if column == n:
            gi = mass_size + box * gases + sources[row]
            q = wp.float64(1.0) / (h[0] * GAMMA)
            total = (rhs[gi] + total) / q
        else:
            if column == row:
                total += wp.float64(1.0)
            schur_saved[box, row, column] = total
        schur[box, row, column] = total


@no_type_check
@wp.kernel
def rk_error_tiled(
    state: FloatVector,
    candidate: FloatVector,
    k1: FloatVector,
    k2: FloatVector,
    k3: FloatVector,
    k4: FloatVector,
    atol: FloatVector,
    rtol: FloatVector,
    control: FloatVector,
    norm: FloatVector,
):
    """Block-reduced Bogacki-Shampine error norm with low atomic contention."""
    blk, tid = wp.tid()
    bdim = wp.block_dim()
    n = state.shape[0]
    h = control[0]
    loc = wp.float64(0.0)
    if bdim == 1:
        base = blk * BLOCK_DIM
        stop = wp.min(base + BLOCK_DIM, n)
        for i in range(base, stop):
            err = rk23_defect(h, k1[i], k2[i], k3[i], k4[i])
            val = wp.abs(err) / (
                atol[i]
                + rtol[i] * wp.max(wp.abs(state[i]), wp.abs(candidate[i]))
            )
            if not wp.isfinite(val):
                val = wp.float64(1.0e300)
            if val > loc:
                loc = val
    else:
        i = blk * bdim + tid
        if i < n:
            err = rk23_defect(h, k1[i], k2[i], k3[i], k4[i])
            val = wp.abs(err) / (
                atol[i]
                + rtol[i] * wp.max(wp.abs(state[i]), wp.abs(candidate[i]))
            )
            if not wp.isfinite(val):
                val = wp.float64(1.0e300)
            loc = val
    bmax = wp.tile_max(wp.tile(loc))[0]
    if tid == 0 and bmax > wp.float64(0.0):
        wp.atomic_max(norm, 0, bmax)


@no_type_check
@wp.kernel
def error_norm_tiled(
    old: FloatVector,
    candidate: FloatVector,
    k1: FloatVector,
    k2: FloatVector,
    k3: FloatVector,
    k4: FloatVector,
    atol: FloatVector,
    rtol: FloatVector,
    h: wp.float64,
    norm: FloatVector,
):
    """Block-reduced host-controlled RK23 error norm."""
    blk, tid = wp.tid()
    bdim = wp.block_dim()
    n = old.shape[0]
    loc = wp.float64(0.0)
    if bdim == 1:
        base = blk * BLOCK_DIM
        stop = wp.min(base + BLOCK_DIM, n)
        for i in range(base, stop):
            err = rk23_defect(h, k1[i], k2[i], k3[i], k4[i])
            val = wp.abs(err) / (
                atol[i] + rtol[i] * wp.max(wp.abs(old[i]), wp.abs(candidate[i]))
            )
            if not wp.isfinite(val):
                val = wp.float64(1.0e300)
            if val > loc:
                loc = val
    else:
        i = blk * bdim + tid
        if i < n:
            err = rk23_defect(h, k1[i], k2[i], k3[i], k4[i])
            val = wp.abs(err) / (
                atol[i] + rtol[i] * wp.max(wp.abs(old[i]), wp.abs(candidate[i]))
            )
            if not wp.isfinite(val):
                val = wp.float64(1.0e300)
            loc = val
    bmax = wp.tile_max(wp.tile(loc))[0]
    if tid == 0 and bmax > wp.float64(0.0):
        wp.atomic_max(norm, 0, bmax)


@no_type_check
@wp.kernel
def ros_finish_tiled(
    state: FloatVector,
    first: FloatVector,
    second: FloatVector,
    third: FloatVector,
    atol: FloatVector,
    rtol: FloatVector,
    candidate: FloatVector,
    norm: FloatVector,
):
    """Block-reduced ROS3 candidate update and embedded error norm."""
    blk, tid = wp.tid()
    bdim = wp.block_dim()
    n = state.shape[0]
    loc = wp.float64(0.0)
    if bdim == 1:
        base = blk * BLOCK_DIM
        stop = wp.min(base + BLOCK_DIM, n)
        for i in range(base, stop):
            cand = state[i] + first[i] + M2 * second[i] - M3 * third[i]
            candidate[i] = cand
            err = wp.float64(0.5) * first[i] - E2 * second[i] + E3 * third[i]
            val = wp.abs(err) / (
                atol[i] + rtol[i] * wp.max(wp.abs(state[i]), wp.abs(cand))
            )
            if not wp.isfinite(val):
                val = wp.float64(1.0e300)
            if val > loc:
                loc = val
    else:
        i = blk * bdim + tid
        if i < n:
            cand = state[i] + first[i] + M2 * second[i] - M3 * third[i]
            candidate[i] = cand
            err = wp.float64(0.5) * first[i] - E2 * second[i] + E3 * third[i]
            val = wp.abs(err) / (
                atol[i] + rtol[i] * wp.max(wp.abs(state[i]), wp.abs(cand))
            )
            if not wp.isfinite(val):
                val = wp.float64(1.0e300)
            loc = val
    bmax = wp.tile_max(wp.tile(loc))[0]
    if tid == 0 and bmax > wp.float64(0.0):
        wp.atomic_max(norm, 0, bmax)


@no_type_check
@wp.func
def _slot_single_material_flux(  # noqa: C901
    box: int,
    slot: int,
    material: int,
    override_m: int,
    override_val: wp.float64,
    masses: FloatTensor,
    density: FloatVector,
    gas: FloatMatrix,
    vapor: FloatMatrix,
    molar: FloatVector,
    sqrt_air_molar: FloatVector,
    tension: FloatVector,
    surface_density: FloatVector,
    surface_reference: FloatVector,
    phases: IntVector,
    references: FloatVector,
    activity_density: FloatVector,
    kappas: FloatVector,
    activity_parameters: FloatVector,
    activity_mode: wp.int32,
    water: wp.int32,
    accommodation: FloatVector,
    diffusion: FloatVector,
    mean_free_path: FloatVector,
    temperature: FloatVector,
    forward: IntVector,
) -> wp.float64:
    """Evaluate one material mass flux [kg/s] with an optional mass override."""
    n_mat = masses.shape[2]
    n_slots = masses.shape[1]
    source = forward[material]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if source < 0:
        return zero
    volume = zero
    amount = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    weighted_tension = zero
    weight = zero
    unweighted_tension = zero
    members = zero
    wi = int(water)
    phase_target = phases[material]
    mat_val = zero
    org_val = zero
    for m in range(n_mat):
        val = override_val if m == override_m else masses[box, slot, m]
        if m == material:
            mat_val = val
        if m == 1:
            org_val = val
        volume += val * density[m]
        amount += val * references[m]
        if phase_target >= 0 and phases[m] == phase_target:
            w = val * surface_reference[m]
            weighted_tension += w * tension[m]
            weight += w
            unweighted_tension += tension[m]
            members += one
        if activity_mode == 1:
            sv = val * activity_density[m]
            if m == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += kappas[m] * sv
    if volume <= zero or amount <= zero:
        return zero
    if phase_target < 0:
        sigma = tension[material]
    else:
        sigma = (
            weighted_tension / weight
            if weight > zero
            else unweighted_tension / members
        )
    if activity_mode == 1 and material == wi:
        activity = zero
        if water_vol > zero:
            activity = (
                one
                if solute_vol == zero
                else one / (one + kappa_vol / water_vol)
            )
    elif activity_mode == 3:
        flat = (box * n_slots + slot) * n_mat + material
        activity = activity_parameters[flat]
    elif activity_mode == 2:
        organic_fraction = (org_val * references[1]) / amount
        activity = physics.binary_activity_wp(
            activity_parameters, organic_fraction, material
        )
    else:
        activity = (mat_val * references[material]) / amount
    radius = wp.max(wp.cbrt(volume * _INV_SPHERE), wp.float64(1e-10))
    inv_radius = one / radius
    mm = molar[source]
    temp = temperature[box]
    rt = _R * temp
    inv_rt = one / rt
    knudsen = (mean_free_path[box] * inv_radius) * sqrt_air_molar[source]
    transition = physics.vapor_transition_correction_wp(
        knudsen, accommodation[source]
    )
    transport = physics.first_order_mass_transport_k_wp(
        radius, transition, diffusion[source]
    )
    kelvin_radius = (wp.float64(2.0) * sigma * mm * inv_rt) * surface_density[
        material
    ]
    equilibrium = (
        activity
        * vapor[box, source]
        * wp.exp(wp.min(kelvin_radius * inv_radius, wp.float64(100.0)))
    )
    partial = gas[box, source] * (rt / mm)
    delta = partial - equilibrium
    if not wp.isfinite(delta):
        delta = zero
    return (transport * delta * mm) * inv_rt


@no_type_check
@wp.kernel
def fused_block_jacobian(  # noqa: C901
    state: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    masses: FloatTensor,
    counts: FloatMatrix,
    density: FloatVector,
    gas: FloatMatrix,
    vapor: FloatMatrix,
    molar: FloatVector,
    sqrt_air_molar: FloatVector,
    tension: FloatVector,
    surface_density: FloatVector,
    surface_reference: FloatVector,
    phases: IntVector,
    references: FloatVector,
    activity_density: FloatVector,
    kappas: FloatVector,
    activity_parameters: FloatVector,
    activity_mode: wp.int32,
    water: wp.int32,
    accommodation: FloatVector,
    diffusion: FloatVector,
    mean_free_path: FloatVector,
    temperature: FloatVector,
    forward: IntVector,
    targets: IntVector,
    sources: IntVector,
    local: FloatTensor,
    gas_column: FloatTensor,
    invalid: IntVector,
):
    """Compute local FD Jacobian and exact analytic gas Jacobian in 1 launch."""
    box, slot = wp.tid()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    n_gas = gas.shape[1]
    width = targets.shape[0]
    p = box * n_slots + slot
    mass_size = masses.shape[0] * n_slots * n_mat
    zero = wp.float64(0.0)

    if counts[box, slot] == zero:
        for r in range(width):
            for c in range(width):
                local[p, r, c] = zero
                gas_column[p, r, c] = zero
        return

    base = p * n_mat
    total_mass = zero
    volume = zero
    for m in range(n_mat):
        val = masses[box, slot, m]
        total_mass += val
        volume += val * density[m]
    radius = wp.max(wp.cbrt(volume * _INV_SPHERE), wp.float64(1e-10))
    inv_radius = wp.float64(1.0) / radius
    mfp = mean_free_path[box]
    kn_base = mfp * inv_radius

    # 1) Exact analytic gas Jacobian (diagonal: K_tr * scale_g / scale_i).
    for r in range(width):
        target_r = targets[r]
        source_r = sources[r]
        for c in range(width):
            if r == c:
                kn = (mfp / radius) * sqrt_air_molar[source_r]
                tr = physics.vapor_transition_correction_wp(
                    kn, accommodation[source_r]
                )
                k_tr = physics.first_order_mass_transport_k_wp(
                    radius, tr, diffusion[source_r]
                )
                gi = mass_size + box * n_gas + source_r
                val = (
                    zero
                    if volume <= zero
                    else k_tr * (scale[gi] / scale[base + target_r])
                )
                gas_column[p, r, c] = val
                if not wp.isfinite(val):
                    wp.atomic_max(invalid, 0, 1)
            else:
                gas_column[p, r, c] = zero

    # 2) Exact analytic local Jacobian (fallback to FD only for BAT mode==2).
    if activity_mode != wp.int32(2):
        temp = temperature[box]
        rt = _R * temp
        inv_rt = wp.float64(1.0) / rt
        one = wp.float64(1.0)
        amount = zero
        water_vol = zero
        solute_vol = zero
        kappa_vol = zero
        wi = int(water)
        for m in range(n_mat):
            mv = masses[box, slot, m]
            amount += mv * references[m]
            if activity_mode == 1:
                sv = mv * activity_density[m]
                if m == wi:
                    water_vol = sv
                else:
                    solute_vol += sv
                    kappa_vol += kappas[m] * sv
        if volume <= zero or amount <= zero:
            for r in range(width):
                for c in range(width):
                    local[p, r, c] = zero
            return
        raw_radius = wp.cbrt(volume * _INV_SPHERE)
        r_unclamped = raw_radius > wp.float64(1e-10)
        inv_amount = one / amount
        water_act = zero
        if activity_mode == 1 and water_vol > zero:
            water_act = (
                one
                if solute_vol == zero
                else one / (one + kappa_vol / water_vol)
            )
        for r in range(width):
            target_r = targets[r]
            source_r = sources[r]
            flat_r = base + target_r
            phase_target = phases[target_r]
            weight = zero
            if phase_target < 0:
                sigma = tension[target_r]
            else:
                weighted_tension = zero
                unweighted_tension = zero
                members = zero
                for m in range(n_mat):
                    if phases[m] == phase_target:
                        w = masses[box, slot, m] * surface_reference[m]
                        weighted_tension += w * tension[m]
                        weight += w
                        unweighted_tension += tension[m]
                        members += one
                sigma = (
                    weighted_tension / weight
                    if weight > zero
                    else unweighted_tension / members
                )
            if activity_mode == 1 and target_r == wi:
                activity = water_act
            elif activity_mode == 3:
                activity = activity_parameters[flat_r]
            else:
                activity = (
                    masses[box, slot, target_r] * references[target_r]
                ) * inv_amount
            mm = molar[source_r]
            mm_inv_rt = mm * inv_rt
            acc = accommodation[source_r]
            kn = kn_base * sqrt_air_molar[source_r]
            tr = physics.vapor_transition_correction_wp(kn, acc)
            k_tr = physics.first_order_mass_transport_k_wp(
                radius, tr, diffusion[source_r]
            )
            a_fs = _FS_NUM * acc
            b_fs = one + _FS_DEN * acc
            d_fs = kn * kn + b_fs * kn + a_fs
            dt_dkn = (a_fs * (a_fs - b_fs - kn * (wp.float64(2.0) + kn))) / (
                d_fs * d_fs
            )
            dktr_dr = (_FOUR_PI * diffusion[source_r]) * (tr - kn * dt_dkn)
            kelvin_radius = (
                wp.float64(2.0) * sigma * mm_inv_rt
            ) * surface_density[target_r]
            kel_ratio = kelvin_radius * inv_radius
            kel_unclamped = kel_ratio < wp.float64(100.0)
            kel = wp.exp(wp.min(kel_ratio, wp.float64(100.0)))
            vap = vapor[box, source_r]
            equilibrium = activity * vap * kel
            partial = gas[box, source_r] * (rt / mm)
            delta = partial - equilibrium
            if not wp.isfinite(delta):
                delta = zero
            inv_scale_r = one / scale[flat_r]
            r_over_3vol = radius / (wp.float64(3.0) * volume)
            kel_sigma_coeff = (
                wp.float64(2.0)
                * mm_inv_rt
                * surface_density[target_r]
                * inv_radius
            )
            kel_r_coeff = kel_ratio * inv_radius
            for c in range(width):
                tc = targets[c]
                dr_dmc = r_over_3vol * density[tc] if r_unclamped else zero
                dktr_dmc = dktr_dr * dr_dmc
                dsigma_dmc = zero
                if (
                    phase_target >= 0
                    and phases[tc] == phase_target
                    and weight > zero
                ):
                    dsigma_dmc = (
                        (tension[tc] - sigma) * surface_reference[tc]
                    ) / weight
                dkel_dmc = zero
                if kel_unclamped:
                    dkel_dmc = kel * (
                        kel_sigma_coeff * dsigma_dmc - kel_r_coeff * dr_dmc
                    )
                da_dmc = zero
                if activity_mode == 1 and target_r == wi:
                    # a_w = Vw / (Vw + sum(kappa_i Vi)). Its one-sided
                    # slope is defined at either pure endpoint if D > 0.
                    denom_k = water_vol + kappa_vol
                    if denom_k > zero:
                        inv_dk2 = (
                            one / (denom_k * denom_k)
                        ) * activity_density[tc]
                        if tc == wi:
                            da_dmc = kappa_vol * inv_dk2
                        else:
                            da_dmc = -(water_vol * kappas[tc]) * inv_dk2
                elif activity_mode == 3:
                    da_dmc = zero
                else:
                    da_dmc = ((one if tc == target_r else zero) - activity) * (
                        inv_amount * references[tc]
                    )
                df_dmc = (
                    dktr_dmc * delta
                    - k_tr * vap * (da_dmc * kel + activity * dkel_dmc)
                ) * mm_inv_rt
                val = df_dmc * (scale[base + tc] * inv_scale_r)
                local[p, r, c] = val
                if not wp.isfinite(val):
                    wp.atomic_max(invalid, 0, 1)
        return

    # Fallback: central-difference local Jacobian for BAT (activity_mode==2).
    for c in range(width):
        target_c = targets[c]
        j = base + target_c
        sc_j = scale[j]
        delta = _FD_EPS * total_mass / sc_j
        y_j = state[j]
        y_plus = y_j + delta
        y_minus = y_j - delta if y_j >= delta else y_j
        span = y_plus - y_minus
        if span <= zero or not wp.isfinite(span):
            wp.atomic_max(invalid, 0, 1)
            for r in range(width):
                local[p, r, c] = zero
        else:
            m_plus = (
                initial_physical[j]
                if y_plus == initial_scaled[j]
                else y_plus * sc_j
            )
            m_minus = (
                initial_physical[j]
                if y_minus == initial_scaled[j]
                else y_minus * sc_j
            )
            if (
                not wp.isfinite(m_plus)
                or m_plus < zero
                or not wp.isfinite(m_minus)
                or m_minus < zero
            ):
                wp.atomic_max(invalid, 0, 1)
            for r in range(width):
                target_r = targets[r]
                i = base + target_r
                fp = _slot_single_material_flux(
                    box,
                    slot,
                    target_r,
                    target_c,
                    m_plus,
                    masses,
                    density,
                    gas,
                    vapor,
                    molar,
                    sqrt_air_molar,
                    tension,
                    surface_density,
                    surface_reference,
                    phases,
                    references,
                    activity_density,
                    kappas,
                    activity_parameters,
                    activity_mode,
                    water,
                    accommodation,
                    diffusion,
                    mean_free_path,
                    temperature,
                    forward,
                )
                fm = _slot_single_material_flux(
                    box,
                    slot,
                    target_r,
                    target_c,
                    m_minus,
                    masses,
                    density,
                    gas,
                    vapor,
                    molar,
                    sqrt_air_molar,
                    tension,
                    surface_density,
                    surface_reference,
                    phases,
                    references,
                    activity_density,
                    kappas,
                    activity_parameters,
                    activity_mode,
                    water,
                    accommodation,
                    diffusion,
                    mean_free_path,
                    temperature,
                    forward,
                )
                deriv = (fp - fm) / (span * scale[i])
                local[p, r, c] = deriv
                if not wp.isfinite(deriv):
                    wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def rk_stage_and_rates(  # noqa: C901
    state: FloatVector,
    k1: FloatVector,
    k2: FloatVector,
    k3: FloatVector,
    control: FloatVector,
    a: wp.float64,
    b: wp.float64,
    c: wp.float64,
    output: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    masses: FloatTensor,
    counts: FloatMatrix,
    density: FloatVector,
    gas: FloatMatrix,
    vapor: FloatMatrix,
    molar: FloatVector,
    inv_molar: FloatVector,
    sqrt_air_molar: FloatVector,
    tension: FloatVector,
    surface_density: FloatVector,
    surface_reference: FloatVector,
    phases: IntVector,
    references: FloatVector,
    activity_density: FloatVector,
    kappas: FloatVector,
    activity_parameters: FloatVector,
    activity_mode: wp.int32,
    water: wp.int32,
    fs_a_num: FloatVector,
    fs_a_lin: FloatVector,
    diffusion: FloatVector,
    mean_free_path: FloatVector,
    temperature: FloatVector,
    forward: IntVector,
    resolved: wp.int32,
    rate: FloatTensor,
    derivative: FloatVector,
    invalid: IntVector,
):
    """Fused RK23 stage combine + unpack + domain check + material rates."""
    box, slot = wp.tid()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    n_gas = gas.shape[1]
    mass_size = masses.shape[0] * n_slots * n_mat
    h = control[0]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    if slot < n_gas:
        gf = mass_size + box * n_gas + slot
        comb = zero
        if a != zero:
            comb += a * k1[gf]
        if b != zero:
            comb += b * k2[gf]
        if c != zero:
            comb += c * k3[gf]
        gs = state[gf] + h * comb
        output[gf] = gs
        g_val = (
            initial_physical[gf] if gs == initial_scaled[gf] else gs * scale[gf]
        )
        if not wp.isfinite(g_val) or g_val < zero:
            wp.atomic_max(invalid, 0, 1)
        gas[box, slot] = g_val

    if slot >= n_slots:
        return

    base = (box * n_slots + slot) * n_mat
    total_mass = zero
    volume = zero
    amount = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    wi = int(water)
    for m in range(n_mat):
        flat = base + m
        comb = zero
        if a != zero:
            comb += a * k1[flat]
        if b != zero:
            comb += b * k2[flat]
        if c != zero:
            comb += c * k3[flat]
        s_val = state[flat] + h * comb
        output[flat] = s_val
        val = (
            initial_physical[flat]
            if s_val == initial_scaled[flat]
            else s_val * scale[flat]
        )
        if not wp.isfinite(val) or val < zero:
            wp.atomic_max(invalid, 0, 1)
        masses[box, slot, m] = val
        total_mass += val
        volume += val * density[m]
        amount += val * references[m]
        if activity_mode == 1:
            sv = val * activity_density[m]
            if m == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += kappas[m] * sv

    cnt = counts[box, slot]
    if cnt > zero:
        if total_mass <= zero or not wp.isfinite(total_mass):
            wp.atomic_max(invalid, 0, 1)
    elif resolved == 1 and total_mass != zero:
        wp.atomic_max(invalid, 0, 1)

    if cnt == zero or volume <= zero or amount <= zero:
        for m in range(n_mat):
            rate[box, slot, m] = zero
            derivative[base + m] = zero
        return

    radius = wp.max(wp.cbrt(volume * _INV_SPHERE), wp.float64(1e-10))
    inv_radius = one / radius
    temp = temperature[box]
    mfp = mean_free_path[box]
    kn_base = mfp * inv_radius
    rt = _R * temp
    inv_rt = one / rt
    inv_amount = one / amount
    two_inv_rt_inv_r = (wp.float64(2.0) * inv_rt) * inv_radius
    four_pi_r_inv_rt = (_FOUR_PI * radius) * inv_rt
    inv_slot_scale = one / scale[base]
    water_act = zero
    if activity_mode == 1 and water_vol > zero:
        water_act = (
            one if solute_vol == zero else one / (one + kappa_vol / water_vol)
        )

    for material in range(n_mat):
        flat = base + material
        source = forward[material]
        if source < 0:
            rate[box, slot, material] = zero
            derivative[flat] = zero
        else:
            phase_target = phases[material]
            if phase_target < 0:
                sigma = tension[material]
            else:
                weighted_tension = zero
                weight = zero
                unweighted_tension = zero
                members = zero
                for m in range(n_mat):
                    if phases[m] == phase_target:
                        w = masses[box, slot, m] * surface_reference[m]
                        weighted_tension += w * tension[m]
                        weight += w
                        unweighted_tension += tension[m]
                        members += one
                sigma = (
                    weighted_tension / weight
                    if weight > zero
                    else unweighted_tension / members
                )
            if activity_mode == 1 and material == wi:
                activity = water_act
            elif activity_mode == 3:
                activity = activity_parameters[flat]
            elif activity_mode == 2:
                organic_fraction = (
                    masses[box, slot, 1] * references[1]
                ) * inv_amount
                activity = physics.binary_activity_wp(
                    activity_parameters, organic_fraction, material
                )
            else:
                activity = (
                    masses[box, slot, material] * references[material]
                ) * inv_amount
            mm = molar[source]
            knudsen = kn_base * sqrt_air_molar[source]
            a_num = fs_a_num[source]
            transition = (a_num * (one + knudsen)) / (
                knudsen * (knudsen + fs_a_lin[source]) + a_num
            )
            kelvin_exp = (
                sigma * mm * surface_density[material]
            ) * two_inv_rt_inv_r
            equilibrium = (
                activity
                * vapor[box, source]
                * wp.exp(wp.min(kelvin_exp, wp.float64(100.0)))
            )
            gf = mass_size + box * n_gas + source
            gcomb = zero
            if a != zero:
                gcomb += a * k1[gf]
            if b != zero:
                gcomb += b * k2[gf]
            if c != zero:
                gcomb += c * k3[gf]
            gs = state[gf] + h * gcomb
            gas_val = (
                initial_physical[gf]
                if gs == initial_scaled[gf]
                else gs * scale[gf]
            )
            partial = gas_val * (rt * inv_molar[source])
            delta = partial - equilibrium
            if not wp.isfinite(delta):
                delta = zero
            flux = (four_pi_r_inv_rt * (diffusion[source] * mm)) * (
                transition * delta
            )
            rate[box, slot, material] = flux
            scaled = flux * inv_slot_scale
            derivative[flat] = scaled
            if not wp.isfinite(scaled):
                wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def rk_stage_and_rates_stage3_err_tiled(  # noqa: C901
    state: FloatVector,
    k1: FloatVector,
    k2: FloatVector,
    k3: FloatVector,
    control: FloatVector,
    candidate: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    atol: FloatVector,
    rtol: FloatVector,
    masses: FloatTensor,
    counts: FloatMatrix,
    density: FloatVector,
    gas: FloatMatrix,
    vapor: FloatMatrix,
    molar: FloatVector,
    inv_molar: FloatVector,
    sqrt_air_molar: FloatVector,
    tension: FloatVector,
    surface_density: FloatVector,
    surface_reference: FloatVector,
    phases: IntVector,
    references: FloatVector,
    activity_density: FloatVector,
    kappas: FloatVector,
    activity_parameters: FloatVector,
    activity_mode: wp.int32,
    water: wp.int32,
    fs_a_num: FloatVector,
    fs_a_lin: FloatVector,
    diffusion: FloatVector,
    mean_free_path: FloatVector,
    temperature: FloatVector,
    forward: IntVector,
    resolved: wp.int32,
    rate: FloatTensor,
    k4: FloatVector,
    norm: FloatVector,
    invalid: IntVector,
):
    """Fused RK23 stage-3 candidate, k4 particle rates, and error norm."""
    box, blk, tid = wp.tid()
    bdim = wp.block_dim()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    n_gas = gas.shape[1]
    mass_size = masses.shape[0] * n_slots * n_mat
    h = control[0]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    c_a = _RK_C2
    c_b = _RK_C3
    c_c = _RK_C4

    if blk == 0 and tid < n_gas:
        gf = mass_size + box * n_gas + tid
        gs = state[gf] + h * (c_a * k1[gf] + c_b * k2[gf] + c_c * k3[gf])
        candidate[gf] = gs
        g_val = (
            initial_physical[gf] if gs == initial_scaled[gf] else gs * scale[gf]
        )
        if not wp.isfinite(g_val) or g_val < zero:
            wp.atomic_max(invalid, 0, 1)
        gas[box, tid] = g_val

    slot = blk * bdim + tid
    err_loc = zero
    if slot < n_slots:
        base = (box * n_slots + slot) * n_mat
        total_mass = zero
        volume = zero
        amount = zero
        water_vol = zero
        solute_vol = zero
        kappa_vol = zero
        wi = int(water)
        for m in range(n_mat):
            flat = base + m
            s_val = state[flat] + h * (
                c_a * k1[flat] + c_b * k2[flat] + c_c * k3[flat]
            )
            candidate[flat] = s_val
            val = (
                initial_physical[flat]
                if s_val == initial_scaled[flat]
                else s_val * scale[flat]
            )
            if not wp.isfinite(val) or val < zero:
                wp.atomic_max(invalid, 0, 1)
            masses[box, slot, m] = val
            total_mass += val
            volume += val * density[m]
            amount += val * references[m]
            if activity_mode == 1:
                sv = val * activity_density[m]
                if m == wi:
                    water_vol = sv
                else:
                    solute_vol += sv
                    kappa_vol += kappas[m] * sv

        cnt = counts[box, slot]
        if cnt > zero:
            if total_mass <= zero or not wp.isfinite(total_mass):
                wp.atomic_max(invalid, 0, 1)
        elif resolved == 1 and total_mass != zero:
            wp.atomic_max(invalid, 0, 1)

        if cnt == zero or volume <= zero or amount <= zero:
            for m in range(n_mat):
                flat = base + m
                rate[box, slot, m] = zero
                k4[flat] = zero
                err = rk23_defect(h, k1[flat], k2[flat], k3[flat], zero)
                ev = wp.abs(err) / (
                    atol[flat]
                    + rtol[flat]
                    * wp.max(wp.abs(state[flat]), wp.abs(candidate[flat]))
                )
                if not wp.isfinite(ev):
                    ev = wp.float64(1.0e300)
                if ev > err_loc:
                    err_loc = ev
        else:
            radius = wp.max(wp.cbrt(volume * _INV_SPHERE), wp.float64(1e-10))
            inv_radius = one / radius
            temp = temperature[box]
            mfp = mean_free_path[box]
            kn_base = mfp * inv_radius
            rt = _R * temp
            inv_rt = one / rt
            inv_amount = one / amount
            two_inv_rt_inv_r = (wp.float64(2.0) * inv_rt) * inv_radius
            four_pi_r_inv_rt = (_FOUR_PI * radius) * inv_rt
            inv_slot_scale = one / scale[base]
            water_act = zero
            if activity_mode == 1 and water_vol > zero:
                water_act = (
                    one
                    if solute_vol == zero
                    else one / (one + kappa_vol / water_vol)
                )
            for material in range(n_mat):
                flat = base + material
                source = forward[material]
                scaled = zero
                if source < 0:
                    rate[box, slot, material] = zero
                    k4[flat] = zero
                else:
                    phase_target = phases[material]
                    if phase_target < 0:
                        sigma = tension[material]
                    else:
                        weighted_tension = zero
                        weight = zero
                        unweighted_tension = zero
                        members = zero
                        for m in range(n_mat):
                            if phases[m] == phase_target:
                                w = masses[box, slot, m] * surface_reference[m]
                                weighted_tension += w * tension[m]
                                weight += w
                                unweighted_tension += tension[m]
                                members += one
                        sigma = (
                            weighted_tension / weight
                            if weight > zero
                            else unweighted_tension / members
                        )
                    if activity_mode == 1 and material == wi:
                        activity = water_act
                    elif activity_mode == 3:
                        activity = activity_parameters[flat]
                    elif activity_mode == 2:
                        organic_fraction = (
                            masses[box, slot, 1] * references[1]
                        ) * inv_amount
                        activity = physics.binary_activity_wp(
                            activity_parameters, organic_fraction, material
                        )
                    else:
                        activity = (
                            masses[box, slot, material] * references[material]
                        ) * inv_amount
                    mm = molar[source]
                    knudsen = kn_base * sqrt_air_molar[source]
                    a_num = fs_a_num[source]
                    transition = (a_num * (one + knudsen)) / (
                        knudsen * (knudsen + fs_a_lin[source]) + a_num
                    )
                    kelvin_exp = (
                        sigma * mm * surface_density[material]
                    ) * two_inv_rt_inv_r
                    equilibrium = (
                        activity
                        * vapor[box, source]
                        * wp.exp(wp.min(kelvin_exp, wp.float64(100.0)))
                    )
                    gf = mass_size + box * n_gas + source
                    gs = state[gf] + h * (
                        c_a * k1[gf] + c_b * k2[gf] + c_c * k3[gf]
                    )
                    gas_val = (
                        initial_physical[gf]
                        if gs == initial_scaled[gf]
                        else gs * scale[gf]
                    )
                    partial = gas_val * (rt * inv_molar[source])
                    delta = partial - equilibrium
                    if not wp.isfinite(delta):
                        delta = zero
                    flux = (four_pi_r_inv_rt * (diffusion[source] * mm)) * (
                        transition * delta
                    )
                    rate[box, slot, material] = flux
                    scaled = flux * inv_slot_scale
                    k4[flat] = scaled
                    if not wp.isfinite(scaled):
                        wp.atomic_max(invalid, 0, 1)
                err = rk23_defect(h, k1[flat], k2[flat], k3[flat], scaled)
                ev = wp.abs(err) / (
                    atol[flat]
                    + rtol[flat]
                    * wp.max(wp.abs(state[flat]), wp.abs(candidate[flat]))
                )
                if not wp.isfinite(ev):
                    ev = wp.float64(1.0e300)
                if ev > err_loc:
                    err_loc = ev

    bmax = wp.tile_max(wp.tile(err_loc))[0]
    if tid == 0 and bmax > zero:
        wp.atomic_max(norm, 0, bmax)


@no_type_check
@wp.kernel
def pack_gas_rate_and_err_tiled(
    rate: FloatTensor,
    counts: FloatMatrix,
    volume: FloatVector,
    mapping: IntVector,
    mass_size: int,
    n_gas: int,
    scale: FloatVector,
    state: FloatVector,
    candidate: FloatVector,
    k1: FloatVector,
    k2: FloatVector,
    k3: FloatVector,
    atol: FloatVector,
    rtol: FloatVector,
    control: FloatVector,
    k4: FloatVector,
    norm: FloatVector,
    invalid: IntVector,
):
    """Block-cooperative gas k4 reduction fused with gas RK23 error norm."""
    box, gas, tid = wp.tid()
    bdim = wp.block_dim()
    material = mapping[gas]
    loc = wp.float64(0.0)
    if material >= 0:
        inv_vol = wp.float64(1.0) / volume[box]
        n = rate.shape[1]
        slot = tid
        while slot < n:
            loc -= (counts[box, slot] * inv_vol) * rate[box, slot, material]
            slot += bdim
    total = wp.tile_sum(wp.tile(loc))[0]
    if tid == 0:
        index = mass_size + box * n_gas + gas
        val = total / scale[index]
        k4[index] = val
        if not wp.isfinite(val):
            wp.atomic_max(invalid, 0, 1)
        err = rk23_defect(control[0], k1[index], k2[index], k3[index], val)
        ev = wp.abs(err) / (
            atol[index]
            + rtol[index]
            * wp.max(wp.abs(state[index]), wp.abs(candidate[index]))
        )
        if not wp.isfinite(ev):
            ev = wp.float64(1.0e300)
        if ev > wp.float64(0.0):
            wp.atomic_max(norm, 0, ev)


@no_type_check
@wp.kernel
def decide_opt(
    control: FloatVector,
    norm: FloatVector,
    invalid: IntVector,
    accepted: IntVector,
    condition: IntVector,
    counters: IntVector,
    max_trials: int,
):
    """Adaptive step accept/reject explicitly setting accepted[0] to 0 or 1."""
    h = control[0]
    floor = wp.min(control[4], control[3] - control[1])
    if h < floor or control[1] + h == control[1]:
        accepted[0] = 0
        counters[3] = 1
        condition[0] = 0
        return
    error = norm[0]
    domain = invalid[0] != 0 or not wp.isfinite(error)
    if not domain and error <= wp.float64(1.0):
        accepted[0] = 1
        counters[0] += 1
        counters[4] = 0
        control[6] = error
        if h == control[3] - control[1]:
            control[1] = control[3]
        else:
            control[1] += h
        factor = wp.float64(5.0)
        if error > wp.float64(0.0):
            factor = wp.min(
                wp.float64(5.0),
                wp.max(
                    wp.float64(0.2),
                    _STEP_SAFETY
                    * wp.pow(error, -wp.float64(1.0) / wp.float64(3.0)),
                ),
            )
        control[2] = wp.min(control[5], wp.max(control[4], h * factor))
    else:
        accepted[0] = 0
        counters[1] += 1
        counters[2] += int(domain)
        counters[4] += 1
        factor = wp.float64(0.5)
        if not domain:
            factor = wp.max(
                _MIN_REJECTED_STEP_FACTOR,
                wp.min(
                    wp.float64(0.5),
                    _STEP_SAFETY
                    * wp.pow(error, -wp.float64(1.0) / wp.float64(3.0)),
                ),
            )
        control[2] = h * factor
        if counters[4] >= max_trials:
            counters[3] = 2
    condition[0] = int(control[1] < control[3] and counters[3] == 0)


@no_type_check
@wp.kernel
def commit_and_prepare_trial(
    state: FloatVector,
    candidate: FloatVector,
    accepted: IntVector,
    control: FloatVector,
    invalid: IntVector,
    norm: FloatVector,
):
    """Commit accepted candidate and prepare the next trial in one pass."""
    i = wp.tid()
    if accepted[0] != 0:
        state[i] = candidate[i]
    if i == 0:
        control[0] = wp.min(
            wp.min(control[2], control[5]), control[3] - control[1]
        )
        invalid[0] = 0
        norm[0] = wp.float64(0.0)


@no_type_check
@wp.kernel
def commit_candidate_fsal(
    state: FloatVector,
    candidate: FloatVector,
    k1: FloatVector,
    k4: FloatVector,
    accepted: IntVector,
    control: FloatVector,
    invalid: IntVector,
    norm: FloatVector,
):
    """Commit accepted candidate + FSAL k1 <- k4 and prepare next trial."""
    i = wp.tid()
    if accepted[0] != 0:
        state[i] = candidate[i]
        k1[i] = k4[i]
    if i == 0:
        control[0] = wp.min(
            wp.min(control[2], control[5]), control[3] - control[1]
        )
        invalid[0] = 0
        norm[0] = wp.float64(0.0)


@no_type_check
@wp.kernel
def unpack_rates_and_analytic_jacobian(  # noqa: C901
    state: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    masses: FloatTensor,
    counts: FloatMatrix,
    density: FloatVector,
    gas: FloatMatrix,
    vapor: FloatMatrix,
    molar: FloatVector,
    inv_molar: FloatVector,
    sqrt_air_molar: FloatVector,
    tension: FloatVector,
    surface_density: FloatVector,
    surface_reference: FloatVector,
    phases: IntVector,
    references: FloatVector,
    activity_density: FloatVector,
    kappas: FloatVector,
    activity_parameters: FloatVector,
    activity_mode: wp.int32,
    water: wp.int32,
    fs_a_num: FloatVector,
    fs_a_lin: FloatVector,
    diffusion: FloatVector,
    mean_free_path: FloatVector,
    temperature: FloatVector,
    forward: IntVector,
    targets: IntVector,
    reverse_target: IntVector,
    resolved: wp.int32,
    invert_1d: wp.int32,
    h_arr: FloatVector,
    rate: FloatTensor,
    derivative: FloatVector,
    local: FloatTensor,
    gas_column: FloatTensor,
    inverse: FloatTensor,
    response: FloatTensor,
    particular: FloatMatrix,
    invalid: IntVector,
):
    """Fused unpack + material rates + exact analytic Jacobian (+ 1D elim)."""
    box, slot = wp.tid()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    n_gas = gas.shape[1]
    width = targets.shape[0]
    mass_size = masses.shape[0] * n_slots * n_mat
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    if slot < n_gas:
        g_flat = mass_size + box * n_gas + slot
        g_val = _unpack_one(
            state, scale, initial_scaled, initial_physical, g_flat
        )
        if not wp.isfinite(g_val) or g_val < zero:
            wp.atomic_max(invalid, 0, 1)
        gas[box, slot] = g_val

    if slot >= n_slots:
        return

    p = box * n_slots + slot
    base = p * n_mat
    total_mass = zero
    volume = zero
    amount = zero
    water_vol = zero
    solute_vol = zero
    kappa_vol = zero
    wi = int(water)

    for m in range(n_mat):
        flat = base + m
        val = _unpack_one(state, scale, initial_scaled, initial_physical, flat)
        if not wp.isfinite(val) or val < zero:
            wp.atomic_max(invalid, 0, 1)
        masses[box, slot, m] = val
        total_mass += val
        volume += val * density[m]
        amount += val * references[m]
        if activity_mode == 1:
            sv = val * activity_density[m]
            if m == wi:
                water_vol = sv
            else:
                solute_vol += sv
                kappa_vol += kappas[m] * sv

    cnt = counts[box, slot]
    if cnt > zero:
        if total_mass <= zero or not wp.isfinite(total_mass):
            wp.atomic_max(invalid, 0, 1)
    elif resolved == 1 and total_mass != zero:
        wp.atomic_max(invalid, 0, 1)

    if cnt == zero or volume <= zero or amount <= zero:
        for m in range(n_mat):
            rate[box, slot, m] = zero
            derivative[base + m] = zero
        for r in range(width):
            for c in range(width):
                local[p, r, c] = zero
                gas_column[p, r, c] = zero
        if invert_1d != 0:
            hg = h_arr[0] * GAMMA
            if hg == zero or not wp.isfinite(hg):
                wp.atomic_max(invalid, 0, 1)
            else:
                inverse[p, 0, 0] = hg
                response[p, 0, 0] = zero
                particular[p, 0] = zero
        return

    raw_radius = wp.cbrt(volume * _INV_SPHERE)
    r_unclamped = raw_radius > wp.float64(1e-10)
    radius = wp.max(raw_radius, wp.float64(1e-10))
    inv_radius = one / radius
    temp = temperature[box]
    mfp = mean_free_path[box]
    kn_base = mfp * inv_radius
    rt = _R * temp
    inv_rt = one / rt
    inv_amount = one / amount
    two_inv_rt_inv_r = (wp.float64(2.0) * inv_rt) * inv_radius
    four_pi_r = _FOUR_PI * radius
    inv_slot_scale = one / scale[base]
    r_over_3vol = radius / (wp.float64(3.0) * volume)
    q_1d = one / (h_arr[0] * GAMMA) if invert_1d != 0 else zero

    water_act = zero
    inv_dk2_base = zero
    if activity_mode == 1:
        if water_vol > zero:
            water_act = (
                one
                if solute_vol == zero
                else one / (one + kappa_vol / water_vol)
            )
        # The derivative also exists at a dry seed with hygroscopic solute.
        denom_k = water_vol + kappa_vol
        if denom_k > zero:
            inv_dk2_base = one / (denom_k * denom_k)

    for material in range(n_mat):
        flat = base + material
        source = forward[material]
        if source < 0:
            rate[box, slot, material] = zero
            derivative[flat] = zero
            continue
        phase_target = phases[material]
        weight = zero
        if phase_target < 0:
            sigma = tension[material]
        else:
            weighted_tension = zero
            unweighted_tension = zero
            members = zero
            for m in range(n_mat):
                if phases[m] == phase_target:
                    w = masses[box, slot, m] * surface_reference[m]
                    weighted_tension += w * tension[m]
                    weight += w
                    unweighted_tension += tension[m]
                    members += one
            sigma = (
                weighted_tension / weight
                if weight > zero
                else unweighted_tension / members
            )
        if activity_mode == 1 and material == wi:
            activity = water_act
        elif activity_mode == 3:
            activity = activity_parameters[flat]
        else:
            activity = (
                masses[box, slot, material] * references[material]
            ) * inv_amount
        mm = molar[source]
        mm_inv_rt = mm * inv_rt
        knudsen = kn_base * sqrt_air_molar[source]
        a_fs = fs_a_num[source]
        b_fs = fs_a_lin[source]
        d_fs = knudsen * (knudsen + b_fs) + a_fs
        inv_d_fs = one / d_fs
        transition = (a_fs * (one + knudsen)) * inv_d_fs
        diff_s = diffusion[source]
        transport = (four_pi_r * diff_s) * transition
        kel_sigma_coeff = (mm * surface_density[material]) * two_inv_rt_inv_r
        kel_ratio = sigma * kel_sigma_coeff
        kel = wp.exp(wp.min(kel_ratio, wp.float64(100.0)))
        vap = vapor[box, source]
        equilibrium = activity * vap * kel
        g_flat = mass_size + box * n_gas + source
        gas_val = _unpack_one(
            state, scale, initial_scaled, initial_physical, g_flat
        )
        partial = gas_val * (rt * inv_molar[source])
        delta = partial - equilibrium
        if not wp.isfinite(delta):
            delta = zero
        flux = (transport * delta) * mm_inv_rt
        rate[box, slot, material] = flux
        scaled = flux * inv_slot_scale
        derivative[flat] = scaled
        if not wp.isfinite(scaled):
            wp.atomic_max(invalid, 0, 1)

        r_row = reverse_target[material]
        if r_row >= 0:
            g_jac = transport * (scale[g_flat] * inv_slot_scale)
            for c in range(width):
                if c == r_row:
                    gas_column[p, r_row, c] = g_jac
                    if not wp.isfinite(g_jac):
                        wp.atomic_max(invalid, 0, 1)
                else:
                    gas_column[p, r_row, c] = zero
            dt_dkn = (
                a_fs * (a_fs - b_fs - knudsen * (wp.float64(2.0) + knudsen))
            ) * (inv_d_fs * inv_d_fs)
            dktr_dr = (_FOUR_PI * diff_s) * (transition - knudsen * dt_dkn)
            kel_unclamped = kel_ratio < wp.float64(100.0)
            j_diag = zero
            kel_r_coeff = kel_ratio * inv_radius
            for c in range(width):
                tc = targets[c]
                dr_dmc = r_over_3vol * density[tc] if r_unclamped else zero
                dktr_dmc = dktr_dr * dr_dmc
                dsigma_dmc = zero
                if (
                    phase_target >= 0
                    and phases[tc] == phase_target
                    and weight > zero
                ):
                    dsigma_dmc = (
                        (tension[tc] - sigma) * surface_reference[tc]
                    ) / weight
                dkel_dmc = zero
                if kel_unclamped:
                    dkel_dmc = kel * (
                        kel_sigma_coeff * dsigma_dmc - kel_r_coeff * dr_dmc
                    )
                da_dmc = zero
                if activity_mode == 1 and material == wi:
                    if inv_dk2_base > zero:
                        inv_dk2 = inv_dk2_base * activity_density[tc]
                        if tc == wi:
                            da_dmc = kappa_vol * inv_dk2
                        else:
                            da_dmc = -(water_vol * kappas[tc]) * inv_dk2
                elif activity_mode == 3:
                    da_dmc = zero
                else:
                    da_dmc = ((one if tc == material else zero) - activity) * (
                        inv_amount * references[tc]
                    )
                df_dmc = (
                    dktr_dmc * delta
                    - transport * vap * (da_dmc * kel + activity * dkel_dmc)
                ) * mm_inv_rt
                j_val = df_dmc * (scale[base + tc] * inv_slot_scale)
                local[p, r_row, c] = j_val
                if not wp.isfinite(j_val):
                    wp.atomic_max(invalid, 0, 1)
                if c == 0:
                    j_diag = j_val
            if invert_1d != 0:
                diag = q_1d - j_diag
                if diag == zero or not wp.isfinite(diag):
                    wp.atomic_max(invalid, 0, 1)
                else:
                    inv0 = one / diag
                    inverse[p, 0, 0] = inv0
                    response[p, 0, 0] = inv0 * g_jac
                    particular[p, 0] = inv0 * scaled


@no_type_check
@wp.kernel
def ros_rhs_and_eliminate(  # noqa: C901
    rate: FloatVector,
    first: FloatVector,
    second: FloatVector,
    control: FloatVector,
    stage: int,
    rhs: FloatVector,
    inverse: FloatTensor,
    gas_columns: FloatTensor,
    targets: IntVector,
    materials: int,
    gases: int,
    n_slots: int,
    compute_response: int,
    response: FloatTensor,
    particular: FloatMatrix,
):
    """Fused ROS3 stage RHS + local elimination (computes response once)."""
    box, idx = wp.tid()
    n_boxes = rhs.shape[0] // (n_slots * materials + gases)
    mass_size = n_boxes * n_slots * materials
    inv_h = wp.float64(1.0) / control[0]

    if idx < gases:
        gi = mass_size + box * gases + idx
        v = rate[gi]
        if stage == 2:
            v -= C21 * first[gi] * inv_h
        elif stage == 3:
            v += (C31 * first[gi] + C32 * second[gi]) * inv_h
        rhs[gi] = v

    if idx >= n_slots:
        return

    p = box * n_slots + idx
    base = p * materials
    for m in range(materials):
        fi = base + m
        v = rate[fi]
        if stage == 2:
            v -= C21 * first[fi] * inv_h
        elif stage == 3:
            v += (C31 * first[fi] + C32 * second[fi]) * inv_h
        rhs[fi] = v

    n = targets.shape[0]
    for i in range(n):
        acc = wp.float64(0.0)
        for k in range(n):
            acc += inverse[p, i, k] * rhs[base + targets[k]]
        particular[p, i] = acc
        if compute_response != 0:
            for j in range(n):
                r_acc = wp.float64(0.0)
                for k in range(n):
                    r_acc += inverse[p, i, k] * gas_columns[p, k, j]
                response[p, i, j] = r_acc


@no_type_check
@wp.kernel
def ros_finish_and_check_tiled(  # noqa: C901
    state: FloatVector,
    first: FloatVector,
    second: FloatVector,
    third: FloatVector,
    atol: FloatVector,
    rtol: FloatVector,
    scale: FloatVector,
    initial_scaled: FloatVector,
    initial_physical: FloatVector,
    counts: FloatMatrix,
    masses: FloatTensor,
    gas: FloatMatrix,
    resolved: wp.int32,
    candidate: FloatVector,
    norm: FloatVector,
    invalid: IntVector,
):
    """Fused ROS3 candidate update, embedded error norm, and domain check."""
    box, blk, tid = wp.tid()
    bdim = wp.block_dim()
    n_slots = masses.shape[1]
    n_mat = masses.shape[2]
    n_gas = gas.shape[1]
    mass_size = masses.shape[0] * n_slots * n_mat
    zero = wp.float64(0.0)
    loc = zero
    bad = int(0)

    slot = blk * bdim + tid
    if slot < n_slots:
        base = (box * n_slots + slot) * n_mat
        tot = zero
        for m in range(n_mat):
            i = base + m
            cand = state[i] + first[i] + M2 * second[i] - M3 * third[i]
            candidate[i] = cand
            err = wp.float64(0.5) * first[i] - E2 * second[i] + E3 * third[i]
            v = wp.abs(err) / (
                atol[i] + rtol[i] * wp.max(wp.abs(state[i]), wp.abs(cand))
            )
            if not wp.isfinite(v):
                v = wp.float64(1.0e300)
            if v > loc:
                loc = v
            phys = (
                initial_physical[i]
                if cand == initial_scaled[i]
                else cand * scale[i]
            )
            if not wp.isfinite(phys) or phys < zero:
                bad = 1
            masses[box, slot, m] = phys
            tot += phys
        if counts[box, slot] > zero:
            if tot <= zero or not wp.isfinite(tot):
                bad = 1
        elif resolved == 1 and tot != zero:
            bad = 1

    if blk == 0 and tid < n_gas:
        gi = mass_size + box * n_gas + tid
        cand = state[gi] + first[gi] + M2 * second[gi] - M3 * third[gi]
        candidate[gi] = cand
        err = wp.float64(0.5) * first[gi] - E2 * second[gi] + E3 * third[gi]
        v = wp.abs(err) / (
            atol[gi] + rtol[gi] * wp.max(wp.abs(state[gi]), wp.abs(cand))
        )
        if not wp.isfinite(v):
            v = wp.float64(1.0e300)
        if v > loc:
            loc = v
        phys = (
            initial_physical[gi]
            if cand == initial_scaled[gi]
            else cand * scale[gi]
        )
        if not wp.isfinite(phys) or phys < zero:
            bad = 1
        gas[box, tid] = phys

    bmax = wp.tile_max(wp.tile(loc))[0]
    any_bad = wp.tile_sum(wp.tile(bad))[0]
    if tid == 0:
        if bmax > zero:
            wp.atomic_max(norm, 0, bmax)
        if any_bad != 0:
            wp.atomic_max(invalid, 0, 1)


@no_type_check
@wp.kernel
def eliminate_particular_only(
    inverse: FloatTensor,
    rhs: FloatVector,
    targets: IntVector,
    materials: int,
    particular: FloatMatrix,
):
    """Apply already-inverted local particle block to stage 2/3 RHS only."""
    p, i = wp.tid()
    n = targets.shape[0]
    base = p * materials
    acc = wp.float64(0.0)
    for k in range(n):
        acc += inverse[p, i, k] * rhs[base + targets[k]]
    particular[p, i] = acc
