"""Bounded-memory parallel properties and exact collision pair maxima.

Pair evaluation remains quadratic in the active cohort size. A configurable cap
on reduction lanes per box bounds scratch independently of pair count.
Selection, acceptance, merge admission and random draws use the original
sequential device function.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, no_type_check

import warp as wp

from particula.gpu.dynamics.ion_pair_data import (
    IonPairData,
    replace_ion_pair_rate,
)
from particula.gpu.dynamics.van_der_waals import CaptureData, capture_pair_wp
from particula.gpu.kernels._coagulation_budget import (
    DEFAULT_MAX_PAIR_LANES,
    pair_reduction_lanes,
)
from particula.gpu.kernels.coagulation import (
    _sanitize_positive_finite,
    _select_coagulation_pairs_impl,
    _total_pair_rate,
    _total_pair_rate_from_transport,
    aerodynamic_mobility_wp,
    brownian_diffusivity_wp,
    brownian_kernel_pair_wp,
    charged_kernel_wp,
    cunningham_slip_correction_wp,
    dynamic_viscosity_wp,
    effective_density_wp,
    g_collection_term_wp,
    knudsen_number_wp,
    mean_thermal_speed_wp,
    molecule_mean_free_path_wp,
    particle_mean_free_path_wp,
    particle_radius_from_volume_wp,
    sedimentation_sp2016_pair_rate_wp,
    settling_velocity_stokes_from_transport_wp,
)

_PI = wp.constant(wp.float64(3.141592653589793))


@no_type_check
@wp.kernel
def _gas_properties(
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    gas_constant: wp.float64,
    molecular_weight_air: wp.float64,
    ref_viscosity: wp.float64,
    ref_temperature: wp.float64,
    sutherland_constant: wp.float64,
    gas_transport: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Evaluate per-box dynamic viscosity and molecular mean free path once."""
    if failure:
        if failure[0] != 0:
            return
    box = wp.tid()
    zero = wp.float64(0.0)
    gas_transport[box, 0] = zero
    gas_transport[box, 1] = zero
    temperature_value = temperature[box]
    pressure_value = pressure[box]
    if (
        not wp.isfinite(temperature_value)
        or temperature_value <= zero
        or not wp.isfinite(pressure_value)
        or pressure_value <= zero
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
        return
    viscosity = dynamic_viscosity_wp(
        temperature_value, ref_viscosity, ref_temperature, sutherland_constant
    )
    if not wp.isfinite(viscosity) or viscosity <= zero:
        return
    free_path = molecule_mean_free_path_wp(
        molecular_weight_air,
        temperature_value,
        pressure_value,
        viscosity,
        gas_constant,
    )
    if not wp.isfinite(free_path) or free_path <= zero:
        return
    gas_transport[box, 0] = viscosity
    gas_transport[box, 1] = free_path


@no_type_check
@wp.kernel
def _properties(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    boltzmann_constant: wp.float64,
    radii: wp.array2d(dtype=wp.float64),
    diffusivities: wp.array2d(dtype=wp.float64),
    g_terms: wp.array2d(dtype=wp.float64),
    speeds: wp.array2d(dtype=wp.float64),
    total_masses: wp.array2d(dtype=wp.float64),
    settling_velocities: wp.array2d(dtype=wp.float64),
    mechanism_mask: wp.int32,
    gas_transport: wp.array2d(dtype=wp.float64),
    mean_density: wp.array(dtype=wp.float64),
    active: wp.array2d(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Evaluate enabled particle transport properties reusing per-box gas."""
    if failure:
        if failure[0] != 0:
            return
    box, slot = wp.tid()
    total_masses[box, slot] = wp.float64(0.0)
    radii[box, slot] = wp.float64(0.0)
    diffusivities[box, slot] = wp.float64(0.0)
    g_terms[box, slot] = wp.float64(0.0)
    speeds[box, slot] = wp.float64(0.0)
    active[box, slot] = 0
    if mechanism_mask & 4:
        settling_velocities[box, slot] = wp.float64(0.0)
    if concentration[box, slot] <= wp.float64(0.0):
        return
    total_mass = wp.float64(0.0)
    total_volume = wp.float64(0.0)
    for species in range(masses.shape[2]):
        species_mass = masses[box, slot, species]
        total_mass += species_mass
        total_volume += species_mass / density[species]
    if total_volume <= wp.float64(0.0) or total_mass <= wp.float64(0.0):
        return
    temperature_value = temperature[box]
    viscosity = gas_transport[box, 0]
    free_path = gas_transport[box, 1]
    radius = particle_radius_from_volume_wp(total_volume)
    radii[box, slot] = radius
    total_masses[box, slot] = total_mass
    active[box, slot] = 1
    if mechanism_mask & (1 | 2 | 16):
        knudsen = knudsen_number_wp(free_path, radius)
        slip = cunningham_slip_correction_wp(knudsen)
        mobility = aerodynamic_mobility_wp(radius, slip, viscosity)
        diffusivity = brownian_diffusivity_wp(
            temperature_value, mobility, boltzmann_constant
        )
        diffusivities[box, slot] = diffusivity
        if mechanism_mask & (1 | 2):
            speed = mean_thermal_speed_wp(
                total_mass, temperature_value, boltzmann_constant
            )
            speeds[box, slot] = speed
            if mechanism_mask & 1:
                path = particle_mean_free_path_wp(diffusivity, speed)
                g_terms[box, slot] = g_collection_term_wp(path, radius)
    if mechanism_mask & 4:
        material_density = effective_density_wp(total_mass, total_volume)
        if mean_density:
            material_density = mean_density[box]
        settling_velocities[box, slot] = (
            settling_velocity_stokes_from_transport_wp(
                radius, material_density, viscosity, free_path
            )
        )


@no_type_check
@wp.kernel
def _mean_material_density(
    masses: wp.array3d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Retain the native strategy's mean over positive-mass material slots."""
    if failure:
        if failure[0] != 0:
            return
    box = wp.tid()
    total = wp.float64(0.0)
    count = int(0)
    for slot in range(masses.shape[1]):
        mass = wp.float64(0.0)
        volume = wp.float64(0.0)
        for species in range(masses.shape[2]):
            mass += masses[box, slot, species]
            volume += masses[box, slot, species] / density[species]
        if mass > wp.float64(0.0) and volume > wp.float64(0.0):
            total += mass / volume
            count += 1
    result[box] = wp.float64(0.0)
    if count > 0:
        result[box] = total / wp.float64(count)


@no_type_check
@wp.kernel
def _compact_active(
    active: wp.array2d(dtype=wp.int32),
    indices: wp.array2d(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Preserve ascending source indices, independent of GPU scheduling."""
    if failure:
        if failure[0] != 0:
            return
    box = wp.tid()
    count = int(0)
    for slot in range(active.shape[1]):
        if active[box, slot] != 0:
            indices[box, count] = slot
            count += 1
    for slot in range(count, active.shape[1]):
        indices[box, slot] = -1
    counts[box] = count


@no_type_check
@wp.kernel
def _pair_maxima(
    radii: wp.array2d(dtype=wp.float64),
    diffusivities: wp.array2d(dtype=wp.float64),
    g_terms: wp.array2d(dtype=wp.float64),
    speeds: wp.array2d(dtype=wp.float64),
    settling_velocities: wp.array2d(dtype=wp.float64),
    mechanism_mask: wp.int32,
    indices: wp.array2d(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    partials: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Tile the upper pair matrix across bounded lanes without storing it."""
    if failure:
        if failure[0] != 0:
            return
    box, lane = wp.tid()
    count = wp.int64(counts[box])
    maximum = wp.float64(0.0)
    # Grid-stride tiles visit each valid upper-triangle pair exactly once.
    # int64 arithmetic avoids capacity-squared overflow before loop admission.
    pair = wp.int64(lane)
    while pair < count * count:
        first_rank = wp.int32(pair // count)
        second_rank = wp.int32(pair % count)
        if first_rank < second_rank:
            first = indices[box, first_rank]
            second = indices[box, second_rank]
            rate = wp.float64(0.0)
            if mechanism_mask & 1:
                rate = _sanitize_positive_finite(
                    brownian_kernel_pair_wp(
                        radii[box, first],
                        radii[box, second],
                        diffusivities[box, first],
                        diffusivities[box, second],
                        g_terms[box, first],
                        g_terms[box, second],
                        speeds[box, first],
                        speeds[box, second],
                        wp.float64(1.0),
                    )
                )
            if mechanism_mask & 4:
                rate = _sanitize_positive_finite(
                    rate
                    + _sanitize_positive_finite(
                        sedimentation_sp2016_pair_rate_wp(
                            radii[box, first],
                            radii[box, second],
                            settling_velocities[box, first],
                            settling_velocities[box, second],
                        )
                    )
                )
            if rate > maximum:
                maximum = rate
        pair += wp.int64(partials.shape[1])
    partials[box, lane] = maximum


@no_type_check
@wp.kernel
def _charged_pair_maxima(
    radii: wp.array2d(dtype=wp.float64),
    masses: wp.array2d(dtype=wp.float64),
    charges: wp.array2d(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    gas_constant: wp.float64,
    boltzmann_constant: wp.float64,
    molecular_weight_air: wp.float64,
    ref_viscosity: wp.float64,
    ref_temperature: wp.float64,
    sutherland_constant: wp.float64,
    elementary_charge_value: wp.float64,
    electric_permittivity: wp.float64,
    mechanism_mask: wp.int32,
    indices: wp.array2d(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    partials: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
    ion_data: IonPairData,
):
    """Tile the upper pair matrix across bounded lanes without storing it."""
    if failure:
        if failure[0] != 0:
            return
    box, lane = wp.tid()
    count = wp.int64(counts[box])
    maximum = wp.float64(0.0)
    # Grid-stride tiles visit each valid upper-triangle pair exactly once.
    # int64 arithmetic avoids capacity-squared overflow before loop admission.
    pair = wp.int64(lane)
    while pair < count * count:
        first_rank = wp.int32(pair // count)
        second_rank = wp.int32(pair % count)
        if first_rank < second_rank:
            first = indices[box, first_rank]
            second = indices[box, second_rank]
            rate = _sanitize_positive_finite(
                charged_kernel_wp(
                    mechanism_mask >> wp.int32(8),
                    radii[box, first],
                    radii[box, second],
                    masses[box, first],
                    masses[box, second],
                    charges[box, first],
                    charges[box, second],
                    temperature[box],
                    pressure[box],
                    boltzmann_constant,
                    elementary_charge_value,
                    electric_permittivity,
                    gas_constant,
                    molecular_weight_air,
                    ref_viscosity,
                    ref_temperature,
                    sutherland_constant,
                )
            )
            rate = replace_ion_pair_rate(ion_data, box, first, second, rate)
            if rate > maximum:
                maximum = rate
        pair += wp.int64(partials.shape[1])
    partials[box, lane] = maximum


@no_type_check
@wp.kernel
def _finish_maxima(
    partials: wp.array2d(dtype=wp.float64),
    majorants: wp.array(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
):
    """Reduce finite maxima without floating-point sum reordering."""
    if failure:
        if failure[0] != 0:
            return
    box = wp.tid()
    maximum = wp.float64(0.0)
    for lane in range(partials.shape[1]):
        maximum = wp.max(maximum, partials[box, lane])
    majorants[box] = maximum


@no_type_check
# Specializing a collision selector should only compile its own module.
@wp.kernel(module="unique")
def _select_brownian(  # noqa: C901
    masses: Any,
    concentration: Any,
    density: Any,
    volume: Any,
    temperature: Any,
    pressure: Any,
    gas_constant: Any,
    boltzmann_constant: Any,
    molecular_weight_air: Any,
    ref_viscosity: Any,
    ref_temperature: Any,
    sutherland_constant: Any,
    elementary_charge_value: Any,
    electric_permittivity: Any,
    time_step: Any,
    radii: Any,
    diffusivities: Any,
    g_terms: Any,
    speeds: Any,
    settling_velocities: Any,
    turbulent_dissipation: Any,
    fluid_density: Any,
    total_masses: Any,
    charge: Any,
    active_indices: Any,
    collision_pairs: Any,
    n_collisions: Any,
    rng_states: Any,
    mechanism_mask: Any,
    collision_capacity: Any,
    active_counts: wp.array(dtype=wp.int32),
    majorants: wp.array(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
    ion_data: IonPairData,
    capture: CaptureData,
    work_counts: wp.array2d(dtype=wp.int32),
    selected_dt: wp.array(dtype=wp.float64),
) -> None:
    """Select from parallel properties and maxima with the original RNG code."""
    if failure:
        if failure[0] != 0:
            return
    box_idx = wp.tid()
    viscosity = gas_transport[box_idx, 0]
    kinematic_viscosity = wp.float64(0.0)
    if mechanism_mask & 8:
        kinematic_viscosity = viscosity / fluid_density[box_idx]
    coulomb_denom_scale = wp.float64(0.0)
    charge_scale = wp.float64(0.0)
    if mechanism_mask & 2:
        denom_scale = (
            wp.float64(4.0)
            * _PI
            * electric_permittivity
            * boltzmann_constant
            * temperature[box_idx]
        )
        q_scale = elementary_charge_value * elementary_charge_value
        if (
            denom_scale > wp.float64(1.0e-100)
            and denom_scale < wp.float64(1.0e100)
            and q_scale > wp.float64(1.0e-100)
            and q_scale < wp.float64(1.0e100)
        ):
            coulomb_denom_scale = denom_scale
            charge_scale = q_scale
    duration = time_step
    if selected_dt:
        duration = selected_dt[0]
    counters = _select_coagulation_pairs_impl(
        masses,
        concentration,
        density,
        volume,
        temperature,
        pressure,
        gas_constant,
        boltzmann_constant,
        molecular_weight_air,
        ref_viscosity,
        ref_temperature,
        sutherland_constant,
        elementary_charge_value,
        electric_permittivity,
        duration,
        radii,
        diffusivities,
        g_terms,
        speeds,
        settling_velocities,
        turbulent_dissipation,
        fluid_density,
        total_masses,
        charge,
        active_indices,
        collision_pairs,
        n_collisions,
        rng_states,
        mechanism_mask,
        collision_capacity,
        box_idx,
        majorants[box_idx],
        active_counts[box_idx],
        kinematic_viscosity,
        ion_data,
        capture,
        wp.int32(1),
        coulomb_denom_scale,
        charge_scale,
    )

    work_counts[box_idx, 0] = counters[0]
    work_counts[box_idx, 1] = counters[1]


@no_type_check
@wp.kernel(module="unique")
def _additive_pair_maxima(  # noqa: C901
    masses: Any,
    concentration: Any,
    density: Any,
    volume: Any,
    temperature: Any,
    pressure: Any,
    gas_constant: Any,
    boltzmann_constant: Any,
    molecular_weight_air: Any,
    ref_viscosity: Any,
    ref_temperature: Any,
    sutherland_constant: Any,
    elementary_charge_value: Any,
    electric_permittivity: Any,
    time_step: Any,
    radii: Any,
    diffusivities: Any,
    g_terms: Any,
    speeds: Any,
    settling_velocities: Any,
    turbulent_dissipation: Any,
    fluid_density: Any,
    total_masses: Any,
    charge: Any,
    active_indices: Any,
    collision_pairs: Any,
    n_collisions: Any,
    rng_states: Any,
    mechanism_mask: Any,
    collision_capacity: Any,
    active_counts: wp.array(dtype=wp.int32),
    partials: wp.array2d(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
    ion_data: IonPairData,
    capture: CaptureData,
) -> None:
    """Reduce exact additive rates with bounded scratch and int64 pair ranks."""
    if failure:
        if failure[0] != 0:
            return
    box_idx, lane = wp.tid()
    count = wp.int64(active_counts[box_idx])
    temperature_value = temperature[box_idx]
    pressure_value = pressure[box_idx]
    viscosity = gas_transport[box_idx, 0]
    kinematic_viscosity = wp.float64(0.0)
    if mechanism_mask & 8:
        kinematic_viscosity = viscosity / fluid_density[box_idx]
    coulomb_denom_scale = wp.float64(0.0)
    charge_scale = wp.float64(0.0)
    if mechanism_mask & 2:
        denom_scale = (
            wp.float64(4.0)
            * _PI
            * electric_permittivity
            * boltzmann_constant
            * temperature_value
        )
        q_scale = elementary_charge_value * elementary_charge_value
        if (
            denom_scale > wp.float64(1.0e-100)
            and denom_scale < wp.float64(1.0e100)
            and q_scale > wp.float64(1.0e-100)
            and q_scale < wp.float64(1.0e100)
        ):
            coulomb_denom_scale = denom_scale
            charge_scale = q_scale
    maximum = wp.float64(0.0)
    if count >= wp.int64(2):
        # Exact upper-triangle bijection visits every unordered pair
        # 0 <= first < second < count once in count*(count - 1)//2 steps.
        total_pairs = count * (count - wp.int64(1)) // wp.int64(2)
        half = count // wp.int64(2)
        is_even = (count & wp.int64(1)) == wp.int64(0)
        modulus = count - wp.int64(1) if is_even else count
        lanes = wp.int64(partials.shape[1])
        pair = wp.int64(lane)
        while pair < total_pairs:
            u = pair // half
            v = pair % half
            first = wp.int32(u)
            if is_even and v == wp.int64(0):
                second = wp.int32(count - wp.int64(1))
            else:
                offset = v if is_even else (v + wp.int64(1))
                second = wp.int32((u + offset) % modulus)
            if first > second:
                temp_rank = first
                first = second
                second = temp_rank
            selected_i = active_indices[box_idx, first]
            selected_j = active_indices[box_idx, second]
            total_rate = _total_pair_rate_from_transport(
                mechanism_mask,
                radii[box_idx, selected_i],
                radii[box_idx, selected_j],
                diffusivities[box_idx, selected_i],
                diffusivities[box_idx, selected_j],
                g_terms[box_idx, selected_i],
                g_terms[box_idx, selected_j],
                speeds[box_idx, selected_i],
                speeds[box_idx, selected_j],
                settling_velocities[box_idx, selected_i],
                settling_velocities[box_idx, selected_j],
                turbulent_dissipation[box_idx],
                kinematic_viscosity,
                total_masses[box_idx, selected_i],
                total_masses[box_idx, selected_j],
                charge[box_idx, selected_i],
                charge[box_idx, selected_j],
                temperature_value,
                pressure_value,
                coulomb_denom_scale,
                charge_scale,
                boltzmann_constant,
                elementary_charge_value,
                electric_permittivity,
                gas_constant,
                molecular_weight_air,
                ref_viscosity,
                ref_temperature,
                sutherland_constant,
            )
            if mechanism_mask & 16:
                thermal_rate = capture_pair_wp(
                    capture,
                    radii[box_idx, selected_i],
                    radii[box_idx, selected_j],
                    total_masses[box_idx, selected_i],
                    total_masses[box_idx, selected_j],
                    charge[box_idx, selected_i],
                    charge[box_idx, selected_j],
                    diffusivities[box_idx, selected_i]
                    + diffusivities[box_idx, selected_j],
                    temperature_value,
                )
                if thermal_rate < wp.float64(0.0):
                    wp.atomic_cas(failure, 0, 0, 10)
                    return
                total_rate += thermal_rate
            total_rate = replace_ion_pair_rate(
                ion_data, box_idx, selected_i, selected_j, total_rate
            )
            maximum = wp.max(maximum, total_rate)
            pair += lanes
    partials[box_idx, lane] = maximum


@no_type_check
@wp.kernel
def _properties_reference(
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    gas_constant: wp.float64,
    boltzmann_constant: wp.float64,
    molecular_weight_air: wp.float64,
    ref_viscosity: wp.float64,
    ref_temperature: wp.float64,
    sutherland_constant: wp.float64,
    radii: wp.array2d(dtype=wp.float64),
    diffusivities: wp.array2d(dtype=wp.float64),
    g_terms: wp.array2d(dtype=wp.float64),
    speeds: wp.array2d(dtype=wp.float64),
    total_masses: wp.array2d(dtype=wp.float64),
    settling_velocities: wp.array2d(dtype=wp.float64),
    mechanism_mask: wp.int32,
    mean_density: wp.array(dtype=wp.float64),
    active: wp.array2d(dtype=wp.int32),
    failure: wp.array(dtype=wp.int32),
):
    """Evaluate the textbook transport formulas independently per slot."""
    if failure:
        if failure[0] != 0:
            return
    box, slot = wp.tid()
    total_masses[box, slot] = wp.float64(0.0)
    radii[box, slot] = wp.float64(0.0)
    diffusivities[box, slot] = wp.float64(0.0)
    g_terms[box, slot] = wp.float64(0.0)
    speeds[box, slot] = wp.float64(0.0)
    active[box, slot] = 0
    if mechanism_mask & 4:
        settling_velocities[box, slot] = wp.float64(0.0)
    if concentration[box, slot] <= wp.float64(0.0):
        return
    total_mass = wp.float64(0.0)
    total_volume = wp.float64(0.0)
    for species in range(masses.shape[2]):
        species_mass = masses[box, slot, species]
        total_mass += species_mass
        total_volume += species_mass / density[species]
    if total_volume <= wp.float64(0.0) or total_mass <= wp.float64(0.0):
        return
    temperature_value = temperature[box]
    viscosity = dynamic_viscosity_wp(
        temperature_value, ref_viscosity, ref_temperature, sutherland_constant
    )
    free_path = molecule_mean_free_path_wp(
        molecular_weight_air,
        temperature_value,
        pressure[box],
        viscosity,
        gas_constant,
    )
    radius = particle_radius_from_volume_wp(total_volume)
    knudsen = knudsen_number_wp(free_path, radius)
    slip = cunningham_slip_correction_wp(knudsen)
    mobility = aerodynamic_mobility_wp(radius, slip, viscosity)
    diffusivity = brownian_diffusivity_wp(
        temperature_value, mobility, boltzmann_constant
    )
    speed = mean_thermal_speed_wp(
        total_mass, temperature_value, boltzmann_constant
    )
    path = particle_mean_free_path_wp(diffusivity, speed)
    g_term = g_collection_term_wp(path, radius)
    radii[box, slot] = radius
    diffusivities[box, slot] = diffusivity
    speeds[box, slot] = speed
    g_terms[box, slot] = g_term
    total_masses[box, slot] = total_mass
    active[box, slot] = 1
    if mechanism_mask & 4:
        material_density = effective_density_wp(total_mass, total_volume)
        if mean_density:
            material_density = mean_density[box]
        settling_velocities[box, slot] = (
            settling_velocity_stokes_from_transport_wp(
                radius, material_density, viscosity, free_path
            )
        )


@no_type_check
@wp.kernel(module="unique")
def _select_brownian_reference(  # noqa: C901
    masses: Any,
    concentration: Any,
    density: Any,
    volume: Any,
    temperature: Any,
    pressure: Any,
    gas_constant: Any,
    boltzmann_constant: Any,
    molecular_weight_air: Any,
    ref_viscosity: Any,
    ref_temperature: Any,
    sutherland_constant: Any,
    elementary_charge_value: Any,
    electric_permittivity: Any,
    time_step: Any,
    radii: Any,
    diffusivities: Any,
    g_terms: Any,
    speeds: Any,
    settling_velocities: Any,
    turbulent_dissipation: Any,
    fluid_density: Any,
    total_masses: Any,
    charge: Any,
    active_indices: Any,
    collision_pairs: Any,
    n_collisions: Any,
    rng_states: Any,
    mechanism_mask: Any,
    collision_capacity: Any,
    active_counts: wp.array(dtype=wp.int32),
    majorants: wp.array(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
    ion_data: IonPairData,
    capture: CaptureData,
    work_counts: wp.array2d(dtype=wp.int32),
    selected_dt: wp.array(dtype=wp.float64),
) -> None:
    """Select pairs using the textbook ``_total_pair_rate`` reference path."""
    if failure:
        if failure[0] != 0:
            return
    box_idx = wp.tid()
    kinematic_viscosity = wp.float64(0.0)
    if mechanism_mask & 8:
        kinematic_viscosity = (
            dynamic_viscosity_wp(
                temperature[box_idx],
                ref_viscosity,
                ref_temperature,
                sutherland_constant,
            )
            / fluid_density[box_idx]
        )
    duration = time_step
    if selected_dt:
        duration = selected_dt[0]
    counters = _select_coagulation_pairs_impl(
        masses,
        concentration,
        density,
        volume,
        temperature,
        pressure,
        gas_constant,
        boltzmann_constant,
        molecular_weight_air,
        ref_viscosity,
        ref_temperature,
        sutherland_constant,
        elementary_charge_value,
        electric_permittivity,
        duration,
        radii,
        diffusivities,
        g_terms,
        speeds,
        settling_velocities,
        turbulent_dissipation,
        fluid_density,
        total_masses,
        charge,
        active_indices,
        collision_pairs,
        n_collisions,
        rng_states,
        mechanism_mask,
        collision_capacity,
        box_idx,
        majorants[box_idx],
        active_counts[box_idx],
        kinematic_viscosity,
        ion_data,
        capture,
        wp.int32(0),
        wp.float64(0.0),
        wp.float64(0.0),
    )

    work_counts[box_idx, 0] = counters[0]
    work_counts[box_idx, 1] = counters[1]


@no_type_check
@wp.kernel(module="unique")
def _additive_pair_maxima_reference(  # noqa: C901
    masses: Any,
    concentration: Any,
    density: Any,
    volume: Any,
    temperature: Any,
    pressure: Any,
    gas_constant: Any,
    boltzmann_constant: Any,
    molecular_weight_air: Any,
    ref_viscosity: Any,
    ref_temperature: Any,
    sutherland_constant: Any,
    elementary_charge_value: Any,
    electric_permittivity: Any,
    time_step: Any,
    radii: Any,
    diffusivities: Any,
    g_terms: Any,
    speeds: Any,
    settling_velocities: Any,
    turbulent_dissipation: Any,
    fluid_density: Any,
    total_masses: Any,
    charge: Any,
    active_indices: Any,
    collision_pairs: Any,
    n_collisions: Any,
    rng_states: Any,
    mechanism_mask: Any,
    collision_capacity: Any,
    active_counts: wp.array(dtype=wp.int32),
    partials: wp.array2d(dtype=wp.float64),
    failure: wp.array(dtype=wp.int32),
    ion_data: IonPairData,
    capture: CaptureData,
) -> None:
    """Reduce exact additive rates using the textbook ``_total_pair_rate``."""
    if failure:
        if failure[0] != 0:
            return
    box_idx, lane = wp.tid()
    count = wp.int64(active_counts[box_idx])
    temperature_value = temperature[box_idx]
    pressure_value = pressure[box_idx]
    kinematic_viscosity = wp.float64(0.0)
    if mechanism_mask & 8:
        kinematic_viscosity = (
            dynamic_viscosity_wp(
                temperature_value,
                ref_viscosity,
                ref_temperature,
                sutherland_constant,
            )
            / fluid_density[box_idx]
        )
    maximum = wp.float64(0.0)
    pair = wp.int64(lane)
    while pair < count * count:
        first = wp.int32(pair // count)
        second = wp.int32(pair % count)
        if first < second:
            selected_i = active_indices[box_idx, first]
            selected_j = active_indices[box_idx, second]
            total_rate = _total_pair_rate(
                mechanism_mask,
                radii[box_idx, selected_i],
                radii[box_idx, selected_j],
                diffusivities[box_idx, selected_i],
                diffusivities[box_idx, selected_j],
                g_terms[box_idx, selected_i],
                g_terms[box_idx, selected_j],
                speeds[box_idx, selected_i],
                speeds[box_idx, selected_j],
                settling_velocities[box_idx, selected_i],
                settling_velocities[box_idx, selected_j],
                turbulent_dissipation[box_idx],
                kinematic_viscosity,
                total_masses[box_idx, selected_i],
                total_masses[box_idx, selected_j],
                charge[box_idx, selected_i],
                charge[box_idx, selected_j],
                temperature_value,
                pressure_value,
                boltzmann_constant,
                elementary_charge_value,
                electric_permittivity,
                gas_constant,
                molecular_weight_air,
                ref_viscosity,
                ref_temperature,
                sutherland_constant,
            )
            if mechanism_mask & 16:
                thermal_rate = capture_pair_wp(
                    capture,
                    radii[box_idx, selected_i],
                    radii[box_idx, selected_j],
                    total_masses[box_idx, selected_i],
                    total_masses[box_idx, selected_j],
                    charge[box_idx, selected_i],
                    charge[box_idx, selected_j],
                    diffusivities[box_idx, selected_i]
                    + diffusivities[box_idx, selected_j],
                    temperature_value,
                )
                if thermal_rate < wp.float64(0.0):
                    wp.atomic_cas(failure, 0, 0, 10)
                    return
                total_rate += thermal_rate
            total_rate = replace_ion_pair_rate(
                ion_data, box_idx, selected_i, selected_j, total_rate
            )
            maximum = wp.max(maximum, total_rate)
        pair += wp.int64(partials.shape[1])
    partials[box_idx, lane] = maximum


@dataclass(frozen=True)
class _PreparedBrownianWork:
    """Retain all parallel scratch and exact launch inputs during setup."""

    selector_inputs: tuple[Any, ...]
    property_inputs: tuple[Any, ...]
    gas_inputs: tuple[Any, ...]
    active: Any
    counts: Any
    partials: Any
    majorants: Any
    gas_transport: Any
    device: Any
    work_counts: Any = None
    ion_data: Any = field(default_factory=IonPairData)
    capture: Any = field(default_factory=CaptureData)
    ion_setup: Callable | None = None
    mean_density: Any = None
    algorithm_mode: str = "optimized"
    reference_property_inputs: tuple[Any, ...] = ()

    def prepare_rates(self, failure):
        """Enqueue retained work without allocation or observation."""
        if self.algorithm_mode == "reference":
            if self.mean_density is not None:
                wp.launch(
                    _mean_material_density,
                    dim=self.active.shape[0],
                    inputs=[
                        self.selector_inputs[0],
                        self.selector_inputs[2],
                        self.mean_density,
                        failure,
                    ],
                    device=self.device,
                )
            wp.launch(
                _properties_reference,
                dim=self.active.shape,
                inputs=(
                    *self.reference_property_inputs,
                    self.mean_density,
                    self.active,
                    failure,
                ),
                device=self.device,
            )
            if self.ion_setup is not None:
                self.ion_setup()
            wp.launch(
                _compact_active,
                dim=self.active.shape[0],
                inputs=[
                    self.active,
                    self.selector_inputs[24],
                    self.counts,
                    failure,
                ],
                device=self.device,
            )
            wp.launch(
                _additive_pair_maxima_reference,
                dim=self.partials.shape,
                inputs=(
                    *self.selector_inputs,
                    self.counts,
                    self.partials,
                    failure,
                    self.ion_data,
                    self.capture,
                ),
                device=self.device,
            )
            wp.launch(
                _finish_maxima,
                dim=self.active.shape[0],
                inputs=[self.partials, self.majorants, failure],
                device=self.device,
            )
            return

        wp.launch(
            _gas_properties,
            dim=self.active.shape[0],
            inputs=(*self.gas_inputs, self.gas_transport, failure),
            device=self.device,
        )
        if self.mean_density is not None:
            wp.launch(
                _mean_material_density,
                dim=self.active.shape[0],
                inputs=[
                    self.selector_inputs[0],
                    self.selector_inputs[2],
                    self.mean_density,
                    failure,
                ],
                device=self.device,
            )
        wp.launch(
            _properties,
            dim=self.active.shape,
            inputs=(
                *self.property_inputs,
                self.gas_transport,
                self.mean_density,
                self.active,
                failure,
            ),
            device=self.device,
        )
        if self.ion_setup is not None:
            self.ion_setup()
        wp.launch(
            _compact_active,
            dim=self.active.shape[0],
            inputs=[
                self.active,
                self.selector_inputs[24],
                self.counts,
                failure,
            ],
            device=self.device,
        )
        wp.launch(
            _additive_pair_maxima,
            dim=self.partials.shape,
            inputs=(
                *self.selector_inputs,
                self.counts,
                self.partials,
                self.gas_transport,
                failure,
                self.ion_data,
                self.capture,
            ),
            device=self.device,
        )
        wp.launch(
            _finish_maxima,
            dim=self.active.shape[0],
            inputs=[self.partials, self.majorants, failure],
            device=self.device,
        )

    def select(self, failure, selected_dt=None):
        """Select pairs only after all boxes pass budget admission."""
        if self.algorithm_mode == "reference":
            wp.launch(
                _select_brownian_reference,
                dim=self.active.shape[0],
                inputs=(
                    *self.selector_inputs,
                    self.counts,
                    self.majorants,
                    failure,
                    self.ion_data,
                    self.capture,
                    self.work_counts,
                    selected_dt,
                ),
                device=self.device,
            )
            return
        wp.launch(
            _select_brownian,
            dim=self.active.shape[0],
            inputs=(
                *self.selector_inputs,
                self.counts,
                self.majorants,
                self.gas_transport,
                failure,
                self.ion_data,
                self.capture,
                self.work_counts,
                selected_dt,
            ),
            device=self.device,
        )

    def enqueue(self, failure):
        """Prepare rates and select using the legacy internal entry point."""
        self.prepare_rates(failure)
        self.select(failure)


def prepare_brownian_work(
    selector_inputs,
    device,
    work_counts=None,
    capture=None,
    *,
    max_pair_lanes=DEFAULT_MAX_PAIR_LANES,
    algorithm_mode="optimized",
):
    """Allocate O(BN) flags and a bounded number of fp64 maxima per box."""
    boxes, slots = selector_inputs[1].shape
    if work_counts is None:
        work_counts = wp.zeros((boxes, 2), dtype=wp.int32, device=device)
    lanes = pair_reduction_lanes(slots, max_pair_lanes)
    active = wp.empty((boxes, slots), dtype=wp.int32, device=device)
    counts = wp.empty(boxes, dtype=wp.int32, device=device)
    partials = wp.empty((boxes, lanes), dtype=wp.float64, device=device)
    majorants = wp.empty(boxes, dtype=wp.float64, device=device)
    gas_transport = (
        wp.empty((boxes, 2), dtype=wp.float64, device=device)
        if algorithm_mode == "optimized"
        else None
    )
    gas_positions = (4, 5, 6, 8, 9, 10, 11)
    property_positions = (0, 1, 2, 4, 7, 15, 16, 17, 18, 22, 19, 28)
    reference_positions = (
        0,
        1,
        2,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        15,
        16,
        17,
        18,
        22,
        19,
        28,
    )
    return _PreparedBrownianWork(
        selector_inputs,
        tuple(selector_inputs[index] for index in property_positions),
        tuple(selector_inputs[index] for index in gas_positions),
        active,
        counts,
        partials,
        majorants,
        gas_transport,
        device,
        work_counts=work_counts,
        capture=CaptureData() if capture is None else capture,
        algorithm_mode=algorithm_mode,
        reference_property_inputs=tuple(
            selector_inputs[index] for index in reference_positions
        ),
    )
