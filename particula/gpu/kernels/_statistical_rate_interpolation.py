"""Guarded interpolation of native proposals at statistical shape nodes."""

# mypy: disable-error-code="valid-type"

from dataclasses import replace
from typing import Any, no_type_check

import numpy as np
import warp as wp

from particula.gpu.dynamics.condensation_funcs import water_activity_ideal_wp
from particula.gpu.kernels.condensation import (
    _MIN_NATIVE_RADIUS,
    _condensation_mass_transfer_impl,
    _get_mapped_proposal_inputs,
)
from particula.gpu.properties.gas_properties import partial_pressure_wp
from particula.gpu.properties.particle_properties import (
    kelvin_radius_wp,
    kelvin_term_wp,
    particle_radius_from_volume_wp,
)
from particula.particles._statistical.rate_interpolation import (
    get_rate_interpolation,
)


@no_type_check
@wp.func
def _requires_exact_proposal(
    box: int,
    slot: int,
    lower: int,
    upper: int,
    fraction: wp.float64,
    material: int,
    gas_lane: int,
    change: wp.float64,
    masses: Any,
    density: Any,
    gas_concentration: Any,
    vapor_pressure: Any,
    molar_mass: Any,
    references: Any,
    surface_tension: Any,
    temperature: Any,
    activity_enabled: wp.int32,
    water_index: wp.int32,
    gas_constant: wp.float64,
    kelvin_density: wp.float64,
):
    """Check live chord geometry and the native local condensation direction.

    Reevaluate at a displaced node, a changed chord, or within one percent
    of its local equilibrium vapor pressure. This also protects interiors
    near a maximum in the Köhler curve when both anchors grow.
    """
    zero = wp.float64(0.0)
    total = wp.float64(0.0)
    lower_total = wp.float64(0.0)
    upper_total = wp.float64(0.0)
    volume = wp.float64(0.0)
    for species in range(masses.shape[2]):
        amount = masses[box, slot, species]
        total += amount
        volume += amount / density[species]
        lower_total += masses[box, lower, species]
        upper_total += masses[box, upper, species]
    if total <= zero or lower_total <= zero or upper_total <= zero:
        return True
    span = wp.log(upper_total / lower_total)
    if wp.abs(span) > wp.float64(0.16) or wp.abs(
        wp.log(total / lower_total) - fraction * span
    ) > wp.float64(0.016):
        return True
    for species in range(masses.shape[2]):
        left = masses[box, lower, species] / lower_total
        spread = masses[box, upper, species] / upper_total - left
        actual = masses[box, slot, species] / total
        if wp.abs(spread) > wp.float64(0.20) or wp.abs(
            actual - left - fraction * spread
        ) > wp.float64(0.02):
            return True
    radius = wp.max(particle_radius_from_volume_wp(volume), _MIN_NATIVE_RADIUS)
    effective_density = total / volume
    if kelvin_density > zero:
        effective_density = kelvin_density
    curvature = kelvin_radius_wp(
        surface_tension[material],
        effective_density,
        molar_mass[gas_lane],
        temperature[box],
        gas_constant,
    )
    activity = wp.float64(1.0)
    if activity_enabled == 1 and material == water_index:
        activity = water_activity_ideal_wp(
            masses, references, box, slot, material
        )
    equilibrium = (
        activity
        * vapor_pressure[box, gas_lane]
        * kelvin_term_wp(radius, curvature)
    )
    partial = partial_pressure_wp(
        gas_concentration[box, gas_lane],
        molar_mass[gas_lane],
        temperature[box],
        gas_constant,
    )
    drive = partial - equilibrium
    return (
        wp.abs(drive) <= wp.float64(0.01) * wp.max(equilibrium, partial)
        or (drive < zero and change >= zero)
        or (drive > zero and change <= zero)
    )


@wp.kernel
def _evaluate_proposals(  # noqa: C901
    anchors: wp.array2d(dtype=wp.int32),
    left: wp.array2d(dtype=wp.int32),
    right: wp.array2d(dtype=wp.int32),
    weight: wp.array2d(dtype=wp.float64),
    anchor_pass: int,
    masses: Any,
    concentration: Any,
    density: Any,
    gas_concentration: Any,
    vapor_pressure: Any,
    molar_mass: Any,
    surface_tension: Any,
    kappas: Any,
    molar_mass_reference: Any,
    effective_surface_tension: Any,
    activity_enabled: wp.int32,
    activity_mode: wp.int32,
    surface_tension_mode: wp.int32,
    water_species_index: wp.int32,
    mass_accommodation: Any,
    diffusion_coefficient_vapor: Any,
    latent_heat: Any,
    latent_heat_enabled: wp.int32,
    dynamic_viscosity: Any,
    mean_free_path: Any,
    gas_constant: Any,
    boltzmann_constant: Any,
    temperature: Any,
    time_step: Any,
    mass_transfer: Any,
    particle_to_gas: Any,
    kelvin_density: wp.float64,
) -> None:
    """Evaluate anchors first, then interpolate or reevaluate guarded nodes.

    The index arrays and weights are fixed at binding. Native arguments use
    the current gas and particle state. The output is kg per member per stage.
    """
    box_idx, slot = wp.tid()  # type: ignore[misc]
    particle_idx = slot
    if anchor_pass != 0:
        particle_idx = anchors[box_idx, slot]
        if particle_idx < 0:
            return
    else:
        lower_node = left[box_idx, slot]
        upper_node = right[box_idx, slot]
        if lower_node == slot and upper_node == slot:
            return
        exact = (
            concentration[box_idx, lower_node] == 0.0
            or concentration[box_idx, upper_node] == 0.0
        )
        for material in range(masses.shape[2]):
            low = mass_transfer[box_idx, lower_node, material]
            high = mass_transfer[box_idx, upper_node, material]
            change = low + weight[box_idx, slot] * (high - low)
            mass_transfer[box_idx, slot, material] = change
            if (
                (low < 0.0 and high > 0.0)
                or (low > 0.0 and high < 0.0)
                or -change > wp.float64(0.25) * masses[box_idx, slot, material]
            ):
                exact = True
            gas_lane = particle_to_gas[material]
            if gas_lane >= 0 and not exact:
                exact = _requires_exact_proposal(
                    box_idx,
                    slot,
                    lower_node,
                    upper_node,
                    weight[box_idx, slot],
                    material,
                    gas_lane,
                    change,
                    masses,
                    density,
                    gas_concentration,
                    vapor_pressure,
                    molar_mass,
                    molar_mass_reference,
                    surface_tension,
                    temperature,
                    activity_enabled,
                    water_species_index,
                    gas_constant,
                    kelvin_density,
                )
        if not exact:
            return
    _condensation_mass_transfer_impl(
        masses,
        concentration,
        density,
        gas_concentration,
        vapor_pressure,
        molar_mass,
        surface_tension,
        kappas,
        molar_mass_reference,
        effective_surface_tension,
        activity_enabled,
        activity_mode,
        surface_tension_mode,
        water_species_index,
        mass_accommodation,
        diffusion_coefficient_vapor,
        latent_heat,
        latent_heat_enabled,
        dynamic_viscosity,
        mean_free_path,
        gas_constant,
        boltzmann_constant,
        temperature,
        time_step,
        mass_transfer,
        particle_to_gas,
        wp.int32(1),
        kelvin_density,
        box_idx,
        particle_idx,
    )


def bind_interpolated_proposal(prepared, layout, pairs):
    """Bind a guarded single-vapor proposal to one validated device call.

    Args:
        prepared: Native four-stage call with material and gas bindings.
        layout: Immutable statistical shape mapping for these device nodes.
        pairs: Active map entries in (gas, solver material) order.

    Returns:
        A call retaining its private interpolation indices on the same device.
        When every point requires an exact evaluation the full call suffices.
    """
    if (
        len(pairs) != 1
        or int(prepared.activity_mode) != 0
        or int(prepared.latent_heat_enabled)
        or int(prepared.surface_tension_mode)
    ):
        raise ValueError(
            "interpolated statistical rates require one mapped vapor, ideal "
            "activity, static surface tension and isothermal transfer"
        )
    solver_target = pairs[0][1]
    # The packet stores liquid water last, independently of the solver order.
    canonical_target = (
        layout.template.n_species
        if solver_target == layout.water_index
        else solver_target - int(solver_target > layout.water_index)
    )
    boxes, slots, materials = prepared.dimensions
    plans = []
    for packet, active in zip(layout.packets, layout.indices, strict=True):
        mass = packet["node_mass"].reshape(-1, materials)[active]
        group = packet["edge_group"][active // 2]
        plans.append(get_rate_interpolation(mass, group, canonical_target))
    if all(len(plan.anchors) == len(plan.left) for plan in plans):
        return prepared
    largest = max(len(plan.anchors) for plan in plans)
    anchors = np.full((boxes, largest), -1, dtype=np.int32)
    left = np.tile(np.arange(slots, dtype=np.int32), (boxes, 1))
    right = left.copy()
    weight = np.zeros((boxes, slots))
    for box, plan in enumerate(plans):
        length = len(plan.left)
        anchors[box, : len(plan.anchors)] = plan.anchors
        left[box, :length], right[box, :length] = plan.left, plan.right
        weight[box, :length] = plan.weight
    indices = [
        wp.array(array, device=prepared.device)
        for array in (anchors, left, right, weight)
    ]

    def propose(call, activities, destination):
        """Write raw transfers from live state before the native gas limiter."""
        inputs = _get_mapped_proposal_inputs(call, activities, destination)
        for width, anchor_pass in ((largest, 1), (slots, 0)):
            wp.launch(
                _evaluate_proposals,
                dim=(boxes, width),
                inputs=[*indices, anchor_pass, *inputs],
                device=call.device,
            )

    return replace(prepared, statistical_proposal=propose)
