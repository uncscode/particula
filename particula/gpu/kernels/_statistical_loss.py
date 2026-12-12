"""Resident wet-flank survival, physical-member draws and sink inventories."""

# mypy: disable-error-code="valid-type"

from math import log
from typing import no_type_check

import warp as wp

from particula.dynamics.statistical_loss import MAX_BINOMIAL_GAPS
from particula.gpu.dynamics.wall_loss_funcs import (
    _combine_charged_wall_loss_coefficient_wp,
    _electric_field_drift_from_viscosity_wp,
    _image_charge_enhancement_wp,
    coupled_wall_loss_coefficient_from_transport_wp,
    rectangle_wall_loss_coefficient_from_transport_wp,
    spherical_wall_loss_coefficient_from_transport_wp,
)
from particula.gpu.kernels._statistical_coagulation import (
    _COUNTER_LIMIT,
    _ticket,
)
from particula.gpu.kernels.wall_loss import (
    _BOLTZMANN_CONSTANT,
    _ELECTRIC_PERMITTIVITY,
    _ELEMENTARY_CHARGE_VALUE,
    _GAS_CONSTANT,
    _MOLECULAR_WEIGHT_AIR,
    _REF_TEMPERATURE_STP,
    _REF_VISCOSITY_AIR_STP,
    _SUTHERLAND_CONSTANT,
)
from particula.gpu.properties.gas_properties import (
    dynamic_viscosity_wp,
    molecule_mean_free_path_wp,
)

_LOG_TWO = wp.constant(wp.float64(0.6931471805599453))
_LOG_RESCALE = wp.constant(wp.float64(512 * log(2.0)))
_INVERSE_RESCALE = wp.constant(wp.float64(2.0**-512))
_MAX_GAPS = wp.constant(MAX_BINOMIAL_GAPS)
_MAX_EXACT = wp.constant(wp.float64(2**53))


@wp.struct
class Chamber:
    """Validated dilution rate or chamber dimensions and electric field."""

    kind: (
        wp.int32
    )  # 0 dilution, 1 sphere, 2 box or neutral cylinder, 3 coupled cylinder
    charged: wp.int32
    coefficient: wp.float64
    eddy: wp.float64
    radius: wp.float64
    length: wp.float64
    width: wp.float64
    height: wp.float64
    field: wp.float64
    scale: wp.float64


@no_type_check
@wp.func
def _wall_rate(
    chamber: Chamber,
    temperature: wp.float64,
    pressure: wp.float64,
    radius: wp.float64,
    density: wp.float64,
    charge: wp.float64,
):
    """Return the native wet-member wall coefficient (s⁻¹) for one chamber."""
    viscosity = dynamic_viscosity_wp(
        temperature,
        _REF_VISCOSITY_AIR_STP,
        _REF_TEMPERATURE_STP,
        _SUTHERLAND_CONSTANT,
    )
    path = molecule_mean_free_path_wp(
        _MOLECULAR_WEIGHT_AIR, temperature, pressure, viscosity, _GAS_CONSTANT
    )
    if (
        chamber.charged == 0
        and chamber.field != wp.float64(0.0)
        and charge != wp.float64(0.0)
    ):
        return coupled_wall_loss_coefficient_from_transport_wp(
            chamber.eddy,
            radius,
            density,
            temperature,
            viscosity,
            path,
            charge,
            chamber.field,
            chamber.kind - 1,
            chamber.radius,
            chamber.length,
            chamber.width,
            chamber.height,
        )
    coefficient = wp.float64(0.0)
    if chamber.kind == 1:
        coefficient = spherical_wall_loss_coefficient_from_transport_wp(
            chamber.eddy,
            radius,
            density,
            temperature,
            chamber.radius,
            viscosity,
            path,
            _BOLTZMANN_CONSTANT,
        )
    else:
        coefficient = rectangle_wall_loss_coefficient_from_transport_wp(
            chamber.eddy,
            radius,
            density,
            temperature,
            chamber.length,
            chamber.width,
            chamber.height,
            viscosity,
            path,
            _BOLTZMANN_CONSTANT,
        )
    if chamber.charged != 0 and charge != wp.float64(0.0):
        image = _image_charge_enhancement_wp(
            radius,
            charge,
            temperature,
            _ELEMENTARY_CHARGE_VALUE,
            _ELECTRIC_PERMITTIVITY,
            _BOLTZMANN_CONSTANT,
        )
        drift = _electric_field_drift_from_viscosity_wp(
            radius,
            charge,
            chamber.field,
            chamber.scale,
            _ELEMENTARY_CHARGE_VALUE,
            viscosity,
        )
        coefficient = _combine_charged_wall_loss_coefficient_wp(
            coefficient, image, drift
        )
    return coefficient


@no_type_check
@wp.kernel
def integrated_loss(
    chamber: Chamber,
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    radius: wp.array2d(dtype=wp.float64),
    density: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    count: wp.array2d(dtype=wp.float64),
    duration: wp.float64,
    depth: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Evaluate integrated loss for each live flank."""
    box, slot = wp.tid()
    if (
        not wp.isfinite(temperature[box])
        or not wp.isfinite(pressure[box])
        or temperature[box] <= wp.float64(0.0)
        or pressure[box] <= wp.float64(0.0)
    ):
        wp.atomic_min(status, box, -1)
        return
    rate = chamber.coefficient
    if chamber.kind != 0 and count[box, slot] > wp.float64(0.0):
        rate = _wall_rate(
            chamber,
            temperature[box],
            pressure[box],
            radius[box, slot],
            density[box, slot],
            wp.float64(charge[box, slot]),
        )
    if not wp.isfinite(rate) or rate < wp.float64(0.0):
        wp.atomic_min(status, box, -2)
        return
    depth[box, slot] = rate * duration


@no_type_check
@wp.kernel
def reserve_tickets(
    count: wp.array2d(dtype=wp.float64),
    depth: wp.array2d(dtype=wp.float64),
    counter: wp.array(dtype=wp.uint64),
    start: wp.array2d(dtype=wp.uint64),
    status: wp.array(dtype=wp.int32),
):
    """Reserve nonoverlapping per-cohort ticket ranges in stable slot order."""
    box = wp.tid()
    if status[box] != 0:
        return
    current = counter[box]
    for slot in range(count.shape[1]):
        value = count[box, slot]
        if value > _MAX_EXACT or value != wp.floor(value):
            status[box] = -3
            return
        start[box, slot] = current
        if (
            value > wp.float64(0.0)
            and depth[box, slot] > wp.float64(0.0)
            and wp.exp(-depth[box, slot]) > wp.float64(0.0)
        ):
            tau = depth[box, slot]
            survival = wp.exp(-tau)
            probability = survival
            if tau <= _LOG_TWO:
                # log/exp round to one at small optical depth. The leading
                # term suffices whenever it could round the complement away.
                probability = wp.float64(1.0) - survival
                if probability == wp.float64(0.0):
                    probability = tau
            if value * probability > wp.float64(_MAX_GAPS):
                status[box] = -7
                return
            members = wp.uint64(value)
            if members > _COUNTER_LIMIT - current:
                status[box] = -4
                return
            current += members
    counter[box] = current


@no_type_check
@wp.func
def _sample_survival(
    count: wp.float64, depth: wp.float64, key: wp.uint64, start: wp.uint64
):
    """Sample the independent geometric gaps between rare outcomes."""
    if count == wp.float64(0.0) or depth == wp.float64(0.0):
        return count
    survival = wp.exp(-depth)
    if survival == wp.float64(0.0):
        return wp.float64(0.0)
    denominator = depth
    losses = depth <= _LOG_TWO
    if not losses:
        complement = wp.float64(1.0) - survival
        denominator = survival
        if complement < wp.float64(1.0):
            denominator = -wp.log(complement) * (
                survival / (wp.float64(1.0) - complement)
            )
    remaining = wp.uint64(count)
    rare = wp.uint64(0)
    while remaining > wp.uint64(0):
        deviate = -wp.log(_ticket(key, start + rare))
        if deviate >= wp.float64(remaining) * denominator:
            break
        gap = wp.uint64(deviate / denominator)
        if gap >= remaining:
            break
        remaining -= wp.uint64(1) + gap
        rare += wp.uint64(1)
        if rare > wp.uint64(_MAX_GAPS * 2):
            return wp.float64(-1.0)
    return count - wp.float64(rare) if losses else wp.float64(rare)


@no_type_check
@wp.func
def _attenuate(value: wp.float64, depth: wp.float64):
    """Return the remaining quantity at the fp64 limit of survival."""
    if value > wp.float64(0.0) and depth > wp.float64(700.0):
        log_remaining = wp.log(value) - depth
        if log_remaining < wp.float64(-700.0):
            # Keep exp in its normal range, then round the final product to
            # fp64. CUDA exp(-745) can otherwise return zero one ulp early.
            return wp.exp(log_remaining + _LOG_RESCALE) * _INVERSE_RESCALE
        return wp.exp(log_remaining)
    return value * wp.exp(-depth)


@no_type_check
@wp.kernel
def apply_survival(
    count: wp.array2d(dtype=wp.float64),
    depth: wp.array2d(dtype=wp.float64),
    key: wp.array(dtype=wp.uint64),
    start: wp.array2d(dtype=wp.uint64),
    stochastic: wp.int32,
    status: wp.array(dtype=wp.int32),
    survivors: wp.array2d(dtype=wp.float64),
):
    """Advance cohort multiplicity and retain per-member material."""
    box, slot = wp.tid()
    if status[box] != 0:
        return
    value = count[box, slot]
    if stochastic:
        survivors[box, slot] = _sample_survival(
            value, depth[box, slot], key[box], start[box, slot]
        )
        if survivors[box, slot] < wp.float64(0.0):
            wp.atomic_min(status, box, -7)
    else:
        survivors[box, slot] = _attenuate(value, depth[box, slot])


@no_type_check
@wp.kernel
def reduce_sink(
    count: wp.array2d(dtype=wp.float64),
    survivors: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    sink: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Sum the lost members, dry/wet materials and elementary charges."""
    box, field = wp.tid()
    if status[box] != 0:
        return
    smallest = wp.float64(0.0)
    removed = wp.float64(0.0)
    for slot in range(count.shape[1]):
        weight = count[box, slot] - survivors[box, slot]
        if field == 0:
            removed += weight
            value = survivors[box, slot]
            if value > wp.float64(0.0) and (
                smallest == wp.float64(0.0) or value < smallest
            ):
                smallest = value
        elif field == mass.shape[2] + 1:
            removed += weight * wp.float64(charge[box, slot])
        else:
            removed += weight * mass[box, slot, field - 1]
    if not wp.isfinite(removed):
        wp.atomic_min(status, box, -5)
    sink[box, field] = removed
    if field == 0:
        sink[box, mass.shape[2] + 2] = smallest


@no_type_check
@wp.kernel
def gas_survival(
    gas: wp.array2d(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    depth: wp.float64,
    remaining: wp.array2d(dtype=wp.float64),
    sink: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Dilute resident gas and report removed gas mass (kg)."""
    box, species = wp.tid()
    value = gas[box, species]
    after = _attenuate(value, depth)
    loss = (value - after) * volume[box]
    if (
        not wp.isfinite(value)
        or value < wp.float64(0.0)
        or not wp.isfinite(loss)
    ):
        wp.atomic_min(status, box, -6)
        return
    remaining[box, species] = after
    sink[box, species] = loss
