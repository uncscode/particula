"""Explicit host forcing and thermodynamic freshness for prepared sessions."""

from __future__ import annotations

from typing import Any

import numpy as np

from particula.execution.preparation_context import BuiltinPreparationContext


def forcing_array(value, shape, name, *, positive):
    """Own finite physical host values with scalar/species/box broadcasting."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric values")
    try:
        result = np.broadcast_to(raw, shape).astype(np.float64).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must broadcast to {shape}") from exc
    if not np.all(np.isfinite(result)) or np.any(
        result <= 0 if positive else result < 0
    ):
        raise ValueError(f"{name} has nonphysical values")
    return result


def apply_forcing(owner: Any, updates: tuple[tuple[Any, np.ndarray], ...]):
    """Observe prior work and finish an explicit, validated upload boundary."""
    owner.synchronize()
    try:
        with owner._scope():
            # Hold staging allocations until all copies/refreshes have finished.
            staging = tuple(
                owner._wp.array(
                    values, dtype=owner._wp.float64, device=owner.device.native
                )
                for _, values in updates
            )
            for (target, _), source in zip(updates, staging, strict=True):
                owner._wp.copy(target, source)
            if owner._refresh is not None:
                owner._refresh()
            owner._wait()
    except BaseException:
        owner._fault()
        raise


def bind_refresh(prepared, gas, environment, failure, gated_precursor):
    """Bind the single optional source gate to every resident refresh."""
    import warp as wp

    from particula.execution.prepared_guards import refresh_saturation
    from particula.gpu.kernels.thermodynamics import (
        _refresh_vapor_pressure_kernel_guarded,
    )

    dim = gas.concentration.shape
    vapor_inputs = [
        prepared.thermodynamics_modes,
        prepared.thermodynamics_parameters,
        prepared.refresh_temperature,
        gas.vapor_pressure,
        failure,
    ]
    ratio_inputs = [
        gas.concentration,
        prepared.gas_molar_mass,
        gas.vapor_pressure,
        prepared.refresh_temperature,
        environment.saturation_ratio,
        gated_precursor,
        failure,
    ]

    def refresh():
        wp.launch(
            _refresh_vapor_pressure_kernel_guarded,
            dim=dim,
            inputs=vapor_inputs,
            device=prepared.device,
        )
        wp.launch(
            refresh_saturation,
            dim=dim,
            inputs=ratio_inputs,
            device=prepared.device,
        )

    from particula.execution.extension_registry import (
        PreparedOperation,
        ProcessCapabilities,
    )

    return PreparedOperation(
        "execution.thermodynamics",
        refresh,
        (tuple(vapor_inputs), tuple(ratio_inputs)),
        ProcessCapabilities(resident=True, capture=True, checkpoint=True),
    )


def compose_operations(
    context: BuiltinPreparationContext, plans, operations, statistical_precursor
):
    """Refresh saturation before declared consumers and after complete steps."""
    if "condensation" not in context.bindings:
        return operations
    from particula.execution.process_extensions import _RegisteredPlan

    # Statistical event sources live outside the inner node plans.
    precursor = statistical_precursor
    for plan in plans:
        if plan.family == "nucleation":
            config = dict(plan.values["config"])
            if config["saturation_lower"] is not None:
                precursor = config["precursor_index"]
    refresh_operation = bind_refresh(
        context.bindings["condensation"].prepared,
        context.gas,
        context.environment,
        context.failure,
        precursor,
    )
    context.refresh = refresh_operation
    result = []
    for plan, operation in zip(plans, operations, strict=True):
        if plan.family == "nucleation" or (
            type(plan) is _RegisteredPlan
            and "environment.saturation_ratio" in plan.configuration.reads
        ):
            result.append(refresh_operation)
        result.append(operation)
        if type(plan) is _RegisteredPlan and set(plan.configuration.writes) & {
            "gas.concentration",
            "environment.temperature",
        }:
            result.append(refresh_operation)
    result.append(refresh_operation)
    refresh_operation()
    return tuple(result)


def validate_extension_freshness(plans):
    """Check native and registered plans for a missing saturation refresh."""
    from particula.execution.process_extensions import _RegisteredPlan

    if any(plan.family == "condensation" for plan in plans):
        if any(
            plan.family == "nucleation"
            and plan.values.get("prescribed_saturation")
            for plan in plans
        ):
            raise ValueError("cannot combine prescribed and derived saturation")
        return
    configurations = [
        plan.configuration for plan in plans if type(plan) is _RegisteredPlan
    ]
    native_reader = any(
        plan.family == "nucleation"
        and dict(plan.values["config"])["saturation_lower"] is not None
        and not plan.values.get("prescribed_saturation")
        for plan in plans
    )
    native_writer = any(
        plan.family in {"dilution", "nucleation"} for plan in plans
    )
    validate_saturation_dependencies(
        configurations, native_reader=native_reader, native_writer=native_writer
    )


def validate_saturation_dependencies(
    configurations, *, native_reader, native_writer
):
    """Reject stale saturation in a repeating cycle without a refresh.

    Args:
        configurations: Chemistry or extension read and write declarations.
        native_reader: Whether nucleation checks a saturation interval.
        native_writer: Whether dilution or nucleation can change the gas.

    Raises:
        ValueError: If saturation can become stale before a consumer runs,
            including across the boundary between consecutive cycles.
    """
    invalidates = {"gas.concentration", "environment.temperature"}
    dirty = any(set(config.writes) & invalidates for config in configurations)
    custom_reader = any(
        "environment.saturation_ratio" in config.reads
        for config in configurations
    )
    if (dirty or native_writer) and (custom_reader or native_reader):
        raise ValueError(
            "saturation consumers require a thermodynamic refresh provider"
            " (MassCondensation) or, for a prescribed nucleation gate, "
            "prescribed_saturation=True"
        )
