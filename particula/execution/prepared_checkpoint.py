"""Prepared configuration around canonical resident continuation."""

from __future__ import annotations

from typing import Any

import numpy as np

from particula.aerosol import Aerosol
from particula.execution import Backend, Device
from particula.execution.prepared_types import (
    SimulationCheckpoint,
    StatisticalCoagulationCheckpoint,
    StatisticalSourceLossCheckpoint,
)


def checkpoint(owner: Any) -> SimulationCheckpoint:
    """Observe errors before saving canonical bytes and last-step results."""
    from particula.execution.checkpoint import (
        ResidentCheckpointController,
        _payload,
    )
    from particula.execution.process_extensions import _RegisteredPlan

    if any(
        type(plan) is _RegisteredPlan
        and not plan.configuration.capabilities.checkpoint
        for plan in owner._plans
    ):
        raise ValueError("registered process does not support checkpoints")
    owner.synchronize()
    if not owner._plans:
        raise ValueError("checkpoint requires a bound process plan")
    with owner._scope():
        # This owner needs nonterminal checkpoints only. A short-lived
        # controller avoids attaching a session -> controller -> session cycle
        # that would otherwise retain large GPU arrays until cyclic GC runs.
        resident = ResidentCheckpointController(
            owner._session, owner._registry, owner._guard
        ).checkpoint()
        auxiliary = tuple(
            _payload("prepared", role, array)
            for role, array in sorted(owner._auxiliary.items())
        )
        from particula.execution.checkpoint_extensions import (
            configurations,
            save_extensions,
        )

        extensions = save_extensions(owner)
    return SimulationCheckpoint(
        3 if owner._statistical_layout is not None else 2,
        resident,
        configurations(owner._plans),
        owner.time_step,
        auxiliary,
        statistical_template=owner._statistical_layout.to_bytes()
        if owner._statistical_layout is not None
        else None,
        **extensions,
    )


def _host_state(resident, primary) -> Aerosol:
    """Materialize validation state from canonical bytes, never inspection."""
    from particula.gas import EnvironmentData, GasData
    from particula.particles import ParticleData

    def unpack(family, role):
        payload = primary[family, role]
        return (
            np.frombuffer(payload.data, dtype=payload.dtype)
            .reshape(payload.shape)
            .copy()
        )

    partitioning = unpack("gas", "partitioning")
    if not np.all(partitioning == partitioning[0]):
        raise ValueError("prepared restart requires shared gas partitioning")
    return Aerosol(
        particles=ParticleData(
            masses=unpack("particles", "masses"),
            population=unpack("particles", "population"),
            charge=unpack("particles", "charge"),
            density=unpack("particles", "density"),
            volume=unpack("particles", "volume"),
            distribution_type=resident.distribution_type,
        ),
        gas=GasData(
            list(resident.gas_names),
            unpack("gas", "molar_mass"),
            unpack("gas", "concentration"),
            partitioning[0].astype(bool),
        ),
        environment=EnvironmentData(
            *(
                unpack("environment", name)
                for name in ("temperature", "pressure", "saturation_ratio")
            )
        ),
    )


def _restore_work_policy(plans, saved):
    """Recover fixed reduction, sampling, and optional subcycling policies."""
    from particula.execution.prepared_condensation import configure_reduction
    from particula.execution.prepared_processes import (
        _ProcessPlan,
        configure_coagulation_work,
    )
    from particula.gpu.kernels._coagulation_budget import (
        DEFAULT_MAX_PAIR_LANES,
        CoagulationWorkConfig,
    )

    for plan in saved.processes:
        if type(plan) is _ProcessPlan and plan.family == "condensation":
            if "reduction" in plan.values:
                mode = plan.values["reduction"]
                if mode not in ("serial", "chunked"):
                    raise ValueError(
                        "invalid checkpoint condensation reduction"
                    )
                dims = saved.resident.dimensions
                plans = configure_reduction(
                    plans,
                    mode,
                    (dims.n_boxes, dims.n_particles, dims.n_gas_species),
                    saved.resident.device.native,
                )
    saved_coagulation = [
        p
        for p in saved.processes
        if type(p) is _ProcessPlan and p.family == "coagulation"
    ]
    work_config = None
    policy = None
    if saved_coagulation:
        values = saved_coagulation[0].values
        if values.get("coagulation_sampler_version") != 1:
            raise ValueError("incompatible coagulation sampler checkpoint")
        work_config = CoagulationWorkConfig(
            max_pair_lanes=values.get("max_pair_lanes", DEFAULT_MAX_PAIR_LANES),
            max_trials_per_box=values["max_trials_per_box"],
            max_collision_buffer_bytes=values["max_collision_buffer_bytes"],
        )
        if "subcycling" in values:
            from particula.gpu.kernels.coagulation import (
                CoagulationSubcyclingConfig,
            )

            version, *settings = values["subcycling"]
            if version != 1:
                raise ValueError(
                    "incompatible coagulation subcycling checkpoint"
                )
            policy = CoagulationSubcyclingConfig(*settings)
            from particula.gpu.kernels._coagulation_subcycling import (
                adaptive_capacity,
            )

            dimensions = saved.resident.dimensions
            capacity = adaptive_capacity(
                dimensions.n_boxes,
                dimensions.n_particles,
                work_config.max_collision_buffer_bytes,
            )
            if any(
                item.capacity != capacity
                for item in saved.resident.payloads
                if item.family == "coagulation"
                and item.role == "collision_pairs"
            ):
                raise ValueError(
                    "adaptive checkpoint collision capacity differs"
                )
    return configure_coagulation_work(plans, work_config, policy)


def _get_restart_registry(saved, processes, registry):
    """Select native chemistry bindings only for statistical checkpoints.

    Args:
        saved: Validated checkpoint envelope.
        processes: Ordered requested runnables.
        registry: Optional caller-supplied adapter registrations.

    Returns:
        Independent registry or None for built-in processes.
    """
    if saved.statistical_template is not None and len(processes) == 1:
        from particula.dynamics.chemistry.process import GasChemistry
        from particula.dynamics.chemistry.statistical import (
            StatisticalChemistry,
        )

        if type(processes[0]) in (GasChemistry, StatisticalChemistry):
            from particula.dynamics.chemistry.statistical_adapter import (
                get_chemistry_registry,
            )

            if registry is not None:
                raise ValueError(
                    "statistical chemistry requires native adapters"
                )
            return get_chemistry_registry(processes[0])
    return registry.snapshot() if registry is not None else None


def _preflight(processes, saved, backend, device, process_registry=None):
    """Reject schema/configuration/device drift before any allocation/upload."""
    from particula._cpu_batch import duration
    from particula.execution.checkpoint import (
        ResidentCheckpoint,
        _preflight_restart,
    )
    from particula.execution.gpu_session import _preflight_cpu_session
    from particula.execution.prepared_cohort import validate_cohort_plans
    from particula.execution.prepared_crossings import validate_crossings
    from particula.execution.prepared_ions import validate_ion_plans
    from particula.execution.prepared_processes import (
        _plan_process,
        _ProcessPlan,
    )

    if type(saved) is not SimulationCheckpoint:
        raise TypeError("checkpoint must be an exact SimulationCheckpoint")
    from particula.execution.checkpoint_extensions import (
        configurations,
        restore_host_fields,
        validate_envelope,
        validate_extension_state,
    )
    from particula.execution.process_extensions import (
        GPUProcessPlan,
        _RegisteredPlan,
    )

    if type(saved.resident) is not ResidentCheckpoint:
        raise TypeError("invalid resident checkpoint")
    validate_envelope(saved)
    if backend is not Backend.WARP:
        raise ValueError("prepared execution requires Backend.WARP")
    target = Device(
        backend, saved.resident.device.native if device is None else device
    )
    restart = _preflight_restart(saved.resident, target)
    dt = duration(saved.time_step, 1)
    if (
        type(saved.processes) is not tuple
        or not saved.processes
        or any(
            type(plan) not in (_ProcessPlan, GPUProcessPlan)
            for plan in saved.processes
        )
    ):
        raise ValueError("invalid prepared checkpoint process plans")
    host = _host_state(saved.resident, restart.primary)
    host = restore_host_fields(saved, host)
    _preflight_cpu_session(host.particles, host.gas, host.environment, target)
    from particula.execution.prepared_extensions import plan_extension

    registry = _get_restart_registry(saved, processes, process_registry)
    plans = tuple(
        plan_extension(registry.resolve(p), p, host)
        if registry is not None and registry.has_type(type(p))
        else _plan_process(p, host)
        for p in processes
    )
    plans = _restore_work_policy(plans, saved)
    from particula.execution.prepared_particle_fields import (
        validate_particle_fields,
    )
    from particula.execution.prepared_updates import (
        validate_extension_freshness,
    )

    validate_particle_fields(host, plans)
    validate_extension_freshness(plans)
    validate_crossings(plans, target)
    validate_cohort_plans(plans)
    validate_ion_plans(plans)
    if configurations(plans) != saved.processes or len(
        {p.family for p in plans}
    ) != len(plans):
        raise ValueError("runnable configuration/order differs from checkpoint")
    validate_extension_state(saved, plans)
    families = {p.family for p in plans if type(p) is not _RegisteredPlan}
    actual = {p.family for p in restart.resource_payloads}
    if (
        actual
        != families
        - {
            "wall_loss",
            "dilution",
            "ion_source",
            "ion_cleanup",
            "ion_condensation",
            "cohort",
            "crossings",
        }
        or saved.resident.communication is not None
    ):
        raise ValueError(
            "checkpoint resource families differ from process plan"
        )
    if set(saved.resident.rng_resource_processes) != families & {
        "coagulation",
        "wall_loss",
    }:
        raise ValueError("checkpoint random streams differ from process plan")
    _validate_auxiliary(saved, plans)
    return target, dt, plans, host


def _auxiliary_layout(dimensions, plans):
    """Return canonical array types and shapes for the planned observers."""
    latent = any(
        p.family == "condensation" and p.values["latent"] is not None
        for p in plans
    )
    expected = {}
    boxes = dimensions.n_boxes
    if latent:
        expected["latent_heat_energy"] = (
            "<f8",
            (boxes, dimensions.gas_species),
        )
    if any(p.family == "ion_source" for p in plans):
        expected["ion_source_rng"] = ("<u4", (boxes,))
        expected["ion_source_pairs"] = ("<i8", (boxes,))
    if any(p.family == "ion_cleanup" for p in plans):
        expected["ion_export_particles"] = ("<i8", (boxes,))
        expected["ion_cleanup_phase"] = ("<i8", (boxes,))
        expected["ion_export_mass"] = (
            "<f8",
            (boxes, dimensions.n_species),
        )
    if any(p.family == "crossings" for p in plans):
        expected["crossing_counts"] = ("<i8", (boxes, 2))
        expected["crossing_run_id"] = ("|u1", (16,))
    if any(p.family == "cohort" for p in plans):
        shape = (boxes, dimensions.n_particles)
        expected["cohort_pending"] = ("<i8", shape)
        expected["cohort_background"] = ("<i4", shape)
        expected["cohort_statistics"] = ("<i8", (boxes, 4))
    return expected


def _validate_auxiliary(saved, plans):
    """Validate auxiliary inventories and counts before setup or upload."""
    from particula.execution.checkpoint import _validate_payload
    from particula.execution.prepared_cohort import validate_cohort_checkpoint

    expected = _auxiliary_layout(saved.resident.dimensions, plans)
    if type(saved.auxiliary) is not tuple or len(saved.auxiliary) != len(
        expected
    ):
        raise ValueError(
            "checkpoint auxiliary inventory differs from process plan"
        )
    seen = set()
    for item in saved.auxiliary:
        _validate_payload(item)
        spec = expected.get(item.role)
        if (
            item.family != "prepared"
            or item.role in seen
            or spec is None
            or (item.dtype, item.shape) != spec
            or item.capacity is not None
        ):
            raise ValueError("invalid prepared checkpoint auxiliary payload")
        seen.add(item.role)
        values = np.frombuffer(item.data, dtype=item.dtype)
        if not np.all(np.isfinite(values)):
            raise ValueError("checkpoint auxiliary values must be finite")
        if item.role == "crossing_counts" and np.any(values < 0):
            raise ValueError("checkpoint crossing counts must be nonnegative")
        if item.role in (
            "ion_source_pairs",
            "ion_export_particles",
            "ion_export_mass",
        ) and np.any(values < 0):
            raise ValueError("checkpoint ion inventories must be nonnegative")
    from particula.execution.prepared_ions import validate_cleanup_phase

    validate_cleanup_phase(saved, plans)
    validate_cohort_checkpoint(saved)


def _restore_after_binding(owner, saved):
    """Undo setup-only refresh/reset writes using canonical bytes once more.

    Recompilation reconstructs private scratch and constant bindings. Some
    direct adapters initialize shared registry buffers and thermodynamics at
    setup, so restore their exact checkpoint contents after compilation. Keep
    staging alive until the dedicated stream finishes every copy.
    """
    wp, session = owner._wp, owner._session
    targets = {
        (family, role): array
        for family, role, array, _ in owner._registry._enumerate_resources()
    }
    for item in saved.resident.payloads:
        if item.family in ("particles", "gas", "environment"):
            targets[item.family, item.role] = getattr(
                getattr(session, item.family), item.role
            )
    targets.update(
        {("prepared", name): array for name, array in owner._auxiliary.items()}
    )
    from particula.execution.checkpoint_extensions import restore_targets

    targets.update(restore_targets(owner))
    staging = []
    payloads = (
        *saved.resident.payloads,
        *saved.auxiliary,
        *saved.field_payloads,
        *saved.extension_state,
    )
    if saved.clock is not None:
        payloads += (saved.clock,)
    staging_device = (
        "cpu" if owner._rollback is not None else owner.device.native
    )
    for item in payloads:
        target = targets[item.family, item.role]
        values = np.frombuffer(item.data, dtype=item.dtype).reshape(item.shape)
        source = wp.array(values, dtype=target.dtype, device=staging_device)
        staging.append(source)
        wp.copy(target, source)
    # Existing restart restores RNG words. Compilation acquires the exact
    # published arrays without initializing or resetting them.
    owner._wait()


def _restore_statistical_layout(saved, processes, host, process_registry):
    """Verify the saved shape binding and requested solver material order."""
    if saved.statistical_template is None:
        return None
    from particula.dynamics import MassCondensation
    from particula.dynamics.chemistry.process import GasChemistry
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.dynamics.condensation.statistical_condensation import (
        StatisticalCondensationLayout,
    )

    if (
        len(processes) != 1
        or type(processes[0])
        not in (MassCondensation, StatisticalChemistry, GasChemistry)
        or process_registry is not None
    ):
        raise ValueError(
            "statistical checkpoint requires native condensation or chemistry"
        )
    process = processes[0]
    statistical_layout = StatisticalCondensationLayout.from_bytes(
        saved.statistical_template,
        host.particles,
        require_initial=type(process) is GasChemistry,
    )
    if type(process) in (GasChemistry, StatisticalChemistry):
        if type(process) is StatisticalChemistry:
            process.bound.validate_materials(statistical_layout.template)
        expected = (
            "rank" if type(process) is StatisticalChemistry else "subgroup"
        )
        if (
            statistical_layout.quadrature != expected
            or statistical_layout.water_index
            != statistical_layout.template.n_species
            or statistical_layout.flank_intervals != 1
        ):
            raise ValueError(
                "statistical chemistry checkpoint quadrature differs"
            )
        return statistical_layout
    water_index = processes[0].statistical_water_index
    if water_index is None:
        water_index = statistical_layout.template.n_species
    if (
        statistical_layout.quadrature != "flank"
        or water_index != statistical_layout.water_index
        or processes[0].statistical_flank_intervals
        != statistical_layout.flank_intervals
    ):
        raise ValueError(
            "statistical checkpoint material order or quadrature differs"
        )
    return statistical_layout


def _resume_statistical_owner(
    processes, saved, backend, device, registry, subcycling
):
    """Dispatch the exact saved cohort format to its matching carrier."""
    if isinstance(saved, StatisticalSourceLossCheckpoint):
        from particula.execution.prepared_statistical_source_loss import (
            resume_source_loss,
        )

        return resume_source_loss(
            processes, saved, backend, device, registry, subcycling
        )
    from particula.execution.prepared_statistical_coagulation import (
        resume_statistical_coagulation,
    )

    return resume_statistical_coagulation(
        processes, saved, backend, device, registry, subcycling
    )


def resume_simulation(
    processes: tuple[Any, ...],
    saved: SimulationCheckpoint
    | StatisticalCoagulationCheckpoint
    | StatisticalSourceLossCheckpoint,
    *,
    backend: Backend = Backend.WARP,
    device: str | None = None,
    process_registry=None,
    retry_subcycling=None,
):
    """Restore owned arrays and counters on the exact checkpoint device."""
    from particula.execution._warp_runtime import require_warp

    require_warp()
    from particula.execution.checkpoint import restart_resident_session
    from particula.execution.prepared import PreparedSimulation

    if isinstance(
        saved,
        (StatisticalSourceLossCheckpoint, StatisticalCoagulationCheckpoint),
    ):
        return _resume_statistical_owner(
            processes,
            saved,
            backend,
            device,
            process_registry,
            retry_subcycling,
        )
    target, dt, plans, host = _preflight(
        processes, saved, backend, device, process_registry
    )
    if retry_subcycling is not None:
        from dataclasses import replace

        from particula.gpu.kernels.coagulation import (
            CoagulationSubcyclingConfig,
        )

        if not isinstance(retry_subcycling, CoagulationSubcyclingConfig):
            raise TypeError("expected CoagulationSubcyclingConfig")
        index = next(
            (i for i, p in enumerate(plans) if p.family == "coagulation"), None
        )
        if index is None or "subcycling" not in plans[index].values:
            raise ValueError("retry requires an adaptive checkpoint")
        values = plans[index].values
        _, minimum, passes, ceiling = values["subcycling"]
        if (
            retry_subcycling.min_substep > minimum
            or retry_subcycling.max_subcycles < passes
            or retry_subcycling.max_device_bytes < ceiling
        ):
            raise ValueError("retry may only relax the subcycling limits")
        values["subcycling"] = (
            1,
            retry_subcycling.min_substep,
            retry_subcycling.max_subcycles,
            retry_subcycling.max_device_bytes,
        )
        plans = tuple(
            replace(p, parameters=tuple(values.items())) if i == index else p
            for i, p in enumerate(plans)
        )
    if any(
        "subcycling" in p.values for p in plans if p.family == "coagulation"
    ):
        from particula.execution.prepared_subcycling import reserve_prepared

        reserve_prepared(host, plans)
    statistical_layout = _restore_statistical_layout(
        saved, processes, host, process_registry
    )
    owner = PreparedSimulation._empty(target, dt)
    if retry_subcycling is not None:
        owner._policy_change = {
            "previous": (minimum, passes, ceiling),
            "current": values["subcycling"][1:],
        }
    owner._statistical_layout = statistical_layout
    owner._initial_time = saved.initial_time
    try:
        with owner._scope():
            owner._session, owner._registry, owner._guard = (
                restart_resident_session(saved.resident, owner.device)
            )
            owner._device_failure = owner._wp.zeros(
                1, dtype=owner._wp.int32, device=owner.device.native
            )
            from particula.execution.field_buffers import FieldBuffers
            from particula.extension_fields import field_dimensions

            owner._extension_fields = FieldBuffers.upload(
                host.fields,
                field_dimensions(host.particles, host.gas),
                owner.device.native,
            )
            owner._bind(plans)
            from particula.execution.checkpoint_extensions import (
                restore_host_rng,
            )

            owner._host_context = restore_host_rng(saved, plans)
            _restore_after_binding(owner, saved)
    except BaseException:
        if owner._guard is not None:
            owner.close()
        else:
            owner._wait()
        raise
    return owner
