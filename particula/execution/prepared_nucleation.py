"""Translation of the existing unit-count, neutral GPU nucleation model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from particula.execution.preparation_context import BuiltinPreparationContext
from particula.execution.prepared_processes import _ProcessPlan

_BOUND_NAMES = (
    "radius_cubed_relative_error",
    "mean_radius_relative_error",
    "surface_relative_error",
    "diversity_absolute_error",
)


def plan_nucleation(process, aerosol) -> _ProcessPlan:
    """Freeze full-gas provenance, source physics and exhaustion controls."""
    from particula._cpu_batch import box_view

    commit = process.commit_config
    if aerosol.particles.distribution_type != "particle_resolved":
        raise ValueError("prepared nucleation requires particle_resolved")
    if commit.maximum_slot_weight != 1 or commit.source_charge != 0:
        raise ValueError(
            "GPU nucleation requires maximum_slot_weight=1 and source_charge=0"
        )
    for box in range(aerosol.particles.n_boxes):
        process._state(box_view(aerosol, box))
    return source_plan(process, aerosol.gas.name, aerosol.particles.n_boxes)


def source_plan(process, gas_names, n_boxes):
    """Freeze the source physics, box controls and full-gas order."""
    from particula.dynamics.nucleation.nucleation_strategies import (
        ActivationNucleationStrategy,
        KineticNucleationStrategy,
    )
    from particula.gpu.kernels.nucleation import NucleationConfig

    source, commit = process.source_config, process.commit_config
    strategy = source.strategy
    if type(strategy) not in (
        ActivationNucleationStrategy,
        KineticNucleationStrategy,
    ):
        raise ValueError("prepared nucleation supports activation/kinetic only")
    if (
        source.species_map is None
        or tuple(gas_names) != source.species_map.gas_names
    ):
        raise ValueError("source gas species order disagrees with prepared gas")
    domain = strategy.validity_domain
    config = dict(
        rate_law="activation"
        if type(strategy) is ActivationNucleationStrategy
        else "kinetic",
        coefficient=float(strategy.coefficient),
        survival_factor=float(strategy.survival_factor),
        precursor_index=int(source.precursor_index),
        molecule_counts=tuple(strategy.injection_composition.molecule_counts),
        formation_diameter=float(
            strategy.formation_metadata.formation_diameter
        ),
        precursor_number_concentration_lower=domain.precursor_number_concentration.lower,
        precursor_number_concentration_upper=domain.precursor_number_concentration.upper,
        temperature_lower=domain.temperature.lower,
        temperature_upper=domain.temperature.upper,
        saturation_lower=domain.saturation.lower if domain.saturation else None,
        saturation_upper=domain.saturation.upper if domain.saturation else None,
    )
    NucleationConfig(**config)
    controls = {}
    for name in ("requested_scale", "minimum_scale", "minimum_volume"):
        values = np.asarray(getattr(commit, name))
        if values.shape != (n_boxes,):
            raise ValueError(f"{name} must contain one value per box")
        controls[name] = tuple(float(x) for x in values)
    requested = np.asarray(controls["requested_scale"])
    minimum = np.asarray(controls["minimum_scale"])
    volume = np.asarray(controls["minimum_volume"])
    if not (
        np.all(np.isfinite(requested))
        and np.all(np.isfinite(minimum))
        and np.all(np.isfinite(volume))
        and np.all(minimum > 0)
        and np.all(requested >= minimum)
        and np.all(requested <= 1)
        and np.all(volume > 0)
    ):
        raise ValueError(
            "nucleation scaling controls are outside physical bounds"
        )
    return _ProcessPlan(
        "nucleation",
        tuple(
            dict(
                config=tuple(config.items()),
                **(
                    {"prescribed_saturation": process.prescribed_saturation}
                    if domain.saturation is not None
                    else {}
                ),
                gas_names=tuple(gas_names),
                pairs=tuple(source.species_map.gas_to_particle),
                resampling=commit.exhaustion_controls.resampling,
                representative_volume_scaling=commit.exhaustion_controls.representative_volume_scaling,
                bounds=tuple(getattr(commit, name) for name in _BOUND_NAMES),
                **controls,
            ).items()
        ),
    )


def compile_nucleation(plan: _ProcessPlan, context: BuiltinPreparationContext):
    """Retain all source/exhaustion buffers and explicit status observation."""
    from particula.dynamics.nucleation.species_mapping import (
        NucleationSpeciesMap,
    )
    from particula.execution.prepared_nucleation_kernels import (
        _releasable_slots,
    )
    from particula.gpu.kernels.nucleation import (
        NucleationConfig,
        NucleationExhaustionControls,
        _enqueue_prepared_nucleation_call,
        _prepare_nucleation_step_gpu,
        _raise_nucleation_status,
    )
    from particula.gpu.nucleation_species_mapping import (
        prepare_nucleation_species_map,
    )

    wp, session = context.wp, context.session
    values = plan.values
    resources = context.registry.acquire_nucleation()
    for name in ("requested_scale", "minimum_scale", "minimum_volume"):
        getattr(resources.exhaustion, name).assign(np.asarray(values[name]))
    binding = prepare_nucleation_species_map(
        context.particles,
        context.gas,
        gas_names=session.metadata.gas_names,
        species_map=NucleationSpeciesMap(values["gas_names"], values["pairs"]),
    )
    prepared = _prepare_nucleation_step_gpu(
        context.particles,
        context.gas,
        NucleationConfig(**dict(values["config"])),
        context.time_step,
        scratch=resources.scratch,
        finalized_demand=resources.finalized_demand,
        diagnostics=resources.diagnostics,
        exhaustion_buffers=resources.exhaustion,
        exhaustion_controls=NucleationExhaustionControls(
            values["resampling"], values["representative_volume_scaling"]
        ),
        environment=context.environment,
        species_binding=binding,
    )
    if prepared.resampling is not None:
        # The CPU record already validates exact nonnegative finite bounds.
        # Retain the same prepared buffers and replace only immutable controls.
        prepared = replace(
            prepared,
            resampling=replace(prepared.resampling, bounds=values["bounds"]),
        )
    from particula.execution.prepared_guards import latch_nucleation_failure

    prepared = replace(prepared, upstream_failure=context.failure)
    from particula.execution.prepared_particle_fields import attach_transport

    prepared = attach_transport(prepared, context)
    context.bindings[plan.family] = prepared
    saved_status = wp.zeros(25, dtype=wp.int32, device=context.device.native)

    def observe():
        _raise_nucleation_status(saved_status.numpy())

    context.observers.append(observe)
    counts = context.particles.population
    budget = resources.exhaustion.resampling_releasable_counts

    def enqueue():
        wp.launch(
            _releasable_slots,
            dim=counts.shape[0],
            inputs=[counts, budget],
            device=context.device.native,
        )
        _enqueue_prepared_nucleation_call(prepared)
        wp.launch(
            latch_nucleation_failure,
            dim=1,
            inputs=[
                prepared.pipeline_invalid,
                prepared.p1_status,
                prepared.p2_status,
                prepared.p3_status,
                prepared.molecule_status,
                prepared.p4_status,
                prepared.resampling.invalid if prepared.resampling else None,
                prepared.resampling.planning_failed
                if prepared.resampling
                else None,
                prepared.scaling.status if prepared.scaling else None,
                prepared.p4_final_status,
                prepared.p5_status,
                saved_status,
                context.failure,
            ],
            device=prepared.device,
        )

    return enqueue
