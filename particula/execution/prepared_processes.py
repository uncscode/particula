"""Translate supported native runnables into immutable resident process plans.

Host validation finishes before any state upload. Compilers then allocate only
the selected process resources and retain the existing direct-kernel enqueue
delegates. User-defined strategies never receive an inferred GPU equivalent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from particula.aerosol import Aerosol
from particula.execution.extension_registry import (
    PreparedOperation,
    ProcessCapabilities,
    ProcessRegistry,
)
from particula.execution.preparation_context import BuiltinPreparationContext


@dataclass(frozen=True)
class _ProcessPlan:
    """Own normalized scalar/tuple configuration independent of CPU objects."""

    family: str
    parameters: tuple[tuple[str, Any], ...] = ()

    @property
    def values(self) -> dict[str, Any]:
        """Make setup-only keyword arguments from the immutable plan."""
        return dict(self.parameters)


def default_coagulation_work(plans, particles, device):
    """Choose a pair-search cap for fresh fixed-step Brownian preparation."""
    from particula.gpu.kernels._coagulation_budget import CoagulationWorkConfig

    # Plain Brownian is the canonical coagulation plan with no parameters.
    if (
        particles.n_boxes <= 4
        and particles.n_particles >= 2048
        and _ProcessPlan("coagulation") in plans
    ):
        import warp as wp

        if wp.get_device(device).is_cuda:
            return CoagulationWorkConfig(max_pair_lanes=16_384)
    return CoagulationWorkConfig()


def configure_coagulation_work(plans, config=None, subcycling=None):
    """Freeze resource policy and sampler version in built-in process plans."""
    from dataclasses import replace

    from particula.gpu.kernels._coagulation_budget import (
        DEFAULT_MAX_PAIR_LANES,
        CoagulationWorkConfig,
    )

    config = CoagulationWorkConfig() if config is None else config
    if not isinstance(config, CoagulationWorkConfig):
        raise ValueError(
            "coagulation_work_config must be a CoagulationWorkConfig"
        )
    if subcycling is not None:
        from particula.gpu.kernels.coagulation import (
            CoagulationSubcyclingConfig,
        )

        if not isinstance(subcycling, CoagulationSubcyclingConfig):
            raise TypeError("expected CoagulationSubcyclingConfig")
        if not any(p.family == "coagulation" for p in plans):
            raise ValueError("adaptive policy requires coagulation")
        if any(type(p) is not _ProcessPlan for p in plans):
            raise ValueError("atomic subcycling requires built-in processes")
    result = []
    for plan in plans:
        if type(plan) is _ProcessPlan and plan.family == "coagulation":
            values = plan.values
            values.update(
                coagulation_sampler_version=1,
                max_trials_per_box=int(config.max_trials_per_box),
                max_collision_buffer_bytes=int(
                    config.max_collision_buffer_bytes
                ),
            )
            # Preserve the canonical plan of existing default-cap checkpoints.
            if config.max_pair_lanes != DEFAULT_MAX_PAIR_LANES:
                values["max_pair_lanes"] = int(config.max_pair_lanes)
            if subcycling:
                values["subcycling"] = (
                    1,
                    subcycling.min_substep,
                    subcycling.max_subcycles,
                    subcycling.max_device_bytes,
                )
            plan = replace(plan, parameters=tuple(values.items()))
        result.append(plan)
    return tuple(result)


def _plan_process(process: Any, aerosol: Aerosol) -> _ProcessPlan:
    """Reject unknown runnable/strategy semantics before any GPU allocation."""
    from particula.cpu_transfer import CPUTransfer, _CPUTransferAdapter

    if type(process) is CPUTransfer:
        from particula.execution.prepared_extensions import plan_extension

        return plan_extension(_CPUTransferAdapter(), process, aerosol)
    registry = _builtin_registry()
    if not registry.has_type(type(process)):
        raise ValueError(
            f"{type(process).__name__} has no prepared GPU translation"
        )
    return registry.resolve(process).plan(process, aerosol)


@dataclass(frozen=True)
class _BuiltinAdapter:
    """Pair admitted native planning with resource-only preparation."""

    planner: Callable[[Any, Aerosol], _ProcessPlan]
    compiler: Callable[
        [_ProcessPlan, BuiltinPreparationContext], Callable[[], object]
    ]

    def plan(self, process: Any, aerosol: Aerosol) -> _ProcessPlan:
        """Keep exact native validation ahead of all GPU allocation."""
        process._validate_batch(aerosol)
        return self.planner(process, aerosol)

    def prepare(
        self, plan: _ProcessPlan, context: BuiltinPreparationContext
    ) -> PreparedOperation:
        """Retain the launch handler and fixed native resources explicitly."""
        handler = self.compiler(plan, context)
        return PreparedOperation(
            name=plan.family,
            handler=handler,
            resources=(
                tuple(context.bindings.values()),
                tuple(context.auxiliary.values()),
            ),
            capabilities=ProcessCapabilities(
                resident=True, capture=True, checkpoint=True
            ),
        )


def _builtin_adapters_by_family() -> dict[str, _BuiltinAdapter]:
    """Resolve normalized families without changing scientific admission."""
    from particula.execution.prepared_cohort import compile_cohort, plan_cohort
    from particula.execution.prepared_condensation import (
        compile_condensation,
        plan_condensation,
    )
    from particula.execution.prepared_crossings import (
        compile_crossings,
        plan_crossings,
    )
    from particula.execution.prepared_ions import (
        compile_ion_cleanup,
        compile_ion_exclusion,
        compile_ion_source,
        plan_ion_cleanup,
        plan_ion_exclusion,
        plan_ion_source,
    )
    from particula.execution.prepared_nucleation import (
        compile_nucleation,
        plan_nucleation,
    )

    return {
        "dilution": _BuiltinAdapter(_plan_dilution, _compile_dilution),
        "coagulation": _BuiltinAdapter(_plan_coagulation, _compile_coagulation),
        "wall_loss": _BuiltinAdapter(_plan_wall_loss, _compile_wall_loss),
        "condensation": _BuiltinAdapter(
            plan_condensation, compile_condensation
        ),
        "nucleation": _BuiltinAdapter(plan_nucleation, compile_nucleation),
        "crossings": _BuiltinAdapter(plan_crossings, compile_crossings),
        "cohort": _BuiltinAdapter(plan_cohort, compile_cohort),
        "ion_source": _BuiltinAdapter(plan_ion_source, compile_ion_source),
        "ion_cleanup": _BuiltinAdapter(plan_ion_cleanup, compile_ion_cleanup),
        "ion_condensation": _BuiltinAdapter(
            plan_ion_exclusion, compile_ion_exclusion
        ),
    }


def _builtin_registry() -> ProcessRegistry[_BuiltinAdapter]:
    """Build exact-type native adapters using the common registry contract."""
    from particula.dynamics.ions.cleanup import IonNeutralCleanup
    from particula.dynamics.ions.coagulation import AtmosphericCoagulation
    from particula.dynamics.ions.condensation import IonCondensationExclusion
    from particula.dynamics.ions.source import IonPairSource
    from particula.dynamics.particle_process import (
        Coagulation,
        Dilution,
        MassCondensation,
        Nucleation,
        WallLoss,
    )
    from particula.execution.cohort import SeedCohort
    from particula.execution.crossings import DiameterCrossings
    from particula.execution.prepared_atmospheric import plan_atmospheric
    from particula.execution.prepared_cohort import plan_cohort
    from particula.execution.prepared_condensation import plan_condensation
    from particula.execution.prepared_crossings import plan_crossings
    from particula.execution.prepared_ions import (
        plan_ion_cleanup,
        plan_ion_exclusion,
        plan_ion_source,
    )
    from particula.execution.prepared_nucleation import plan_nucleation

    planners: dict[type, Callable[[Any, Aerosol], _ProcessPlan]] = {
        AtmosphericCoagulation: plan_atmospheric,
        IonCondensationExclusion: plan_ion_exclusion,
        DiameterCrossings: plan_crossings,
        SeedCohort: plan_cohort,
        IonNeutralCleanup: plan_ion_cleanup,
        IonPairSource: plan_ion_source,
        Dilution: _plan_dilution,
        Coagulation: _plan_coagulation,
        WallLoss: _plan_wall_loss,
        MassCondensation: plan_condensation,
        Nucleation: plan_nucleation,
    }
    compilers = _builtin_adapters_by_family()
    families = {
        AtmosphericCoagulation: "coagulation",
        IonCondensationExclusion: "ion_condensation",
        DiameterCrossings: "crossings",
        SeedCohort: "cohort",
        IonNeutralCleanup: "ion_cleanup",
        IonPairSource: "ion_source",
        Dilution: "dilution",
        Coagulation: "coagulation",
        WallLoss: "wall_loss",
        MassCondensation: "condensation",
        Nucleation: "nucleation",
    }
    registry: ProcessRegistry[_BuiltinAdapter] = ProcessRegistry()
    for process_type, planner in planners.items():
        registry.register(
            process_type,
            _BuiltinAdapter(
                planner, compilers[families[process_type]].compiler
            ),
        )
    return registry.snapshot()


def _plan_dilution(process: Any, _aerosol: Aerosol) -> _ProcessPlan:
    """Freeze the exact exponential dilution coefficient in inverse seconds."""
    from particula.dynamics.dilution import (
        DilutionStrategy,
        _validate_nonnegative_scalar,
    )

    strategy = process.dilution_strategy
    if type(strategy) is not DilutionStrategy:
        raise ValueError("prepared dilution requires exact DilutionStrategy")
    coefficient = _validate_nonnegative_scalar(
        strategy.coefficient, "coefficient"
    )
    return _ProcessPlan("dilution", (("coefficient", float(coefficient)),))


def _plan_coagulation(process: Any, aerosol: Aerosol) -> _ProcessPlan:
    """Require the ordinary GPU sampler's equal positive resolved weights."""
    process._validate_statistical_batch_size()
    if aerosol.particles.distribution_type != "particle_resolved":
        raise ValueError("prepared coagulation requires particle_resolved")
    for row in aerosol.particles.population:
        active = row[row > 0]
        if active.size and not np.all(active == active[0]):
            raise ValueError(
                "Brownian GPU coagulation requires equal active counts"
            )
    return _plan_coagulation_mechanisms(
        process.coagulation_strategy,
        algorithm_mode=getattr(process, "algorithm_mode", "optimized"),
    )


def _plan_coagulation_mechanisms(  # noqa: C901
    strategy: Any, *, algorithm_mode: str = "optimized"
) -> _ProcessPlan:
    """Freeze native GPU collision laws independently of the sampling method."""
    from particula.dynamics import (
        BrownianCoagulationStrategy,
        ChargedCoagulationStrategy,
        CombineCoagulationStrategy,
        SedimentationCoagulationStrategy,
        TurbulentShearCoagulationStrategy,
        VanDerWaalsCoagulationStrategy,
    )
    from particula.dynamics.coagulation import charged_kernel_strategy as models

    supported = {
        models.HardSphereKernelStrategy: "hard_sphere",
        models.CoulombDyachkov2007KernelStrategy: "dyachkov2007",
        models.CoulombGatti2008KernelStrategy: "gatti2008",
        models.CoulombGopalakrishnan2012KernelStrategy: "gopalakrishnan2012",
        models.CoulumbChahl2019KernelStrategy: "chahl2019",
    }
    components = (
        tuple(strategy.strategies)
        if type(strategy) is CombineCoagulationStrategy
        else (strategy,)
    )
    if len({type(child) for child in components}) != len(components):
        raise ValueError("prepared coagulation requires unique mechanisms")
    values: dict[str, Any] = {}
    mechanisms = []
    for child in components:
        if type(child) is BrownianCoagulationStrategy:
            if child.mobility_diameter is not None:
                raise ValueError(
                    "prepared Brownian does not support mobility_diameter"
                )
            mechanisms.append("brownian")
        elif type(child) is VanDerWaalsCoagulationStrategy:
            from particula.dynamics.coagulation.van_der_waals_kernel import (
                TABLE_VERSION,
                validate_material,
            )

            validate_material(
                child.hamaker_constant, child.relative_permittivity
            )
            values.update(
                hamaker_constant=child.hamaker_constant,
                relative_permittivity=child.relative_permittivity,
                capture_table_version=TABLE_VERSION,
            )
            mechanisms.append("van_der_waals")
        elif type(child) is ChargedCoagulationStrategy:
            model = supported.get(type(child.kernel_strategy))
            if model is None:
                raise ValueError(
                    "charged kernel has no prepared GPU translation"
                )
            values["charged_model"] = model
            mechanisms.append("charged_hard_sphere")
        elif type(child) is SedimentationCoagulationStrategy:
            if (
                not isinstance(child.settling_model, str)
                or child.settling_model != "stokes"
            ):
                raise ValueError(
                    "prepared sedimentation requires settling_model='stokes'"
                )
            _require_spherical_settling(child)
            if child.collision_efficiency is not None:
                raise ValueError(
                    "prepared sedimentation rejects collision_efficiency"
                )
            mechanisms.append("sedimentation_sp2016")
            values["mean_sedimentation_density"] = True
        elif type(child) is TurbulentShearCoagulationStrategy:
            mechanisms.append("turbulent_shear_st1956")
            values["turbulent_dissipation"] = float(child.turbulent_dissipation)
            values["fluid_density"] = float(child.fluid_density)
        else:
            raise ValueError(
                "coagulation strategy has no prepared GPU translation"
            )
    for child in (strategy, *components):
        if (
            child.particle_resolved_radius is not None
            or child.particle_resolved_bins_number is not None
            or child.particle_resolved_bins_per_decade != 10
        ):
            raise ValueError(
                "CPU kernel interpolation controls have no GPU equivalent"
            )
    if not isinstance(algorithm_mode, str) or algorithm_mode not in (
        "optimized",
        "reference",
    ):
        raise ValueError("algorithm_mode must be 'optimized' or 'reference'")
    # Preserve the existing Brownian/charged checkpoint signatures.
    if mechanisms not in (["brownian"], ["charged_hard_sphere"]):
        values["mechanisms"] = tuple(sorted(mechanisms))
    if algorithm_mode != "optimized":
        values["algorithm_mode"] = algorithm_mode
    return _ProcessPlan("coagulation", tuple(values.items()))


def _plan_wall_loss(process: Any, aerosol: Aerosol) -> _ProcessPlan:
    """Freeze neutral/charged chamber geometry and explicit electric fields."""
    if aerosol.particles.distribution_type != "particle_resolved":
        raise ValueError("prepared wall loss requires particle_resolved")
    return _wall_loss_plan(process.wall_loss_strategy)


def _coupled_wall_plan(strategy, geometry):
    """Preserve the physical chamber, axis and signed field for restart."""
    values = dict(
        geometry=geometry,
        mode="coupled",
        field_axis=strategy.field_axis,
        wall_electric_field=float(strategy.wall_electric_field),
        wall_eddy_diffusivity=float(strategy.wall_eddy_diffusivity),
    )
    if geometry == "rectangular":
        values["chamber_dimensions"] = tuple(
            map(float, strategy.chamber_dimensions)
        )
    else:
        values["chamber_radius"] = float(strategy.chamber_radius)
        if geometry == "cylindrical":
            values["chamber_height"] = float(strategy.chamber_height)
    return _ProcessPlan("wall_loss", tuple(values.items()))


def _require_spherical_settling(strategy):
    """Warp requires volume-equivalent spheres for drag and diffusion."""
    if getattr(strategy, "mobility_diameter", None) is not None:
        raise ValueError("prepared settling does not support mobility_diameter")
    factor = getattr(strategy, "shape_factor", 1.0)
    if np.ndim(factor) or factor != 1:
        raise ValueError("prepared settling requires scalar shape_factor=1")


def _wall_loss_plan(strategy, *, statistical=False):
    """Freeze physical geometry and charge inputs for a native wall strategy.

    Coupled films preserve the signed scalar and axis on both paths.
    Only the original charged rectangular kernel requires a vector.
    """
    from particula.dynamics.wall_loss.wall_loss_strategies import (
        ChargedWallLossStrategy,
        CoupledCylindricalWallLossStrategy,
        CoupledRectangularWallLossStrategy,
        CoupledSphericalWallLossStrategy,
        CylindricalWallLossStrategy,
        RectangularWallLossStrategy,
        SphericalWallLossStrategy,
    )

    _require_spherical_settling(strategy)
    coupled = {
        CoupledSphericalWallLossStrategy: "spherical",
        CoupledRectangularWallLossStrategy: "rectangular",
        CoupledCylindricalWallLossStrategy: "cylindrical",
    }
    if type(strategy) in coupled:
        strategy._validate_configuration()
        geometry = coupled[type(strategy)]
        return _coupled_wall_plan(strategy, geometry)

    if type(strategy) not in (
        SphericalWallLossStrategy,
        RectangularWallLossStrategy,
        ChargedWallLossStrategy,
        CylindricalWallLossStrategy,
    ):
        raise ValueError("wall-loss strategy has no prepared GPU translation")
    strategy._validate_configuration()
    if type(strategy) is CylindricalWallLossStrategy:
        return _ProcessPlan(
            "wall_loss",
            (
                ("geometry", "cylindrical"),
                (
                    "wall_eddy_diffusivity",
                    float(strategy.wall_eddy_diffusivity),
                ),
                ("chamber_radius", float(strategy.chamber_radius)),
                ("chamber_height", float(strategy.chamber_height)),
                ("mode", "neutral"),
            ),
        )
    charged = type(strategy) is ChargedWallLossStrategy
    geometry = (
        strategy.chamber_geometry
        if charged
        else "spherical"
        if type(strategy) is SphericalWallLossStrategy
        else "rectangular"
    )
    field: Any = strategy.wall_electric_field if charged else 0.0
    if statistical and charged:
        # A scalar is signed, whereas a field vector contributes its norm.
        # Preserve that distinction in the prepared checkpoint fingerprint.
        field = (
            float(field) if np.ndim(field) == 0 else tuple(map(float, field))
        )
    elif geometry == "spherical":
        if np.ndim(field):
            raise ValueError("spherical GPU wall loss requires a scalar field")
        field = float(field)
    elif charged:
        if np.ndim(field) == 0:
            # CPU scalar fields have a signed magnitude; a vector norm cannot
            # represent a negative scalar without changing the drift model.
            if field < 0 and not statistical:
                raise ValueError(
                    "rectangular GPU wall loss requires a vector field"
                )
            field = (float(field), 0.0, 0.0)
        else:
            field = tuple(float(value) for value in field)
    return _ProcessPlan(
        "wall_loss",
        tuple(
            dict(
                geometry=geometry,
                wall_eddy_diffusivity=float(strategy.wall_eddy_diffusivity),
                chamber_radius=float(strategy.chamber_radius)
                if geometry == "spherical"
                else None,
                chamber_dimensions=tuple(
                    float(x) for x in strategy.chamber_dimensions
                )
                if geometry == "rectangular"
                else None,
                mode="charged" if charged else "neutral",
                wall_potential=float(strategy.wall_potential)
                if charged
                else 0.0,
                wall_electric_field=field,
            ).items()
        ),
    )


def _compile_process(plan: _ProcessPlan, context: BuiltinPreparationContext):
    """Prepare a built-in through its explicit adapter contract."""
    adapter = _builtin_adapters_by_family().get(plan.family)
    if adapter is None:
        raise ValueError(f"unsupported prepared process family: {plan.family}")
    return adapter.prepare(plan, context)


def _compile_dilution(plan: _ProcessPlan, context: BuiltinPreparationContext):
    """Bind the native exponential dilution operation."""
    session, registry = context.session, context.registry
    from particula.execution.process_adapters import (
        ResidentDilutionAdapter,
        ResidentDilutionRequest,
    )

    binding = ResidentDilutionAdapter().prepare(
        ResidentDilutionRequest(
            session,
            registry,
            plan.values["coefficient"],
            context.time_step,
        )
    )
    binding = replace(
        binding,
        prepared=replace(binding.prepared, failure=context.failure),
    )
    context.bindings[plan.family] = binding
    return binding.execute


def _compile_wall_loss(plan: _ProcessPlan, context: BuiltinPreparationContext):
    """Bind the admitted neutral or charged wall-loss operation."""
    session, registry = context.session, context.registry
    from particula.execution.process_adapters import (
        ResidentWallLossAdapter,
        ResidentWallLossRequest,
    )
    from particula.gpu.kernels.wall_loss import NeutralWallLossConfig

    values = plan.values
    if values["geometry"] == "rectangular" and values["mode"] == "charged":
        values["wall_electric_field"] = context.wp.array(
            values["wall_electric_field"],
            dtype=context.wp.float64,
            device=context.device.native,
        )
    binding = ResidentWallLossAdapter().prepare(
        ResidentWallLossRequest(
            session,
            registry,
            registry.acquire_wall_loss(),
            NeutralWallLossConfig(**values),
            context.time_step,
        )
    )
    from particula.gpu.kernels import wall_loss as kernels

    prepared = binding.prepared
    if prepared.launch_kernel is not None:
        prepared = replace(
            prepared,
            launch_kernel=getattr(
                kernels, prepared.launch_kernel.key + "_guarded"
            ),
            launch_inputs=(*prepared.launch_inputs, context.failure),
        )
    binding = replace(binding, prepared=prepared)
    context.bindings[plan.family] = binding
    return binding.execute


def _get_coagulation_mechanism(plan):
    """Build the native device mechanism from a validated, immutable plan."""
    from particula.gpu.kernels.coagulation import CoagulationMechanismConfig

    model = plan.values.get("charged_model")
    mechanisms = plan.values.get("mechanisms")
    if model is not None and mechanisms is None:
        mechanisms = ("charged_hard_sphere",)
    return CoagulationMechanismConfig(
        mechanisms=mechanisms,
        charged_model=model or "hard_sphere",
        hamaker_constant=plan.values.get("hamaker_constant"),
        relative_permittivity=plan.values.get("relative_permittivity"),
        algorithm_mode=plan.values.get("algorithm_mode", "optimized"),
    )


def _compile_coagulation(plan, context: BuiltinPreparationContext):
    """Retain the common collision sampler with optional ion rate work."""
    session, registry = context.session, context.registry
    from particula.gpu.kernels.coagulation import (
        _enqueue_prepared_coagulation_call,
        _prepare_coagulation_step_gpu,
    )

    mechanism = _get_coagulation_mechanism(plan)
    from particula.gpu.kernels._coagulation_budget import (
        DEFAULT_MAX_PAIR_LANES,
        CoagulationWorkConfig,
    )

    work_config = CoagulationWorkConfig(
        max_pair_lanes=plan.values.get(
            "max_pair_lanes", DEFAULT_MAX_PAIR_LANES
        ),
        max_trials_per_box=plan.values["max_trials_per_box"],
        max_collision_buffer_bytes=plan.values["max_collision_buffer_bytes"],
    )
    from particula.gpu.kernels.coagulation import _resolve_collision_capacity

    requested_capacity = max(1, session.dimensions.n_particles // 2)
    policy = plan.values.get("subcycling")
    if policy:
        from particula.gpu.kernels._coagulation_subcycling import (
            adaptive_capacity,
        )

        requested_capacity = adaptive_capacity(
            session.dimensions.n_boxes,
            session.dimensions.n_particles,
            work_config.max_collision_buffer_bytes,
        )
    capacity = _resolve_collision_capacity(
        requested_capacity,
        session.dimensions.n_boxes,
        session.dimensions.n_particles,
        work_config.max_collision_buffer_bytes,
    )
    resources = registry.acquire_coagulation(capacity)
    prepared = _prepare_coagulation_step_gpu(
        context.particles,
        None,
        None,
        context.time_step,
        max_collisions=capacity,
        collision_pairs=resources.collision_pairs,
        n_collisions=resources.n_collisions,
        rng_states=resources.rng_states,
        initialize_rng=False,
        environment=context.environment,
        mechanism_config=mechanism,
        work_config=work_config,
        turbulent_dissipation=plan.values.get("turbulent_dissipation"),
        fluid_density=plan.values.get("fluid_density"),
    )
    if plan.values.get("mean_sedimentation_density"):
        work = prepared.brownian_parallel
        prepared = replace(
            prepared,
            brownian_parallel=replace(
                work,
                mean_density=context.wp.empty(
                    session.dimensions.n_boxes,
                    dtype=context.wp.float64,
                    device=context.device.native,
                ),
            ),
        )
    from particula.execution.prepared_guards import equal_active_counts

    prepared = replace(prepared, failure=context.failure)
    if plan.values.get("atmospheric"):
        from particula.execution.prepared_atmospheric import (
            configure_atmospheric,
        )

        prepared = configure_atmospheric(plan, context, prepared)
    if policy:
        from particula.gpu.kernels._coagulation_subcycling import (
            AdaptiveInterval,
            CoagulationSubcyclingConfig,
        )

        controller = AdaptiveInterval(
            prepared,
            CoagulationSubcyclingConfig(*policy[1:]),
            context.time_step,
        )
        prepared = replace(prepared, adaptive=controller)
    context.bindings[plan.family] = prepared
    counts, failure = context.particles.population, context.failure
    wp = context.wp

    def enqueue():
        wp.launch(
            equal_active_counts,
            dim=counts.shape[0],
            inputs=[counts, failure],
            device=prepared.device,
        )
        _enqueue_prepared_coagulation_call(prepared)

    return enqueue


def statistical_node_processes(processes, registry):
    """Select the single shared node layout before uploading any arrays.

    Args:
        processes: Ordered native statistical runnables.
        registry: User adapters lack a statistical material projection.

    Returns:
        Growth, particle chemistry and gas kinetics in canonical binding
        order. Execution still follows the caller's original sequence.
    """
    from particula.dynamics import MassCondensation
    from particula.dynamics.chemistry.process import GasChemistry
    from particula.dynamics.chemistry.statistical import StatisticalChemistry

    families = (MassCondensation, StatisticalChemistry, GasChemistry)
    selected = {type(process): process for process in processes}
    if (
        registry is not None
        or not selected
        or not selected.keys() <= set(families)
    ):
        raise NotImplementedError(
            "statistical node composition supports native condensation "
            "and chemistry only"
        )
    if len(selected) != len(processes):
        raise ValueError(
            "prepared execution supports one occurrence per family"
        )
    return tuple(selected.get(family) for family in families)


def statistical_capabilities(process):
    """Return explicit fixed-step support independently of resolved adapters.

    Args:
        process: A native leaf in a shared statistical endpoint cycle.

    Returns:
        Device, graph and restart support. Standalone samplers can expose
        different capabilities from this fixed-address composition.
    """
    from particula.dynamics import (
        Coagulation,
        Dilution,
        MassCondensation,
        Nucleation,
        WallLoss,
    )
    from particula.dynamics.chemistry.process import GasChemistry
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.dynamics.condensation.condensation_strategies import (
        CondensationIsothermalStaggered,
        CondensationLatentHeat,
    )

    family = type(process)
    if family is MassCondensation:
        strategy = process.condensation_strategy
        if isinstance(strategy, CondensationIsothermalStaggered) or (
            isinstance(strategy, CondensationLatentHeat)
            and strategy._has_ventilation
        ):
            return ProcessCapabilities()
    if family not in (
        Coagulation,
        Dilution,
        MassCondensation,
        Nucleation,
        WallLoss,
        StatisticalChemistry,
        GasChemistry,
    ) or (
        family is Coagulation and process.statistical_sampler != "full_pairs"
    ):
        return ProcessCapabilities()
    return ProcessCapabilities(
        resident=True, capture=family is not GasChemistry, checkpoint=True
    )
