"""Runnable particle-centric aerosol processes.

Includes condensation and evaporation, coagulation, wall loss, dilution, and
the CPU-only nucleation process.
"""

from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass, fields, replace
from functools import partial
from inspect import getattr_static
from numbers import Integral
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import current_witness, unqualified
from particula._cpu_batch import require_layout
from particula.aerosol import Aerosol
from particula.aerosol_validation import validate_aerosol_structure
from particula.dynamics.dilution import (
    DilutionStrategy,
    _commit_native_dilution,
    _validate_nonnegative_scalar,
)
from particula.dynamics.nucleation.nucleation_configuration import (
    NucleationSourceConfig,
)
from particula.dynamics.nucleation.nucleation_strategies import (
    ActivationNucleationStrategy,
    KineticNucleationStrategy,
)
from particula.dynamics.nucleation.particle_source import (
    PotentialEventData as _PotentialEventData,
)
from particula.dynamics.nucleation.particle_source import (
    _GasCarry,
    _plan_particle_source,
    _SourceCommitControls,
    _SubstepCommitConfig,
)
from particula.dynamics.nucleation.particle_source import (
    commit_particle_source as _commit_particle_source,
)
from particula.dynamics.nucleation.particle_source import (
    finalize_particle_source as _finalize_particle_source,
)
from particula.dynamics.nucleation.species_mapping import (
    NucleationSpeciesMap,
    validate_nucleation_mapping,
)
from particula.gas.environment_data import EnvironmentData
from particula.gas.gas_data import GasData
from particula.particles.particle_data import ParticleData
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)

# Particula imports
from particula.runnable import RunnableABC

from .coagulation.coagulation_strategy.coagulation_strategy_abc import (
    CoagulationStrategyABC,
)
from .coagulation.statistical_coagulation import (
    DEFAULT_MAX_EVENTS,
    DEFAULT_MAX_PAIR_EVALUATIONS,
)
from .condensation import _citations as growth
from .condensation._native_step import UnderflowCarry
from .condensation.condensation_strategies import (
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
    CondensationStrategy,
)
from .wall_loss.wall_loss_strategies import WallLossStrategy

_MAX_NUCLEATION_SUB_STEPS = 10_000
_ALGORITHM_MODES = ("optimized", "reference")


def _validate_algorithm_mode(algorithm_mode: object) -> str:
    """Validate an implementation mode selector for CPU/GPU execution."""
    if not isinstance(algorithm_mode, str) or algorithm_mode not in (
        _ALGORITHM_MODES
    ):
        raise ValueError("algorithm_mode must be 'optimized' or 'reference'")
    return algorithm_mode


_CONDENSATION_ALGORITHM_MODES = ("optimized", "reference", "mixed_precision")


def _validate_condensation_algorithm_mode(algorithm_mode: object) -> str:
    """Validate an implementation mode selector for fixed-step condensation."""
    if (
        not isinstance(algorithm_mode, str)
        or algorithm_mode not in _CONDENSATION_ALGORITHM_MODES
    ):
        raise ValueError(
            "algorithm_mode must be 'optimized', 'reference', or "
            "'mixed_precision'"
        )
    return algorithm_mode


def _native_process_state(
    aerosol: Aerosol,
) -> tuple[ParticleData, GasData, float, float]:
    """Read and validate the currently held single-box native process state.

    This boundary never creates a facade or caches aggregate references.
    Scientific strategies additionally validate their own physical inputs.
    """
    particles, gas, environment = (
        aerosol.particles,
        aerosol.gas,
        aerosol.environment,
    )
    validate_aerosol_structure(particles, gas, environment)
    particles.validate_representation()
    if particles.n_boxes != 1:
        raise ValueError("CPU runnables require exactly one box.")
    temperature = float(environment.temperature[0])
    pressure = float(environment.pressure[0])
    if not all(
        np.isfinite(value) and value > 0 for value in (temperature, pressure)
    ):
        raise ValueError(
            "temperature and pressure must be finite and positive."
        )
    return particles, gas, temperature, pressure


def _native_duration(time_step: object, sub_steps: object) -> float:
    """Validate equal-substep controls before any native process mutation."""
    if (
        isinstance(sub_steps, (bool, np.bool_))
        or not isinstance(sub_steps, Integral)
        or sub_steps <= 0
    ):
        raise ValueError("sub_steps must be a positive integer.")
    return _validate_nonnegative_scalar(time_step, "time_step") / int(sub_steps)


class DilutionStrategyProtocol(Protocol):
    """Structural contract for strategies compatible with ``Dilution``."""

    def rate(self, aerosol: Aerosol) -> float | NDArray[np.float64]:
        """Return the particle-number concentration rate."""

    def step(self, aerosol: Aerosol, time_step: float) -> Aerosol:
        """Apply one dilution step to an aerosol."""


@dataclass(frozen=True)
class NucleationCommitConfig(_SourceCommitControls):
    """Immutable per-box controls for CPU nucleation source commits.

    The record owns read-only float64 copies of its rank-one sidecars.
    The runnable checks their batch length and commits each substep
    through the particle-source transaction.

    Args:
        maximum_slot_weight: Positive maximum represented events per slot:
            represented counts for native Nucleation.
        source_charge: Finite dimensionless elementary-charge count assigned to
            activated source slots.
        exhaustion_controls: Immutable fixed-capacity policy controls.
        requested_scale: Requested representative-volume scale per box.
        minimum_scale: Minimum allowed representative-volume scale per box.
        minimum_volume: Minimum representative volume per box [m³].
        radius_cubed_relative_error: Allowed resampling radius-cubed error.
        mean_radius_relative_error: Allowed resampling mean-radius error.
        surface_relative_error: Allowed resampling surface-area error.
        diversity_absolute_error: Allowed resampling diversity error.

    Raises:
        TypeError: If a scalar control, tolerance, exhaustion control, or
            sidecar type is invalid.
        ValueError: If a scalar or tolerance is outside its allowed domain, or
            a sidecar is not rank one.
    """


class _NativeBatchRunnable(RunnableABC):
    """Bind native single-box strategies to the shared batch transaction."""

    _strategy_attribute: str | None = None
    _namespace = ""

    def _writer_fields(self, aerosol):
        if self._namespace == "condensation":
            writers = ["particles.masses"]
            if aerosol.particles.distribution_type == "particle_resolved":
                writers.extend(["particles.population", "particles.charge"])
            if getattr(self.condensation_strategy, "update_gases", True):
                writers.append("gas.concentration")
            return (
                tuple(writers)
                + aerosol.fields.particle_names()
                + tuple(name for name, _ in aerosol.fields.transaction_arrays())
            )
        writers = ["particles.population"]
        resolved = aerosol.particles.distribution_type == "particle_resolved"
        if self._namespace == "nucleation" or (
            resolved and self._namespace in ("coagulation", "wall_loss")
        ):
            writers.extend(["particles.masses", "particles.charge"])
        if self._namespace in ("dilution", "nucleation"):
            writers.append("gas.concentration")
        if self._namespace == "nucleation":
            writers.append("particles.volume")
        return (
            tuple(writers)
            + aerosol.fields.particle_names()
            + tuple(name for name, _ in aerosol.fields.transaction_arrays())
        )

    def _advance_box(self, aerosol, time_step):
        """Update field sinks using the exact native count change."""
        names = aerosol.fields.particle_names()
        counts = aerosol.particles.population.copy() if names else None
        result = self._execute_box(aerosol, time_step, sub_steps=1)
        if names and self._namespace in (
            "wall_loss",
            "dilution",
            "condensation",
        ):
            # Match direct dilution's finite-ledger check after retirement.
            with (
                np.errstate(over="ignore", invalid="ignore")
                if self._namespace == "dilution"
                else nullcontext()
            ):
                aerosol.fields.retire_particles(
                    counts, aerosol.particles.population
                )
        if names:
            from particula.extension_fields import field_dimensions

            aerosol.fields.validate_layout(
                field_dimensions(aerosol.particles, aerosol.gas),
                aerosol.particles.distribution_type,
                aerosol.particles.population > 0,
            )
        return result

    def _validate_batch(self, aerosol):
        self._validate_gas_schema(aerosol.gas)
        if aerosol.fields.particle_names() and self._namespace == "coagulation":
            aerosol.fields.require_additive()
            if (
                type(self.coagulation_strategy).step
                is not CoagulationStrategyABC.step
            ):
                raise ValueError(
                    "custom coagulation step lacks field event support"
                )
        if self._strategy_attribute is not None:
            strategy = getattr(self, self._strategy_attribute)
            expected = getattr(strategy, "distribution_type", None)
            if expected is not None and (
                expected != aerosol.particles.distribution_type
            ):
                raise ValueError(
                    "strategy distribution_type must match particle "
                    "distribution_type"
                )
        if self._namespace == "nucleation":
            if aerosol.particles.distribution_type != "particle_resolved":
                raise ValueError("Nucleation requires particle_resolved data")
            for name in ("requested_scale", "minimum_scale", "minimum_volume"):
                if getattr(self.commit_config, name).shape != (
                    aerosol.particles.n_boxes,
                ):
                    raise ValueError(f"{name} must have one entry per box")

    def _validate_gas_schema(self, gas):
        """Reject raw replacements before GasData copying can normalize them.

        Only gas-coupled processes require these schemas. Condensation uses
        float64 throughout; nucleation allows real numeric molar-mass metadata
        but its writable gas inventory must remain float64.
        """
        if self._namespace not in ("condensation", "nucleation"):
            return
        if gas.partitioning.dtype != np.bool_:
            raise ValueError("gas partitioning must have boolean dtype")
        if gas.concentration.dtype != np.float64:
            raise ValueError("gas concentration must have dtype float64")
        if self._namespace == "condensation":
            if gas.molar_mass.dtype != np.float64:
                raise ValueError("gas molar_mass must have dtype float64")
        elif gas.molar_mass.dtype.kind in "bOSUc":
            raise ValueError("gas molar_mass must be real numeric storage")

    def _is_stochastic(self, aerosol):
        if self._namespace in ("coagulation", "wall_loss"):
            return aerosol.particles.distribution_type == "particle_resolved"
        if self._namespace == "condensation":
            strategy = self.condensation_strategy
            return getattr(strategy, "theta_mode", None) == "random" or getattr(
                strategy, "shuffle_each_step", False
            )
        return False

    def _box_worker(self, box, boxes, transaction, *, clone=copy):
        worker = clone(self)
        if self._strategy_attribute is not None:
            original = getattr(self, self._strategy_attribute)
            strategy = clone(original)
            for name in ("random_generator", "random_state"):
                if hasattr(original, name):
                    value = getattr(original, name)
                    setattr(strategy, name, deepcopy(value))
                    if transaction is not None:
                        setattr(
                            strategy,
                            name,
                            transaction.generator(self._namespace, box),
                        )
            setattr(worker, self._strategy_attribute, strategy)
        if self._namespace == "nucleation":
            worker.commit_config = replace(
                self.commit_config,
                **{
                    name: getattr(self.commit_config, name)[box : box + 1]
                    for name in (
                        "requested_scale",
                        "minimum_scale",
                        "minimum_volume",
                    )
                },
            )
        return worker

    def _record_latent_heat(self, energies):
        """Stage heat on private runners and publish only on live owners."""
        if "_staged_latent_heat" in vars(self):
            self._staged_latent_heat = energies
        else:
            self.last_latent_heat_energy = energies

    def _prepare_commit(self, workers, uses_context):  # noqa: C901
        if self._strategy_attribute is None:
            return lambda: None
        random_updates = []
        energies = None
        original = getattr(self, self._strategy_attribute)
        if len(workers) == 1 and not uses_context:
            staged = getattr(workers[0], self._strategy_attribute)
            for name in ("random_generator", "random_state"):
                value = getattr(original, name, None)
                updated = getattr(staged, name, None)
                if isinstance(value, np.random.Generator):
                    random_updates.append(
                        (value.bit_generator, updated.bit_generator.state)
                    )
                elif isinstance(value, np.random.RandomState):
                    random_updates.append((value, updated.get_state()))
        if hasattr(original, "last_latent_heat_energy"):
            energies = np.asarray(
                [
                    getattr(
                        worker, self._strategy_attribute
                    ).last_latent_heat_energy
                    for worker in workers
                ],
                dtype=np.float64,
            )
        scalar_energy = (
            float(energies[0])
            if energies is not None and len(workers) == 1
            else None
        )

        def commit():
            for target, state in random_updates:
                if isinstance(target, np.random.RandomState):
                    target.set_state(state)
                else:
                    target.state = state
            if energies is not None:
                self._record_latent_heat(energies)
                original.last_latent_heat_energy = scalar_energy

        return commit


class Nucleation(_NativeBatchRunnable):
    """Apply mapped nucleation to resolved or statistical parcels.

    Source rates and demand planning finalization use densities. The commit
    converts event
    density to represented counts using the current physical volume. Each
    attempted substep is atomic; earlier successful substeps remain applied.
    Gas and environment are read from the currently held aerosol every time.

    Attributes:
        last_statistical_source: Admitted physical number, dry species kg,
            liquid water kg and elementary charge by box, summed over the
            committed substeps of the latest statistical call. Zero-duration
            calls record a zero ledger. A first-substep failure retains the
            previous ledger; a later failure retains this call's committed sum.
    """

    _strategy_attribute = None
    _namespace = "nucleation"
    _maximum_sub_steps = _MAX_NUCLEATION_SUB_STEPS
    _gas_carry: list[_GasCarry] | None = None

    def __init__(
        self,
        source_config: NucleationSourceConfig,
        commit_config: NucleationCommitConfig,
        *,
        algorithm_mode: str = "optimized",
        prescribed_saturation: bool = False,
    ) -> None:
        """Bind source selection, mode and commit controls.

        Args:
            source_config: Potential rate, precursor and gas mapping.
            commit_config: Slot and volume controls for source admission.
            algorithm_mode: Prepared source implementation.
            prescribed_saturation: Use the supplied environment ratio even
                across gas changes in a cycle. Otherwise a saturation gate
                requires a condensation vapor law in managed cycles. Direct
                rate and execute calls always use the supplied environment.
        """
        if type(prescribed_saturation) is not bool:
            raise TypeError("prescribed_saturation must be a bool")
        self.prescribed_saturation = prescribed_saturation
        if not isinstance(source_config, NucleationSourceConfig):
            raise TypeError("source_config must be NucleationSourceConfig")
        if not isinstance(commit_config, NucleationCommitConfig):
            raise TypeError("commit_config must be NucleationCommitConfig")
        if not isinstance(source_config.species_map, NucleationSpeciesMap):
            raise TypeError("native nucleation requires NucleationSpeciesMap")
        self.source_config = source_config
        self.commit_config = commit_config
        self.algorithm_mode = _validate_algorithm_mode(algorithm_mode)
        self.last_statistical_source = None

    def execute(
        self, aerosol, time_step, sub_steps=1, *, context=None, time=0.0
    ):
        """Advance gas-backed birth on resolved or statistical particles.

        Resolved substeps carry gas rounding errors within this call.
        Each new call starts from the supplied gas concentrations.

        Args:
            aerosol: Native particle, gas and environment state.
            time_step: Full interval in seconds.
            sub_steps: Equal subdivisions, each committed atomically.
            context: Optional native CPU context.
            time: Absolute starting time (s).

        Returns:
            The aerosol after the committed substeps.
        """
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            from particula.dynamics.nucleation.statistical_source import (
                execute_statistical_nucleation,
            )

            return execute_statistical_nucleation(
                self, aerosol, time_step, sub_steps, context, time
            )
        runner = self
        if (
            isinstance(sub_steps, Integral)
            and 1 < sub_steps <= self._maximum_sub_steps
            and isinstance(aerosol, Aerosol)
        ):
            runner = copy(self)
            errors = np.zeros_like(aerosol.gas.concentration)
            runner._gas_carry = [
                _GasCarry(errors[i : i + 1]) for i in range(len(errors))
            ]
        return super(Nucleation, runner).execute(
            aerosol, time_step, sub_steps, context=context, time=time
        )

    def _box_worker(self, box, boxes, transaction):
        """Reuse only this box's rounding errors across detached substeps."""
        worker = super()._box_worker(box, boxes, transaction)
        if self._gas_carry is not None:
            worker._gas_carry = self._gas_carry[box : box + 1]
        return worker

    def rate(self, aerosol):
        """Return potential formation rate per box (particles m⁻³ s⁻¹).

        Args:
            aerosol: Current native aerosol and full gas mixture.

        Returns:
            The potential rate before gas scarcity or slot admission.
        """
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            from particula.dynamics.nucleation.statistical_source import (
                get_statistical_nucleation_rate,
            )

            return get_statistical_nucleation_rate(self, aerosol)
        return super().rate(aerosol)

    def _state(
        self, aerosol: Aerosol
    ) -> tuple[ParticleData, GasData, EnvironmentData]:
        """Validate current topology and configured injection alignment."""
        if not isinstance(aerosol, Aerosol):
            raise TypeError("Nucleation requires a native Aerosol")
        particles, gas, _, _ = _native_process_state(aerosol)
        strategy = cast(
            ActivationNucleationStrategy | KineticNucleationStrategy,
            self.source_config.strategy,
        )
        validate_nucleation_mapping(
            particles,
            gas,
            self.source_config.species_map,
            np.asarray(strategy.injection_composition.molecule_counts),
        )
        if self.source_config.precursor_index >= gas.n_species:
            raise ValueError("precursor_index is out of range for gas species")
        writers = (
            particles.masses,
            particles.population,
            particles.charge,
            particles.volume,
            gas.concentration,
        )
        protected = (
            aerosol.environment.temperature,
            aerosol.environment.pressure,
            aerosol.environment.saturation_ratio,
        )
        if any(
            np.shares_memory(writer, field)
            for writer in writers
            for field in protected
        ):
            raise ValueError(
                "source writers must not alias environment storage"
            )
        return particles, gas, aerosol.environment

    @unqualified
    def _rate(self, gas: GasData, environment: EnvironmentData) -> float:
        """Evaluate the current precursor and optional saturation gate."""
        precursor = self.source_config.precursor_index
        strategy = cast(
            ActivationNucleationStrategy | KineticNucleationStrategy,
            self.source_config.strategy,
        )
        saturation = None
        if strategy.validity_domain.saturation is not None:
            saturation = float(environment.saturation_ratio[0, precursor])
        return strategy.potential_rate(
            precursor_mass_concentration=float(gas.concentration[0, precursor]),
            precursor_molar_mass=float(gas.molar_mass[precursor]),
            temperature=float(environment.temperature[0]),
            saturation=saturation,
        )

    def _rate_box(self, aerosol: Aerosol) -> float:
        """Return the current potential event density rate [m^-3 s^-1]."""
        _, gas, environment = self._state(aerosol)
        return self._rate(gas, environment)

    def _execute_box(
        self,
        aerosol: Aerosol,
        time_step: float | np.number,
        sub_steps: int | np.integer = 1,
    ) -> Aerosol:
        """Commit equal sequential source substeps and retain all identities."""
        duration = _native_duration(time_step, sub_steps)
        if sub_steps > _MAX_NUCLEATION_SUB_STEPS:
            raise ValueError(
                f"sub_steps must not exceed {_MAX_NUCLEATION_SUB_STEPS}."
            )
        self._state(aerosol)
        if duration == 0:
            return aerosol
        config = _SubstepCommitConfig(
            **{
                field.name: getattr(self.commit_config, field.name)
                for field in fields(self.commit_config)
            },
            species_map=self.source_config.species_map,
            carry=self._gas_carry[0] if self._gas_carry else None,
        )
        for _ in range(sub_steps):
            particles, gas, environment = self._state(aerosol)
            rate = self._rate(gas, environment)
            if rate == 0:
                continue
            plan = _finalize_particle_source
            if config.carry is not None and config.carry.balances:
                plan = partial(
                    _plan_particle_source, balances=config.carry.balances
                )
            demand, diagnostics = plan(
                _PotentialEventData(
                    np.array([rate], dtype=np.float64), duration
                ),
                cast(
                    ActivationNucleationStrategy | KineticNucleationStrategy,
                    self.source_config.strategy,
                ).injection_composition,
                config.available_gas(gas),
            )
            if np.all(diagnostics.gas_admitted_event_count == 0):
                break
            _commit_particle_source(
                demand,
                diagnostics,
                particles,
                gas,
                config,
                extension_fields=aerosol.fields,
            )
        return aerosol


_FIXED_CONDENSATION_LAWS = (
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
)


def _condensation_snapshot(owner):
    """Give a private runner independent attribute bindings, including slots.

    An execution snapshot needs the live runtime law even when serialization
    omits it. Keep referenced physics and random streams shared until the
    normal box worker stages them.
    """
    snapshot = object.__new__(type(owner))
    state = object.__getstate__(owner)
    if isinstance(state, tuple):
        state, slots = state
        for name, value in slots.items():
            object.__setattr__(snapshot, name, value)
    if state:
        vars(snapshot).update(state)
    return snapshot


def _condensation_stage(owner):
    """Keep the original copy source through nested diagnostic stages."""
    stage = _condensation_snapshot(owner)
    stage._condensation_source = vars(owner).get("_condensation_source", owner)
    return stage


def _condensation_worker_copy(owner):
    """Run the copy protocol on the original owner and isolate its result."""
    # Serialization may look up the source by identity or restore state
    # onto a cached instance. Neither side should see private runner state.
    source = vars(owner).get("_condensation_source", owner)
    return _condensation_snapshot(copy(source))


def _inherits_condensation_hooks(owner, base, *hooks):
    """Check inherited execution without invoking custom descriptors."""
    if type(owner) is base:
        return True
    names = ("__copy__", *hooks)
    # Single-step calls and rate queries check each box. For a direct
    # subclass, no overrides means there is no need to resolve every hook.
    if (
        type(owner).__bases__ == (base,)
        and vars(type(owner))
        .keys()
        .isdisjoint(("__dict__", "__getattribute__", *names))
        and vars(owner).keys().isdisjoint(names)
    ):
        return True
    return issubclass(type(owner), base) and all(
        getattr_static(owner, name, None) is getattr_static(base, name, None)
        for name in names
    )


def _uses_condensation_carry(process):
    """Keep custom execution and copy hooks on their original owners."""
    if not _inherits_condensation_hooks(
        process,
        MassCondensation,
        "execute",
        "_execute_steps",
        "_use_fast_cpu_rates",
        "_writer_fields",
        "_validate_batch",
        "_validate_gas_schema",
        "_is_stochastic",
        "_box_worker",
        "_advance_box",
        "_execute_box",
        "_prepare_commit",
        "_publish_batch",
    ):
        return False
    strategy = process.condensation_strategy
    return type(strategy) in _FIXED_CONDENSATION_LAWS or any(
        _inherits_condensation_hooks(
            strategy,
            law,
            "step",
            "_native_single_step",
            "_native_staggered_step",
        )
        for law in _FIXED_CONDENSATION_LAWS
    )


class MassCondensation(_NativeBatchRunnable):
    """Handles the mass condensation process for aerosols.

    Apply a strategy to the currently held native particle and gas containers.
    Each equal substep reads the current environment and preserves container
    identity. Process-owned physics and species maps define the mass transfer;
    non-native aggregates reject before strategy dispatch.

    Attributes:
        condensation_strategy: The condensation strategy used for mass
            transfer calculations.

    Methods:
    - execute : Perform the mass condensation over a specified time step.
    - rate : Calculate the mass condensation rate for each particle.

    Examples:
        ```py title="Example Mass Condensation"
        import particula as par
        condensation = par.dynamics.MassCondensation(
            condensation_strategy=my_strategy
        )
        updated_aerosol = condensation.execute(aerosol, time_step=1.0)
        # updated_aerosol now reflects condensed mass
        ```

    References:
    - [Aerosol Wikipedia](https://en.wikipedia.org/wiki/Aerosol)
    - Seinfeld, J. H. and Pandis, S. N., "Atmospheric Chemistry and Physics:
      From Air Pollution to Climate Change," Wiley, 2016.
    """

    _strategy_attribute = "condensation_strategy"
    _namespace = "condensation"
    _gas_roundoff: NDArray[np.float64] | None = None
    _underflow_carry: list[UnderflowCarry] | None = None

    def __init__(
        self,
        condensation_strategy: CondensationStrategy,
        *,
        algorithm_mode: str = "optimized",
        statistical_water_index=None,
        statistical_flank_intervals=1,
    ):
        """Initialize the MassCondensation process.

        Args:
            condensation_strategy: The condensation strategy to use,
                responsible for calculating mass transfer.
            algorithm_mode: Implementation mode for CPU and device-resident GPU
                evaluation: ``"optimized"`` (default, algebraically equivalent
                FP64 fast path), ``"reference"`` (textbook multi-stage
                implementation for auditing and A/B benchmarking), or
                ``"mixed_precision"`` (opt-in FP32 geometry/transport/Kelvin
                with exact FP64 composition, pressure difference, and
                conservative inventory updates).
            statistical_water_index: Optional material lane for liquid water
                in statistical condensation. By default water follows the dry
                species. All solver material parameters use this order.
            statistical_flank_intervals: Positive number of integration
                intervals per fitted triangle flank. Refinement increases
                spatial resolution at a partial evaporation front.

        Returns:
            result (None): No return value.
        """
        self.condensation_strategy = condensation_strategy
        self.algorithm_mode = _validate_condensation_algorithm_mode(
            algorithm_mode
        )
        self.statistical_water_index = statistical_water_index
        self.statistical_flank_intervals = statistical_flank_intervals

    @growth.observe
    def execute(
        self, aerosol, time_step, sub_steps=1, *, context=None, time=0.0
    ):
        """Advance fixed-step condensation on ordinary or statistical storage.

        With gas updates enabled, built-in fixed steps carry gas rounding
        errors between substeps and staggered batches of this call. This
        includes subclasses that inherit the execution and copy hooks.
        Each new call starts from the supplied concentrations.

        Args:
            aerosol: Native aggregate, held by identity.
            time_step: Total duration (s).
            sub_steps: Number of equal subdivisions.
            context: Optional CPU execution context for logical box streams.
            time: Start time (s).

        Returns:
            The original aggregate after the successful substeps.
        """
        # A private runner shares the strategy (including its RNG) but
        # keeps numerical scratch out of subsequent calls and checkpoints.
        # Inherited steps need the carry even on the reference fallback.
        if (
            isinstance(sub_steps, Integral)
            and sub_steps > 1
            and isinstance(aerosol, Aerosol)
            and _uses_condensation_carry(self)
            and self.condensation_strategy.update_gases
        ):
            runner = _condensation_stage(self)
            latent = isinstance(
                self.condensation_strategy, CondensationLatentHeat
            )
            # Only a committed substep fills this slot. A caller's public
            # diagnostic may return a defensive copy on every read.
            runner._staged_latent_heat = None
            runner._gas_roundoff = np.zeros_like(aerosol.gas.concentration)
            runner._underflow_carry = [{} for _ in runner._gas_roundoff]
            try:
                return runner._execute_steps(
                    aerosol, time_step, sub_steps, context, time
                )
            finally:
                # Preserve the last accepted diagnostic even on a late error.
                if latent and runner._staged_latent_heat is not None:
                    self.last_latent_heat_energy = runner._staged_latent_heat
        return self._execute_steps(aerosol, time_step, sub_steps, context, time)

    def _execute_steps(self, aerosol, time_step, sub_steps, context, time):
        """Dispatch ordinary or statistical steps with call-local scratch."""
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            from particula.dynamics.condensation import (
                statistical_condensation,
            )

            return statistical_condensation._execute_statistical(
                self, aerosol, time_step, sub_steps, context, time
            )
        if self._use_fast_cpu_rates(aerosol):
            from particula.dynamics.condensation._optimized_cpu import (
                execute_mass_condensation_cpu,
            )

            return execute_mass_condensation_cpu(
                self,
                aerosol,
                time_step,
                sub_steps,
                context=context,
                time=time,
            )
        return super().execute(
            aerosol, time_step, sub_steps, context=context, time=time
        )

    def _box_worker(self, box, boxes, transaction):
        """Share only this box's carry with its staged worker."""
        # Isolate reconstructed owners before staging RNG or scratch, also
        # when a single-step retry follows an earlier rejected substep.
        clone = (
            _condensation_worker_copy
            if self._gas_roundoff is not None or _uses_condensation_carry(self)
            else copy
        )
        worker = super()._box_worker(box, boxes, transaction, clone=clone)
        if self._gas_roundoff is not None:
            worker.condensation_strategy._gas_roundoff = self._gas_roundoff[box]
        if self._underflow_carry is not None:
            worker.condensation_strategy._underflow_carry = (
                self._underflow_carry[box]
            )
        return worker

    def _use_fast_cpu_rates(self, aerosol: Aerosol) -> bool:
        """Apply the same physics and precision checks to rate and execute."""
        if (
            self.algorithm_mode not in ("optimized", "mixed_precision")
            or not isinstance(aerosol, Aerosol)
            or type(self) is not MassCondensation
        ):
            return False
        from particula.dynamics.condensation._optimized_cpu import (
            supports_fast_cpu_condensation,
            supports_fast_cpu_staggered,
        )

        if supports_fast_cpu_condensation(self.condensation_strategy, aerosol):
            return True
        if (
            self.algorithm_mode == "mixed_precision"
            and isinstance(self.condensation_strategy, CondensationLatentHeat)
            and self.condensation_strategy._has_ventilation
        ):
            raise ValueError("mixed_precision does not support ventilation")
        # Staggered steps select their fused sweeps in _execute_box.
        if self.algorithm_mode == "mixed_precision" and (
            aerosol.fields.particle_names()
            or not supports_fast_cpu_staggered(self.condensation_strategy)
        ):
            raise ValueError(
                "algorithm_mode='mixed_precision' requires a standard "
                "isothermal, staggered, or latent-heat condensation "
                "strategy with supported pressure, activity, and surface "
                "laws and no particle extension fields"
            )
        return False

    @growth.observe
    def rate(self, aerosol):
        """Get material mass-rate contributions by box and particle row.

        Args:
            aerosol: Native aggregate holding the current gas and particles.

        Returns:
            Condensation rates (kg m⁻³ s⁻¹). Statistical columns follow
            the solver material order. Empty rows contribute zero.
        """
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            from particula.dynamics.condensation import (
                statistical_condensation,
            )

            layout, physical = statistical_condensation._get_node_aerosol(
                self, aerosol
            )
            return layout.get_row_rates(super().rate(physical))
        if self._use_fast_cpu_rates(aerosol):
            from particula.dynamics.condensation._optimized_cpu import (
                rate_mass_condensation_cpu,
            )

            return rate_mass_condensation_cpu(self, aerosol)
        return super().rate(aerosol)

    def _execute_box(
        self,
        aerosol: Aerosol,
        time_step: float,
        sub_steps: int = 1,
    ) -> Aerosol:
        """Perform the mass condensation process over a given time step.

        Args:
            aerosol: The Aerosol instance to modify.
            time_step: The total time interval for condensation.
            sub_steps: Number of subdivisions for iterative calculation.

        Returns:
            The updated aerosol object after condensation.

        Examples:
            ```py title="Example Condensation Execution"
            updated_aerosol = condensation.execute(
                aerosol, time_step=1.0, sub_steps=2
            )
            # The aerosol now has reduced/increased particle/gas mass
            ```
        """
        if not isinstance(aerosol, Aerosol):
            raise TypeError("MassCondensation requires a native Aerosol")
        duration = _native_duration(time_step, sub_steps)
        if self.algorithm_mode in ("optimized", "mixed_precision"):
            from particula.dynamics.condensation._optimized_cpu import (
                execute_staggered_box_cpu,
                supports_fast_cpu_staggered,
            )

            if supports_fast_cpu_staggered(self.condensation_strategy):
                mixed = self.algorithm_mode == "mixed_precision"
                for _ in range(sub_steps):
                    execute_staggered_box_cpu(
                        self.condensation_strategy,
                        aerosol,
                        duration,
                        mixed_precision=mixed,
                    )
                return aerosol
        for _ in range(sub_steps):
            particles, gas, temperature, pressure = _native_process_state(
                aerosol
            )
            result = self.condensation_strategy.step(
                particle=particles,
                gas_species=gas,
                temperature=temperature,
                pressure=pressure,
                time_step=duration,
            )
            if result[0] is not particles or result[1] is not gas:
                raise ValueError(
                    "Native condensation must retain its containers."
                )
        return aerosol

    def _rate_box(self, aerosol: Aerosol) -> Any:
        """Compute mass condensation rates for each particle.

        Args:
            aerosol: The Aerosol instance containing particles and gases.

        Returns:
            An array of condensation rates for each particle,
                in units of mass per unit time.

        Examples:
            ```py title="Rate Calculation Example"
            rates = condensation.rate(aerosol)
            # rates may look like array([1.2e-12, 4.5e-12, ...])
            ```
        """
        if not isinstance(aerosol, Aerosol):
            raise TypeError("MassCondensation requires a native Aerosol")
        particles, gas, temperature, pressure = _native_process_state(aerosol)
        return self.condensation_strategy.rate(
            particle=particles,
            gas_species=gas,
            temperature=temperature,
            pressure=pressure,
        )


_CONDENSATION_METHODS = growth._bindings(
    (MassCondensation,),
    "execute",
    "rate",
    "_execute_steps",
    "_use_fast_cpu_rates",
    "_execute_box",
    "_rate_box",
    "_advance_box",
    "_box_worker",
    "_prepare_commit",
)


class Coagulation(_NativeBatchRunnable):
    """Implements a coagulation process for aerosol particles.

    Apply a strategy to the held single-box native particle population.
    Each equal substep reads the current environment and retains the particle
    container. Non-native aggregates reject before strategy dispatch.

    Attributes:
        coagulation_strategy: The coagulation strategy used for particle
            collision calculations.

    Methods:
    - execute : Perform the coagulation step over a given time interval.
    - rate : Calculate the coagulation rate for each particle.

    Examples:
        ```py title="Example Usage"
        import particula as par
        coagulation = par.dynamics.Coagulation(
            coagulation_strategy=my_strategy
        )
        updated_aerosol = coagulation.execute(aerosol, time_step=0.5)
        # updated_aerosol now reflects coalesced or aggregated particles
        ```

    References:
        - [Aerosol Wikipedia](https://en.wikipedia.org/wiki/Aerosol)
        - Seinfeld, J. H. and Pandis, S. N., "Atmospheric Chemistry and
          Physics: From Air Pollution to Climate Change," Wiley, 2016.
    """

    _strategy_attribute = "coagulation_strategy"
    _namespace = "coagulation"
    # Objects serialized before the option retain the exact process.
    statistical_max_batch_size = 1

    def __init__(
        self,
        coagulation_strategy: CoagulationStrategyABC,
        *,
        algorithm_mode: str = "optimized",
        statistical_flank_intervals=1,
        statistical_sampler="full_pairs",
        statistical_max_batch_size: int = 1,
        statistical_max_events=DEFAULT_MAX_EVENTS,
        statistical_max_pair_evaluations=DEFAULT_MAX_PAIR_EVALUATIONS,
    ):
        """Bind the physical kernel, algorithm mode, and statistical limits.

        Args:
            coagulation_strategy: Native coagulation mechanism or combination.
            algorithm_mode: Implementation mode for native NumPy CPU and
                device-resident GPU evaluation: ``"optimized"`` (default,
                algebraically equivalent fast path with per-particle transport
                reuse, exact zero-charge-product limits, and symmetric tiled
                evaluation) or ``"reference"`` (textbook implementation for
                readability, auditing, and exact pre-optimization comparison).
            statistical_flank_intervals: Minimum equal-number subdivisions of
                each original statistical mass flank.
            statistical_sampler: "full_pairs" evaluates all active pairs.
                "size_first" thins proposals using Brownian size bounds; it
                supports the native Brownian strategy only.
            statistical_max_batch_size: Maximum physical pairs per event
                (1 to 2**53). Values above one opt into approximate grouped
                full_pairs jumps on NumPy and Warp. They preserve
                instantaneous mean loss but change fluctuations and can
                shift later means. Check convergence as the cap decreases
                to one.
            statistical_max_events: Maximum accepted collision events per box
                and substep, including daughter collisions.
            statistical_max_pair_evaluations: Maximum number of unordered
                active cohort pairs in any full-pair calculation or exact
                rate diagnostic. For size_first execution, it bounds proposed
                collisions per box per substep, including rejections.
        """
        if not isinstance(algorithm_mode, str) or algorithm_mode not in (
            "optimized",
            "reference",
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        self.coagulation_strategy = coagulation_strategy
        self.algorithm_mode = algorithm_mode
        self.statistical_flank_intervals = statistical_flank_intervals
        self.statistical_sampler = statistical_sampler
        self.statistical_max_batch_size = statistical_max_batch_size
        self.statistical_max_events = statistical_max_events
        self.statistical_max_pair_evaluations = statistical_max_pair_evaluations

    def _validate_statistical_batch_size(self, *, statistical=False):
        """Reject unsupported grouping before dispatch or prepared planning."""
        size = self.statistical_max_batch_size
        if (
            isinstance(size, (bool, np.bool_))
            or not isinstance(size, Integral)
            or not 1 <= int(size) <= 2**53
        ):
            raise ValueError(
                "statistical_max_batch_size must be an integer in [1, 2**53]"
            )
        if size != 1 and (
            not statistical or self.statistical_sampler != "full_pairs"
        ):
            raise ValueError(
                "statistical_max_batch_size > 1 requires "
                "StatisticalParticleData with full_pairs"
            )

    def execute(
        self, aerosol, time_step, sub_steps=1, *, context=None, time=0.0
    ):
        """Advance coagulation on native or weighted statistical particles.

        Args:
            aerosol: Native particles, gases and box environment.
            time_step: Total duration (s).
            sub_steps: Number of equal stochastic substeps.
            context: Optional context for native streams. Statistical particles
                retain their box-local continuation in the particle checkpoint.
            time: Initial physical time (s).

        Returns:
            The input aerosol with completed substeps committed.
        """
        statistical = _is_statistical_coagulation(aerosol)
        self._validate_statistical_batch_size(statistical=statistical)
        if statistical:
            from particula.dynamics.coagulation.statistical_coagulation import (
                execute_statistical_coagulation,
            )

            return execute_statistical_coagulation(
                self, aerosol, time_step, sub_steps, context, time
            )
        return super().execute(
            aerosol, time_step, sub_steps, context=context, time=time
        )

    def rate(self, aerosol):
        """Evaluate the native net rate or the statistical population loss rate.

        Args:
            aerosol: Current native particles and box environment.

        Returns:
            For statistical particles, signed total number change per box
            (m⁻³ s⁻¹), without consuming random tickets. Other representations
            use their existing per-particle or sectional rate conventions.
        """
        statistical = _is_statistical_coagulation(aerosol)
        self._validate_statistical_batch_size(statistical=statistical)
        if statistical:
            from particula.dynamics.coagulation.statistical_coagulation import (
                get_statistical_coagulation_rate,
            )

            return get_statistical_coagulation_rate(self, aerosol)
        return super().rate(aerosol)

    def _execute_box(
        self,
        aerosol: Aerosol,
        time_step: float,
        sub_steps: int = 1,
    ) -> Aerosol:
        """Perform the coagulation process over a given time step.

        Args:
            aerosol: The Aerosol instance to modify.
            time_step: The total time interval for coagulation.
            sub_steps: Number of internal subdivisions for iterative
                calculation.

        Returns:
            Aerosol: The updated aerosol object after the coagulation step.

        Examples:
            ```py title="Example Coagulation Execution"
            updated_aerosol = coagulation.execute(
                aerosol, time_step=0.5, sub_steps=2
            )
            # The aerosol now reflects changes from particle collisions
            ```
        """
        if not isinstance(aerosol, Aerosol):
            raise TypeError("Coagulation requires a native Aerosol")
        duration = _native_duration(time_step, sub_steps)
        use_native_step = (
            "step" not in vars(self.coagulation_strategy)
            and type(self.coagulation_strategy).step
            is CoagulationStrategyABC.step
        )
        for _ in range(sub_steps):
            particles, _, temperature, pressure = _native_process_state(aerosol)
            if use_native_step or aerosol.fields.particle_names():
                from .coagulation.coagulation_strategy import (
                    _native_step,
                )

                result = _native_step.step_native(
                    self.coagulation_strategy,
                    particles,
                    temperature,
                    pressure,
                    duration,
                    extension_fields=(
                        aerosol.fields
                        if aerosol.fields.particle_names()
                        else None
                    ),
                    algorithm_mode=self.algorithm_mode,
                )
            else:
                result = self.coagulation_strategy.step(
                    particle=particles,
                    temperature=temperature,
                    pressure=pressure,
                    time_step=duration,
                )
            if result is not particles:
                raise ValueError(
                    "Native coagulation must retain its container."
                )
        return aerosol

    def _rate_box(self, aerosol: Aerosol) -> Any:
        """Compute the coagulation rate for each particle in the aerosol.

        Args:
            aerosol: The Aerosol instance containing particles.

        Returns:
            np.ndarray: An array of coagulation rates for each particle,
                in units related to particle collisions per unit time.

        Examples:
            ```py title="Coagulation Rate Calculation Example"
            rates = coagulation.rate(aerosol)
            # rates might look like array([0.1, 0.05, ...])
            ```
        """
        if not isinstance(aerosol, Aerosol):
            raise TypeError("Coagulation requires a native Aerosol")
        particles, _, temperature, pressure = _native_process_state(aerosol)
        if (
            "net_rate" not in vars(self.coagulation_strategy)
            and type(self.coagulation_strategy).net_rate
            is CoagulationStrategyABC.net_rate
        ):
            from .coagulation.coagulation_strategy import _native_step

            evaluate = _native_step.net_rate_native
            result = evaluate(
                self.coagulation_strategy,
                particles,
                temperature,
                pressure,
                algorithm_mode=self.algorithm_mode,
            )
            witness = current_witness()
            if witness is not None:
                witness.box(evaluate, result)
            return result
        return self.coagulation_strategy.net_rate(
            particle=particles,
            temperature=temperature,
            pressure=pressure,
        )


@unqualified
def _is_statistical_coagulation(aerosol):
    """Mask particle-property access during population-type dispatch."""
    return isinstance(aerosol, Aerosol) and isinstance(
        aerosol.particles, StatisticalParticleData
    )


# Native identities used to qualify a direct rate query without running it.
_NATIVE_COAGULATION_RATE_HOOKS = {
    name: getattr(Coagulation, name)
    for name in (
        "rate",
        "_rate_box",
        "_box_worker",
        "_validate_batch",
        "_validate_gas_schema",
    )
}


class WallLoss(_NativeBatchRunnable):
    """Apply wall loss strategy to aerosol particles.

    Supports discrete, continuous PDF, and particle-resolved distributions via
    the configured wall loss strategy. The total ``time_step`` is split across
    ``sub_steps``. Native strategies reject oversized steps before writing;
    the runnable clamps concentrations after successful strategy delegation.

    Example:
        >>> import particula as par
        >>> strategy = par.dynamics.SphericalWallLossStrategy(
        ...     wall_eddy_diffusivity=0.001,
        ...     chamber_radius=0.5,
        ...     distribution_type="discrete",
        ... )
        >>> wall_loss = par.dynamics.WallLoss(
        ...     wall_loss_strategy=strategy,
        ... )
        >>> _ = wall_loss.execute(aerosol, time_step=1.0, sub_steps=2)
    """

    _strategy_attribute = "wall_loss_strategy"
    _namespace = "wall_loss"

    def __init__(
        self,
        wall_loss_strategy: WallLossStrategy,
        *,
        algorithm_mode: str = "optimized",
        statistical_survival="expected",
    ):
        """Bind the chamber strategy, algorithm mode, and survival law.

        Args:
            wall_loss_strategy: Chamber geometry and effective loss coefficient.
            algorithm_mode: Implementation mode: ``"optimized"`` (default,
                per-box gas transport reuse, fused expected survival, and
                block-cooperative sink reduction) or ``"reference"`` (textbook
                per-slot implementation for auditing and A/B benchmarking).
            statistical_survival: "expected" for continuous physical weights or
                "binomial" for independent survival of integral flank counts.
        """
        from particula.dynamics.statistical_loss import validate_survival

        self.wall_loss_strategy = wall_loss_strategy
        self.algorithm_mode = _validate_algorithm_mode(algorithm_mode)
        self.statistical_survival = validate_survival(statistical_survival)
        self.last_statistical_sink = None

    def execute(
        self, aerosol, time_step, sub_steps=1, *, context=None, time=0.0
    ):
        """Advance chamber survival and publish statistical sink totals."""
        from particula.box_process import validate_time
        from particula.dynamics.statistical_loss import execute_statistical_loss
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            validate_time(time)
            return execute_statistical_loss(
                self, aerosol, time_step, sub_steps, context
            )
        return super().execute(
            aerosol, time_step, sub_steps, context=context, time=time
        )

    def rate(self, aerosol):
        """Return native slot rates or statistical number loss per box."""
        from particula.dynamics.statistical_loss import (
            get_statistical_loss_rate,
        )
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            return get_statistical_loss_rate(self, aerosol)
        return super().rate(aerosol)

    def _clamp_non_negative(self, particle: ParticleData) -> None:
        """Clamp particle concentrations to non-negative values.

        Args:
            particle: Particle object whose concentration is clipped in place.
        """
        np.maximum(particle.population, 0.0, out=particle.population)

    def _execute_box(
        self,
        aerosol: Aerosol,
        time_step: float,
        sub_steps: int = 1,
    ) -> Aerosol:
        """Apply wall loss over the provided time step.

        Concentrations are clamped to remain non-negative after each
        sub-step.

        Args:
            aerosol: Aerosol instance to update.
            time_step: Total simulation interval in seconds.
            sub_steps: Number of internal steps used to split ``time_step``.

        Returns:
            Aerosol with updated particle concentrations.
        """
        if not isinstance(aerosol, Aerosol):
            raise TypeError("WallLoss requires a native Aerosol")
        duration = _native_duration(time_step, sub_steps)
        for _ in range(sub_steps):
            particles, _, temperature, pressure = _native_process_state(aerosol)
            result = self.wall_loss_strategy.step(
                particle=particles,
                temperature=temperature,
                pressure=pressure,
                time_step=duration,
            )
            if result is not particles:
                raise ValueError("Native wall loss must retain its container.")
            self._clamp_non_negative(particles)
        return aerosol

    def _rate_box(self, aerosol: Aerosol) -> Any:
        """Return the wall loss rate for the aerosol particles.

        Args:
            aerosol: Aerosol instance containing particles to evaluate.

        Returns:
            Array of wall loss rates matching the particle representation.
        """
        if not isinstance(aerosol, Aerosol):
            raise TypeError("WallLoss requires a native Aerosol")
        particles, _, temperature, pressure = _native_process_state(aerosol)
        return self.wall_loss_strategy.rate(
            particle=particles,
            temperature=temperature,
            pressure=pressure,
        )


class Dilution(_NativeBatchRunnable):
    """Apply a dilution strategy over one or more equal substeps.

    Each substep delegates aerosol mutation to the configured strategy. The
    runnable preserves the input aerosol identity and ignores a strategy's
    return value. When configured with the public ``DilutionStrategy``, it
    validates concrete aerosol state before its first delegated substep, so
    malformed state cannot permit a partial multi-substep update. Compatible
    custom strategies retain generic equal-substep delegation and own their
    validation and atomicity.

    Args:
        dilution_strategy: Public ``DilutionStrategy`` or a compatible custom
            strategy that reports particle-number rates and applies aerosol
            dilution steps.
    """

    _strategy_attribute = "dilution_strategy"
    _namespace = "dilution"

    def _publish_batch(self, aerosol, candidate, writers):
        """Derive retired slots from net loss across the staged boxes."""
        from particula._cpu_batch import arrays

        staged = arrays(candidate)
        _commit_native_dilution(
            aerosol, {name: staged[name] for name in writers}
        )

    def _advance_box(self, aerosol, time_step):
        """Account once for net loss, including overridden strategy steps."""
        deferred = aerosol.fields._defer_dilution_removal
        previous = deferred[0]
        deferred[0] = True
        try:
            return super()._advance_box(aerosol, time_step)
        finally:
            deferred[0] = previous

    def execute(self, aerosol, time_step, sub_steps=1, *, context=None):
        """Batch native dilution or delegate to a custom strategy.

        A nested native runnable cannot take over an active box's additive
        removal ledger. Delegate to a strategy step inside an override.
        """
        from particula.dynamics.statistical_loss import execute_statistical_loss
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            return execute_statistical_loss(
                self, aerosol, time_step, sub_steps, context
            )
        if isinstance(self.dilution_strategy, DilutionStrategy):
            if (
                isinstance(aerosol, Aerosol)
                and aerosol.fields.transaction_arrays()
                and np.any(aerosol.fields._defer_dilution_removal)
            ):
                raise ValueError(
                    "A nested Dilution would record tracer removal twice. "
                    "Delegate to strategy.step on the active box instead."
                )
            return super().execute(
                aerosol, time_step, sub_steps, context=context
            )
        require_layout(aerosol)
        if context is not None:
            raise TypeError("custom dilution strategies do not support context")
        return self._execute_box(aerosol, time_step, sub_steps)

    def rate(self, aerosol):
        """Return native batched rates or the custom strategy's own result."""
        from particula.dynamics.statistical_loss import (
            get_statistical_loss_rate,
        )
        from particula.particles.statistical_particle_data import (
            StatisticalParticleData,
        )

        if isinstance(aerosol, Aerosol) and isinstance(
            aerosol.particles, StatisticalParticleData
        ):
            return get_statistical_loss_rate(self, aerosol)
        if isinstance(self.dilution_strategy, DilutionStrategy):
            return super().rate(aerosol)
        require_layout(aerosol)
        return self._rate_box(aerosol)

    def __init__(
        self,
        dilution_strategy: DilutionStrategyProtocol,
        *,
        algorithm_mode: str = "optimized",
        statistical_survival="expected",
    ):
        """Initialize the dilution runnable.

        Args:
            dilution_strategy: Public dilution strategy or compatible custom
                strategy for native aerosol data.
            algorithm_mode: Implementation mode: ``"optimized"`` (default,
                fused expected survival and block-cooperative sink reduction)
                or ``"reference"`` (textbook implementation).
            statistical_survival: "expected" for fractional survival or
                "binomial" for independent physical-member survival.
        """
        from particula.dynamics.statistical_loss import validate_survival

        self.dilution_strategy = dilution_strategy
        self.algorithm_mode = _validate_algorithm_mode(algorithm_mode)
        self.statistical_survival = validate_survival(statistical_survival)
        self.last_statistical_sink = None

    def _rate_box(self, aerosol: Aerosol) -> float | NDArray[np.float64]:
        """Delegate particle-number dilution-rate evaluation to the strategy.

        Args:
            aerosol: Aerosol whose particle concentration is evaluated.

        Returns:
            Particle-number concentration rate [1/(m³ s)] with the scalar or
            array shape returned by the strategy.
        """
        return self.dilution_strategy.rate(aerosol)

    def _execute_box(
        self,
        aerosol: Aerosol,
        time_step: float | np.number,
        sub_steps: int | np.integer = 1,
    ) -> Aerosol:
        """Apply dilution as equal, sequential substeps over a total duration.

        The runnable validates the total duration and substep count before
        calling the strategy. A ``DilutionStrategy`` validates and executes one
        preflight before the first equal native substep. Each substep is atomic;
        prior successful steps persist if a later step fails.
        Custom strategies are not inspected and retain equal-substep delegation
        with responsibility for aerosol validation, mutation, and atomicity.

        Args:
            aerosol: Aerosol to mutate in place.
            time_step: Total elapsed time [s], finite and nonnegative.
            sub_steps: Positive count of equal internal dilution steps.

        Returns:
            The identical, mutated aerosol instance.

        Raises:
            ValueError: If ``sub_steps`` is not a positive integer,
                ``time_step`` is nonfinite, negative, or nonscalar, or
                supported concrete aerosol state is invalid.
            TypeError: If ``time_step`` is not numeric or a required supported
                concrete aerosol value is not numeric.
        """
        if (
            isinstance(sub_steps, bool)
            or not isinstance(sub_steps, (int, np.integer))
            or sub_steps <= 0
        ):
            raise ValueError("sub_steps must be a positive integer.")

        validated_time_step = _validate_nonnegative_scalar(
            time_step,
            "time_step",
        )
        if isinstance(self.dilution_strategy, DilutionStrategy):
            self.dilution_strategy._preflight(aerosol, validated_time_step)
        sub_step_time_step = validated_time_step / sub_steps
        for _ in range(sub_steps):
            self.dilution_strategy.step(aerosol, sub_step_time_step)
        return aerosol
