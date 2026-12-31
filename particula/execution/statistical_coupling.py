"""Shared process controls and restart data for statistical boxes."""

from dataclasses import astuple, dataclass, replace

import numpy as np

from particula._citation_guard import unqualified
from particula.aerosol import Aerosol
from particula.dynamics.chemistry.process import GasChemistry
from particula.dynamics.chemistry.statistical import (
    StatisticalChemistry,
    _validate_state,
)
from particula.dynamics.ions.statistical import (
    StatisticalIonInventory,
    _validate_inputs,
    advance_statistical_ions,
)
from particula.dynamics.particle_process import (
    Coagulation,
    Dilution,
    MassCondensation,
    Nucleation,
    WallLoss,
)
from particula.dynamics.statistical_loss import _attenuate, validate_process
from particula.execution._nucleation_saturation import (
    nucleation_provider,
    refresh_saturation,
)
from particula.execution.cpu_configuration import NATIVE_PROCESSES
from particula.particles.statistical_archive import (
    _pack_statistical_state,
    _unpack_statistical_state,
)
from particula.particles.statistical_exchange import StatisticalExchange


def _check_material_writers(process, ions, particles):
    """Protect attached ion lanes from other material sources and sinks."""
    if type(process) is StatisticalChemistry:
        reactions = process.bound.reactions
        targets = {
            lane - len(reactions.gas_names) for lane in reactions.indices
        }
    elif type(process) is MassCondensation:
        water = process.statistical_water_index
        if water is None:
            water = particles.n_species
        mapping = process.condensation_strategy.species_map
        if mapping is None:
            raise ValueError("statistical condensation requires a species map")
        targets = {
            lane - int(lane > water)
            for _, lane in mapping.gas_to_particle
            if lane != water
        }
    elif type(process) is Nucleation:
        targets = {
            lane
            for _, lane in process.source_config.species_map.gas_to_particle
        }
    else:
        return
    if targets.intersection(ions.columns):
        raise ValueError("attached ion material columns must remain reserved")


def _can_change_precursor(process, gas, lane):
    """Check configured gas writes without advancing the saved cycle."""
    if type(process) is MassCondensation:
        strategy = process.condensation_strategy
        mapping = strategy.species_map
        skipped = strategy.skip_partitioning_indices
        return (
            strategy.update_gases
            and mapping is not None
            and gas.partitioning[lane]
            and (skipped is None or lane not in skipped)
            and any(index == lane for index, _ in mapping.gas_to_particle)
        )
    if type(process) is Dilution:
        return process.dilution_strategy.coefficient > 0
    if type(process) is Nucleation:
        strategy = process.source_config.strategy
        return (
            strategy.coefficient > 0
            and strategy.survival_factor > 0
            and strategy.injection_composition.molecule_counts[lane] > 0
        )
    if type(process) is GasChemistry:
        bound = process.bound
        active = np.any(bound.stoichiometry, axis=0)
        return lane in np.asarray(bound.indices)[active]
    if type(process) is StatisticalChemistry:
        return np.any(np.asarray(process.bound.reactions.net)[:, lane])
    return False


def _validate_leaf(process, state, *, previous):
    """Run native admission checks before the first candidate is advanced."""
    if type(process) not in (
        *NATIVE_PROCESSES,
        GasChemistry,
        StatisticalChemistry,
    ):
        raise TypeError("unsupported statistical CPU process")
    if type(process) is StatisticalChemistry:
        process.bound.validate_materials(state.particles)
    elif type(process) in (Dilution, WallLoss):
        validate_process(process)
    elif type(process) is Coagulation:
        from particula.dynamics.coagulation.statistical_coagulation import (
            _validate_inputs as validate_collision,
        )

        validate_collision(process, state)
    elif type(process) is Nucleation:
        from particula.dynamics.nucleation.statistical_source import (
            validate_statistical_source,
        )

        lane = process.source_config.precursor_index
        validate_statistical_source(
            process,
            state.particles,
            state.gas,
            state.environment,
            domain_only=True,
            defer_saturation=not process.prescribed_saturation,
            defer_precursor=lane < state.gas.n_species
            and any(
                _can_change_precursor(earlier, state.gas, lane)
                for earlier in previous
            ),
        )


def _validate_saturation(processes, refresh_available):
    """Check all chemistry and source dependencies before splitting a cycle."""
    from particula.execution.prepared_updates import (
        validate_saturation_dependencies,
    )

    nucleation_provider(processes, prepared=refresh_available)
    if refresh_available:
        return
    chemistry = [
        process._process if type(process) is StatisticalChemistry else process
        for process in processes
        if type(process) in (GasChemistry, StatisticalChemistry)
    ]
    validate_saturation_dependencies(
        chemistry,
        native_reader=False,
        native_writer=any(
            type(process) in (Dilution, Nucleation) for process in processes
        ),
    )


def _advance_clocks(particles, clocks, duration):
    """Reject a positive physical step lost to overflow or roundoff."""
    for box, start in zip(particles.boxes, clocks, strict=True):
        box.clock = start + duration
        if not np.isfinite(box.clock) or box.clock <= start:
            raise ValueError("statistical cycle clock cannot advance")


@dataclass(frozen=True)
class StatisticalIonConfig:
    """Optional LF2013 ion step after the ordered aerosol processes.

    Attributes:
        production_rate: Ion pairs per cubic metre per second.
        recombination: Opposite-ion coefficient in m³/s.
        cleanup: Export neutral pairs after recombination.
        omitted: Repulsive-rate policy, reject, lower or upper.
        max_events: Maximum accepted events in each box per interval.
        algorithm_mode: Implementation mode: ``"optimized"`` (default, cached
            per-slot radii and attachment rates with block-cooperative prefix
            evaluation) or ``"reference"`` (textbook per-event recomputation).
    """

    production_rate: float = 0.0
    recombination: float = 1.7e-12
    cleanup: bool = False
    omitted: str = "reject"
    max_events: int = 1024
    algorithm_mode: str = "optimized"

    def __post_init__(self):
        """Validate algorithm_mode immediately at construction."""
        if not isinstance(
            self.algorithm_mode, str
        ) or self.algorithm_mode not in ("optimized", "reference"):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )


@dataclass(frozen=True)
class StatisticalCoupling:
    """End-of-cycle physics for native CPU and prepared statistical runs.

    Attributes:
        ions: Optional free positive, negative and neutral inventories.
        kinetics: Optional kinetic controls. Without kinetics, free pools
            still undergo dilution and transport.
        exchange: Optional simultaneous transfer between physical box IDs.
    """

    ions: StatisticalIonInventory | None = None
    kinetics: StatisticalIonConfig | None = None
    exchange: StatisticalExchange | None = None

    def validate(
        self,
        state,
        processes,
        duration,
        *,
        refresh_available=False,
        resuming=False,
    ):
        """Validate the complete cycle before execution or restart.

        Args:
            state: Native aerosol with statistical particles.
            processes: Ordered process leaves for one repeating cycle.
            duration: Physical step length in seconds.
            refresh_available: Whether the executor will recompute saturation
                from gas and temperature before consumers run.
            resuming: Restore an accepted CPU cycle whose gas may change
                before the next nucleation rate evaluation.
        """
        if type(state) is not Aerosol:
            raise TypeError("statistical execution requires a native Aerosol")
        _validate_state(state)
        for index, process in enumerate(processes):
            _validate_leaf(
                process, state, previous=processes[:index] if resuming else ()
            )
        _validate_saturation(processes, refresh_available)
        if self.ions is not None:
            if type(self.ions) is not StatisticalIonInventory:
                raise TypeError("expected a statistical ion inventory")
            self.ions.validate(state.particles)
            for process in processes:
                _check_material_writers(process, self.ions, state.particles)
        if self.kinetics is not None:
            if (
                type(self.kinetics) is not StatisticalIonConfig
                or self.ions is None
            ):
                raise ValueError(
                    "ion kinetics require a bound inventory and controls"
                )
            _validate_inputs(
                state,
                self.ions,
                self.kinetics.production_rate,
                self.kinetics.recombination,
                self.kinetics.cleanup,
                self.kinetics.omitted,
                self.kinetics.max_events,
            )
        if self.exchange is not None:
            if type(self.exchange) is not StatisticalExchange:
                raise TypeError("expected a statistical exchange")
            self.exchange.matrix(state.particles.box_ids, duration)

    def identity(self, particles):
        """Freeze physical identities and controls independently of counts."""
        kinetics = None
        if self.kinetics is not None:
            raw = astuple(self.kinetics)
            kinetics = (
                raw[:-1] if self.kinetics.algorithm_mode == "optimized" else raw
            )
        return (
            particles.box_ids,
            particles.species,
            tuple(map(int, particles.boxes[0].packet["registry"])),
            self.ions.columns if self.ions is not None else None,
            kinetics,
            self.exchange.edges if self.exchange is not None else None,
        )

    @staticmethod
    def _retain_chemistry_ranks(particles, processes):
        """Decode all ranks before an earlier operator can coarsen them."""
        from particula.particles._statistical.condensation_shape import (
            _get_condensation_shape,
        )

        if len(processes) > 1 and any(
            type(process) is StatisticalChemistry for process in processes
        ):
            for box in particles.boxes:
                box.packet = _get_condensation_shape(box.packet, max_ranks=None)

    @unqualified
    def advance(self, state, processes, context, duration, time):
        """Advance a staged aerosol through one ordered split cycle.

        Each operator sees the starting particle clocks. The clocks advance
        once by the cycle duration, except for gas-only chemistry without
        ion kinetics or exchange, which leaves particle clocks unchanged.

        Args:
            state: Candidate aerosol mutated in place, including particle
                counts, random counters, gas concentrations and masses.
            processes: Ordered processes to apply before ions and exchange.
            context: Execution context passed to each process.
            duration: Cycle duration in seconds.
            time: Absolute cycle start time in seconds.

        Returns:
            A coupling with updated ion pools to publish together with
            the staged aerosol after validation.
        """
        particles = state.particles
        self._retain_chemistry_ranks(particles, processes)
        clocks = tuple(box.clock for box in particles.boxes)
        ions = self.ions
        provider = nucleation_provider(processes)
        for process in processes:
            refresh_saturation(state, provider, process)
            options = {} if type(process) is Dilution else {"time": time}
            if (
                process.execute(state, duration, context=context, **options)
                is not state
            ):
                raise ValueError("statistical process replaced native state")
            for box, start in zip(particles.boxes, clocks, strict=True):
                box.clock = start
            if type(process) is Dilution and ions is not None:
                ions = replace(
                    ions,
                    counts=_attenuate(
                        ions.counts, validate_process(process) * duration
                    ),
                )
        refresh_saturation(state, provider)
        if self.kinetics is not None:
            ions = advance_statistical_ions(
                state, ions, duration, **vars(self.kinetics)
            ).inventory
        if self.exchange is not None:
            ions = self.exchange.apply(particles, duration, ions)
        if (
            self.kinetics is not None
            or self.exchange is not None
            or any(type(process) is not GasChemistry for process in processes)
        ):
            _advance_clocks(particles, clocks, duration)
        _validate_state(state)
        if ions is not None:
            ions.validate(particles)
        return replace(self, ions=ions)

    def pack(self, state):
        """Detach buffers, random streams, ion pools and forcing for disk."""
        header, arrays = _pack_statistical_state(state.particles.copy())
        return (
            tuple(header.items()),
            tuple(arrays.items()),
            state.gas.copy(),
            state.environment.copy(),
            self.ions.counts.copy() if self.ions is not None else None,
        )

    @classmethod
    def unpack(cls, saved, identity):
        """Rebind physical pools to the saved box and material identities."""
        header, arrays, gas, environment, counts = saved
        particles = _unpack_statistical_state(dict(header), dict(arrays))
        state = Aerosol(
            particles=particles, gas=gas.copy(), environment=environment.copy()
        )
        ids, species, registry, columns, kinetics, edges = identity
        if (counts is None) != (columns is None):
            raise ValueError("statistical checkpoint ion inventory differs")
        result = cls(
            StatisticalIonInventory(
                columns, counts.copy(), ids, registry, species
            )
            if counts is not None
            else None,
            StatisticalIonConfig(*kinetics) if kinetics is not None else None,
            StatisticalExchange(edges) if edges is not None else None,
        )
        if result.identity(particles) != identity:
            raise ValueError("statistical checkpoint identities differ")
        return state, result
