"""Gas-coupled bulk chemistry on weighted statistical particle endpoints.

Each distinct endpoint carries its own member composition. Counts convert
per-member uptake (mol/s) to a shared gas tendency (mol/m³ air/s) through
the native resolved chemistry equations. No diagnostic redraw is involved.
"""

from dataclasses import dataclass

import numpy as np

from particula import _cpu_batch
from particula.aerosol import Aerosol
from particula.aerosol_validation import validate_aerosol_structure
from particula.box_process import validate_time
from particula.dynamics.chemistry.process import _DEFAULT_SOLVER
from particula.dynamics.chemistry.resolved import ResolvedChemistry
from particula.dynamics.chemistry.resolved_binding import ResolvedBinding
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
    _validate_gas_writer,
)
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)
from particula.runnable import RunnableABC, _bind_cycle_clocks


def _validate_state(aerosol):
    """Check statistical geometry, shared box dimensions and gas precision."""
    if not isinstance(aerosol.particles, StatisticalParticleData):
        raise TypeError(
            "statistical chemistry requires StatisticalParticleData"
        )
    validate_aerosol_structure(
        aerosol.particles, aerosol.gas, aerosol.environment
    )
    aerosol.particles.validate_representation()
    if aerosol.gas.concentration.dtype != np.float64:
        raise ValueError(
            "statistical chemistry requires float64 gas concentrations"
        )
    if aerosol.fields.specs:
        raise NotImplementedError(
            "statistical chemistry has no extension-field projection"
        )


@dataclass(frozen=True)
class StatisticalBinding:
    """Reaction tables and stable dry material identities in solver order.

    Attributes:
        reactions: Shared reaction tables with liquid water in the last lane.
        species: Ordered dry species names.
        registry: Stable dry material identifiers in the same order.
    """

    reactions: ResolvedBinding
    species: tuple[str, ...]
    registry: tuple[int, ...]

    @classmethod
    def create(cls, mechanism, aerosol, particle_columns, gas_overrides):
        """Bind reaction metadata independently of row occupancy.

        Args:
            mechanism: Version-two reaction mechanism.
            aerosol: Initial statistical aerosol with gas in kg/m³.
            particle_columns: Mechanism material IDs mapped into wet columns.
            gas_overrides: Optional gas IDs mapped to simulation names.

        Returns:
            Immutable binding reusable after particle admission or regrouping.
        """
        _validate_state(aerosol)
        particles = aerosol.particles
        reactions = ResolvedBinding.from_materials(
            mechanism,
            aerosol.gas,
            np.r_[particles.density, 1000.0],
            particle_columns,
            gas_overrides,
        )
        return cls(
            reactions,
            tuple(particles.species),
            tuple(map(int, particles.boxes[0].packet["registry"])),
        )

    def validate_materials(self, particles):
        """Require the dry material order used when the mechanism was bound.

        Args:
            particles: Validated statistical population, including its registry.
        """
        if (
            tuple(particles.species) != self.species
            or tuple(particles.boxes[0].packet["registry"]) != self.registry
        ):
            raise ValueError(
                "statistical material order changed, rebind chemistry"
            )


class StatisticalChemistry(RunnableABC):
    """Integrate bulk reactions and reactive uptake on distinct shape nodes.

    NumPy and coupled mechanisms share one RK23 controller per box.
    Prepared bulk-only mechanisms integrate endpoints independently.
    Storage grows linearly with the distinct positive endpoints. All fitted
    ranks participate, including ranks with identical size but different
    reactant concentrations.
    """

    _namespace = "statistical_chemistry"

    def __init__(
        self,
        bound: StatisticalBinding,
        solver=_DEFAULT_SOLVER,
        *,
        algorithm_mode="optimized",
    ):
        """Configure weighted chemistry with prescribed parcel temperature.

        Args:
            bound: Material mapping from ReactionMechanism.bind_statistical.
            solver: RK23 controls with a scalar molar absolute tolerance.
            algorithm_mode: ``"optimized"`` (default, block-cooperative FSAL
                RK23 on GPU) or ``"reference"`` (single-thread-per-box RK23).
        """
        if not isinstance(bound, StatisticalBinding):
            raise TypeError("expected a statistical chemistry binding")
        if not isinstance(algorithm_mode, str) or algorithm_mode not in (
            "optimized",
            "reference",
        ):
            raise ValueError(
                "algorithm_mode must be 'optimized' or 'reference'"
            )
        self.bound = bound
        self.algorithm_mode = algorithm_mode
        self._process = ResolvedChemistry(
            bound.reactions, solver, algorithm_mode=algorithm_mode
        )
        # Keep the statistical endpoint solver's uptake-only compensation.
        self._process._compensate_bulk = False

    def execute(
        self, aerosol, time_step, sub_steps=1, *, context=None, time=0.0
    ):
        """Advance the gas and particle inventories together across all boxes.

        Args:
            aerosol: Native statistical aerosol, updated in place.
            time_step: Total duration in seconds.
            sub_steps: Number of equal sequential intervals.
            context: Optional native CPU execution context.
            time: Initial physical time in seconds.

        Returns:
            Original aerosol with all successful substeps committed. A failed
            substep leaves every box at the previous accepted boundary.
        """
        duration = _cpu_batch.duration(time_step, sub_steps)
        start = validate_time(time)
        validate_time(start + float(time_step))
        _validate_state(aerosol)
        particles = aerosol.particles
        self.bound.validate_materials(particles)
        writes_gas = "gas.concentration" in self._process.writes
        if writes_gas:
            _validate_gas_writer(aerosol)
        layout, nodes = StatisticalCondensationLayout.from_particles(
            particles, quadrature="rank"
        )
        split = _bind_cycle_clocks(aerosol, layout, "chemistry")
        staged = Aerosol(
            particles=nodes,
            gas=aerosol.gas.copy(),
            environment=aerosol.environment.copy(),
        )
        for step in range(sub_steps):
            self._process.execute(
                staged, duration, context=context, time=start + step * duration
            )
            if not duration:
                return aerosol
            restored = layout.restore(
                nodes, (step + 1) * duration, allow_retirement=False
            )
            if not split and any(
                box.clock <= previous.clock
                for box, previous in zip(
                    restored.boxes, particles.boxes, strict=True
                )
            ):
                raise ValueError("statistical chemistry clock cannot advance")
            if writes_gas:
                np.copyto(aerosol.gas.concentration, staged.gas.concentration)
            particles.boxes = restored.boxes
        return aerosol
