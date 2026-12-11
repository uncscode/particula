"""Handoff between one statistical aerosol box and the wet rising-parcel law."""

import numpy as np

from particula.aerosol import Aerosol
from particula.aerosol_validation import validate_aerosol_structure
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
    _validate_statistical_water_index,
)
from particula.dynamics.multivapor_parcel import (
    RD,
    MultiVaporParcelInitialState,
    MultiVaporParcelTrajectory,
    ParcelVapor,
)
from particula.gas import EnvironmentData, GasData
from particula.particles.activity_strategies import ActivityStrategy
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)
from particula.util.constants import GAS_CONSTANT


def _bind_parcel_layout(
    particles, vapors, water_index, flank_intervals, quadrature
):
    """Select and bind parcel quadrature within the 32 MiB dense ROS3 cap."""
    if quadrature not in ("auto", "flank", "subgroup", "row"):
        raise ValueError(
            "quadrature must be 'auto', 'flank', 'subgroup', or 'row'"
        )
    if quadrature == "auto":
        if flank_intervals > 1:
            quadrature = "flank"
        else:
            # Stay well below the 32 MiB dense parcel ROS3 Jacobian cap
            # (n <= 2048 -> target n <= 1536, ~18 MiB). Resident ROS3 allocates
            # coordinates for every declared vapor lane, including disabled.
            total_vapors = max(1, len(vapors))
            node_budget = (1536 - 2) // total_vapors
            layout_try, nodes_try = (
                StatisticalCondensationLayout.from_particles(
                    particles,
                    water_index=water_index,
                    flank_intervals=flank_intervals,
                    quadrature="flank",
                )
            )
            if nodes_try.n_particles <= node_budget:
                return layout_try, nodes_try
            quadrature = (
                "subgroup"
                if len(particles.boxes[0].packet["count"]) <= node_budget
                else "row"
            )
    return StatisticalCondensationLayout.from_particles(
        particles,
        water_index=water_index,
        flank_intervals=flank_intervals,
        quadrature=quadrature,
    )


class StatisticalParcelHandoff:
    """Bind statistical flanks to physical classes of one closed wet parcel.

    Pass `initial` to `run_parcel` and pass its trajectory back to
    `aerosol_at` for an owned statistical snapshot. Each quadrature node
    carries a physical count, individual material masses and liquid water.
    The parcel integrator owns the pressure, temperature and vapor feedback.

    Attributes:
        initial: Wet multi-vapor initial state with finite gas reservoirs.
    """

    def __init__(
        self,
        aerosol: Aerosol[StatisticalParticleData],
        *,
        vapors: tuple[ParcelVapor, ...],
        activity_strategy: ActivityStrategy,
        flank_intervals: int = 1,
        quadrature: str = "auto",
        height: float = 0.0,
        surface_tension: float = 0.072,
    ):
        """Bind the parcel and infer dry-air mass from its initial gas law.

        Args:
            aerosol: One statistical box with pressure (Pa), temperature (K),
                volume (m³) and gas mass concentrations (kg/m³). The gas law
                determines humidity from the finite inventories.
            vapors: One entry per gas, in the native gas order with matching
                molar mass and partitioning flag. The vapor named `water`
                determines the liquid-water material lane. The remaining
                material lanes follow the statistical dry-species order.
            activity_strategy: Activity model for that wet material order.
            flank_intervals: Minimum integration intervals per fitted flank.
            height: Initial height (m).
            surface_tension: Constant liquid surface tension (N/m).

        Raises:
            ValueError: The layout, gas bindings or gas law is incompatible.
            TypeError: The supplied population is not statistical.
        """
        particles = aerosol.particles
        if not isinstance(particles, StatisticalParticleData):
            raise TypeError(
                "rising-parcel handoff requires statistical particles"
            )
        if particles.n_boxes != 1 or aerosol.fields.specs:
            raise ValueError(
                "provide one statistical box without extension fields"
            )
        gas = aerosol.gas
        environment = aerosol.environment
        validate_aerosol_structure(particles, gas, environment)
        if (
            gas.concentration.dtype != np.float64
            or gas.molar_mass.dtype != np.float64
        ):
            raise ValueError(
                "parcel gas concentration and molar mass must be float64"
            )
        if gas.partitioning.dtype != np.bool_:
            raise ValueError("parcel gas partitioning must have boolean dtype")
        vapors = tuple(vapors)
        names = [vapor.name for vapor in vapors]
        if names != list(gas.name) or names.count("water") != 1:
            raise ValueError(
                "parcel vapors must match gas order and include water"
            )
        molar_mass = np.array([vapor.molar_mass for vapor in vapors])
        if not np.array_equal(gas.molar_mass, molar_mass) or not np.array_equal(
            gas.partitioning, [vapor.enabled for vapor in vapors]
        ):
            raise ValueError("parcel vapor properties disagree with native gas")
        pressure = environment.pressure[0]
        temperature = environment.temperature[0]
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("parcel temperature must be positive and finite")
        volume = particles.volume[0]
        gas_constants = GAS_CONSTANT / molar_mass
        dry_pressure = pressure - temperature * (
            gas.concentration[0] @ gas_constants
        )
        if not np.isfinite(dry_pressure) or dry_pressure <= 0:
            raise ValueError("parcel dry-air partial pressure must be positive")
        dry_air_mass = dry_pressure * volume / (RD * temperature)
        water_index = vapors[names.index("water")].material_index
        _validate_statistical_water_index(activity_strategy, water_index)
        self._layout, self._nodes = _bind_parcel_layout(
            particles, vapors, water_index, flank_intervals, quadrature
        )
        materials = list(particles.species)
        materials.insert(water_index, "water")
        self.initial = MultiVaporParcelInitialState(
            masses=self._nodes.masses[0],
            number=self._nodes.population[0],
            vapor=gas.concentration[0] * volume / dry_air_mass,
            material_names=tuple(materials),
            density=self._nodes.density,
            vapors=vapors,
            activity_strategy=activity_strategy,
            pressure=pressure,
            temperature=temperature,
            dry_air_mass=dry_air_mass,
            height=height,
            surface_tension=surface_tension,
        )

        validate_names = getattr(
            activity_strategy, "validate_material_names", None
        )
        if validate_names is not None:
            validate_names(self.initial.material_names)

    def aerosol_at(
        self, trajectory: MultiVaporParcelTrajectory, sample: int
    ) -> Aerosol[StatisticalParticleData]:
        """Restore an accepted sample with parcel-local volume and humidity.

        Args:
            trajectory: Output of the wet parcel solver for this binding.
            sample: Time-index into that trajectory, including negative indices.

        Returns:
            Owned statistical aerosol with conserved physical counts, evolved
            particle composition and parcel clocks in seconds. Vapor mass
            concentrations (kg/m³) use the volume at the observation.
            Saturation ratios use each vapor's pure saturation pressure.

        Raises:
            ValueError: The trajectory belongs to another initial state.
        """
        if trajectory.initial is not self.initial:
            raise ValueError("trajectory belongs to another parcel handoff")
        nodes = self._nodes.copy()
        nodes.masses[0] = trajectory.masses[sample]
        particles = self._layout.restore(nodes, trajectory.time[sample])
        volume = trajectory.volume[sample]
        particles.volume[0] = volume
        temperature = trajectory.temperature[sample]
        vapors = self.initial.vapors
        molar_mass = np.array([vapor.molar_mass for vapor in vapors])
        gas_constants = GAS_CONSTANT / molar_mass
        concentration = (
            trajectory.vapor[sample] * self.initial.dry_air_mass / volume
        )
        saturation_pressure = np.array(
            [
                vapor.reference_pressure
                * np.exp(
                    vapor.latent_heat
                    / gas_constant
                    * (1 / vapor.reference_temperature - 1 / temperature)
                )
                for vapor, gas_constant in zip(
                    vapors, gas_constants, strict=True
                )
            ]
        )
        return Aerosol(
            particles=particles,
            gas=GasData(
                name=[vapor.name for vapor in vapors],
                molar_mass=molar_mass,
                concentration=concentration[None, :],
                partitioning=np.array([vapor.enabled for vapor in vapors]),
            ),
            environment=EnvironmentData(
                [temperature],
                [trajectory.pressure[sample]],
                (
                    concentration
                    * gas_constants
                    * temperature
                    / saturation_pressure
                )[None, :],
            ),
        )
