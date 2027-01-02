"""Non-executable identity for supported native CPU configurations.

GPU plans intentionally impose GPU-specific support limits. CPU restart uses
an exact signature of known CPU physics objects instead. The signature is data
only: callers supply the actual strategy when resuming, and no type named in a
file is imported or instantiated. Unknown custom physics is rejected.
"""

import numpy as np

from particula.dynamics import (
    BrownianCoagulationStrategy,
    ChargedCoagulationStrategy,
    Coagulation,
    CombineCoagulationStrategy,
    CoulombDyachkov2007KernelStrategy,
    CoulombGatti2008KernelStrategy,
    CoulombGopalakrishnan2012KernelStrategy,
    CoulumbChahl2019KernelStrategy,
    Dilution,
    HardSphereKernelStrategy,
    MassCondensation,
    MassMobility,
    Nucleation,
    SedimentationCoagulationStrategy,
    TurbulentDNSCoagulationStrategy,
    TurbulentShearCoagulationStrategy,
    VanDerWaalsCoagulationStrategy,
    WallLoss,
)
from particula.dynamics.condensation import condensation_strategies as cs
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.dilution import DilutionStrategy
from particula.dynamics.nucleation import nucleation_strategies as ns
from particula.dynamics.nucleation.nucleation_configuration import (
    NucleationSourceConfig,
)
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.dynamics.particle_process import NucleationCommitConfig
from particula.dynamics.wall_loss import wall_loss_strategies as wl
from particula.execution.forcing import EnvironmentForcing
from particula.gas import latent_heat_strategies as lh
from particula.gas import vapor_pressure_strategies as vp
from particula.particles import activity_strategies as ac
from particula.particles import surface_strategies as su
from particula.particles.bulk_particle_data import BulkParticleData
from particula.particles.exhaustion import ExhaustionControls

NATIVE_PROCESSES = (
    MassCondensation,
    Coagulation,
    WallLoss,
    Dilution,
    Nucleation,
)

_CONFIGURATION_TYPES = (
    EnvironmentForcing,
    *NATIVE_PROCESSES,
    MassMobility,
    BrownianCoagulationStrategy,
    ChargedCoagulationStrategy,
    CombineCoagulationStrategy,
    SedimentationCoagulationStrategy,
    TurbulentDNSCoagulationStrategy,
    TurbulentShearCoagulationStrategy,
    VanDerWaalsCoagulationStrategy,
    HardSphereKernelStrategy,
    CoulombDyachkov2007KernelStrategy,
    CoulombGatti2008KernelStrategy,
    CoulombGopalakrishnan2012KernelStrategy,
    CoulumbChahl2019KernelStrategy,
    DilutionStrategy,
    wl.SphericalWallLossStrategy,
    wl.CylindricalWallLossStrategy,
    wl.RectangularWallLossStrategy,
    wl.CoupledCylindricalWallLossStrategy,
    wl.CoupledRectangularWallLossStrategy,
    wl.CoupledSphericalWallLossStrategy,
    wl.ChargedWallLossStrategy,
    NucleationSourceConfig,
    NucleationSpeciesMap,
    NucleationCommitConfig,
    ExhaustionControls,
    ns.ActivationNucleationStrategy,
    ns.KineticNucleationStrategy,
    ns.ClosedInterval,
    ns.NucleationValidityDomain,
    ns.InjectionComposition,
    ns.FormationMetadata,
    cs.CondensationIsothermal,
    cs.CondensationIsothermalStaggered,
    cs.CondensationLatentHeat,
    CondensationSpeciesMap,
    ac.ActivityIdealMass,
    ac.ActivityIdealMolar,
    ac.ActivityIdealVolume,
    ac.ActivityKappaParameter,
    ac.ActivityNonIdealBinary,
    ac.ActivityBAT,
    su.SurfaceStrategyMass,
    su.SurfaceStrategyMolar,
    su.SurfaceStrategyVolume,
    vp.ConstantVaporPressureStrategy,
    vp.AntoineVaporPressureStrategy,
    vp.ClausiusClapeyronStrategy,
    vp.WaterBuckStrategy,
    vp.TableVaporPressureStrategy,
    vp.ArblasterLiquidVaporPressureStrategy,
    vp.LiquidClausiusHybridStrategy,
    lh.ConstantLatentHeat,
    lh.LinearLatentHeat,
    lh.PowerLawLatentHeat,
)


def _spherical_settling(strategy, particles):
    """Validate bin alignment before eliding the spherical default."""
    factor = strategy.shape_factor
    if particles is not None and isinstance(factor, np.ndarray):
        if getattr(particles, "distribution_type", None) not in (
            "discrete",
            "continuous_pdf",
        ):
            raise ValueError("resolved particles require a scalar shape_factor")
        if factor.size != particles.n_particles:
            raise ValueError("shape_factor must have one value per bin")
    return np.all(np.asarray(factor) == 1)


def _excluded_attributes(value, particles=None):
    """Return transient or non-CPU attributes omitted from CPU identity."""
    # CPUExecutionContext owns stochastic draws, and latent energy is an
    # output diagnostic. Neither identifies the physical configuration.
    excluded = {
        "random_state",
        "random_generator",
        "last_latent_heat_energy",
    }
    if (
        type(value)
        in (
            su.SurfaceStrategyMass,
            su.SurfaceStrategyMolar,
            su.SurfaceStrategyVolume,
        )
        and value.surface_tension_table is not None
        and value.temperature_table is not None
    ):
        # Recomputed from the complete tables at every rate evaluation.
        excluded.add("surface_tension")
    if type(value) is vp.WaterBuckStrategy and value.phase == "auto":
        # The original temperature switch had no configuration attributes.
        excluded.add("_phase")
    if isinstance(
        value, (wl.WallLossStrategy, SedimentationCoagulationStrategy)
    ):
        if _spherical_settling(value, particles):
            excluded.add("_shape_factor")
    if type(value) is SedimentationCoagulationStrategy:
        if callable(value.collision_efficiency):
            raise TypeError(
                "CPU restart cannot identify a collision_efficiency callback"
            )
        # Keep the pre-option identities for both geometric settling laws.
        if value.collision_efficiency is None:
            excluded.add("_collision_efficiency")
        if (
            isinstance(value.settling_model, str)
            and value.settling_model == "stokes"
        ):
            excluded.add("settling_model")
    if type(value) in (WallLoss, Dilution, Nucleation):
        # Native NumPy CPU execution is identical across modes;
        # algorithm_mode only selects Warp/GPU kernels for these runnables.
        excluded.add("algorithm_mode")
    return excluded


def _freeze(value, *, particles=None, viscosity_override=False):
    """Represent configuration as data, without retaining live objects."""
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, np.generic):
        return _freeze(value.item())
    if type(value) is np.ndarray:
        if value.dtype.kind not in "biuf" or not np.all(np.isfinite(value)):
            raise ValueError("configuration arrays must be finite numeric data")
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if type(value) in (tuple, list):
        return tuple(_freeze(item, particles=particles) for item in value)
    if isinstance(value, ac.ActivityStrategy):
        from particula.particles.prepared_activity import provider_identity

        identity = provider_identity(value)
        if identity is not None:
            return _freeze(identity)
    if type(value) in _CONFIGURATION_TYPES:
        excluded = _excluded_attributes(value, particles)
        # Preserve the existing schema-2 keys even when a standalone
        # statistical call populated these transient ledgers.
        ledgers = {"last_statistical_sink", "last_statistical_source"}
        attributes = tuple(
            (
                name,
                None if name in ledgers else _freeze(item, particles=particles),
            )
            for name, item in sorted(vars(value).items())
            if name not in excluded
            # Preserve checkpoint identities for the exact collision process.
            and not (name == "statistical_max_batch_size" and item == 1)
            # Ungated sources retain their pre-option checkpoint identity.
            and not (
                name == "prescribed_saturation"
                and value.source_config.strategy.validity_domain.saturation
                is None
            )
            # Retain shared-factor checkpoint identities from before the option.
            and not (
                item is None
                and name
                in (
                    "heat_transition_factor",
                    "vapor_ventilation_factor",
                    "heat_ventilation_factor",
                )
            )
        )
        # Old checkpoints lack this marker. Their transport (including
        # any cached derivative) matches only an explicit viscosity run.
        if (
            isinstance(value, cs.CondensationStrategy)
            and not viscosity_override
        ):
            attributes += (("vapor_path", cs._VAPOR_PATH_MODEL),)
        return (type(value).__module__, type(value).__name__, attributes)
    raise TypeError(
        f"CPU restart has no configuration identity for {type(value).__name__}"
    )


def condensation_identity(strategy, *, dynamic_viscosity=None):
    """Retain all declared CPU transport, mapping and thermodynamic inputs."""
    return _freeze(strategy, viscosity_override=dynamic_viscosity is not None)


def cpu_process_identity(process, *, particles=None):
    """Retain native configuration without imposing GPU capability limits."""
    from particula.dynamics.chemistry.process import GasChemistry
    from particula.dynamics.chemistry.resolved import ResolvedChemistry
    from particula.dynamics.chemistry.statistical import StatisticalChemistry
    from particula.dynamics.optical_heating import OpticalHeating

    if isinstance(particles, BulkParticleData):
        # Direct layout admission alone cannot identify a restartable scheme.
        # Bulk strategies need explicit identities, including slotted controls.
        raise NotImplementedError("unsupported bulk_moment CPU process")
    if type(process) is StatisticalChemistry:
        return (
            "statistical_chemistry",
            process.bound.species,
            process.bound.registry,
            cpu_process_identity(process._process),
        )
    if type(process) in (GasChemistry, ResolvedChemistry, OpticalHeating):
        return (
            process.extension_id,
            process.version,
            process.name,
            process.configuration(),
        )
    if type(process) not in NATIVE_PROCESSES:
        raise TypeError("CPU restart requires a supported native runnable")
    return _freeze(process, particles=particles)
