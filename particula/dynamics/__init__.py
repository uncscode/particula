"""Provide public dynamics strategies, construction APIs, and runnables.

``Breakup`` divides discrete particles and accounts for unresolved fines.

Re-exports wall loss, dilution, condensation, and coagulation utilities,
strategies, builders, factories, and runnable processes for access through
:mod:`particula.dynamics`. Condensation exports include mass-transfer
helpers such as the thermal resistance factor. Neutral wall loss supports
spherical, rectangular, and upright cylindrical chambers. Charged wall loss
for spherical and rectangular chambers adds image-charge enhancement even at
zero wall potential and optional electric-field drift. Runnables include
``MassCondensation``, ``Coagulation``, ``WallLoss``, ``SurfaceParticleExchange``,
``Dilution``, and ``Nucleation``. ``DilutionStrategy`` and ``Dilution`` are
the supported dilution construction APIs. Low-level aerosol
mutation and finite-step helpers remain available only from the concrete
``particula.dynamics.dilution`` module. The separate CPU helper
``get_material_vapor_exchange_step`` exchanges one vapor with a material
whose stored mass stays outside the ventilated gas columns.

Nucleation exports provide the bounded public construction surface for immutable
activation and kinetic potential-rate strategies. ``NucleationSourceConfig``
selects one of those strategies and a precursor index. The CPU-only single-box
``Nucleation`` runnable and its immutable ``NucleationCommitConfig`` provide
the runnable execution process boundary. Nucleation uses equal sequential
substeps, preserves
the aerosol and backing-container identities, and provides atomicity per
attempted substep rather than for the whole call. Demand planning/source
transaction ``particle_source``
helpers remain concrete-only.
"""


# pylint: disable=unused-import, disable=line-too-long
# flake8: noqa
# pyright: basic

from particula.dynamics.breakup import Breakup
from particula.dynamics.mass_mobility import MassMobility

from particula.dynamics.equilibrium_parcel import (
    EquilibriumParcel,
    get_equilibrium_parcel,
)

from particula.dynamics.dilution import (
    DilutionStrategy,
    get_dilution_rate,
    get_volume_dilution_coefficient,
)

from particula.dynamics.material_vapor import get_material_vapor_exchange_step

from particula.dynamics.nucleation import (
    ActivationNucleationBuilder,
    ActivationNucleationStrategy,
    ClosedInterval,
    FormationMetadata,
    InjectionComposition,
    KineticNucleationBuilder,
    KineticNucleationStrategy,
    NucleationFactory,
    NucleationSourceConfig,
    NucleationSourceConfigBuilder,
    NucleationStrategy,
    NucleationValidityDomain,
    get_brownian_coagulation_sink,
    get_nucleation_survival_probability,
)

from particula.dynamics.wall_loss import (
    get_charged_wall_loss_rate,
    get_rectangle_wall_loss_rate,
    get_spherical_wall_loss_rate,
    ChargedWallLossBuilder,
    ChargedWallLossStrategy,
    CoupledCylindricalWallLossBuilder,
    CoupledRectangularWallLossBuilder,
    CoupledSphericalWallLossBuilder,
    CoupledCylindricalWallLossStrategy,
    CoupledRectangularWallLossStrategy,
    CoupledSphericalWallLossStrategy,
    CylindricalWallLossBuilder,
    CylindricalWallLossStrategy,
    RectangularWallLossBuilder,
    RectangularWallLossStrategy,
    SphericalWallLossBuilder,
    SphericalWallLossStrategy,
    WallLossFactory,
    WallLossStrategy,
)

from particula.dynamics.particle_process import (
    MassCondensation,
    Coagulation,
    Dilution,
    Nucleation,
    NucleationCommitConfig,
    WallLoss,
)

from particula.dynamics.surface_particle_exchange import SurfaceParticleExchange

# particula.dynamics.properties
from particula.dynamics.properties.wall_loss_coefficient import (
    get_spherical_wall_loss_coefficient,
    get_spherical_wall_loss_coefficient_via_system_state,
    get_rectangle_wall_loss_coefficient,
    get_rectangle_wall_loss_coefficient_via_system_state,
)

# particula.dynamics.condensation
from particula.dynamics.condensation.condensation_strategies import (
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
)
from particula.dynamics.condensation.condensation_builder import (
    CondensationIsothermalBuilder,
    CondensationIsothermalStaggeredBuilder,
    CondensationLatentHeatBuilder,
)
from particula.dynamics.condensation.condensation_factories import (
    CondensationFactory,
)
from particula.dynamics.condensation.mass_transfer import (
    get_mass_transfer_rate,
    get_mass_transfer_rate_latent_heat,
    get_latent_heat_energy_released,
    get_first_order_mass_transport_k,
    get_thermal_resistance_factor,
    get_radius_transfer_rate,
    get_mass_transfer,
    get_mass_transfer_of_single_species,
    get_mass_transfer_of_multiple_species,
)

# particula.dynamics.coagulation
from particula.dynamics.coagulation.van_der_waals_kernel import (
    get_van_der_waals_kernel_via_system_state,
)
from particula.dynamics.coagulation.coagulation_strategy.van_der_waals_coagulation_strategy import (
    VanDerWaalsCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_builder.van_der_waals_coagulation_builder import (
    VanDerWaalsCoagulationBuilder,
)
from particula.dynamics.coagulation.brownian_kernel import (
    get_brownian_kernel,
    get_brownian_kernel_via_system_state,
)
from particula.dynamics.coagulation.charged_kernel_strategy import (
    HardSphereKernelStrategy,
    CoulombDyachkov2007KernelStrategy,
    CoulombGatti2008KernelStrategy,
    CoulombGopalakrishnan2012KernelStrategy,
    CoulumbChahl2019KernelStrategy,
)
from particula.dynamics.coagulation import coagulation_strategy
from particula.dynamics.coagulation.coagulation_rate import (
    get_coagulation_loss_rate_continuous,
    get_coagulation_loss_rate_discrete,
    get_coagulation_gain_rate_discrete,
    get_coagulation_gain_rate_continuous,
)
from particula.dynamics.coagulation.charged_dimensionless_kernel import (
    get_dimensional_kernel,
    get_hard_sphere_kernel,
    get_coulomb_kernel_dyachkov2007,
    get_coulomb_kernel_gatti2008,
    get_coulomb_kernel_gopalakrishnan2012,
    get_coulomb_kernel_chahl2019,
)
from particula.dynamics.coagulation.charged_dimensional_kernel import (
    get_hard_sphere_kernel_via_system_state,
    get_coulomb_kernel_dyachkov2007_via_system_state,
    get_coulomb_kernel_gatti2008_via_system_state,
    get_coulomb_kernel_gopalakrishnan2012_via_system_state,
    get_coulomb_kernel_chahl2019_via_system_state,
)
from particula.dynamics.coagulation.turbulent_shear_kernel import (
    get_turbulent_shear_kernel_st1956_via_system_state,
)
from particula.dynamics.coagulation.turbulent_dns_kernel.turbulent_dns_kernel_ao2008 import (
    get_turbulent_dns_kernel_ao2008,
    get_turbulent_dns_kernel_ao2008_via_system_state,
)
from particula.dynamics.coagulation import turbulent_dns_kernel
from particula.dynamics.coagulation.coagulation_factories import (
    CoagulationFactory,
)

# particula.dynamics.coagulation.coagulation_strategy
from particula.dynamics.coagulation.coagulation_strategy.brownian_coagulation_strategy import (
    BrownianCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy import (
    ChargedCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.turbulent_shear_coagulation_strategy import (
    TurbulentShearCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc import (
    CoagulationStrategyABC,
)
from particula.dynamics.coagulation.coagulation_strategy.turbulent_dns_coagulation_strategy import (
    TurbulentDNSCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.combine_coagulation_strategy import (
    CombineCoagulationStrategy,
)
from particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy import (
    SedimentationCoagulationStrategy,
)

# particula.dynamics.coagulation.coagulation_builder
from particula.dynamics.coagulation.coagulation_builder.brownian_coagulation_builder import (
    BrownianCoagulationBuilder,
)
from particula.dynamics.coagulation.coagulation_builder.charged_coagulation_builder import (
    ChargedCoagulationBuilder,
)
from particula.dynamics.coagulation.coagulation_builder.turbulent_shear_coagulation_builder import (
    TurbulentShearCoagulationBuilder,
)
from particula.dynamics.coagulation.coagulation_builder.turbulent_dns_coagulation_builder import (
    TurbulentDNSCoagulationBuilder,
)
from particula.dynamics.coagulation.coagulation_builder.combine_coagulation_strategy_builder import (
    CombineCoagulationStrategyBuilder,
)
from particula.dynamics.coagulation.coagulation_builder.sedimentation_coagulation_builder import (
    SedimentationCoagulationBuilder,
)

# particula.dynamics.coagulation.particle_resolved_step
from particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method import (
    get_particle_resolved_coagulation_step,
    get_particle_resolved_update_step,
)

from particula.dynamics.coagulation.particle_resolved_step.sequential import (
    SequentialResolvedConfig,
    sequential_resolved_step,
)

__all__ = [name for name in globals() if not name.startswith("_")]
