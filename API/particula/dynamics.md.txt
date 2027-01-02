# particula.dynamics

*module*

Provide public dynamics strategies, construction APIs, and runnables.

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/__init__.py#L1-L1)

**Modules**

- `particula.dynamics._forced_parcel`
- `particula.dynamics._loss_citations`
- `particula.dynamics._parcel_citations`
- `particula.dynamics._parcel_cuda`
- `particula.dynamics._parcel_device`
- `particula.dynamics._parcel_events`
- `particula.dynamics._parcel_exchange`
- `particula.dynamics._parcel_experiment`
- `particula.dynamics._parcel_forcing`
- `particula.dynamics._parcel_warp`
- `particula.dynamics._settling`
- `particula.dynamics.breakup`
- `particula.dynamics.bulk`
- `particula.dynamics.chemistry`
- `particula.dynamics.coagulation`
- `particula.dynamics.condensation`
- `particula.dynamics.dilution`
- `particula.dynamics.equilibrium_parcel`
- `particula.dynamics.forced_parcel`
- `particula.dynamics.ions`
- `particula.dynamics.mass_mobility`
- `particula.dynamics.material_vapor`
- `particula.dynamics.multivapor_parcel`
- `particula.dynamics.nucleation`
- `particula.dynamics.optical_heating`
- `particula.dynamics.optical_heating_gpu`
- `particula.dynamics.parcel`
- `particula.dynamics.parcel_cluster`
- `particula.dynamics.parcel_motion`
- `particula.dynamics.parcel_replay`
- `particula.dynamics.parcel_trace`
- `particula.dynamics.particle_process`
- `particula.dynamics.properties`
- `particula.dynamics.sb2001`
- `particula.dynamics.statistical_heating`
- `particula.dynamics.statistical_loss`
- `particula.dynamics.statistical_parcel`
- `particula.dynamics.surface_particle_exchange`
- `particula.dynamics.wall_loss`
