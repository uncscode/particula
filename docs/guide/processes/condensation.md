# Condensation Strategy System

Condensation adds vapor mass to existing particles. Evaporation returns it
to the gas. To check a closed box with gas updates enabled, compare the gas
mass lost with the particle mass gained for each exchanging material. Multiply
the gas concentration change (kg/m³) by the box volume (m³) before comparing
it with the population-weighted particle mass change (kg).
[Population measures and species inventories](index.md#representation-and-inventory)

The [glyoxal chamber example](../../studies/literature/evaporation-and-uptake/glyoxal_chamber.py)
adds reversible transfer and particle chemistry during a measured chamber dilution.

**Upgrading existing runs.** Omit `dynamic_viscosity` to use the corrected
[vapor diffusion path](#vapor-diffusivity-and-the-collision-limit).
If you copied the earlier latent heat example, remove its explicit
`dynamic_viscosity=1.8e-5` argument. That argument retains the previous
rates, which can exceed the kinetic collision limit.

## Complete direct-process context

In a [direct Warp condensation step](../gpu/direct/condensation.md), first bind
the gas species to the corresponding particle materials. The
[explicit-transfer sequence](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py)
shows where to prepare that mapping after transferring the containers and
before the first transfer of vapor mass. For supported runnable configurations,
see [prepared GPU simulations](../gpu/prepared.md).

## Overview

The condensation strategy system models mass transfer between gas and particle
phases using the same object-oriented patterns as wall loss and coagulation.
Strategies expose `rate` and `step`, work with native `ParticleData` across
"discrete", "continuous_pdf", and "particle_resolved" modes, and plug directly
into runnable pipelines. You can choose simultaneous isothermal updates or
staggered two-pass Gauss-Seidel sweeps with theta-controlled first-pass
fractions, batch partitioning, and gas-field updates for stability.

CondensationLatentHeat mirrors the isothermal workflow for particle-resolved
runs while adding latent-heat-aware mass transfer and per-step energy
diagnostics. The step records `last_latent_heat_energy`.

This feature is built around user-facing APIs exposed via
`particula.dynamics` and `particula.dynamics.condensation`:

- `CondensationStrategy` – abstract base defining `rate` / `step`, exposed via
  `particula.dynamics.condensation`.
- `CondensationIsothermal` – simultaneous isothermal mass transfer.
- `CondensationIsothermalStaggered` – two-pass staggered (Gauss-Seidel) update
  with theta modes (`"half"`, `"random"`, `"batch"`) and batching.
- `CondensationLatentHeat` – latent-heat-corrected rate with per-step energy
  diagnostics.
- `CondensationIsothermalBuilder`, `CondensationIsothermalStaggeredBuilder`,
  `CondensationLatentHeatBuilder` – fluent builders with validation and unit
  handling, exported via both `particula.dynamics` and
  `particula.dynamics.condensation`.
- `CondensationFactory` – factory selecting a condensation strategy by name,
  exported via both `particula.dynamics` and
  `particula.dynamics.condensation`.
- `MassCondensation` runnable – delegates to a condensation strategy, splits
  `time_step` across `sub_steps`, and composes in pipelines.
- Mass-transfer helpers – `get_mass_transfer_rate`, `get_first_order_mass_
  transport_k`, `get_mass_transfer`, `get_radius_transfer_rate` for reference
  and lower-level workflows.

### Sparse AIOMFAC activities

With `particula[aiomfac]` installed, an AIOMFAC provider accepts
`evaluation="hybrid"` and `table="mixed-two-vapor"` in its factory parameters.
Select a recipe whose analytical components and order match the configured
mixture. The material mapping still includes dissolved nonvolatile components.
Each direct or interpolated result uses the current wet composition and
temperature. The box and parcel request an exact evaluation when the
activity error interval makes a vapor flux direction uncertain. The default
remains direct AIOMFAC. With `method="ros3"` on a native CPU or CUDA box, or
`ParcelROS3` on a resident CUDA parcel, each stage uses guarded activities.
Every finite-difference sample for the Jacobian uses direct AIOMFAC on the
simulation device. This keeps derivatives consistent when a perturbation crosses
a table face or flux-sign threshold. See the [domain limits, timing sweeps and activation ascent](../../studies/validation/condensation/aiomfac-sparse/index.md).

## Identify the methods behind a growth result

To see which equations contributed to a fixed-step CPU run, create
`CPUSimulation` with `capture_citations=True`. After advancing, call
`simulation.cite(mode="observed")`. For a direct comparison, wrap each
strategy call or `MassCondensation` call in its own
`with particula.citations.collect() as run:` block and inspect
`run.cite()` after leaving the block.

- A rate query records signed vapor flux and the transport, activity,
  surface and pressure models identified on occupied, mapped lanes.
  A supplied transport coefficient in `get_mass_transfer_rate` establishes
  only the flux equation. A negative rate means evaporation.
- A positive step also identifies the simultaneous Euler proposal or
  staggered batch updates. For statistical particles, collect a direct
  `MassCondensation.rate` or `MassCondensation.execute` call to include
  the node calculation. `CPUSimulation` reports a coverage gap for
  `StatisticalCoupling` and its cache reuse.
  The inventory limits, staggered schedule and statistical reconstruction
  still need implementation references.
- With positive latent heat, look for the linearized thermal resistance
  and air conductivity. The isothermal fallback omits both. Vapor and
  heat ventilation have separate entries for enhancements above one on
  represented slots. Heat ventilation requires a nonzero latent heat term
  on an enhanced slot. Equal molecular transition factors cancel from
  the thermal correction. Supplying factors leaves their empirical source
  to you.

A zero-duration setup check adds no growth evidence. Failed calls discard
their staged citations, even when earlier substeps remain in the state.
Capture covers the built-in fixed-step paths. A custom provider, a
prepared or hybrid activity model, or the organic-only
`ActivityNonIdealBinary` can leave the entire direct call without a
snapshot. CPU owners flag unqualified providers in their coverage gaps.
Adaptive trial rates and device calculations are outside this coverage.
To include methods missing from a saved report, repeat the calculation
with capture enabled.

## Vapor diffusivity and the collision limit

Supply a gas-phase diffusion coefficient $D_i$ in m²/s for each vapor
in full gas order, or one value for all vapors. The default is
$2 \times 10^{-5}$ m²/s. Choose values appropriate to the gas temperature
and pressure. Particula holds these inputs fixed during forcing.

For particle radius $r$ and vapor molar mass $M_i$ in kg/mol, the
[transition correction](../../theory/dynamics/condensation-equations.md)
uses the mean molecular speed $\bar c_i=\sqrt{8RT/(\pi M_i)}$ and
$\mathrm{Kn}_i=3D_i/(\bar c_i r)$. The per-particle coefficient in m³/s
approaches $4\pi rD_i$ in the continuum limit and
$\pi r^2\bar c_i\alpha_i$ in the kinetic limit, where $\alpha_i$ is
mass accommodation. At fixed diffusivity, changing pressure alone leaves
this correction unchanged.

**Recomputing earlier runs.** Before [the path correction](https://github.com/uncscode/particula/issues/2208),
the default used air viscosity and vapor molar mass. At 298.15 K and
101325 Pa, for a 0.200 kg/mol vapor with $D=5\times10^{-6}$ m²/s and
unit accommodation, the 5 nm radius coefficient fell from 3.116 to
0.982 times the collision limit. At accommodation 0.01 the old coefficient
was still 59% higher at 10 µm radius. Equilibrium vapor pressure is
unchanged. Rerun transient growth, evaporation, coupled studies and fits
from initial conditions. Rebuild prepared plans and keep checkpoints
with the code revision that produced them. A condensation checkpoint
using the previous default path fails the physics or configuration check
even if the package version matches. This prevents reuse of rates saved
under the previous law. CPU runs with an explicit viscosity keep their
original restart identity.

Earlier saved figures and
timing records retain their original calculations. For example, the
saved cloud chamber cycles, biomass burning and soot histories need
a new run before comparing growth rates with current code. The
[reservoir example](../../studies/validation/condensation/adaptive/adaptive_reservoir_depletion.py)
and [5 nm crossing example](../../studies/examples/particle-processes/coagulation/diameter_crossings.py)
show the revised time evolution.

On CPU, explicitly passing `dynamic_viscosity` in Pa s to a strategy
or `CondensationODE` selects the legacy viscosity path for reproducibility.
That override can exceed the collision limit. Omit it for the default
diffusion path, including when comparing with native Warp. The latent
heat model shares that vapor transition factor by default.

The historical SIMBA native replay and Liu closed-reservoir comparison
explicitly retain the viscosity convention of their reference models.
The [tracer uptake study](../../studies/literature/xie-matrix/experiment.md)
already prescribed a path through the override. Its kinetic case used
$3D/\bar c$ before this change.

## Water phase and numerical accuracy

For a supercooled droplet, pass `WaterBuckStrategy(phase="liquid")` as the
condensation strategy's `vapor_pressure_strategy`. At 258.15 K (−15 °C),
178 Pa of water vapor is below saturation over liquid (191.41 Pa) and above
saturation over ice (165.34 Pa). In this air a 10 µm radius pure water drop
evaporates with the liquid reference and grows with the default reference.

Choose the saturation surface for each water vapor law.

| `phase` | Below 273.15 K | At and above 273.15 K |
| --- | --- | --- |
| `"auto"` (default) | Ice | Liquid |
| `"liquid"` | Supercooled liquid | Liquid |
| `"ice"` | Ice | Ice fit, extrapolated above 273.15 K |

The same choice applies to a scalar or an array of temperatures in kelvin.
These three calls select liquid water for a pressure calculation in pascals
and for two equivalent strategies.

```python
import particula as par

pressure_pa = par.gas.get_buck_vapor_pressure(258.15, phase="liquid")
law = par.gas.WaterBuckVaporPressureBuilder().set_phase("liquid").build()
factory_law = par.gas.VaporPressureFactory().get_strategy(
    "water_buck", {"phase": "liquid"}
)
```

Prepared condensation retains the choice through temperature updates.
Restart with the same phase even when two options give the same pressure
at the checkpoint temperature. Existing default runs use `"auto"`.
The [direct Warp configuration](../gpu/direct/condensation-configuration.md)
uses a separate mode code for each choice.
The [optical history recorder](../optics/optical-history.md) computes humidity
independently and always uses the default switch, so below 273.15 K it reports
humidity relative to ice even for a supercooled-liquid condensation run.

The selection changes only the saturation pressure. It does not simulate
freezing, change the particle's material properties or track liquid drops
and ice crystals sharing one vapor. Treat warm ice values as mathematical
extrapolations. Check that the [Buck fits](https://www.hygrometers.com/wp-content/uploads/CR-1A-users-manual-2009-12.pdf#page=21)
are suitable for your temperature range.

Inventory limiting prevents transfers larger than the available material; it
does not establish timestep accuracy. Refine the timestep and compare radius,
each particle species and each mapped gas species separately. A step longer
than about twice the time the vapor and particles take to approach balance can make
the result jump back and forth, even though total mass is conserved.
[§4.4.3](../../theory/thermodynamics/condensation-kinetics.md#theory-4.4.3)
follows a haze to balance. The independent
`condensation_reference_test.py` checks a zero-surface-vapor-pressure transport
limit in a closed box and a fixed reservoir; it does not qualify stiff water
equilibrium or latent-temperature feedback.

The [moist parcel example](../../studies/examples/thermodynamics/moist_parcel.py)
advances parcel temperature, vapor and physical volume together during
ascent and differentiates the final liquid-water mixing ratio with respect
to updraft speed.

### Replay forcing and exchange between parcels

In a closed ascent, water condensed onto droplets comes from the parcel's
vapor inventory. When a trace prescribes vapor, check the water supplied or
removed by the external reservoir as well as the liquid gained by droplets.
The parcel guide shows how to record an ascent, replay it, and exchange a
named vapor between cells. [Run a parcel experiment](parcels.md) ·
[Derive the parcel water budget](../../theory/thermodynamics/parcel-dynamics.md#replaying-prescribed-water-vapor)

### Account for prescribed vapor in a replay

The [ten-second ascent](parcels.md#record-a-closed-ascent-and-replay-it)
illustrates why droplet growth can coexist with net removal by the external
reservoir. In this isolated replay the prescribed vapor inventory falls
by about 949.67 ng, while the droplets gain 948.93 ng. The reservoir
removes the remaining 0.74 ng to maintain the prescribed history.

To check the sign, multiply the change in vapor mixing ratio by the fixed
dry-air mass. Add the change in replay liquid mass, already in kg per
parcel. The sum should match the change in `water_restored` over the same
interval. Use unrounded values for this subtraction because the two large
terms nearly cancel. For connected parcels, include incoming and outgoing
water before attributing the residual to the reservoir.

<span id="native-data-contract-v030"></span>

## Native data contract

Direct native calls to `CondensationIsothermal`,
`CondensationIsothermalStaggered`, and `CondensationLatentHeat` accept tagged
`ParticleData` and `GasData`. Supply process-owned activity, surface and vapor
pressure models plus an explicit `CondensationSpeciesMap` from
`particula.dynamics.condensation.species_mapping`. Its expected full gas-name
order and unique `(gas_index, particle_material_index)` pairs are checked at
admission. Equal species widths do not establish an identity map. Transport,
vapor-pressure and latent parameters follow full gas order; activity and
surface composition use all particle materials, including nonvolatile ones.

Native `mass_transfer_rate` is kg/s per particle and material. Native `rate`
returns each node's contribution in kg/m³/s. Divide represented population
by the box's air volume for all three kinds. For radius PDFs, also multiply
each node by its trapezoidal width on the full radius grid. Multiplying the
per-particle transfer rate by these weights gives the bulk rate.

Native steps stage particle and mapped gas updates, bound evaporation by
remaining particle mass, and limit uptake by available mapped gas plus actual
released inventory. Unmapped/skipped/nonpartitioning lanes remain unchanged.
`update_gases=False` keeps the external reservoir unchanged while retaining the
finite-stage availability limiter. Native latent energy is extensive J, using
represented counts per slot, including the radius quadrature weights for PDFs.

When a resolved particle fully evaporates (every material mass is zero), its
count and charge are cleared after gas and energy accounting. This releases a
fixed slot that subsequent coagulation and wall-loss calls can consume. A
remaining unmapped or nonvolatile material keeps the particle active. Clearing
charge records removal of the particle; no gas-phase charge transport is
modeled. Resolved count and charge storage must therefore also be writable
and nonoverlapping.

Discrete bins and radius PDFs retain their prescribed populations and
signed charges. Every occupied bin needs some material to provide a surface.
Fixed-step CPU condensation raises `ValueError` if an occupied bin starts
with zero total mass or would lose its last material during an update,
including either staggered sweep. The failing substep leaves particle and
gas arrays unchanged across all boxes. Earlier successful substeps remain
applied. A zero-population node can stay empty, and a volatile component
can evaporate completely if a core remains.

Shorten the interval to study the approach to evaporation. To model particle
removal, use resolved particles. Restart older runs from before the first
depleted occupied bin, since later steps could spuriously regrow it.
The [version 1 water recipe](../getting-started/simulation-recipes.md#check-closed-water-transfer)
can record a final dry observation for analysis only.

The native staggered step preserves two theta sweeps, seeded or caller-owned
random generators, shuffle and batching. Each node uses its own local theta
duration. Material/radius evaluation is frozen from the original particle
state during the two sweeps; current private gas and remaining mass determine
coupling and limiting. Full-grid PDF weights are computed before selecting
batches. Physical arrays publish only after successful staging. A direct
strategy call can consume random draws before a late model failure.
Fully evaporated resolved particles leave subsequent staggered batches/sweeps.

Before each active batch in either sweep, CPU `MassCondensation` checks
the ambient partial pressures computed from the current gas. If evaporation
in an earlier batch makes a pressure nonfinite, the runnable rejects the
current substep across all boxes. Particle and gas arrays and random streams
retain the results of earlier successful substeps. A nonfinite pressure
difference after the input pressures pass validation still gives zero
transfer on that lane.

Direct CPU strategy calls require one box and revalidate mutable state at each
entry. `MassCondensation` iterates a batch through the shared transactional
driver and reports rates with shape `(B, N, Sp)`. Latent-energy diagnostics on
the runnable have shape `(B,)` for the last successful substep; multi-box runs
set the strategy scalar diagnostic to `None`.
They preserve carrier and destination-array identities and reject protected
storage overlap before writes. CPU condensation accepts tagged `ParticleData`
and `GasData` only; activity, surface and vapor-pressure laws and the species
map belong to the process. Facade dispatch, untagged CPU execution, implicit
physics lookup and legacy normalization helpers have been removed. Empty
populations retain their native shapes and gas state while still validating
configuration. The examples below use native state and process-owned physics.

### Empty nodes between PDF modes

An empty node can receive a [coagulation product](coagulation.md#native-kernel-and-rate-contract)
later. If its material volume stays fixed while a smaller particle grows
past it, the next gain calculation loses its ordered destinations.

For a single material, fixed-step CPU condensation keeps each interior
empty node at the same fraction of the material volume interval between
its nearest occupied neighbors. For example, a node one quarter of the way
across the old interval stays one quarter of the way across the new one.
Mass is proportional to volume at the common material density. This
interpolation sets the mass of a possible destination. Its population and
transfer rate stay zero, so it consumes no vapor and contributes no heat.
Keep integrating on the original `radius_grid`.

The span from the first to the last occupied node must have positive,
strictly increasing volumes before and after interpolation. Empty nodes
outside that span stay fixed. If an occupied node passes an empty tail,
interior nodes still follow their neighbors on this and later steps.
Coagulation checks the entire grid and will reject the crossed tail.
Check the full volume order before coagulation, especially after shrinkage
or if nearby volumes round to the same value. Multispecies
grids retain their original empty destinations.
To recover a [previously crossed gap](https://github.com/uncscode/particula/issues/2684),
restart before growth. Later births can change even in runs that previously
completed, so check the distribution under grid refinement.

## Key Benefits

- **Consistent dynamics workflow**: Same strategy-based API (`rate`, `step`,
  builders, factory) as wall loss and coagulation.
- **Stability for particle-resolved runs**: Staggered two-pass Gauss-Seidel with
  theta modes and batch clipping reduces lag and preserves mass.
- **Gas-particle coupling control**: Toggle `update_gases` and
  `skip_partitioning_indices` to steer which species condense and whether gas
  fields are depleted.
- **Pipeline-ready**: Use `MassCondensation` with `sub_steps` for tight coupling
  to other runnables in a single pipeline.
- **Latent heat diagnostics**: Track per-step energy release for
  particle-resolved runs with `CondensationLatentHeat`.

## Who It's For

This feature is designed for:

- **Chamber and box-model users**: Time-dependent condensation combined with wall
  loss and coagulation.
- **Particle-resolved modelers**: Needing Gauss-Seidel batches, theta control,
  and deterministic or shuffled ordering for stability.
- **Multi-species workflows**: Tracking several vapors with selective
  partitioning and optional gas-field depletion.

## Capabilities

### Unified condensation API in `particula.dynamics`

Concrete condensation implementations are exported alongside other dynamics
components, while the abstract base interface remains available from the
condensation subpackage:

Run the following setup once before the other Python snippets on this page.
Each recipe then creates fresh aligned state with the indicated molar masses;
no recipe silently reuses a different species layout. The shared illustrative PMF uses
64 nodes over 50–500 nm, mode 100 nm, GSD 1.5 and 1e8 m⁻³; resolved examples
use two unit-count slots in 1e-6 m³. The discrete quick start below retains the
default two-mode, 250-bin initializer. Vapor pressures are prescribed at
1e-3 Pa for this illustration, not calibrated species properties. No grid or
timestep convergence is claimed. Composed wall-loss runs preserve their stated
elapsed durations with 0.25-second substeps to avoid negative native proposals.

```python
import particula as par

# Abstract interface
par.dynamics.condensation.CondensationStrategy

# Concrete implementations
par.dynamics.CondensationIsothermal
par.dynamics.CondensationIsothermalStaggered
par.dynamics.CondensationLatentHeat

# Builders and factory
par.dynamics.CondensationIsothermalBuilder
par.dynamics.CondensationIsothermalStaggeredBuilder
par.dynamics.CondensationLatentHeatBuilder
par.dynamics.CondensationFactory

import numpy as np
from particula.dynamics.condensation.species_mapping import CondensationSpeciesMap


def make_example(molar_mass, *, resolved=False):
    """Create illustrative state and explicit process-owned configuration."""
    molar_mass = np.atleast_1d(molar_mass).astype(float)
    names = [f"vapor_{i}" for i in range(molar_mass.size)]
    if resolved or molar_mass.size > 1:
        particles = par.particles.create_resolved_particle_data(
            masses=np.full((2, molar_mass.size), 1e-18),
            density=np.full(molar_mass.size, 1000.0),
            concentration=[1.0, 1.0], volume=1e-6,
        )
    else:
        particles = par.particles.create_lognormal_binned_particle_data(
            distribution_type="discrete",
            radius_bins=np.geomspace(50e-9, 500e-9, 64),
            mode=[100e-9], geometric_standard_deviation=[1.5],
            number_concentration=[1e8],
        )
    gas = par.gas.GasData(
        name=names, molar_mass=molar_mass,
        concentration=np.full((1, molar_mass.size), 1e-6),
        partitioning=np.ones(molar_mass.size, dtype=bool),
    )
    environment = par.gas.EnvironmentData(
        temperature=[298.15], pressure=[101325.0],
        saturation_ratio=np.ones((1, molar_mass.size)),
    )
    aerosol = par.Aerosol(particles=particles, gas=gas, environment=environment)
    physics = dict(
        activity_strategy=par.particles.ActivityIdealMass(),
        surface_strategy=par.particles.SurfaceStrategyVolume(
            density=np.full(molar_mass.size, 1000.0)
        ),
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(1e-3),
        species_map=CondensationSpeciesMap(
            tuple(names), tuple((i, i) for i in range(molar_mass.size))
        ),
    )
    return aerosol, physics

```

All strategies share a common shape: initialize with physical parameters (molar
mass, diffusion coefficient, accommodation coefficient) and coupling controls
(`update_gases`, `skip_partitioning_indices`); call `rate(...)` for
instantaneous transfer; call `step(...)` to advance.

### Runnable entry point: `MassCondensation`

`MassCondensation` is a `RunnableABC` exported as `par.dynamics.MassCondensation`.
It requires a native `Aerosol` holding `ParticleData`, `GasData` and
`EnvironmentData`, delegates to the configured strategy, splits `time_step`
across `sub_steps`, and composes with other runnables. Every substep reads the
currently held particle, gas and environment state. The strategy must return
the same particle and gas containers; replacement results reject. Physics and
species mappings belong to the strategy. Non-native aggregates reject before
strategy dispatch.

`MassCondensation` also accepts `algorithm_mode`:

- `"optimized"` (default): algebraically equivalent FP64 fast path (vectorized,
  multi-box batched, and L2-cache-blocked NumPy on CPU; exact frozen
  geometry/transport reuse across staggered Gauss-Seidel batches; and fused
  device proposals/reductions on prepared GPU), automatically falling back to
  `"reference"` on CPU for custom pressure laws, row-shaped surface tension,
  surface tables, or particle extension fields.
- `"reference"`: literal textbook implementation retained for auditing, A/B
  parity checks, and exact pre-optimization replay.
- `"mixed_precision"` (opt-in): evaluates particle radius, Fuchs–Sutugin
  transition correction, and Kelvin exponentials in FP32 (with automatic FP64
  fallback above Kelvin ratio 80) while retaining exact FP64 activity, pressure
  difference, latent heat, and conservative inventory updates. Near rapid
  Kelvin evaporation of small droplets, per-slot relative errors can reach
  `~10⁻⁴` even when the FP64 inventory check passes. For ordinary CPU
  particles, both `rate` and `execute` reject unsupported physics in this
  mode. Mixed precision is also unavailable for statistical GPU
  condensation, hybrid flux-guard activity providers, and
  adaptive ODE solvers (`CondensationODE`, `GPUCondensationODE`, and
  `GPUResidentCondensation` accept `"optimized"` or `"reference"` only).

Both `CPUSimulation` and prepared GPU checkpoints record `algorithm_mode` so a
checkpoint cannot silently resume under a different numerical path.

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
import particula as par

condensation = par.dynamics.MassCondensation(
    condensation_strategy=par.dynamics.CondensationIsothermal(
        **physics,
        molar_mass=0.018,
        diffusion_coefficient=2e-5,
        accommodation_coefficient=1.0,
    ),
)
wall_loss = par.dynamics.WallLoss(
    wall_loss_strategy=par.dynamics.SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type="discrete",
    ),
)
workflow = condensation | wall_loss
updated = workflow.execute(aerosol, time_step=60.0, sub_steps=240)
```

### CondensationIsothermal (simultaneous update)

`CondensationIsothermal` evaluates the mass-transfer equation in one shot for all
particles/bins:

- dm/dt = 4π × r × D × M × f(Kn, α) × Δp / (R × T)

Before a rate query or each fixed substep, CPU `MassCondensation` checks
the ambient partial pressure of every gas species, including unmapped
species. The ideal gas law uses each box's current concentration and
temperature in cRT/M (Pa). Optimized and mixed-precision CPU rates multiply
the concentration by R and then by T before dividing by M, just as the
pressure check does. The optimized CPU Jacobian for ROS2 and ROS3 uses
the same order. Multiplying by a rounded RT/M instead could overflow near
the float64 limit and suppress a finite transfer or its derivative.
If a particle mass derivative is nonfinite, the Jacobian recomputes that
entry with separate binary exponents. Near the float64 limit it subtracts
the two converted products using the exact values of the stored factors
and rounds the difference once. The products can exceed the limit if
their difference fits. A nonfinite factor or an out-of-range difference
at the accepted state causes repeated trial rejection. The step raises
`RuntimeError` below the minimum step size without advancing time or
changing the accepted state.

Evaporation can leave a finite concentration whose pressure overflows on
the next evaluation. In that case, a direct `execute` call retains completed
substeps and rejects the next substep in all boxes. `CPUSimulation.step`
rejects the entire failing cycle without changing the state, time or
completed step count.

The calculation fills zero radii and enforces a minimum radius of `1e-10 m`.
If a pressure difference (Δp) becomes nonfinite after the input pressures
pass validation, the affected transfer rate is zero. Gas mass is optionally
depleted (`update_gases=True`).

```python
aerosol, physics = make_example(0.18)
particle, gas = aerosol.particles, aerosol.gas
iso = par.dynamics.CondensationIsothermal(
    **physics,
    molar_mass=0.18,
    diffusion_coefficient=2e-5,
    accommodation_coefficient=0.9,
    update_gases=True,
)
particle, gas = iso.step(
    particle=particle,
    gas_species=gas,
    temperature=298.15,
    pressure=101325.0,
    time_step=1.0,
)
```

### CondensationLatentHeat (energy diagnostics)

`CondensationLatentHeat` mirrors the isothermal step but applies a latent-heat
correction when a latent heat strategy is provided. Direct manual
`CondensationLatentHeat(...)` construction is supported, and the constructor
also accepts a positive scalar `latent_heat` compatibility fallback. For most
public user workflows, prefer the builder/factory path below when you want
validated parameter loading or a strategy object. When both
`latent_heat_strategy` and `latent_heat` are supplied, the explicit strategy
takes precedence. It records `last_latent_heat_energy` each step (positive for
condensation, negative for evaporation).

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
latent = par.dynamics.CondensationLatentHeat(
    **physics,
    molar_mass=0.018,
    diffusion_coefficient=2e-5,
    accommodation_coefficient=1.0,
    latent_heat=2.4e6,  # J/kg fallback
)
particle, gas = latent.step(
    particle=particle,
    gas_species=gas,
    temperature=298.15,
    pressure=101325.0,
    time_step=1.0,
)
energy_released = latent.last_latent_heat_energy  # total energy [J]
```

To vary mass accommodation while holding heat conductance fixed, set
`heat_transition_factor` on the strategy or in the factory parameters.
The builder exposes `set_heat_transition_factor`. Supply one dimensionless
factor in (0, 1] for all gases
or a vector in full gas order. A value of 1 gives continuum heat transfer.
The factor stays fixed across radii and substeps. Omitting it shares the
vapor factor, which changes with radius and mass accommodation.

A thermal accommodation coefficient of 1 can still give a heat factor
below 1. For example, one can evaluate the Fuchs–Sutugin function with
thermal accommodation and a Knudsen number based on three times the air
thermal diffusivity divided by the mean molecular speed of air and the
drop radius. This is a model choice. Agreement with a numerical heat
balance checks the approximation without establishing the heat law
experimentally.

For radius-dependent heat factors, call `get_mass_transfer_rate_latent_heat`
with broadcastable `vapor_transition_factor` and `heat_transition_factor`
arrays. Use the same vapor factor already included in
`first_order_mass_transport`, with bulk diffusivity and conductivity.
[Equation 5](../../theory/dynamics/condensation-equations.md) shows why the
ratio only enters the heat correction. A prescribed heat factor is part
of the checkpoint configuration even if latent heat is disabled. It has
no effect on isothermal rates. Start a new simulation to change the
factor. Default checkpoints retain their existing identity.

The linearized resistance must stay positive and finite. For example,
if `L < R T / M`, a very small heat factor can make the resistance
nonpositive. Independent heat transfer then raises an error on CPU and
in direct Warp calls. Prepared Warp runs report it on synchronization.
These failures do not roll back prior updates. Discard the failed state
and its diagnostics.

When neither a `latent_heat_strategy` nor a positive scalar `latent_heat`
fallback is configured, the step follows the isothermal path and reports
`last_latent_heat_energy = 0.0`.

For native state, `last_latent_heat_energy` is signed extensive energy in J:
sum the applied per-particle material transfer times represented counts and
latent heat. For a PDF, weight each stored ordinate by its radius-node width. Condensation is positive and evaporation negative. The
example regression checks this against the actual particle inventory change;
it is a per-call diagnostic, not a temperature-evolution model.

Prepared fixed-step Warp runs support constant latent heat and the
same prescribed heat factors. The [direct GPU step](../gpu/direct/condensation.md)
uses four equal substeps and accepts a full-gas device vector. A zero
latent heat entry retains the species' isothermal rate. Both paths
update gas and particle inventories and report signed energy without
evolving temperature.

#### Ventilation of falling drops

By default, `CondensationLatentHeat` assumes still air relative to the
particle. A falling drop can exchange both vapor and heat faster. Supply
`vapor_ventilation_factor` and `heat_ventilation_factor` independently.
Each is a finite, dimensionless scalar or a vector of shape `(N,)` in
particle storage order, including inactive slots. Values must be at least
1. Each omitted factor gives 1. All mapped vapors and boxes share the same
slot factors.

For example, give two resolved water drops diameters of 0.20 and 0.50 mm.
Both exchange water with the same gas over 0.25 s. The rounded factors
below use sphere settling speeds with drag and unit slip, air density
1.1033 kg/m³ and air heat capacity 1,006 J/(kg K).

```python
aerosol, physics = make_example(0.01801528, resolved=True)
aerosol.environment.temperature[:] = 283.15
aerosol.environment.pressure[:] = 90000.0
aerosol.environment.saturation_ratio[:] = 0.7
diameter = np.array([0.20, 0.50]) * 1e-3  # m
aerosol.particles.masses[0, :, 0] = 1000 * np.pi / 6 * diameter**3
water = par.gas.WaterBuckStrategy()
physics["vapor_pressure_strategy"] = water
aerosol.gas.concentration[0, 0] = 0.7 * water.saturation_concentration(
    0.01801528, 283.15
)
particle, gas = aerosol.particles, aerosol.gas
falling = par.dynamics.CondensationLatentHeat(
    **physics,
    molar_mass=0.01801528, diffusion_coefficient=2.55e-5,
    latent_heat=2.477e6,
    vapor_ventilation_factor=np.array([1.58, 2.92]),
    heat_ventilation_factor=np.array([1.62, 3.02]),
)
particle, gas = falling.step(particle, gas, 283.15, 90000.0, time_step=0.25)
```

To estimate the factors, the [drizzle study](../../studies/literature/drizzle-settling/drizzle_settling.py)
uses the relative speed $u$ (m/s), wet diameter $d$ (m) and air kinematic
viscosity $\nu$ (m²/s). Form $x=\sqrt{ud/\nu}\,(\nu/a)^{1/3}$, with vapor
diffusivity for $a$ in the mass calculation and air thermal diffusivity
for $a$ in the heat calculation (both m²/s). Use $1+0.108x^2$ below
$x=1.4$ and $0.78+0.308x$ otherwise.

These vapor fits describe water drops falling at terminal velocity in
air. [Beard and Pruppacher](https://doi.org/10.1175/1520-0469%281971%29028%3C1455%3AAWTIOT%3E2.0.CO%3B2)
studied small drops. [Pruppacher and Rasmussen](https://doi.org/10.1175/1520-0469%281979%29036%3C1255%3AAWTIOT%3E2.0.CO%3B2)
recommend the quadratic below the breakpoint and report the combined
linear fit for $1.4 \le x \le 51.4$. [Loftus and Wordsworth,
equations 10–14](https://doi.org/10.1029/2020JE006653) also limit the
experimental evidence to Reynolds numbers $ud/\nu < 2600$ and estimate
heat transfer by analogy. Treat use outside these ranges as extrapolation.

The factors multiply vapor and heat conductance after the molecular
transition corrections. Keep bulk diffusivity and accommodation fixed.
Equal enhancements multiply the unconstrained rate by that common factor.
Increasing vapor transfer alone leaves heat conduction unchanged. A heat
enhancement requires a latent heat balance. The inventory limits still
apply to both condensation and evaporation.

Recalculate factors from the current radii before each direct step if
speeds change. Assign the new vectors to the same strategy attributes.
Keep the physical step common to all sizes. The drizzle study's change
of time variable is a model comparison for independent trajectories.
It cannot represent different speeds in a shared, evolving reservoir.

Use direct NumPy CPU calls or fixed-step `MassCondensation` on resolved,
discrete or radius-PDF particles. Both `"reference"` and `"optimized"` use
the FP64 reference calculation for prescribed ventilation. The builder
offers `set_vapor_ventilation_factor` and `set_heat_ventilation_factor`.
The factory uses the constructor keys. Factors stay fixed across substeps.
They follow storage slots, so refresh them if a particle grows, merges or
occupies a reused slot. `CPUSimulation` copies the factors at construction
and keeps them for the whole run, including checkpoint restarts. Use
direct steps for changing factors. Mixed precision,
statistical particles, adaptive solvers and Warp execution do not support
prescribed ventilation.

### CondensationIsothermalStaggered (two-pass Gauss-Seidel)

`CondensationIsothermalStaggered` splits each timestep into two passes. Theta
controls the first-pass fraction; batches are clipped to the particle count and
optionally shuffled each step. Gas concentration is updated after every batch to
reduce lag. Radii are clamped and Δp is sanitized before computing dm/dt.

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
staggered = par.dynamics.CondensationIsothermalStaggered(
    **physics,
    molar_mass=0.018,
    diffusion_coefficient=2e-5,
    accommodation_coefficient=1.0,
    theta_mode="random",
    num_batches=8,
    shuffle_each_step=True,
    random_state=1234,
)
particle, gas = staggered.step(
    particle=particle,
    gas_species=gas,
    temperature=298.0,
    pressure=101325.0,
    time_step=0.5,
)
```

#### Theta modes and batching

- `"half"`: deterministic θ = 0.5 (symmetric two-pass).
- `"random"`: θ ~ U[0,1] using the configured RNG (`random_state`).
- `"batch"`: θ = 1.0; staggering comes from batch ordering instead of θ.

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
half = par.dynamics.CondensationIsothermalStaggered(
    **physics,
    molar_mass=0.018,
    theta_mode="half",
    num_batches=1,
)

batch = par.dynamics.CondensationIsothermalStaggered(
    **physics,
    molar_mass=0.018,
    theta_mode="batch",
    num_batches=16,
    shuffle_each_step=False,  # deterministic ordering
)

rand = par.dynamics.CondensationIsothermalStaggered(
    **physics,
    molar_mass=0.018,
    theta_mode="random",
    num_batches=4,
    random_state=2024,
)
```

### Builder and factory workflow

Builders provide validation, units, and consistent naming; the factory selects
a strategy by string while reusing builder validation. The public builder and
factory entry points are available from both import surfaces:

- `particula.dynamics.CondensationLatentHeatBuilder`
- `particula.dynamics.condensation.CondensationLatentHeatBuilder`
- `particula.dynamics.CondensationFactory`
- `particula.dynamics.condensation.CondensationFactory`

The shipped latent-heat factory key is `"latent_heat"`.

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
import particula as par
from particula.gas.latent_heat_strategies import ConstantLatentHeat

iso = (
    par.dynamics.CondensationIsothermalBuilder()
    .set_molar_mass(0.018, "kg/mol")
    .set_diffusion_coefficient(2.1e-5, "m^2/s")
    .set_accommodation_coefficient(1.0)
    .set_update_gases(True)
    .set_activity_strategy(physics["activity_strategy"])
    .set_surface_strategy(physics["surface_strategy"])
    .set_vapor_pressure_strategy(physics["vapor_pressure_strategy"])
    .set_species_map(physics["species_map"])
    .build()
)

staggered = (
    par.dynamics.CondensationIsothermalStaggeredBuilder()
    .set_molar_mass(0.018, "kg/mol")
    .set_diffusion_coefficient(2e-5, "m^2/s")
    .set_accommodation_coefficient(0.95)
    .set_theta_mode("batch")
    .set_num_batches(12)
    .set_shuffle_each_step(True)
    .set_random_state(7)
    .set_update_gases(False)
    .set_activity_strategy(physics["activity_strategy"])
    .set_surface_strategy(physics["surface_strategy"])
    .set_vapor_pressure_strategy(physics["vapor_pressure_strategy"])
    .set_species_map(physics["species_map"])
    .build()
)

latent_strategy = ConstantLatentHeat(latent_heat_ref=2.4e6)

latent = (
    par.dynamics.CondensationLatentHeatBuilder()
    .set_molar_mass(0.018, "kg/mol")
    .set_diffusion_coefficient(2e-5, "m^2/s")
    .set_accommodation_coefficient(1.0)
    .set_latent_heat_strategy(latent_strategy)
    .set_update_gases(True)
    .set_activity_strategy(physics["activity_strategy"])
    .set_surface_strategy(physics["surface_strategy"])
    .set_vapor_pressure_strategy(physics["vapor_pressure_strategy"])
    .set_species_map(physics["species_map"])
    .build()
)

factory = par.dynamics.CondensationFactory()
latent_factory_with_strategy = factory.get_strategy(
    strategy_type="latent_heat",
    parameters={
        **physics,
        "molar_mass": 0.018,
        "molar_mass_units": "kg/mol",
        "diffusion_coefficient": 2e-5,
        "diffusion_coefficient_units": "m^2/s",
        "accommodation_coefficient": 1.0,
        "latent_heat_strategy": latent_strategy,
    },
)

iso_factory = factory.get_strategy(
    strategy_type="isothermal",
    parameters={
        **physics,
        "molar_mass": 0.018,
        "molar_mass_units": "kg/mol",
        "diffusion_coefficient": 2e-5,
        "diffusion_coefficient_units": "m^2/s",
        "accommodation_coefficient": 1.0,
    },
)
latent_factory = factory.get_strategy(
    strategy_type="latent_heat",
    parameters={
        **physics,
        "molar_mass": 0.018,
        "molar_mass_units": "kg/mol",
        "diffusion_coefficient": 2e-5,
        "diffusion_coefficient_units": "m^2/s",
        "accommodation_coefficient": 1.0,
        "latent_heat": 2.4e6,
    },
)
```

Use direct `CondensationLatentHeat(...)` construction when you want to wire the
strategy manually. For the supported public workflow, prefer
`CondensationLatentHeatBuilder` or
`CondensationFactory().get_strategy("latent_heat", parameters=...)`. The
builder/factory path supports both documented latent-heat inputs:

- `latent_heat_strategy`: pass an explicit latent heat strategy object.
- `latent_heat`: pass a positive scalar fallback that the builder forwards to
  `CondensationLatentHeat`.

If both are supplied, the explicit `latent_heat_strategy` remains active and
the scalar value is preserved only as constructor input metadata.

### Skip-partitioning indices and gas updates

Use `skip_partitioning_indices` to zero-out selected species during rate/step
without touching others; combine with `update_gases` to control depletion.

```python
aerosol, physics = make_example([0.1, 0.2])
particle, gas = aerosol.particles, aerosol.gas
iso_skip = par.dynamics.CondensationIsothermal(
    **physics,
    molar_mass=[0.1, 0.2],
    diffusion_coefficient=[2e-5, 1.5e-5],
    accommodation_coefficient=[1.0, 0.8],
    skip_partitioning_indices=[1],  # second species stays in gas
    update_gases=True,
)
rates = iso_skip.rate(particle, gas, temperature=298.0, pressure=101325.0)
```

### Multi-species and particle-resolved batching

```python
aerosol, physics = make_example([0.018, 0.046])
particle, gas = aerosol.particles, aerosol.gas
multi = par.dynamics.CondensationIsothermalStaggered(
    **physics,
    molar_mass=[0.018, 0.046],
    diffusion_coefficient=[2e-5, 1.2e-5],
    accommodation_coefficient=[1.0, 0.7],
    theta_mode="batch",
    num_batches=24,
    shuffle_each_step=True,
)
particle, gas = multi.step(
    particle=particle,
    gas_species=gas,
    temperature=296.0,
    pressure=101325.0,
    time_step=0.25,
)
```

### Sub-steps in runnable pipelines

To let another process act on the newly grown particles, set `sub_steps`
on the whole sequence. In the example below, each of the 480 cycles starts
with 0.25 s of condensation. Coagulation sees those updated masses, then
wall loss acts on the resulting population. Together they advance the
simulation by 120 s.

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
iso = par.dynamics.CondensationIsothermal(
    molar_mass=gas.molar_mass.copy(), **physics,
)
wall_loss = par.dynamics.WallLoss(
    par.dynamics.SphericalWallLossStrategy(1e-3, 0.5, "discrete")
)
cond = par.dynamics.MassCondensation(condensation_strategy=iso)
coag = par.dynamics.Coagulation(
    coagulation_strategy=par.dynamics.BrownianCoagulationStrategy(
        distribution_type="discrete",
    ),
)
workflow = cond | coag | wall_loss
updated = workflow.execute(aerosol, time_step=120.0, sub_steps=480)
```

To test the interval, rebuild the same initial aerosol and run the sequence
with 960 cycles of 0.125 s. Compare the final vapor concentration and particle
number density at 120 s. With the setup above, the vapor concentration
changes from about 5.6175 × 10⁻⁸ to 5.6158 × 10⁻⁸ kg/m³ and the number
density from 9.7276 × 10⁷ to 9.7288 × 10⁷ m⁻³. Compare each difference
with the precision you need.

Calling condensation alone for 480 substeps before
one coagulation and wall-loss update leaves the other processes waiting
the full 120 s. That changes when they see the growing particles.

### Mass conservation, stability, and sanitization

- **Two-pass Gauss-Seidel** (staggered): theta split plus batch sweeps, with gas
  updated after each batch.
- **Batch clipping**: `num_batches` is clipped to the particle count to avoid
  empty batches.
- **Minimum radius clamp**: Radii are clipped to `1e-10 m`; zeros filled to avoid
  divide-by-zero.
- **Δp sanitization**: Non-finite partial-pressure deltas are zeroed before
  computing dm/dt.
- **Inventory limits** in the standalone `get_mass_transfer` helper apply
  first to each species' total evaporation and then to each bin's release.
  Uptake can use only the initial gas plus the actual release of that species.
  Gas inputs and signed particle gains per bin are both in kg/m³.
- **Gas updates optional**: `update_gases=False` leaves gas concentrations
  unchanged.

## Getting Started

### Quick start: isothermal condensation on a discrete distribution

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
particle = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete",
)
aerosol.particles = particle

condensation = par.dynamics.CondensationIsothermal(
    **physics,
    molar_mass=0.018,
    diffusion_coefficient=2e-5,
    accommodation_coefficient=1.0,
)
rate = condensation.rate(
    particle, gas, temperature=298.15, pressure=101325.0
)
particle, gas = condensation.step(
    particle=particle,
    gas_species=gas,
    temperature=298.15,
    pressure=101325.0,
    time_step=10.0,
)
```

### Staggered quick start with theta and batches

```python
aerosol, physics = make_example(0.018)
particle, gas = aerosol.particles, aerosol.gas
staggered = par.dynamics.CondensationIsothermalStaggered(
    **physics,
    molar_mass=0.018,
    diffusion_coefficient=2e-5,
    accommodation_coefficient=1.0,
    theta_mode="half",
    num_batches=4,
)
particle, gas = staggered.step(
    particle=particle,
    gas_species=gas,
    temperature=298.15,
    pressure=101325.0,
    time_step=5.0,
)
```

## Prerequisites

- Native `ParticleData` with an explicit population kind.
- `GasData`, aligned `EnvironmentData`, and process-owned vapor properties and mapping.
- Familiarity with particula dynamics and examples.

## Typical Workflows

### 1. Configure via builder

```python
aerosol, physics = make_example(0.05)
particle, gas = aerosol.particles, aerosol.gas
condensation = (
    par.dynamics.CondensationIsothermalBuilder()
    .set_molar_mass(0.05, "kg/mol")
    .set_diffusion_coefficient(1.5e-5, "m^2/s")
    .set_accommodation_coefficient(0.85)
    .set_update_gases(True)
    .set_activity_strategy(physics["activity_strategy"])
    .set_surface_strategy(physics["surface_strategy"])
    .set_vapor_pressure_strategy(physics["vapor_pressure_strategy"])
    .set_species_map(physics["species_map"])
    .build()
)
```

### 2. Run inside a runnable pipeline

```python
aerosol, physics = make_example(0.05)
particle, gas = aerosol.particles, aerosol.gas
condensation = par.dynamics.CondensationIsothermal(
    molar_mass=gas.molar_mass.copy(), **physics,
)
cond = par.dynamics.MassCondensation(condensation_strategy=condensation)
wall = par.dynamics.WallLoss(
    wall_loss_strategy=par.dynamics.SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type="discrete",
    ),
)
workflow = cond | wall
aerosol = workflow.execute(aerosol, time_step=30.0, sub_steps=120)
```

### 3. Particle-resolved batching with deterministic ordering

```python
aerosol, physics = make_example(0.018, resolved=True)
particle, gas = aerosol.particles, aerosol.gas
staggered = (
    par.dynamics.CondensationIsothermalStaggeredBuilder()
    .set_molar_mass(0.018, "kg/mol")
    .set_diffusion_coefficient(2e-5, "m^2/s")
    .set_accommodation_coefficient(1.0)
    .set_theta_mode("batch")
    .set_num_batches(32)
    .set_shuffle_each_step(False)
    .set_activity_strategy(physics["activity_strategy"])
    .set_surface_strategy(physics["surface_strategy"])
    .set_vapor_pressure_strategy(physics["vapor_pressure_strategy"])
    .set_species_map(physics["species_map"])
    .build()
)
aerosol = par.dynamics.MassCondensation(staggered).execute(
    aerosol,
    time_step=60.0,
    sub_steps=2,
)
```

## Use Cases

### Use case 1: Chamber growth with gas depletion

**Scenario:** Track condensational growth of secondary organic aerosol while
reducing gas phase mass.

**Solution:** Use `CondensationIsothermal` with `update_gases=True` and couple to
wall loss in one pipeline.

```python
aerosol, physics = make_example(0.15)
particle, gas = aerosol.particles, aerosol.gas
wall_loss = par.dynamics.WallLoss(
    par.dynamics.SphericalWallLossStrategy(1e-3, 0.5, "discrete")
)
cond = par.dynamics.MassCondensation(
    condensation_strategy=par.dynamics.CondensationIsothermal(
        **physics,
        molar_mass=0.15,
        diffusion_coefficient=1.8e-5,
        accommodation_coefficient=0.95,
        update_gases=True,
    )
)
workflow = cond | wall_loss
updated = workflow.execute(aerosol, time_step=120.0, sub_steps=480)
```

### Use case 2: Particle-resolved stability with batch staggering

**Scenario:** Particle-resolved simulation oscillates when large particles
dominate.

**Solution:** Switch to `CondensationIsothermalStaggered` with `theta_mode`
`"batch"` and multiple batches to spread updates and reduce lag.

```python
aerosol, physics = make_example(0.018, resolved=True)
particle, gas = aerosol.particles, aerosol.gas
stable = par.dynamics.CondensationIsothermalStaggered(
    **physics,
    molar_mass=0.018,
    theta_mode="batch",
    num_batches=24,
    shuffle_each_step=True,
)
aerosol = par.dynamics.MassCondensation(stable).execute(
    aerosol,
    time_step=10.0,
    sub_steps=2,
)
```

### Use case 3: Mixed-species with selective partitioning

**Scenario:** Only one of two vapors should condense; the other stays in gas.

**Solution:** Provide vector properties and set `skip_partitioning_indices` for
the species that should remain in gas; keep `update_gases` enabled for the
condensing species.

```python
aerosol, physics = make_example([0.018, 0.05])
particle, gas = aerosol.particles, aerosol.gas
selective = par.dynamics.CondensationIsothermal(
    **physics,
    molar_mass=[0.018, 0.05],
    diffusion_coefficient=[2e-5, 1.6e-5],
    accommodation_coefficient=[1.0, 0.5],
    skip_partitioning_indices=[1],
    update_gases=True,
)
particle, gas = selective.step(
    particle=particle,
    gas_species=gas,
    temperature=300.0,
    pressure=101325.0,
    time_step=5.0,
)
```

## Fixed steps with statistical particles

A fitted statistical row can contain a range of dry masses and compositions.
During condensation, each flank of a fitted triangle carries a linear
profile of per-particle material masses, including liquid water. The native
solver evaluates material transfer at the endpoints using their physical
multiplicities. Initially the outside endpoint represents one third of the
flank count and the mode represents two thirds. Growth can move the two
ends by different amounts. Number and species CDF diagnostics integrate
the resulting profile continuously.

The following recipe uses the `make_example` helper above to fit a dry
organic material and liquid water. The gas-to-material map in that helper
places organic vapor in lane zero and water vapor in lane one.

```python
statistical_box, physics = make_example([0.09, 0.018], resolved=True)
statistical_box.particles = par.particles.StatisticalParticleData.from_resolved(
    statistical_box.particles, species=("organic",), water_index=1
)
strategy = par.dynamics.CondensationIsothermal(
    **physics,
    molar_mass=[0.09, 0.018],
    diffusion_coefficient=[1e-5, 2e-5],
    accommodation_coefficient=[0.8, 1.0],
)
process = par.dynamics.MassCondensation(strategy, statistical_flank_intervals=1)
process.execute(statistical_box, time_step=0.01, sub_steps=4)
```

CPU execution evaluates the native rate at every distinct shape node. With
multiple substeps it binds the node mapping once per call and reuses it as
the masses change. Retirement triggers a fresh binding before the next
substep. Staggered transfer also rebinds if nodes in a subgroup become
identical, so batch order and random draws follow the live population. Each
new call reads the current parcel, including changes from regrouping and
exchange. If a later substep fails, the completed substeps remain visible.

Fixed-step CPU condensation uses the represented count to decide whether
a node is occupied. In a very large box, a positive count divided by the
air volume can round to zero in float64. The member can still grow or
evaporate in kg per particle. Its contribution to the bulk rate (kg/m³/s)
and gas change (kg/m³) can be zero. Check `water_mass_inventory` (kg per
box) for changes too small to resolve in the gas concentration.

The CPU solver raises `ValueError` before publishing a substep if the
omitted gain or loss for one material is representable in kg/m³. Even a
smaller transfer can change how the gas concentration rounds when combined
with the initial vapor and other members. The solver also rejects a missed
change to that stored concentration. With gas updates enabled, the solver
tracks gains and losses separately across batches and substeps of one
`MassCondensation.execute` call. It stops before the first update that
would miss a representable transfer. Earlier successful substeps remain
visible. A new call starts from the supplied gas concentration.

This accounting across substeps applies to the built-in fixed steps and
subclasses that inherit their execution and copy hooks. If you override
`execute`, a batch execution hook, the strategy's `step` or `__copy__`,
your implementation is responsible for carrying rounding errors between
substeps, even if it calls `super()`.

In an affected box, the latent heat diagnostic sums signed changes for all
represented members before rounding the total to float64 joules. Opposing
contributions can cancel even when each exceeds the float64 range. An
out-of-range total raises `ValueError` before the substep is published.
The diagnostic covers only the last accepted substep. Exact checks include
ordinary members of an affected box because their contributions can change
how the gas rounds. Boxes with varied counts and masses therefore require
more work than boxes with identical members.

The solver's default material order is the fitted dry species followed by
water. Set `statistical_water_index` to insert water at a different position.
Use the same order in the activity, surface and gas-to-particle material
mapping. For example, binary BAT uses water at index zero. With
`update_gases=True`, the gas and particles share a finite inventory in
each box. With prescribed gas, the external reservoir supplies the net
transfer. A particle with liquid water and zero dry mass still contributes
to particle number.

When complete evaporation cuts through a broad group, the number surviving
is particularly sensitive to resolution. Fixed-step `MassCondensation` retires
each completely depleted endpoint (zero dry and water mass) together with its
associated multiplicity, while preserving dry-free water-only survivors with
zero dry diameter. By contrast, adaptive ODE solvers (`CondensationODE` and
`GPUCondensationODE`) keep the active node domain fixed and reject complete
evaporation at `min_step` without retiring nodes. Set
`statistical_flank_intervals` to subdivide each original flank into
equal-number intervals before evaluating transfer at sharp dry evaporation
fronts. Compare survivor counts at increasing resolutions for such cases. A
finer setting costs more evaluations and storage. When standalone condensation
first decodes a compact fit, it uses rank-coarsened subgroup-level quadrature
by default. This averages chemistry ranks within each subgroup while preserving
the slopes along both triangle flanks. It uses at most three nodes per
subgroup before refinement.

After a parcel exchange, use `transport.to_statistical_particles(parcel)` to
obtain an independently owned population for each parcel's forcing.
Detachment retains all distinct fitted chemistry ranks, up to nine per
subgroup. Condensation reuses these flanks, so it can require more storage
and rate evaluations at the same core and buffer row capacities.
[GPU support](../gpu/support.md#fixed-step-statistical-condensation) covers
device binding, fixed-four stepping, and restart. For adaptive integration,
see [Statistical particles in an adaptive box](numerical-integration.md#statistical-particles-in-an-adaptive-box).

## Configuration

| Option | Description | Default |
|--------|-------------|---------|
| `molar_mass` | Molar mass of condensing species [kg/mol]. | Required |
| `diffusion_coefficient` | Vapor diffusion coefficient [m^2/s]. | `2e-5` |
| `accommodation_coefficient` | Mass accommodation coefficient (unitless). | `1.0` |
| `update_gases` | Whether to deplete gas concentrations during step. | `True` |
| `skip_partitioning_indices` | Species indices to exclude from partitioning. | `None` |
| `latent_heat_strategy` | Optional latent heat strategy. | `None` |
| `latent_heat` | Scalar fallback latent heat [J/kg]. | `0.0` |
| `heat_transition_factor` | Heat conductance multiplier in (0, 1], scalar or full gas order. | `None` shares the vapor factor. |
| `vapor_ventilation_factor`, `heat_ventilation_factor` | Airflow enhancements ≥ 1, scalar or one per particle slot. | Each defaults to 1 (still air). |
| `theta_mode` | Staggered theta selection: `"half"`, `"random"`, `"batch"`. | `"half"` (staggered) |
| `num_batches` | Gauss-Seidel batch count (clipped to particle count). | `1` |
| `shuffle_each_step` | Shuffle particle order each step (staggered). | `True` |
| `random_state` | Seed / RNG for theta draws and shuffling. | `None` |
| `sub_steps` | Runnable-only: split `time_step` into `sub_steps`. | `1` |
| `algorithm_mode` | Runnable-only: `"optimized"`, `"reference"`, or opt-in `"mixed_precision"` (adaptive ODEs accept `"optimized"` or `"reference"`). | `"optimized"` |

## Best Practices

1. **Match strategy to stability needs**: Use simultaneous isothermal for bulk
   runs; switch to staggered with batches when particle-resolved lag or
   oscillations appear.
2. **Choose sensible batches**: Start with `num_batches` near √N for
   particle-resolved cases; never exceed particle count.
3. **Control gas coupling explicitly**: Set `update_gases=False` when gas is
   externally prescribed; leave it on for conservation.
4. **Use skip indices sparingly**: Limit `skip_partitioning_indices` to species
   that should remain entirely in gas.
5. **Sub-step when composing processes**: Increase `sub_steps` to reduce
   operator-splitting error when coupling with wall loss or coagulation.

## Limitations

- Continuous adaptive integration is available separately through the concrete
  [numerical integration APIs](numerical-integration.md); it does not change
  these strategies' finite-step or staggered behavior.
- Staggered solver is Gauss-Seidel only; other solvers are not exposed.
- Factory supports `"isothermal"`, `"isothermal_staggered"`, and
  `"latent_heat"` only.
- Direct low-level GPU latent heat is a per-species rate correction only; it
  has no temperature feedback or strategy/`Runnable` integration. Its signed
  `energy_transfer` sidecar is finalized-transfer diagnostic bookkeeping only.
- The minimum-radius clamp (1e-10 m) is a numerical safeguard, not evidence
  of physical validity at that scale; sub-continuum physics is out of scope.

## Related Documentation

- **Dynamics overview**: [Wall loss strategy system](wall-loss.md)
- **Examples**: [docs/studies/examples/coupled-populations/index.md](../../studies/examples/coupled-populations/index.md)
- **Latent-heat example (latent-heat example)**: [CPU latent-heat condensation bookkeeping](../../studies/examples/particle-processes/condensation/condensation_latent_heat.py)
- **CPU integration baseline**: `particula/integration_tests/condensation_latent_heat_conservation_test.py`
- **Theory**: [docs/theory/index.md](../../theory/index.md)

## FAQ

### When should I choose staggered over isothermal?

Choose `CondensationIsothermalStaggered` when particle-resolved runs show
numerical oscillations or lag, or when you need reproducible Gauss-Seidel
ordering with batches and theta control.

### How do theta modes differ?

- `"half"` uses θ = 0.5 for symmetric two-pass updates.
- `"random"` draws θ per particle with the configured RNG to reduce ordering
  bias.
- `"batch"` uses θ = 1.0 and relies on batch ordering for staggering.

### How is mass conserved?

Check each gas–material pair across an isolated condensation step with
`update_gases=True` and fixed box volume. For example, if the water vapor
concentration falls by 2 µg/m³ in 0.25 m³, the water inventory in the
particles should increase by 0.5 µg (5 × 10⁻¹⁰ kg). An equal decrease in a
different vapor would give the same total mass change while assigning the
uptake to the wrong material.

Before stepping, copy `particle.species_mass_inventory` and
`gas.concentration`, since the step changes the containers in place. For
each pair in your species map, subtract the saved particle inventory from
the new value for that material. Compare the gain in kg to the decrease in
the mapped gas concentration times the box volume. The particle inventory
already includes slot multiplicity or radius-PDF quadrature. Multiplying it
by population again would count the same particles twice. If the workflow
also removes particles by wall loss, perform this check before that removal.

A small transfer may be less than half the spacing between adjacent
floating-point gas concentrations. Within one CPU `MassCondensation.execute`
call, the built-in strategies carry the gas rounding error for each box and
vapor across substeps. Staggered condensation also carries that error
between batches in both sweeps, even for a single direct strategy step.
Each rate uses the corrected concentration. If it rounded up, the uptake
limit uses the next lower representable value so a later batch cannot
spend gas already taken up by earlier batches.

For a check near this limit, subtract the realized particle gain per unit
volume from the initial gas concentration once and compare the result to
the final concentration at the precision of the gas storage.

Each new call starts from the supplied state. Separate calls can still lose
individually unrepresentable changes. With `update_gases=False`, the gas
stays prescribed and the external reservoir supplies or receives the transfer.

## See Also

- [Wall loss strategy system](wall-loss.md)
- [Particle phase examples](../../studies/tutorials/building-an-aerosol/particles/index.md)
- [Simulations overview](../../studies/examples/coupled-populations/index.md)
