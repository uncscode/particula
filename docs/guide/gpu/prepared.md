# Prepared GPU simulations

Build a native CPU `Aerosol`, choose supported dynamics, and call `prepare()`
to upload its particle, gas and environment state once. The returned
`PreparedSimulation` owns a fixed GPU workspace. Repeated steps stay on that
device; `snapshot()` returns a detached CPU aerosol for analysis and plotting.
The initial aerosol remains unchanged.

[Install Warp and the plotting tools](index.md#install-warp-for-your-project)
before running the example. The [complete quick start](../../studies/tutorials/working-with-gpu/gpu_prepared_quick_start.py)
constructs all inputs and plots the resulting distributions. With an existing
native `aerosol` and configured `condensation` and `dilution` runnables:

```python
from particula import Backend

processes = condensation | dilution
with processes.prepare(
    aerosol, backend=Backend.WARP, device="cuda:0",
    time_step=1e-6, root_seed=42,
) as simulation:
    simulation.run(steps=1000)
    simulation.update_environment(temperature=283.15)
    simulation.capture()
    simulation.run(steps=2000)
    summary = simulation.diagnostics()
    checkpoint = simulation.checkpoint()
    result = simulation.snapshot()

with processes.resume(checkpoint) as continuation:
    continuation.run(steps=1000)
    later = continuation.snapshot()
```

This is explicit CUDA execution. Warp must be installed and the selected GPU
available; an unavailable target raises instead of substituting CPU execution.
`Backend.WARP` with `device="cpu"` is a separate regression path. Native NumPy
CPU execution continues to use the existing runnable execution methods.

## Supported process plans

Preparation validates exact supported classes and their configuration before
upload. Compose ordered subsets with `|`, with one occurrence of each family.
The order is scientifically meaningful. Supported preparation is narrower than
the full collection of CPU strategies or direct GPU mechanism masks.

| Family | Prepared support | Boundaries |
| --- | --- | --- |
| Condensation | `MassCondensation` with isothermal or latent-heat strategy | Native discrete or resolved populations; explicit species maps; supported ideal, κ and homogeneous binary BAT activities and constant/Water Buck vapor-pressure models; four fixed equal GPU substeps. |
| Coagulation | `Coagulation` with Brownian, charged, SP2016 Stokes sedimentation, ST1956 shear, or their combined strategy | Particle-resolved, equal positive active counts, default interpolation controls; at most one of each mechanism. A charged strategy selects its fit; combining it explicitly with Brownian sums both terms. |
| Dilution | `Dilution` with exact exponential strategy | Counts/densities and gas inventory decrease consistently; no volume change. |
| Wall loss | `WallLoss` with neutral or [coupled](../processes/wall-loss.md#choosing-a-strategy-and-backend) spheres, cylinders and boxes, or image-enhanced spheres and boxes | Particle-resolved. Preparation freezes the geometry and field settings. Retired slots retain native raw-count semantics. |
| Nucleation | `Nucleation` with activation or kinetic strategy | Resolved unit-count, neutral injection with explicit species mapping, integral event demand and fixed capacity; supported exhaustion/resampling policy is retained. |
| Ion source | `IonPairSource` with constant production | Paired Poisson unit-count injection into fixed capacity; independent source RNG and inventory ledger. |
| Ion cleanup | `IonNeutralCleanup` | Exports neutral ion-only products from reserved material lanes; retains neutralized aerosol particles and records exported mass. |
| Ion condensation exclusion | `IonCondensationExclusion` | Companion configuration gating ion-only vapor proposals before inventory limiting in every substep. |
| Seed cohort | `SeedCohort` | Original unit-count seed lineages; first passage before background capture; observes after every physical process. |
| Diameter crossings | `DiameterCrossings` | Fixed-step Warp CPU, resolved unit counts, monotone isothermal growth, Brownian coagulation and optional wall loss. |

For a fitted statistical population, use a [coupled cycle](#coupled-statistical-cycles)
or prepare a single coagulation runnable
with `statistical_sampler="full_pairs"` (default) or `"size_first"` (built-in Brownian).
See the [statistical sampler work limits and restart rules](support.md#statistical-coagulation).

Prepared charged coagulation accepts `HardSphereKernelStrategy`,
`CoulombDyachkov2007KernelStrategy`, `CoulombGatti2008KernelStrategy`,
`CoulombGopalakrishnan2012KernelStrategy`, and `CoulumbChahl2019KernelStrategy`
inside `ChargedCoagulationStrategy`. The selected fit is frozen and included in
checkpoint compatibility. Each uses the shared stochastic sampler and bounded
parallel pair maximum reduction. Capture and resume use the same model.
Custom subclasses and unsupported interpolation controls reject before upload.

Pass `coagulation_work_config=CoagulationWorkConfig(...)` to `prepare()` to
set the per-box trial budget and collision-buffer byte limit. Import this
configuration from `particula.gpu.kernels.coagulation`. Budgets and sampler
version are frozen in checkpoints. All 15 nonempty mechanism subsets share
exact tiled pair reduction with quadratic work and bounded scratch; population
size has no algorithmic cap. Slot indices remain signed int32. Prepared
sedimentation retains the CPU strategy's mean material density convention;
the direct kernel uses each particle's effective density. Both use Stokes
settling at unit efficiency. Warp CPU and CUDA preparation reject
`settling_model="drag"` and any supplied `collision_efficiency`, including
in a combined strategy.

By default, each step admits conservative trial demand before touching coagulation outputs,
particles or RNG. Excessive demand latches a failure; `synchronize()`,
`snapshot()` or another observation boundary reports it. Reduce the configured
timestep and prepare a fresh owner. Adaptive admission is available through the optional policy below. See
[direct configuration and preflight](direct/coagulation-configuration.md).
See the [charged model comparison](../../studies/validation/coagulation/charged-aerosols/gpu_charged_models.py).
The [charged coagulation validation record](../../studies/validation/coagulation/charged-aerosols/index.md)
lists actual CUDA checks and remaining scientific boundaries.
For explicit atmospheric ions, use the separate
[atmospheric collision configuration](#atmospheric-ion-collisions) below.

Condensation uses each mapped vapor’s diffusivity and molar mass at the
current box temperature, matching the [default CPU diffusion path](../processes/condensation.md#vapor-diffusivity-and-the-collision-limit).
Restarting an older viscosity-based plan with this transport law fails
the configuration check.
It requires compatible
material/surface density, surface-tension model and molar masses. Ideal mass or
volume activity has narrower single-material/inactive support. Unsupported
custom classes, PDF populations, staggered/adaptive stepping, multiple volatile
material mappings or unsupported thermodynamics reject explicitly. See the
[direct condensation configuration](direct/condensation-configuration.md) for
underlying physics and the executable preparation error for a rejected plan.
Latent energy is diagnostic bookkeeping, not automatic temperature feedback.
For the supported single-phase volume-weighted surface model, each particle
uses its own composition and requires uniform physical material densities;
separate surface-weighting density translation is not implemented. CPU surface
mixing and Kelvin terms preserve that particle axis as well; independent rows
are never averaged into one mixture.

Process configuration, timestep, box layout and buffer capacity are frozen.
Editing the original Python strategy after preparation does not change a running
simulation. Changing these requires a new preparation; a checkpoint resume also
requires matching configuration and the exact supported device.

## Adaptive coagulation intervals

Use an adaptive interval when a physical box outgrows its original trial
budget during a run. Each admitted pass recomputes the rate majorant from the
current particles. All boxes first try the time remaining to the observation.
The controller halves this duration until every box can schedule its full
demand. It consumes random draws only after admission. The final duration
covers the observation interval within eight fp64 ULPs. Timestep convergence
and sampling of rare particles require separate scientific checks.

```python
from particula.gpu.kernels.coagulation import (
    CoagulationSubcyclingConfig, CoagulationSubcyclingError,
    CoagulationWorkConfig,
)

policy = CoagulationSubcyclingConfig(
    min_substep=0.001, max_subcycles=32, max_device_bytes=64 * 1024**2
)
with processes.prepare(
    aerosol, device="cuda:0", time_step=1.0,
    coagulation_work_config=CoagulationWorkConfig(max_trials_per_box=256),
    coagulation_subcycling=policy,
) as sim:
    try:
        sim.step()
    except CoagulationSubcyclingError as error:
        print(error.diagnostics["reason"], error.diagnostics["remaining_seconds"])
        committed = sim.checkpoint()
        with processes.resume(
            committed, retry_subcycling=CoagulationSubcyclingConfig(
                min_substep=0.0001, max_subcycles=128, max_device_bytes=128 * 1024**2
            ),
        ) as retry:
            retry.step()
            print(retry.coagulation_diagnostics()["substep_sizes"])
```

The trial cap, allocated collision slots and half the active slot count all
limit a pass. The byte cap on the scratch pair buffer determines its capacity
at setup. The device-memory ceiling covers a conservative reservation for
Particula's live arrays, rollback copies, bounded history and ordered pair
log. A one-pair-per-box buffer is the minimum. The reservation can exceed the
eventual allocation when a process shares scratch arrays. CUDA context,
allocator pool, compiled modules and graph runtime storage are additional
driver costs. No arrays grow during a step.

A prepared step saves device state before running the first process and reads
one compact commit status at the end. Condensation, sources, dilution and
wall loss each run once at their declared positions with the outer timestep.
Field and cohort updates follow every admitted merge. A subcycling limit
restores the entire attempted interval on device, including earlier processes,
pair buffers and RNG. Earlier steps in `run(n)` stay committed. Custom process
adapters are excluded because their external writes cannot be restored.
Physical-domain and unexpected execution errors follow the terminal fault path.

`coagulation_diagnostics()` returns a row per accepted pass and box, including
majorant, active slots, remaining-interval demand, accepted-duration demand,
work limits and their ties, scheduled and attempted trials, and actual mergers.
`include_pairs=True` downloads the ordered interval log. For pass i in box b,
slice from the previous `pair_end_offsets[i-1,b]` (zero for the first pass)
to `pair_end_offsets[i,b]`. The device scratch pair buffer holds the last pass.
`last_rejection` preserves tentative counts separately, marked `rolled_back`. Its `last_*` fields
include the last candidate duration, demand for the remaining interval,
active counts and controlling capacities, even on a first-pass rejection.
`allocation_bytes` reports retained live and restore storage. Fresh owners
collect diagnostics starting at their first step.

Adaptive checkpoints freeze the controller version, policy, outer timestep and
sampler configuration. Ordinary resume uses the same random streams and
policy. An explicit retry can lower the minimum, raise the pass or memory
ceiling, or combine these changes. The new owner records the change in
`policy_change` and requires explicit capture for graph execution. Captured
steps use the same bounded device decisions as ordinary steps. Once a step
finishes, unused passes skip physics and RNG. A recoverable rejection keeps
the existing owner's graph valid. The worked example follows two cloud boxes
through exhaustion and retry. [Adaptive cloud coagulation](../../studies/validation/coagulation/adaptive/adaptive_coagulation.py)

## Atmospheric ion collisions

Choose the process by the particles you track. If every slot represents
an aerosol and you already know its charge, use a charged coagulation
strategy. If you also track free ions that can attach or recombine, use
the atmospheric process below. Changing the aerosol fit alone leaves
the ion attachment law unchanged.

Check the setup before copying values from the
[CPU ion comparison](../../studies/examples/particle-processes/coagulation/charged-particles/ionparticle-coagulation.py).
That calculation uses a 0.45 nm **radius** at 278 K. The prepared
[ion balance](../../studies/validation/coagulation/charged-aerosols/gpu_ion_balance.py)
uses a 0.5 nm **diameter** at 298.15 K. The CPU temperature lies outside
the LF2013 attachment conditions. The ion-only balance has no aerosol
partners, so use it to check production and recombination first.

`AtmosphericCoagulation` from `particula.dynamics.ions.coagulation` selects
one collision law per pair within the existing prepared sampler:

- aerosol–aerosol: the selected `charged_model`;
- free ion–aerosol: the conductive-air LF2013 attachment coefficients;
- opposite free ions: a constant recombination coefficient, default
  `1.7e-12 m³/s`;
- same-sign free ions and neutral ion-only products: zero collision rate.

This is one coagulation process, so do not compose a second `Coagulation` with
it. Supply distinct `positive_species` and `negative_species` material lanes.
Active particles must have unit represented counts. Positive ions have mass
150 u and charge +1; negative ions have mass 90 u and charge −1. The module
exports `POSITIVE_ION_MASS` and `NEGATIVE_ION_MASS` in kg for source setup.
Choose physical material densities to obtain the intended free-ion diameter;
these densities continue to determine volume after attachment.

LF2013 is restricted to 298.15 K and 101325 Pa, integer aerosol charge between
−100 and +100, and the published radius interval for each charge and polarity.
The global radius domain is 0.2 nm–10 µm. State and needed attachment rates are
validated on the device before collision sampling; invalid states or unsupported
fits fault at observation without advancing the collision RNG or applying merges.
A prior process in the same ordered step may already have completed.

The default `omitted="reject"` rejects repulsive rates below the table's fitted
radius interval. `omitted="lower"` assigns zero and `omitted="upper"` assigns
the published omission cutoff, `1e-15 m³/s`, only in those omitted repulsive
regions. These are explicit sensitivity bounds, not an extrapolation. Report
both when using this uncertainty treatment. Other unsupported inputs still
reject. Fits are evaluated only for polarities currently present in a box.

Ion source, cleanup and condensation-exclusion material maps must agree.
Sources must use the reference ion masses. Condensation requires the explicit
`IonCondensationExclusion` companion. Recombination products conserve their
material masses until cleanup exports them; neutralized aerosols remain active.
The collision law supports CUDA capture and checkpoint continuation. Derived
classifications and rates are rebuilt from physical state each step.

The [ion-balance example](../../studies/validation/coagulation/charged-aerosols/gpu_ion_balance.py)
checks production, recombination and export against an independent finite-box
reference. The [validation record](../../studies/validation/coagulation/charged-aerosols/index.md)
distinguishes pair-law, conservation and finite-population decay evidence from
the [Lucky Few sensitivity study](../../studies/examples/coupled-populations/charged-aerosols/gpu_lucky_few.py).
Its rate assumptions do not guarantee bounds on survival probability.
The coefficients follow
[López-Yglesias and Flagan (2013)](https://doi.org/10.1080/02786826.2013.783684).

## Coupled statistical cycles

A prepared statistical cycle can grow newly nucleated particles, collide
them, remove material and exchange the survivors between boxes in a single
device step. The order of the runnables determines which particles and
gases the next operator sees. All boxes advance by one interval. Free-ion
kinetics and then simultaneous exchange run at the end of that interval.

For a fitted aerosol with at least two boxes, this example transfers 2% of
the first box and 1% of the second box each second. The air volumes and
gas stay local. The rates use the physical IDs in the fitted population.

```python
from particula.dynamics import (
    BrownianCoagulationStrategy, Coagulation, Dilution, DilutionStrategy,
)
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.particles.statistical_exchange import StatisticalExchange

first, second = aerosol.particles.box_ids[:2]
exchange = StatisticalExchange(((first, second, 0.02), (second, first, 0.01)))
cycle = Coagulation(BrownianCoagulationStrategy("particle_resolved")) | Dilution(
    DilutionStrategy(0.001)
)
with cycle.prepare(
    aerosol, device="cuda:0", time_step=1.0, root_seed=42,
    statistical_coupling=StatisticalCoupling(exchange=exchange),
) as simulation:
    simulation.capture()
    simulation.run(3)
    save_checkpoint(simulation.checkpoint(), "mixed.npz")

with cycle.resume(load_checkpoint("mixed.npz")) as continued:
    continued.capture()
    continued.step()
    after_four_seconds = continued.snapshot()
```

For Warp CPU, set `device="cpu"` and omit both `capture()` calls. On either
device, `step()` operates on resident arrays. Use `snapshot()` to download a
fitted population or `diagnostics()` for bulk concentrations. In this
shared layout, `active_slots` counts occupied solver endpoints. Several
endpoints can belong to one statistical row.

Each positive endpoint count must be at least the smallest normal
float64 value (about 2.23 × 10⁻³⁰⁸ particles). Subdividing a fitted
flank can put an endpoint below this limit even when the original
flank is valid. In that case `prepare()` raises `ValueError` before
upload. Fewer `statistical_flank_intervals` can help if the coarser
resolution is suitable for your calculation.

At upload, the solver multiplies each relative endpoint count by
its row weight to store a physical count. When the weight is not a
power of two, rounding each product can change the endpoint ratio
slightly. Near the minimum, a loss calculated from the original
relative counts can therefore give a different result.

Each flank and each subgroup must also have a finite total count.
Flanks with the same exchange origin belong to one subgroup even
when different growth histories give them different masses.
Exchange checks these limits after combining matching flanks.
Nucleation can add newborns to an existing point. The solver checks
the resulting subgroup total before updating particles or removing
gas. New point products and survivors must meet the same limits.

Losses split the rounded surviving flank total between endpoints. At the
float64 limit this can round differently from multiplying each
endpoint by the survival fraction independently. The limits apply
to the stored counts.

Near the minimum, the solver computes both shares in scaled units
before rounding each to a physical count. For example, let `m` be
the smallest normal float64 value. If the surviving total is one
float64 step below `2 * m` and the shares are equal, both round to
`m` under round-to-nearest, ties-to-even. Their stored sum is then
`2 * m`, one step above the input to the split.

A violation during a step faults the cycle at synchronization,
including when `checkpoint()` synchronizes the device. Resume from
an earlier valid checkpoint. Restart also rejects saved subnormal
endpoint counts and overflowing flank or subgroup totals.

When small and large populations share a row, `snapshot()` limits
the row weight so that dividing by it keeps every positive endpoint
count in the normal range. The weight remains a power of two to
preserve integer counts for later binomial draws.

### Choose the fixed workspace

Each occupied slot represents a fitted flank or a point. A flank has two
weighted endpoint masses, each with all dry species followed by liquid
water. The solver retains all fitted composition ranks. Growth and
chemistry advance the endpoint masses. Collision, wall and ion rates use
each flank's mean wet member. Removing members scales both endpoint
counts. Newly activated points can take part in subsequent operations
during the same step. A snapshot maps products back to core and buffer
rows while retaining distinct compositions and charges.

When no row is free, the snapshot assigns each new subgroup to the
core row closest in log wet mass. It compares the mean mass per particle
(dry material plus water, in kg), weighting each endpoint by its physical
count. Flanks from the same incoming origin travel together. The snapshot
scales the sums for each row and origin separately so that tiny counts
can still give a usable mean even when total mass rounds to zero.

`statistical_capacity` sets the **total flank slots per box**, including
vacancies. This differs from the number of statistical rows. By default
the largest initial flank count across boxes is increased by the core
and buffer row capacities. Set a larger value at preparation if many
distinct incoming shapes or daughter products must coexist. For example,
a box starting with 120 flanks has room for 80 more with
`statistical_capacity=200`. Both endpoint arrays and scratch are fixed
before recording a graph. The pair budget applies to live flanks.

The shared carrier is selected when a sequence includes an event or loss
process, or when either statistical option is supplied. Each process family
may occur once. Use fixed-step condensation, full-pair coagulation, native
activation or kinetic nucleation, wall loss, dilution and supported
[chemistry](../processes/resolved-chemistry.md#combine-chemistry-and-condensation).
Binomial loss requires integer counts on each live flank. The full-pair
event loop advances one parcel per worker. Its cost grows quadratically
with occupied flanks per event. Use the standalone sampler for size-first
selection or adaptive collision subcycling. Gas chemistry precludes graph
capture. A [saturation gate](../processes/nucleation.md#choose-the-saturation-used-by-a-gate)
requires condensation to refresh the ratio or an explicitly prescribed
ratio without condensation. This applies even when nucleation runs first
and dilution or chemistry changes the gas later. Staggered growth and custom extension
fields lack a shared projection. See [closed exchange](support.md#closed-statistical-exchange)
for fixed-grid limits.

### Continue a coupled run

Pass `ions=inventory` to `StatisticalCoupling` to carry free positive,
negative and neutral counts through dilution, exchange and restart.
Add `kinetics=StatisticalIonConfig()` from the same module for LF2013
events at 298.15 K and 101325 Pa. Reserve the two attached-material lanes
as described [below](#ions-with-statistical-particles). Use fixed
temperature with these kinetics. Read `simulation.ion_inventory` for an
independent copy of the current pools.

Use `update_environment()` and `update_gas()` between run segments.
A checkpoint saves gas, forcing, clocks, active and idle slots, the
transfer map, ion pools and the random counter for each physical box.
Resume the same ordered sequence on the same device. Capture again after
resume.

After a completed cycle, the gas left by nucleation can fall below
the precursor interval for the next birth. If an earlier process can
change that gas, `resume()` and `update_environment()` leave the interval
check to the next nucleation stage. For example, evaporation can return
vapor before nucleation runs. A saturation refresh alone or a reaction
with a fixed zero rate cannot defer this check. Fresh `prepare()` and explicit
`update_gas()` calls check the supplied gas immediately, even when you
pass the values from a snapshot.

At zero precursor concentration, nucleation skips the interval check
and forms no particles. If an active source encounters a positive
precursor concentration outside its validity interval, it adds no
particles and removes no gas. The next synchronization
reports a statistical event failure and faults the owner. Earlier stages
keep their changes, but you cannot take a snapshot or checkpoint of the
failed run. Resume from an earlier valid checkpoint. Other invalid event
rates, capacity exhaustion and exceeded work budgets also fault the owner.
Synchronize before relying on a step.

Changing capacity requires fresh preparation from a fitted state. This
resets each box's random counter to zero. Reusing the same `root_seed`
and logical box IDs replays the initial draws, even at a different
capacity. Choose a distinct seed for an independent segment. Statistical
collisions, binomial loss and ion events share one counter per box.
For atomic acceptance of a whole CPU cycle, see
[statistical CPU cycles](../getting-started/recording-restart.md#statistical-cpu-cycles).

## Ions with statistical particles

Use the direct ion step for a fitted aerosol at 298.15 K and 101325 Pa.
Reserve two nonvolatile dry columns for **attached** ion material. Free
positive ions (150 u), negative ions (90 u) and neutral recombination
products occupy separate pools outside the statistical rows. This excludes
them from condensation. Only map condensable gases to ordinary aerosol
materials. Aerosol–aerosol coagulation runs separately.

For example, if columns 1 and 2 hold the attached positive and negative
materials, start with empty pools and supply 10 pairs per box per second
in a 1 cm³ parcel. The source below is per cubic metre of air.

```python
from particula.dynamics.ions.statistical import (
    StatisticalIonInventory,
    advance_statistical_ions,
)

ions = StatisticalIonInventory.from_particles(
    aerosol.particles, positive_species=1, negative_species=2
)
for _ in range(5):
    result = advance_statistical_ions(
        aerosol, ions, 0.1, production_rate=1e7, cleanup=True, device="cuda:0"
    )
    ions = result.inventory
```

Pass the returned inventory to the next interval in the same box and
material order. For nonempty starting pools, supply `counts` with one
row per parcel and three physical counts in positive, negative, neutral
order. Each neutral contains one monomer of each sign. For either polarity,
initial free ions plus `result.pairs` equal remaining free ions plus
`result.recombined` plus the corresponding column of `result.attached`.
Cleanup exports only neutral products and records their count in
`result.exported`. Attached ions change charge by one elementary charge
per member and add one monomer mass to the corresponding dry column.

Pair production, LF2013 attachment and opposite-ion recombination compete
in a continuous-time event simulation. For counts $N_1$ and $N_2$, each
binary event transfers $w=\min(1,N_1,N_2)$ members at frequency
$K N_1 N_2/(V w)$ for parcel volume $V$ and rate coefficient $K$. This
preserves the expected material transfer rate for fractional populations.
The variance then differs from a unit-event simulation. Each fitted
flank uses its mean wet mass for attachment. Surviving parents retain
their original flanks and each changed member enters a point subgroup.
Use the LF2013 domain and omitted-rate policies described above.

The direct call defaults to NumPy. Warp `"cpu"` and `"cuda:0"` run each
parcel's event sequence on the selected device and return updated CPU
state. The direct GPU call requires explicit inventory handoff.
[Prepared statistical cycles](#continue-a-coupled-run) and
[statistical CPU cycles](../getting-started/recording-restart.md#statistical-cpu-cycles)
can carry and checkpoint these pools automatically.
Work is limited to 1,024 events per box per call by default. An exhausted
budget rejects the interval without publishing aerosol or random-stream
changes. Shorten the interval or raise `max_events` within the workspace
limit.

## Paired ion production

`IonPairSource` from `particula.dynamics.ions.source` is an explicit,
prepared-only particle source. It composes with runnables using `|`. Supply
`production_rate` in ion pairs m^-3 s^-1, distinct positive/negative material
indices, and each ion's mass in kg. It samples a Poisson number of pairs per
box per step, with mean `production_rate * volume * time_step`. Each event
inserts both polarities with unit count and charges +1 and -1.

The source owns a separate random stream keyed by the root seed and logical
box identity. It participates in native CUDA capture and exact checkpoint
continuation. `simulation.ion_source_diagnostics()` returns detached cumulative
`injected_pairs` and extensive `injected_mass` [kg, box by particle species].
Include these external inputs in conservation checks.

Free slots must accommodate both members of every sampled pair. Insufficient
capacity faults the simulation at observation; no partial pair, resampling or
volume scaling occurs. The Poisson mean is bounded at one million pairs per
box per step and uses Warp's float32 Poisson parameter. Ordinary particle
state and inventories remain fp64. Zero production advances no source RNG.
CPU `execute()` is unsupported and rejects explicitly.

This source supplies particles, not atmospheric ion collision physics. Do not
interpret ordinary charged coagulation of these particles as validated
ion–aerosol attachment or ion–ion recombination.

Compose `IonCondensationExclusion` from `particula.dynamics.ions.condensation`
with `MassCondensation` to keep free ions and neutral ion-only products out of
vapor transfer. Specify the reserved positive/negative material indices; they
must match any ion source/cleanup configuration and must not be condensation
targets. Particles containing any other material remain eligible, including
aerosols carrying attached ions. Uptake and evaporation proposals are zeroed
for ion-only particles before gas inventory limiting in each substep. Physical
particle counts, masses and charges are never temporarily masked.

This configuration is frozen at preparation and preserved by capture/restart.
The native minimum-radius setting is a transport floor, not an exclusion rule.
Prepared condensation with a static surface-tension model supports different
physical material densities with a constant surface-model density for Kelvin
curvature. Composition-weighted surfaces reject mixed material densities before
upload because CPU surface weights and device physical-volume weights differ.
Physical particle volume still sums mass divided by each material's density.
Nonuniform surface-model
densities remain unsupported. This distinction allows equal-diameter ions of
different molecular masses without changing their physical material densities.

`IonNeutralCleanup` from `particula.dynamics.ions.cleanup` removes neutral
products containing both reserved ion materials and no other material.
Supply the same positive/negative material indices as the source. These lanes
must be reserved for ions; material composition is the classification contract.
Neutral aerosol particles with any mass in another lane are retained. Cleanup
does not itself model a recombination reaction or remove charged free ions.

Place cleanup at the chosen point in the ordered composition. By default it
exports every prepared step, reclaiming slots by zeroing all particle fields.
Set `interval_steps=N` for export on steps N, 2N, and so on; the physical interval
is `N * time_step`. Its phase survives capture and checkpoint continuation.
Unit-count validation still runs every step. Neutral products remain inert but
occupy slots between exports, so capacity must accommodate the entire interval.
Source-before-cleanup ordering can fault on capacity before an export later in
that same step.
`simulation.ion_cleanup_diagnostics()` observes detached cumulative
`exported_particles` and `exported_mass` [kg, box by species]. Exported charge
is exactly zero. Check each species' initial mass plus injected mass against
remaining mass plus exported mass. The ledgers participate in CUDA capture and
exact checkpoint continuation. Unit active counts are required throughout;
evolving fractional counts fault before a box is modified.

## Count products reaching a diameter

Use `DiameterCrossings` to count the particles that reach a chosen diameter by
vapor uptake or by merging. A 4 nm sphere that grows to 5 nm contributes one
growth event. Two equal-density 4 nm spheres form one 5.04 nm product and
contribute one merger event. If either parent was already 5 nm or larger, the
merger contributes zero. A subsequent loss leaves the recorded event intact.
The diameter is the spherical equivalent of the summed material volumes.

Compose the observer with the physical processes in their intended order.
Take two readings on the same trajectory to calculate per-box and pooled
interval rates. The first column is growth and the second is coagulation.

```python
from particula.execution.crossings import DiameterCrossings

processes = condensation | coagulation | DiameterCrossings(target_diameter=5e-9)
with processes.prepare(aerosol, device="cpu", time_step=1.0) as sim:
    start = sim.crossing_observation()
    sim.run(10)
    interval = sim.crossing_observation().interval_since(start)
    growth_counts = interval.counts[:, 0]
    merger_rates = interval.rates[:, 1]  # m⁻³ s⁻¹ in each box
    pooled_rates = interval.pooled_rates  # both channels over total exposure
```

The observer starts at zero and checks each accepted isothermal condensation
substep and each applied Brownian pair. A decrease in particle material volume
faults the simulation when synchronized or observed. Use fixed box volumes,
one particle per occupied slot, and fixed-step Warp CPU execution. Prepared
checkpoints preserve the cumulative counts and box identities, so an interval
can begin before a checkpoint and end after its exact continuation.

The [worked growth and merger examples](../../studies/examples/particle-processes/coagulation/diameter_crossings.py)
illustrate the effect of sampling cadence. The [CLOUD comparison](../../../studies/cloud-1833/FOLLOWUPS.md#check-how-simulated-particles-reach-5-nm)
checks the counting rule on the same events as the reference study.

## Original seed lineages

`SeedCohort` from `particula.execution.cohort` adds an observer to a prepared
composition. Supply distinct `seed_species` and `background_species` indices
and `target_diameter` [m, default 50 nm]. At preparation, each active particle
containing seed material contributes one original lineage; particles containing
background material receive a persistent background label. Labels describe the
initial population, not a later test of material composition.

The observer runs after every physical process, regardless of where its
configuration appears in the composition. It follows successfully applied
coagulation pairs, adds unresolved lineage counts on seed–seed mergers, and
clears donor labels before slot reuse. Any background merger captures unresolved
lineages before the merged particle's diameter is tested. A lineage that already
reached the threshold remains successful after later mergers. Diameter uses the
sum of material volumes, consistent with the native spherical-particle model.

`simulation.cohort_diagnostics()` returns detached per-box arrays `initial`,
`reached`, `captured` and `unresolved`. The invariant is
`initial = reached + captured + unresolved`. At the chosen end time, unresolved
lineages are right-censored. These counts differ from surviving particle counts:
two seeds may become one particle while retaining two unresolved lineages.
The labels and outcome ledger survive native capture and exact checkpoint
continuation; they never modify physical mass, charge or the collision RNG.

Supported physical companions are condensation, coagulation, ion sources and
ion cleanup. Ion material lanes must be distinct from both cohort markers.
Removal, dilution and resampling processes reject because their lineage-outcome
semantics are not defined here. All active counts must remain one.
First passage is resolved at process boundaries, not interpolated within a
condensation substep or physical time interval. A survival study must test
timestep and process-order sensitivity before interpreting rare-event results.

## Registered custom processes

Register an exact process class in a caller-owned `ProcessRegistry` and pass it
as `process_registry=` to `prepare()` and `resume()`. Registration does not
implicitly apply to subclasses. An adapter implements two public methods:

- `plan(process, aerosol)` validates detached CPU state and returns a frozen
  `GPUProcessPlan` with instance name, extension ID/version, read/write names,
  immutable parameters, capabilities and optional persistent-state descriptors.
- `prepare(plan, context)` receives a `GPUPreparationContext` and returns a
  `PreparedOperation` retaining a launch-only handler and its resources.

The context exposes declared device arrays, the device and stream, timestep,
logical box IDs, a device clock and shared failure flag. It exposes no private
simulation owner. Allocate scratch during preparation. The retained operation
must not allocate, synchronize, download data or reseed streams during a step.
Callbacks are trusted numerical implementations; declarations are not a Python
or device-memory security boundary.

Built-in physics uses the same exact-type registration and retained operation
records. Its internal preparation context supplies native buffers, resource
allocation and configuration without exposing simulation lifecycle methods.
Composition preserves operation capabilities and resource identities through
particle-field accounting, cohort observation and thermodynamic refreshes.

Declare `GPUStateSpec` arrays for persistent counters or other continuation
state. Access them through `context.state`. Scratch buffers are reconstructed
on resume and are not checkpointed. Checkpoint schema v2 stores immutable
configuration and bytes, not Python implementations. Resume matches the
caller-supplied registry and validates the payload inventory before upload.
Built-in-only v1 checkpoints remain readable with a zero initial time.

For managed Warp random streams, set `GPUProcessPlan(stochastic=True, ...)`.
`context.rng` then supplies one uint32 state word per logical box. One kernel
thread per box loads that word, draws with Warp's random functions, and writes
the advanced word back. Streams depend on root seed, extension ID, instance
name and logical box ID; reordering boxes or processes does not reseed them.
Checkpoint/resume preserves these words exactly, and capture records without
consuming draws. A zero timestep skips custom advancement. NumPy host random
streams and Warp streams have distinct algorithms and continuation formats.

Kernels must check `context.failure[0]` before writing and suppress work if it
is nonzero. They can report their own failure using codes 100 or greater.
Particula adds device-side finite/bounds checks for declared destinations and
floating persistent state. These checks latch failure before later guarded
operations, including subsequent captured replays; observation reports the
failure and faults the owner. Earlier writes are not rolled back. Integer
field checks retain integer precision, including int64 values above 2**53.

`time=` selects the initial absolute time. `current_time` includes that origin;
`simulated_time` remains elapsed time. Custom kernels read the current interval's
start from `context.clock[0]`, so captured replay follows evolving time.

## Registered particle fields

Prepared execution uploads `aerosol.fields` once and includes detached field
values and inventory ledgers in snapshots and checkpoints. Particle fields
require a resolved population. Their schema and device identities remain fixed
until a new preparation.

Additive float64 fields follow actual native collision pairs and the exact
represented-count overlaps used by native resampling. Dilution records removed
inventory and retains each survivor's field values. When a resolved count
[decays to zero](../processes/dilution.md#execution-validation-and-recovery),
dilution clears the slot's fields, individual masses and charge. Wall loss and
condensation also clear freed slots and record removed inventory. Nucleation initializes
actual newborn slots from `FieldSpec.initial_value` and records source inventory.
For each field, compare `sum(count * value)` with the initial inventory plus
`fields.inventory_changes(name)["source"]` minus its `"removal"` ledger. Vector
fields retain a separate budget for each particle-species component.

Passive fields, including int32/int64 labels, support births and retirement but
reject coagulation and enabled resampling because their merge rule is undefined.
Particle fields reject representative-volume scaling and ion source/cleanup
sequences without a supported field-event contract. Custom processes may change
values but must preserve slot activity. Active slots obey the declared bounds;
inactive slots must contain zero even when the active minimum is positive.

Field lifecycle operations retain their buffers during preparation and support
resident CUDA capture and exact checkpoint continuation. These accounting rules
preserve represented inventory; resampling can still alter the joint
particle/tracer distribution. Custom scientific sources and sinks remain the
custom process author's responsibility.

## State, forcing and observations

`run(steps)` enqueues fixed-duration steps. `completed_steps` and
`simulated_time` track enqueued work; synchronize or observe to establish device
success. Resident prepared steps perform no simulation-state download or device
array allocation. Explicit `CPUTransfer` operations incur host round trips. Explicit observation and forcing boundaries wait for pending
work and check status.

| Operation | Result and cost |
| --- | --- |
| `synchronize()` | Waits for this owner's stream and checks device failure status. |
| `diagnostics()` | Downloads box/species reductions: number, charge and mass concentration, active slots, thermodynamics and optional last-step latent energy. Does not download every particle. |
| `snapshot()` | Downloads detached native CPU particle, gas and environment arrays, retaining gas names, physical volumes and population measure. |
| `update_environment(...)` | Replaces positive temperature [K] and pressure [Pa], accepting scalars or per-box vectors. Without condensation, saturation can be prescribed explicitly. |
| `update_gas(concentration)` | Replaces the full ordered gas vector or box-by-gas matrix [kg/m³], in `gas_names` order. |
| `checkpoint()` | Saves immutable continuation bytes, RNG streams, counters, auxiliary state and frozen process configuration. Also provides detached inspection state. |
| `close()` | Drains outstanding work and releases resources; does not download a final snapshot. Context managers call it automatically. |

With condensation, saturation is derived from current gas and temperature using
the configured vapor-pressure law. A gated nucleation precursor needs finite,
positive pure vapor pressure and a finite, nonnegative ratio at every refresh.
If either check fails, the device stops dependent writes before the source
can debit gas. Synchronize to surface the failure. For gases outside the
gate, zero pure vapor pressure gives a zero ratio. With positive pure vapor
pressure, an empty gas column also gives zero, even when multiplying molar
mass by pure vapor pressure would round to zero.

With condensation, `update_environment` rejects a prescribed saturation
ratio. Forcing updates change values in place and refresh thermodynamics
while keeping the plan fixed. Gas replacement is an external source or sink.
Record its actual inventory change when checking conservation.
`ParticleData` owns the volume.

### Change one vapor while preserving the other gases

A measured vapor pulse usually changes one column. Start from the current
diagnostic concentrations so the replacement preserves every other gas and
box after the preceding physics steps. Given a prepared `simulation` and the
original `aerosol` used to prepare it, look up water in the original species
order. Add 2 µg/m³ to box 0 at an observation boundary.

```python
import numpy as np

water = list(aerosol.gas.name).index("water")
before = simulation.diagnostics().gas_concentration
target = before.copy()
target[0, water] += 2e-9  # kg/m³
simulation.update_gas(target)
after = simulation.diagnostics().gas_concentration
np.testing.assert_allclose(after, target, rtol=1e-14, atol=0)
```

Read the second diagnostic before advancing time so condensation or dilution
cannot obscure the pulse. At a current box volume of 0.25 m³ the external
addition is 5 × 10⁻¹⁰ kg of water. Record that amount in the forcing budget
before interpreting any subsequent transfer to particles.

Snapshots are independent analysis objects. Editing one cannot change the GPU,
the initial CPU aerosol or another snapshot. A snapshot alone does not preserve
random-stream continuation. Checkpoints do; their canonical bytes, rather than
editable inspection arrays, govern restart. External forcing schedules and
their current position remain caller-owned.

### Save a prepared checkpoint to disk

To continue after Python exits, save the checkpoint while the prepared owner
is active. The quick start above creates `checkpoint` after 3,000 steps.
Using that checkpoint and the same configured `processes`, the following
round trip checks the step counter before and after the first resumed step.

```python
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint

save_checkpoint(checkpoint, "prepared.restart")
with processes.resume(load_checkpoint("prepared.restart"), device="cuda:0") as restored:
    assert restored.completed_steps == 3000
    restored.step()
    restored.synchronize()
    assert restored.completed_steps == 3001
```

Loading checks the Particula, NumPy and Warp versions. Resume also checks the
device and process configuration. If the next segment needs a captured graph,
call `restored.capture()` on the new owner before advancing it. To keep a time
series alongside a restart, follow the [prepared recording example](../getting-started/recording-restart.md#observe-and-restart-prepared-gpu-runs).

## Capture and random streams

`capture()` records one timestep without advancing physics. Later `step()` and
`run()` replay the graph; `uncapture()` waits and restores ordinary prepared
execution. Capture requires native CUDA. The graph belongs to one live owner,
with fixed array identities, shapes, process order and timestep. Forcing may
update values between segments. Resume creates fresh buffers and requires a new
explicit capture. Warm up the first replay when timing: Warp may instantiate
the executable then.

For stable random-stream identities, supply a root seed and unique string
`logical_box_ids`, for example `("chamber-a", "chamber-b")`. Logical box identity
and process namespace determine streams, independently of physical box order.
In a [coupled statistical cycle](#coupled-statistical-cycles), collisions,
binomial loss and ion events share one random counter per logical box.
Changing their order can change which process receives each draw.
Checkpoints preserve stream words and counters. Exact continuation is qualified
on the same device/runtime; cross-device bitwise reproducibility is not promised.

## Evolving compatibility and failure

Brownian coagulation requires equal active represented counts at every step.
For example, dilution can reduce existing counts while a later unit-count source
creates unequal cohorts. Such a sequence can become incompatible even though its
initial state was valid. A device guard stops coagulation before consuming its
RNG, and observation reports the failure. The cyclic chamber example omits
weight-changing sinks so repeated unit-count injection remains compatible.

Device failures stop dependent writers and fault the owner when observed.
For example, a failed precursor refresh prevents queued statistical events
from changing gas, particles, free ion pools or random counters, including
during CUDA graph replay. Observation reports the original failure.
Earlier successful operations keep their updates. Use a prior checkpoint
to restart a failed experiment.
Nucleation capacity and integral-demand failures likewise remain explicit.

## Choosing a useful workload

Small jobs can be dominated by preparation, transfers and graph setup. Keep
several steps resident and request reduced diagnostics when full distributions
are unnecessary. The Brownian majorant uses bounded temporary storage, but pair
work remains quadratic in particles per box. Large aggregate populations spread
across many independent boxes can therefore be more practical than one very
large coagulating box. Condensation and dilution have different scaling.

The [GPU examples](../../studies/tutorials/working-with-gpu/index.md) show heterogeneous boxes,
time-varying forcing, stochastic ensembles, repeated source pulses and a
million-particle lifecycle. Their saved CUDA figures are deliberately refreshed;
site builds do not run these experiments.

## Runtime basis

This implementation is qualified with Warp 1.11.1. Warp arrays live on a chosen
device, kernel inputs must share that device, and CUDA graphs replay recorded
operations. Those constraints motivate explicit upload, stable owned buffers
and a graph tied to one simulation. See the matching
[Warp runtime documentation](https://nvidia.github.io/warp/v1.11/user_guide/runtime.html).
Our API's process support and exact continuation guarantees are established by
Particula tests, rather than inferred from Warp's broader API.

GPU launches are asynchronous, so timing only Python dispatch misses device
work. The campaign waits for the measured work before stopping its timer and
reports separate preparation and transfer costs. Nsight Systems supplies
kernel-level attribution; profiling runs are separate from timing repetitions.
See [Warp profiling guidance](https://nvidia.github.io/warp/v1.11/deep_dive/profiling.html).

### Tune condensation for a fixed workload

The `condensation_reduction` preparation option accepts `"auto"` (the
default), `"serial"`, or `"chunked"`. Serial summation scans slots in one
lane per box and gas species. For one vapor on CUDA, automatic
dispatch starts chunking at 512 slots for a single box and 640 slots per box
for two through eight boxes. Other shapes and Warp CPU use the historical
4,096-slot cutoff. The process plan records the selected
reduction choice. Resume with the same `algorithm_mode`; switching modes
requires a fresh preparation.

For fixed-step condensation (both CPU and prepared/direct GPU), select the
implementation on the runnable:

```python
import particula as par

reference = par.dynamics.MassCondensation(strategy, algorithm_mode="reference")
optimized = par.dynamics.MassCondensation(strategy, algorithm_mode="optimized")
mixed = par.dynamics.MassCondensation(
    strategy, algorithm_mode="mixed_precision"
)
```

| Reduction / Backend | `reference` | `optimized` (default) | `mixed_precision` (opt-in) |
| --- | --- | --- | --- |
| GPU serial | Separate proposal, bounds, Kahan reduction, and update stages | Fused FP64 proposal/bounds with hoisted reciprocals and single-launch Kahan serial budget/update | FP32 geometry, transition, and Kelvin (FP64 fallback above ratio 80) + FP64 pressure delta and Kahan serial budget/update |
| GPU chunked | Sum groups of 256 slots, then sum the groups | Fused FP64 proposal/bounds + one 256-thread block per box and gas for cooperative budget, reconciliation, and update | Same fused cooperative FP64 budget/update with FP32 geometry/transport/Kelvin proposal |
| GPU with hybrid flux guard | Separate stages | Same separate stages | Explicitly rejected at preflight |
| Native NumPy CPU | Per-box textbook strategy loop with scalar `math.fsum` | Hoisted validation, vectorized multi-species rates, shared geometry, and BLAS-dot/exact-fsum conservative finalizer | Same vectorized CPU path with FP32 geometry/transition/Kelvin and FP64 pressure delta/inventory |

Both exact FP64 paths compute spherical radius once per active slot in each
proposal before looping over materials, reusing current masses on every
substep (freezing radius across substeps misses rapid Kelvin evaporation
feedback on small droplets). Prepared fixed-step GPU condensation also
supports multi-vapor `ActivityIdealMolar` in addition to binary `ActivityBAT`
and prepared activity providers. For multi-vapor workloads with fewer than
4,096 slots on CUDA, passing `condensation_reduction="chunked"` selects the
block-cooperative tiled path instead of the historical 4,096-slot serial
cutoff.

To reproduce the fixed-step, fusion-ablation, CPU, and adaptive (RK23/ROS3)
comparisons from the checkout, run
`python -m scripts.gpu_studies.condensation_modes --large --cpu --adaptive --ablation`.
See the [resolved CUDA and CPU measurements](../../studies/benchmarks/prepared-scaling/qualification.md#fixed-step-resolved-condensation-modes).

To choose for your own GPU, supply an initial aerosol, the production process
or sequence, and a reference final aerosol for the same duration and forcing.
Here `reference` is a matched deterministic condensation calculation. Set
tolerances in the units and precision appropriate to your workload.

```python
import numpy as np
from particula.execution.gpu_timing import tune_condensation_reduction

def validate(final):
    np.testing.assert_allclose(final.particles.masses, reference.particles.masses,
                               rtol=2e-7, atol=1e-30)
    np.testing.assert_allclose(final.gas.concentration, reference.gas.concentration,
                               rtol=2e-7, atol=1e-15)
    np.testing.assert_array_equal(final.particles.population,
                                  reference.particles.population)

timings = tune_condensation_reduction(
    processes, aerosol, steps=32, time_step=0.2 / 32, device="cuda:0",
    capture=True, repetitions=32, validate=validate,
)
for trial in timings:
    print(trial.configuration, trial.minimum_s, trial.median_s, trial.mean_s)

with processes.prepare(aerosol, time_step=0.2 / 32, device="cuda:0",
                       condensation_reduction=timings[0].configuration) as simulation:
    simulation.capture()
    simulation.run(32)
    final = simulation.snapshot()
```

Each trial prepares fresh device state, optionally captures, advances, downloads
the final aerosol and closes the simulation. A warm-up precedes the measured
rounds. The timer waits for the selected device on both sides of each run.
Rank settings by the minimum complete time across the same number of trials.
The minimum gives the fastest observed run and is less sensitive to occasional
scheduling delays. For one box with 2,048 slots on the RTX 5060, chunked
summation took 72.43 ms at best, 73.12 ms at the median, and 85.29 ms on
average. Use the median when estimating a typical run. The
[graph of all 32 trials](../../studies/benchmarks/prepared-scaling/campaign.md#condensation-reduction-crossover)
shows how a few slower runs affected the mean.

Keep the same particle population,
time step, duration, forcing and seed across candidates. For workloads with
custom setup, observations or execution parameters, pass a mapping of named
fresh-run callbacks and a validator to `time_gpu_configurations` in the same
module.

The [two-million-particle environmental sweep](../../studies/examples/coupled-populations/environment/gpu_environment_sweep.py)
combines charged Brownian coagulation with closed water condensation across
sixteen temperature, pressure and initial-humidity conditions. It keeps all
2,097,152 initial particles resident together and documents its constant
vapor-diffusivity approximation.

### Tune coagulation alone or with condensation

Set `coagulation_work_config` when preparing a simulation to control how many
parallel lanes per box search particle pairs for the maximum collision rate.
All pairs are covered at every width. The lane cap controls how they are
divided among workers. The collision budget and physical timestep have separate
settings. For fresh fixed-step Brownian coagulation on CUDA, preparation
selects a cap of 16,384 lanes per box for one through four boxes with at least
2,048 slots per box. Other layouts, Warp CPU, adaptive subcycling and other
collision mechanisms use 4,096. Passing a work configuration uses its cap
directly, including the 4,096 default of `CoagulationWorkConfig()`. Restart
uses the saved cap; older checkpoints without that field resume at 4,096.

The threshold comes from [RTX 5060 timings](../../studies/benchmarks/prepared-scaling/campaign.md#coagulation-alone-and-with-condensation)
for Brownian coagulation alone and with condensation. The full sweep reached 4,096
slots per box and a Brownian spot check reached 8,192. For larger boxes or different GPUs, the
tuner below can measure the best cap for the production workload.

For a known split, pass the settings directly. Here `processes` is your
coagulation runnable or an ordered sequence such as `condensation | coagulation`.

```python
from particula.gpu.kernels.coagulation import CoagulationWorkConfig

options = dict(time_step=0.01, device="cuda:0", root_seed=41)
work = CoagulationWorkConfig(max_pair_lanes=16384)
with processes.prepare(aerosol, **options, coagulation_work_config=work) as sim:
    sim.capture()
    sim.run(8)
    result = sim.snapshot()
```

To measure a split on your own GPU, use the same initial aerosol, seed, process
order and number of steps as your intended run. First compute a reference with
the default settings. For the equal-count water example below, validation
checks which slots survive, their masses and charges, and the remaining vapor
concentration in each box.

```python
import numpy as np
from particula.execution.gpu_timing import tune_coagulation_work

with processes.prepare(aerosol, **options) as sim:
    sim.capture()
    sim.run(8)
    reference = sim.snapshot()

def validate(final):
    np.testing.assert_array_equal(final.particles.population, reference.particles.population)
    np.testing.assert_array_equal(final.particles.charge, reference.particles.charge)
    np.testing.assert_allclose(final.particles.masses, reference.particles.masses,
                               rtol=2e-12, atol=0)
    np.testing.assert_allclose(final.gas.concentration, reference.gas.concentration,
                               rtol=2e-12, atol=0)

ranked = tune_coagulation_work(
    processes, aerosol, steps=8, **options, validate=validate, repetitions=32,
    lane_caps=(4096, 1024, 16384, 65536),
)
for trial in ranked:
    print(trial.configuration, trial.minimum_s, trial.median_s, trial.mean_s)

with processes.prepare(aerosol, **options, **ranked[0].prepare_options) as sim:
    sim.capture()
    sim.run(8)
    result = sim.snapshot()
```

The tuner ranks distinct splits by minimum synchronized elapsed time. When
built-in condensation and coagulation run together, it measures serial and
chunked condensation with each split. Pass `condensation_reduction="chunked"`
to hold that choice fixed. Supply `coagulation_work_config=work` to keep your
custom trial and collision-buffer budgets during tuning. At small slot
capacities, several caps can produce the same allocation and are timed once.
The [coagulation timing study](../../studies/benchmarks/prepared-scaling/campaign.md#coagulation-alone-and-with-condensation)
shows where wider splits helped on one GPU.

### Profile and plot timings on your own machine

To find where a GPU starts paying off for water condensation, time the same
closed-box simulation at several particle counts. Run these commands from the
root of a Particula checkout in a Python 3.12+ environment. Install Warp and the plotting
tools and keep your machine's results in a separate directory. The published
CPU comparison used one OpenBLAS thread. The [benchmark script](https://github.com/uncscode/particula/blob/main/scripts/gpu_studies/condensation_reductions.py)
contains the initial aerosol, integration loop and timing boundaries.

```bash
python -m pip install -e '.[gpu,plot]'
mkdir -p profile-results
export OPENBLAS_NUM_THREADS=1
```

On a machine with a CUDA-capable NVIDIA GPU, use `--backend both` to time
native NumPy and both CUDA summation modes. On a CPU-only machine, use
`--backend cpu` with the same arguments. Each trial starts with fresh
droplets and advances 0.2 s of physical time. The CPU executes 128 updates.
The GPU captures one four-update step and replays it 32 times. Both timers
include building the initial aerosol and observing the final state. GPU wall
time also includes preparation, capture, download and synchronization.
The script warms each configuration once. It shuffles CPU sizes within each
round and GPU modes within each size. It checks the final outputs after the
timer stops.

```bash
python -m scripts.gpu_studies.condensation_reductions --backend both \
  --boxes 1 --slots 256 512 2048 --repetitions 32 --output profile-results/water.json
python -m scripts.gpu_studies.condensation_reduction_figure \
  --input profile-results/water.json --output profile-results/water.png \
  --boxes 1 --trial-slots 512
```

Open `water.png`. The lowest curve at a given slot count identifies the
fastest observed configuration at that size. The second panel orders the
individual runs at 512 slots, so you can see how far typical runs lie above
the minimum. Use equal repetition counts when comparing minima. The JSON
retains the samples, median and mean. Add particle counts near a crossing to
locate it more precisely. For comparison, see the
[published CPU and GPU measurements](../../studies/benchmarks/prepared-scaling/campaign.md#condensation-reduction-crossover).

#### Find the expensive functions and kernels

After timing, profile one size in a separate run. For the CPU, save a
Python function profile and open it with `pstats`. At its prompt, enter
`sort cumulative`, then `stats 15` to see the fifteen most expensive calls
including time spent in their callees.

```bash
python -m scripts.gpu_studies.condensation_reductions --backend cpu \
  --boxes 1 --slots 512 --cpu-profile profile-results/cpu.prof
python -m pstats profile-results/cpu.prof
```

For CUDA, the published study used NVIDIA Nsight Systems on Linux. With
`nsys` and `libcudart.so` available, capture the warmed advance for one
summation mode. The kernel summary shows where the device spent its time
during those 32 steps. Repeat with `--trace chunked` and a different output
name to see how splitting the sums changes that cost.

```bash
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  --output=profile-results/water-serial python -m scripts.gpu_studies.condensation_reductions \
  --backend cuda --boxes 1 --slots 512 --trace serial
nsys stats --report cuda_gpu_kern_sum profile-results/water-serial.sqlite
```

#### Compare coagulation work splits on CUDA

The coagulation sweep runs Brownian collisions alone and then a separate case
with condensation before each collision step. It keeps the initial state,
timestep and random seed fixed within each comparison. Generate the report
and draw the minimum elapsed time against the number of lanes sharing the
pair search.

```bash
python -m scripts.gpu_studies.coagulation_work_splits --device cuda:0 \
  --repetitions 32 --output profile-results/coagulation.json
python -m scripts.gpu_studies.coagulation_work_split_figure \
  --input profile-results/coagulation.json --output profile-results/coagulation.png
```

Read each panel at a fixed box count. The lowest point on each curve gives
the fastest measured split for that workload. To try those settings on your
production simulation, follow the [coagulation tuner example](#tune-coagulation-alone-or-with-condensation).

#### Scale particle count toward the GPU memory limit

How many particles can your GPU advance in one timestep, and how long does
that step take? On a Linux CUDA workstation with `nvidia-smi` available,
start with `--layout boxes` to measure throughput across independent boxes.
The sweep begins with one box of 1,024 droplets and adds boxes while keeping
the population and concentration in each box fixed. It measures condensation,
Brownian coagulation and the two processes together.

Run the sweep from the checkout and plot its saved report. The example gives
the whole sweep eight minutes. Each size gets up to 45 seconds for worker
startup, warm-up, three measured trials and validation. A series can finish
earlier when its share of the total time expires.

```bash
mkdir -p profile-results
python -m scripts.gpu_studies.maximum_extent --layout boxes \
  --fraction 0.90 --seconds 480 --point-seconds 45 --repetitions 3 \
  --output profile-results/extent-boxes.json
python -m scripts.gpu_studies.extent_figure \
  --input profile-results/extent-boxes.json --output profile-results/extent-boxes.png
```

Use `--layout slots` with a different output filename to grow the particle
population inside one box. Its volume grows with particle count to preserve
concentration. For coagulation, with `n` occupied slots the
collision-rate search covers `n(n−1)/2` distinct pairs per box. Doubling the
number of independent boxes doubles that work. Doubling the particles in a
single box nearly quadruples it.

The GPU target is 90% of physical board VRAM. The worker samples occupied
board memory every 50 ms and at the final snapshot. This includes the driver
and other GPU users. The JSON also records the peak bytes used by the Warp
memory pool and peak resident host RAM. Each worker checks its estimated
device demand against current headroom and its estimated host demand against
70% of Linux’s available RAM. Read the final particle count alongside the
series’ `stop` field to see whether the sweep approached the VRAM
target, ran out of time, or reached a memory limit.

CPU trials repeat the same completed GPU shapes in ascending order while
time and host RAM permit. Set `--cpu-max-particles` to end CPU testing at a
smaller particle count. A value of zero runs the GPU sweep alone. Use
`--start-boxes` to begin a separate batched scan near a previously measured
size. Condensation uses native NumPy with four substeps.
Coagulation and coupled runs use Warp CPU with the prepared collision
sampler. For each shape, `complete` covers building the aerosol and advancing
one 0.01 s step, including GPU preparation, graph capture and download where
applicable. The wall-time axis fits the measured steps and uses minutes or
hours when timings reach those ranges. When CPU and GPU trials complete
for the same workload and box shape, a separate panel shows their speedup.
A value of 5× means the fastest GPU run took one fifth of the fastest CPU
run's wall time. GPU-only sizes appear in the timing and memory panels.
`advance` isolates the step with device synchronization on the prepared
backends. Compare the minimum across equal numbers of measured
trials for the fastest observed performance. The median and mean in the JSON
show typical elapsed time and its sensitivity to slower runs.

Compare the [single-box results](../../studies/benchmarks/prepared-scaling/single-box.md)
with the [independent-box results](../../studies/benchmarks/prepared-scaling/multiple-boxes.md).
Both pages include the [profiling scripts and measured trials (ZIP)](../../../website/public/study-data/prepared-scaling/particle-scaling.zip).

### Variable-temperature/pressure ion attachment

`AtmosphericCoagulation(..., attachment_model="mobility")` selects an explicit
Coulomb transport approximation instead of the reference-only LF2013 tables.
It uses each box's current temperature, pressure, wet aerosol radius, total
mass and charge; rates refresh before collision sampling, including graph
replay and restart. `omitted` sensitivity choices apply only to LF2013.

Ion friction is `e / Z`, with
`Z = Z_ref * sqrt(T / 298.15) * 101325 / P`. This scaling assumes a constant
momentum-transfer collision cross section in the low-field Mason–Schamp
relation. The default positive/negative reference mobilities, 1.4/1.9 × 10⁻⁴
m²/(V s), are illustrative configuration values, not fitted measurements for
all environments. Ion masses remain 150/90 u. `ion_radius` (default 0.25 nm)
sets contact geometry independently of mobility. Aerosol friction retains
Stokes–Cunningham transport.

The transition interpolation uses the hard-sphere dimensionless fit with
Coulomb continuum/ballistic enhancement. With `a = r_a + r_i`, reduced mass
`m`, reduced friction `f`, and enhancement factors `Gc`, `Gk`, its normalized
Knudsen number is `sqrt(kBT*m)/(f*a) * Gc/Gk`. This yields the independent
limits `4*pi*a*kBT/f * Gc` and `pi*a**2*sqrt(8*kBT/(pi*m)) * Gk`.
The same normalization correction applies to the charged aerosol CPU/GPU
kernels; previous CPU/GPU parity alone did not establish these physical limits.

This approximation omits image forces, three-body trapping, ion hydration and
composition changes. Strong attractive collisions can therefore be
underestimated. It is not an extrapolation of LF2013 or an empirical model of
the whole atmosphere. Recombination remains the separately supplied constant
`recombination` in m³/s; varying attachment with T/P does not predict its T/P
dependence. Source, neutral cleanup and condensation exclusion remain explicit
companion processes. Check mass including injected/exported material and total
aerosol-plus-ion charge, rather than aerosol charge alone.

References: [Gopalakrishnan and Hogan (2012)](https://doi.org/10.1103/PhysRevE.85.026410)
for the transition scaling and Coulomb limits;
[Stow et al. (2017)](https://doi.org/10.1021/acs.analchem.7b01729) for the
low-field mobility relation. Constant cross section and fixed ion composition
are assumptions of this implementation.

See [custom processes across CPU and CUDA](../../studies/examples/custom-processes/custom_process_backends.py)
for equivalent NumPy/Warp updates, explicit CPU transfers, a registered field,
absolute-time capture, detached snapshots and exact restart checks.

### Coagulation work diagnostics

`prepared.coagulation_diagnostics()` synchronizes and returns per-box expected,
required and available trials, the resource maximum timestep in seconds, and
actual scheduled trials, attempted trials and accepted collisions. Counts refer
to the latest step; fresh or resumed owners report zero until their first step.
Capture recording does not advance these counts. This compact observation does
not download particle arrays. The resource timestep is not an accuracy bound.

## Prepared dielectric-sphere coagulation

Prepare a `Coagulation` runnable with `VanDerWaalsCoagulationStrategy`
on a particle-resolved population. Preparation freezes the Hamaker constant,
static dielectric constant and geometry table version in the restart identity.
Graph replay evaluates live radii, environment and signed charges, including
charges produced by earlier merges. The existing equal-count and work-admission
rules apply to all boxes. [CUDA restart example](../../studies/validation/coagulation/dispersion/gpu_van_der_waals.py)
