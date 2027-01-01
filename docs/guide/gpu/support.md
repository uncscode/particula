# GPU support

Use [prepared simulations](prepared.md) for the native CPU aerosol → resident
CUDA computation → CPU analysis workflow. Direct kernels and the concrete
resident interfaces remain available for callers who need explicit resource
control. [Install the GPU extra](index.md#install-warp-for-your-project)
for Warp CPU and CUDA execution with Particula 0.5.0 or later.
The 0.4.1 release includes Warp by default. A CUDA request requires an
available device and compatible driver. There is no automatic CPU fallback.

## Check a process plan before choosing CUDA

Start with the population you need to represent. A native radius PDF stores
number per metre of radius and uses CPU dynamics. With a discrete binned
population, you can prepare supported condensation, while ordinary prepared coagulation
requires resolved slots with equal positive counts among occupied slots in
each box. Changing a representation tag alone would change how Particula
interprets the stored values.

Next, check every process in the planned sequence. For example, a resolved
condensation–dilution experiment can start from the
[prepared quick start](../../studies/tutorials/working-with-gpu/gpu_prepared_quick_start.py),
which constructs the aerosol, runs both processes and checks the change in
water inventory against dilution. When adding coagulation to a different plan,
recheck the count constraint after any step that introduces new particles.
[Supported process plans](prepared.md#supported-process-plans)

<span id="support"></span>
<span id="current-shipped-support-boundaries"></span>

| Area | Support | Boundary |
| --- | --- | --- |
| Native CPU storage | Multi-box particle, gas and environment containers | Explicit leading box axis and population metadata. |
| Native CPU dynamics | Five batched runnables through the shared box loop | Direct strategy methods remain single-box. |
| Prepared runnables | Ordered subsets of condensation, Brownian/charged/settling/shear coagulation, dilution, wall loss, nucleation, atmospheric ion collisions, ion-pair production and neutral ion-product cleanup | One occurrence per family; exact supported configuration, fixed capacity and timestep. |
| Native gas chemistry | Registered resident RK23 and ROS3 for closed gas reactions | Explicit layout binding, bounded per-box scratch, prescribed temperature, same-device restart. [Setup and units](../processes/gas-chemistry.md) |
| Resolved particle chemistry | Registered resident RK23 with bulk reactions and finite shared gas uptake | Explicit material bindings, same-device checkpoint and CUDA graph replay. [Setup and units](../processes/resolved-chemistry.md) |
| CPU → CUDA | `runnable.prepare(aerosol, device="cuda:0", time_step=...)` | Validates, uploads once, owns private resources; initial CPU state is unchanged. |
| CUDA → CPU | `simulation.snapshot()` or reduced `diagnostics()` | Explicit synchronized, detached observations; full snapshots preserve native names and measures. |
| Forcing | Environment and full-gas updates between segments | Explicit uploads; condensation owns derived saturation. |
| Seed cohort observations | Original-lineage threshold, background capture and censoring | Unit-count populations; supported process compositions and explicit initial material markers. |
| Continuation | `checkpoint()` and matching runnable `resume()` | Exact device/configuration and canonical bytes; no automatic CPU fallback. |
| Native CUDA capture | `capture()`, then ordinary `step/run` | Non-advancing capture; fixed bindings; fresh capture after resume. |
| Direct kernels | Supported process-specific fixed-shape interfaces | Caller owns transfers, scratch, species bindings and RNG sidecars. |
| Continuous adaptive condensation | Multi-material RK23/ROS3 with ideal, κ, binary BAT and optional direct AIOMFAC activities and surface phases | `GPUCondensationODE` uses host control; `GPUResidentCondensation` uses native CUDA conditional graphs for adaptation. |
| Direct AIOMFAC condensation | Fixed-step and adaptive neutral exchange from the full dissolved composition with `particula[aiomfac,gpu]` on profile-capable builds | Explicit analytical material map, inert lanes, finite vapor reservoirs and same-device restart. [Two-vapor example](../../studies/examples/thermodynamics/activity/aiomfac_closed_box.py) |
| Sparse AIOMFAC neutral activities | Fixed-step box condensation, host or resident RK23 and ROS3 boxes, and resident RK23 and ROS3 multi-vapor parcels | Select `evaluation="hybrid"` and a matching `table`. Stage fluxes use guarded lookup. ROS3 evaluates the physical Jacobian with direct CUDA activities. [Measured accuracy, timings and activation](../../studies/validation/condensation/aiomfac-sparse/index.md) |
| Forced water interval | [`advance_forced_interval`](../processes/parcels.md#advance-droplets-through-a-chamber-interval) on Warp CPU or CUDA | Fixed dry density, neutral discrete classes, fixed relaxed steps or RK23. CUDA requires explicit upload and readback. The host controls stepping. |
| Multi-vapor rising parcel | Explicit wet classes, finite vapor mixing ratios and shared surface heat balance through `run_parcel` | Constant updraft, continuum transport, unit accommodation and resident RK23/ROS3. [Parcel example](../../studies/examples/thermodynamics/parcel-experiments/aiomfac_multivapor_parcel.py) |
| Coupled adaptive simulation | `GPUCoupledSimulation(..., resident=True)` | Fixed event schedule and persistent RNG; device-only stage handoff, explicit observations and boundary restart. |
| Shortwave radiative transfer | [Batched columns and live parcel diagnostics](../optics/solar-flux.md#compare-several-columns-on-a-warp-device) | Spectral flux, directional radiance and paired broadband changes. A prepared simulation can sample discrete or resolved particles between steps. |
| Warp CPU | Separate regression target | CPU evidence is labeled separately from actual CUDA execution and performance. |

Discrete and resolved Warp state holds raw `population` and per-box air
`volume`. Physical number density for either is count divided by that volume.
Native radius PDFs and the measured-density setter stay on the CPU.
[Transfer fields and units](transfers.md#particle-transfer-boundary)

Fractional weights are supported by dilution, particle mass transfer, and
resolved wall loss. For resolved Brownian coagulation, equal positive active
weights within each box may be fractional. A wall-loss event removes the
whole weight of the selected representative. Prepared particle-resolved nucleation injects neutral unit-count events with integral
demand and explicit capacity policies. Their evolving compatibility matters;
see [failure boundaries](prepared.md#evolving-compatibility-and-failure).
Prepared atmospheric coagulation additionally requires unit counts, reference
ion masses, and the fixed LF2013 air conditions and fitted domains described in
[atmospheric ion collisions](prepared.md#atmospheric-ion-collisions).
Prepared condensation supports a bounded set of thermodynamic configurations and
four equal fixed substeps; it does not imply general CPU-strategy equivalence.
For the separate opt-in adaptive owner, see
[numerical integration](../processes/numerical-integration.md) and its measured
accuracy and transfer costs. It does not change prepared simulation semantics.

## Direct-kernel details

Direct and prepared coagulation support all 15 nonempty subsets of Brownian,
charged Brownian, SP2016 Stokes settling and ST1956 shear. There is no fixed
physical population cap. Exact tiled pair reductions have bounded scratch but quadratic
work; explicit trial and collision budgets reject overloaded steps before
writers. Equal active represented counts remain required. Prepared settling
preserves native mean density, while direct settling uses particle effective
density. Both use unit efficiency. Preparation rejects a supplied
`collision_efficiency`. No CPU bin interpolation is introduced.
See [configuration](direct/coagulation-configuration.md).

Direct collision outputs and persistent RNG are caller-owned, same-device
resources. Omitted optional sidecars may allocate call-local storage. Supplied
RNG advances in place; `initialize_rng=True` explicitly resets it. These are
execution resources, not new native container fields.

`ParticleData.volume` owns each box's represented air volume. `EnvironmentData` owns CPU
temperature, pressure and saturation. Device vapor pressure is derived helper
state and has no native CPU `GasData` field. Direct restore therefore needs
externally retained gas names and drops vapor pressure; prepared snapshots retain
the names automatically, while checkpoints preserve continuation helper state.

Direct validation may synchronize status flags or scans. Prepared steps retain
validated resources and defer observation to explicit boundaries. Neither path
adds hidden backend fallback, general adaptive stepping, dynamic storage resizing,
a new PDF algorithm or multi-GPU execution. The weighted statistical sampler
has a separate population and work contract.

Explicit ions also support the opt-in `attachment_model="mobility"` transport
approximation at variable temperature and pressure. LF2013 remains the default
and retains its reference-condition restrictions. See
[variable-environment ion attachment](prepared.md#variable-temperaturepressure-ion-attachment)
for mobility scaling, fixed recombination, and omitted physical processes.

Direct and prepared CUDA also support the complete dispersion and dielectric
thermal mechanism, alone or with settling and shear. The tested range and
strong opposite-charge boundary are recorded in the
[dielectric capture validation](../../studies/validation/coagulation/dispersion/index.md).

## Statistical coagulation

A single `Coagulation` runnable can prepare a fitted statistical aerosol on
Warp CPU or CUDA. Wet member masses, multiplicities, signed charge and the
random stream stay on the selected device between committed steps. Each
collision uses the weighted pair law and updates the rates before the next
draw. The host reads control scalars to advance the event loop. This owner
supports Brownian, charged, Stokes sedimentation, turbulent shear and supported
van der Waals mechanisms. Preparation rejects `settling_model="drag"`
and any supplied `collision_efficiency`.
Turbulent DNS is available on native CPU.

```python
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.gpu.kernels.coagulation import CoagulationSubcyclingConfig

policy = CoagulationSubcyclingConfig(
    min_substep=0.0001, max_subcycles=64, max_device_bytes=256 * 1024**2,
)
with coagulation.prepare(
    aerosol, device="cuda:0", time_step=1.0, root_seed=42,
    coagulation_subcycling=policy,
) as simulation:
    simulation.run(3)
    work = simulation.coagulation_diagnostics()
    fitted = simulation.snapshot().particles
    save_checkpoint(simulation.checkpoint(), "coagulation.npz")

with coagulation.resume(load_checkpoint("coagulation.npz")) as simulation:
    simulation.step()
```

Set `statistical_sampler="size_first"` on `Coagulation` to use Brownian size-first
selection on the resident device. Set `statistical_max_pair_evaluations` to
bound proposed collisions per box and substep. Adaptive subcycling uses a
proposal-rate bound at the start of each substep to target half of both the
proposal and accepted-event limits. Subsequent collisions can change that rate. The device can grow the daughter
workspace across successive steps within the memory ceiling. The default
`full_pairs` sampler
uses the exact event rate and half the event limit. A realized overflow, minimum
interval failure or exhausted pass budget discards the entire candidate outer
step, including its random counters. The last successful step reports per-box
event counts and accepted substep durations in seconds.

For high multiplicities, set `statistical_max_batch_size=8` on the
`Coagulation` runnable to group up to eight binary collisions per event.
Read the [accuracy and convergence guidance](../processes/coagulation.md#grouping-collisions-at-high-multiplicity)
before changing the default of one. Standalone prepared runs and fixed
statistical pipelines support this option with `full_pairs`. The grouped
sampler recomputes pair rates after each batch. Optimized runs use tiled
device kernels for that calculation. Reference runs retain their direct
pair evaluation. Compare wall time as well as event counts because the
unit-event path can update some kernels incrementally.

The device uses binary64 balances with checked debits. The NumPy CPU
sampler can retain additional precision for fractional balances. Compare
inventories and ensembles across devices. Use the same cap on restart.
The direct Warp carrier calls the option `max_batch_size`. Its propensities,
adaptive work estimates and diagnostic event counts refer to grouped jumps.
The runnable's `rate()` still reports physical number loss per volume.

Fresh preparation starts independent streams from the root seed and box IDs.
Use the same sampler, runnable and exact-device checkpoint to continue the existing
streams, buffered daughter state and clock. Environment and gas can be updated
between steps. The concrete direct API is `WarpStatisticalCoagulation` in
`particula.gpu.statistical_coagulation`; its `total_propensity` returns event
frequencies in s⁻¹ for each box and uses the exhaustive pair limit.
In size-first mode, `proposal_rate` includes rejected trials and can be used to
estimate sampling work on larger fits. See the [weighted number-rate
definition](../processes/coagulation.md#coagulation-with-statistical-particles)
for the distinction with fractional parents.

## Fixed-step statistical condensation

Prepare a statistical aerosol through `MassCondensation.prepare` with
`device="cuda:0"` and a fixed time step. The native prepared strategy
restrictions still apply. Equal-step isothermal and supported latent-heat
configurations use four device substeps. The prepared owner keeps the evolving
material masses, gas and working arrays resident between steps. A snapshot
reconstructs the statistical rows and their continuous flanks. Diagnostics
report occupied statistical rows and physical inventories. A prepared
checkpoint retains the shape mapping needed for continuation with the same
water lane and flank resolution.

For a direct call, construct `WarpStatisticalCondensation` from
`particula.gpu.statistical_condensation`, bind the ordinary condensation
species map and sidecars to its `nodes`, then call `step(gas, temperature, pressure, time_step, **options)` on
the statistical binding. It calls the native four-stage solver with full
per-node rate evaluation and retains the fixed-capacity resident statistical
carrier on `.resident`. Call `to_cpu()` to recover statistical particles.
When standalone condensation decodes a compact fit, it uses rank-coarsened
subgroup-level quadrature by default. A [detached transport parcel](../data-model/construction.md#regroup-a-fitted-parcel-or-exchange-particles-between-parcels)
already stores flanks for its distinct chemistry ranks. Both CPU and CUDA
reuse those flanks. Count the resulting nodes when estimating memory and
rate evaluations. Even two 512-row populations can require different amounts
of storage. Time complete synchronized steps and measure snapshot cost
separately when comparing against resolved storage.

## Statistical particle capability matrix

Choose a process and execution mode together. **Qualified** applies to the
configuration named in the row. **Explicitly rejected** means preflight
refuses the configuration. **Pending** means qualification is incomplete.
A dash means that the operation does not apply to this path.

CPU uses native NumPy. Warp CPU and CUDA use Warp kernels. Prepared refers
to a device owner. Capture requires CUDA. A checkpoint
continues the corresponding solver and its random streams. An observation
between steps is separate from capture and restart.

| Process & strategy | CPU | Warp CPU | CUDA | Prepared | Adaptive | Capture | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `StatisticalParticleData / to_warp_statistical_particles` | qualified | qualified | qualified | — | — | pending | qualified |
| `StatisticalParticleTransport / WarpStatisticalParticleTransport` | qualified | qualified | qualified | — | — | pending | qualified |
| `MassCondensation(CondensationIsothermal)` | qualified | qualified | qualified | qualified | — | qualified | qualified |
| `MassCondensation(CondensationIsothermalStaggered)` | qualified | explicitly rejected | explicitly rejected | explicitly rejected | — | explicitly rejected | explicitly rejected |
| `MassCondensation(CondensationLatentHeat) without ventilation` | qualified | qualified | qualified | qualified | — | qualified | qualified |
| `CondensationODE / GPUCondensationODE / GPUResidentCondensation` | qualified | qualified | qualified | — | qualified | qualified | qualified |
| `StatisticalParcelHandoff(ParcelRK23 / ParcelROS3)` | qualified | explicitly rejected | qualified | — | qualified | qualified | pending |
| `Coagulation(particle_resolved kernels — full_pairs; Brownian size_first)` | qualified | qualified | qualified | qualified | qualified | explicitly rejected | qualified |
| `Coagulation(discrete/continuous_pdf or non-Brownian size_first)` | explicitly rejected | explicitly rejected | explicitly rejected | explicitly rejected | — | explicitly rejected | explicitly rejected |
| `Nucleation` | qualified | qualified | qualified | qualified | — | explicitly rejected | qualified |
| `WallLoss` | qualified | qualified | qualified | qualified | — | explicitly rejected | qualified |
| `Dilution` | qualified | qualified | qualified | qualified | — | explicitly rejected | qualified |
| `GasChemistry (RK23 or ROS3)` | qualified | qualified | qualified | qualified | qualified | explicitly rejected | qualified |
| `StatisticalChemistry (RK23)` | qualified | qualified | qualified | qualified | qualified | qualified | qualified |
| `advance_statistical_ions (LF2013)` | qualified | qualified | qualified | — | — | — | — |
| `Equilibria` | explicitly rejected | explicitly rejected | explicitly rejected | explicitly rejected | — | — | — |
| `StatisticalChemistry + MassCondensation` | qualified | qualified | qualified | qualified | — | qualified | qualified |
| `StatisticalExchange / WarpStatisticalExchange` | qualified | qualified | qualified | — | — | qualified | qualified |
| `Fixed-step statistical endpoints with full-pair collisions` | qualified | qualified | qualified | qualified | — | qualified | qualified |
| `Bulk, CCN and homogeneous optics in coupled cycles` | qualified | qualified | qualified | qualified | — | — | — |
| `Dry counter, concentric spheres and air heating` | qualified | — | — | — | — | — | — |
| `SeedCohort / DiameterCrossings` | explicitly rejected | — | — | — | — | — | — |

Read standalone processes and coupled cycles separately. For example,
standalone dilution cannot be captured, but a supported fixed-step cycle
with dilution can. Standalone coagulation supports subcycling. The
[fixed-step coupled cycle](prepared.md#coupled-statistical-cycles) requires
full-pair collisions. Adding gas chemistry to that cycle disables capture.
The adaptive condensation capture entry applies to the resident solver.
[WarpStatisticalExchange](#closed-statistical-exchange) resumes in memory
on the same device. For disk restart with exchange on CPU, checkpoint
the [whole simulation](../getting-started/recording-restart.md#statistical-cpu-cycles).

For reactive runs, check [statistical chemistry](../processes/resolved-chemistry.md#use-statistical-particles),
[condensation coupling](../processes/resolved-chemistry.md#combine-chemistry-and-condensation)
and [free ion inventories](prepared.md#ions-with-statistical-particles).
Check support before building a long run. A successful fit alone cannot
establish that all selected processes can advance that representation.

### Observing statistical particles

The coupled prepared owner supports [bulk diagnostics](../getting-started/recording-restart.md#record-a-statistical-population),
[CCN scans](../processes/ccn-retrieval.md#sample-statistical-particles),
[homogeneous optical histories](../optics/optical-history.md#record-statistical-particle-optics)
and [resident shortwave fluxes](../optics/solar-flux.md#heat-statistical-air-parcels)
on Warp CPU and CUDA. Sample between accepted steps. Standalone statistical
source, loss and coagulation owners support snapshot analysis. Select
a coupled owner to bind live observers to those processes.

Use an explicit CPU snapshot for the dry counter response, concentric
core-shell optics and layer heating tendencies. The fixed-node optical
adjoint covers the homogeneous optical model on Warp CPU and CUDA.
It does not differentiate fitting or particle events.

## Closed statistical exchange

`StatisticalExchange` in `particula.particles.statistical_exchange` takes
directed edges as triples of donor ID, receiver ID and rate in s⁻¹.
For example, `StatisticalExchange(((51, 12, 0.2), (12, 7, 0.1)))` moves
20% of box 51 to box 12 and 10% of the **initial** population of box 12
to box 7 over one second. The transferred counts are extensive. Number
density in each receiver uses its own air volume. The sum of outgoing
rates times the step must be at most one for every donor.

Use `exchange.apply(particles, time_step, ions)` for one CPU transfer.
The call updates the statistical particles and returns a detached ion
inventory. Attached ion material already travels with each shape. At
capacity, incoming shapes share nearby rows in wet mass while retaining
separate composition and charge. Distinct flanks can increase storage
inside those rows. The transfer leaves gas, air volumes and clocks local.

For [binomial loss](../processes/wall-loss.md#wall-deposition-of-statistical-particles),
check the physical count on each flank after exchange. A shared row can
change its storage weight to preserve those counts. Moving half of a
two-member flank leaves one member in each box. Splitting either one
in half again gives fractional counts that require expected survival.

For dry species and water, exchange checks each positive contribution
whose stored mass per unit row weight is subnormal in float64 or rounds
to zero. When several such contributions share a material and row, it
also checks their combined mass. For this subset, it sums the exact
products of per-particle mass and physical count before rounding once.

With a row weight below one, a normal stored mass can yield a subnormal
physical mass or round to zero. These contributions fall outside the
trace check. Rounding during storage and again when applying the weight
can erase even a single contribution without raising an error. A reported
total can also differ from the exact sum rounded once.

Exchange tries a bounded set of weights and can reject
a transfer before changing the boxes, for example if splitting the
smallest positive mass in kg equally would round both halves to zero.

Each subgroup has an integer origin within the closed network. Surviving
groups keep that identity through condensation, chemistry, particle loss,
exchange and restart on CPU and GPU. If a two-member group splits into
1.4 and 0.6 members, reuniting the fractions restores one collision pair.
Fractions that grew to different sizes retain separate flanks and share
the same finite-member correction.

New collision, attachment and nucleation products receive distinct origins
even when their sizes, charges and compositions match. Refitting creates
new subgroup identities. Keep the network together when restoring its
checkpoint.

For evolving parcels, use the
[prepared statistical cycle](prepared.md#coupled-statistical-cycles).
To reuse an Eulerian grid map, call
`get_statistical_exchange(particles, configuration, device="cuda:0")`
from `particula.execution.resident_communication` and pass the result to
`StatisticalCoupling(exchange=...)`. The setup step validates enabled
neighbor or arbitrary directed edges on the selected device, then freezes
their rates by physical box ID. Only fixed-volume particle maps are
accepted. Gas transport, parcel motion, surface sources and extension-field
transport are outside this interface. Donors contribute their post-physics
flanks and free ion pools simultaneously. Flanks from one fitted subgroup
retain their shared finite-member collision correction. Identical shapes
from different donor subgroups still require separate slots. A full
receiver faults the step. The dense transfer matrix requires storage proportional to the
square of the box count, so use this path for modest networks.

For repeated transfers of an unchanged source catalog, use
`WarpStatisticalExchange` from `particula.gpu.statistical_exchange`.
Its `from_communication` constructor validates an existing particle-only
`CommunicationConfiguration` with fixed volumes. It freezes enabled
positional edges to physical IDs during setup. Rebind after changing the
map or evolving source shapes. A device step moves source fractions and
optional ion counts on fixed arrays. It stores a dense square matrix of
parcel contributions, so memory grows quadratically with box count.
`snapshot()` reconstructs the fitted particles on the host and returns
them with the ion inventory. `checkpoint()` and `resume()` support
same-device in-memory continuation. Capture a new graph after resume.
This operator does not move gas, advect parcel positions, evolve volumes,
apply surface sources or project extension fields.

## Adaptive statistical condensation

Pass the fitted aerosol and its isothermal strategy to `GPUCondensationODE`
for host-controlled RK23 or ROS3. Use `GPUResidentCondensation` on a CUDA
device with conditional-graph support to run the adaptive controller on the
device. Both evaluate full continuous rates at every active node. The
`statistical_water_index` and `statistical_flank_intervals` arguments match
the CPU adaptive owner. The plotted or stored row count can be much smaller
than the number of nodes that the solver advances.

Host control accepts a step at a time. Resident `advance(bound)` runs to an
observation time and returns controller metadata. In both cases `snapshot()`
downloads the accepted state and reconstructs the statistical rows. A
host-controlled checkpoint saves the original shape and the adaptive
controller for exact restart on the same device. The resident box has its
own controller-reset interface. For stage forcing and supported
thermodynamic laws, see [Numerical integration](../processes/numerical-integration.md).

## Statistical sources and losses

When a source or loss first receives a fitted parcel, it retains all distinct
chemistry ranks in each subgroup. Emitting pure water therefore preserves the
existing cumulative dry species mass at every composition threshold. Uniform
expected dilution scales that spectrum by the survival factor.

Prepare one `Nucleation`, `WallLoss` or `Dilution` runnable on a fitted
statistical aerosol. A source owner keeps particle slots on the selected Warp
device, evaluates native source configuration with host gas and environment,
and commits mapped gas depletion and particle admission together. A loss
owner keeps both particle counts and the full gas concentration array on the
device. Each completed step observes per-box budgets on the host.
[Coupled wall laws](../processes/wall-loss.md#choosing-a-strategy-and-backend)
use the same signed horizontal field configuration for resolved and statistical
particles. Expected and binomial statistical survival support all three shapes.
Each backend evaluates the first Debye function for neutral spherical
deposition. An earlier qualification run found 0.079% fewer first-hour
wall removals on native CPU than on Warp. That comparison predates the
correction to the CPU integral, which now includes the interval at zero.

```python
from particula.dynamics import Dilution, DilutionStrategy
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint

flush = Dilution(DilutionStrategy(coefficient=1 / 600))
with flush.prepare(aerosol, device="cuda:0", time_step=30) as simulation:
    simulation.run(2)
    removed_gas_kg = simulation.process_diagnostics()["gas_mass"]
    save_checkpoint(simulation.checkpoint(), "flush.npz")

with flush.resume(load_checkpoint("flush.npz")) as continued:
    continued.step()
    aerosol_after_90_seconds = continued.snapshot()
```

`process_diagnostics()` returns the last local operation's detached ledger.
The source returns a `StatisticalSourceLedger`; the sink returns a mapping of
particle and gas losses. A fresh or resumed owner has no local step history.
Restart preserves the fitted geometry, multiplicities, gas, clock and random
continuation. A fresh binomial `prepare()` initializes new streams from
`root_seed` and the logical box IDs. Reusing the same seed and IDs at each
handoff repeats the initial random sequence. Keep the owner or resume its
checkpoint for exact continuation. Use distinct seeds for independent
segments. Use the same process configuration and device.

For direct execution use `WarpStatisticalSource` in
`particula.gpu.statistical_source` and `WarpStatisticalLoss` in
`particula.gpu.statistical_loss`. A direct sink takes an explicit device
float64 gas concentration matrix with shape (boxes, gas species). For a
particle-only run, pass a contiguous matrix of shape `(boxes, 0)`. Dilution
still acts on the particles and returns `gas_mass` with shape `(boxes, 0)`.
Prepared runs require at least one gas species in `GasData`.

To switch between statistical source, growth, collision and loss owners, take a
native snapshot and pass it to the next process. That handoff transfers
fitted slots.
[Particle sources](../processes/nucleation.md#birth-and-emission-into-statistical-particles) · [Wall deposition](../processes/wall-loss.md#wall-deposition-of-statistical-particles) · [Dilution](../processes/dilution.md#dilution-of-a-statistical-parcel)

### Cite a statistical loss step

Import `citations` from `particula`. Wrap a direct `WarpStatisticalLoss.step()`
or a prepared single-process loss step in `with citations.collect() as run:`.
Read `run.cite()` after leaving the block. Preparation, snapshots and checkpoint
restores supply no new loss evidence. Keep device and version information
with the report.

A positive dilution frequency selects the same exponential decay reference
as the [CPU calculation](../processes/wall-loss.md#distinguish-deposition-from-dilution)
for gas or expected particle counts. If frequency times duration rounds
to zero, the optimized particle update copies the counts and only a
separate gas calculation can select decay. Binomial particle survival
alone does not select that reference.

For neutral deposition, the report credits the chamber shape only when
the step removes particles. This includes cylinders evaluated with
equivalent box widths. Both algorithm modes use this rule.
The same zero sink can result from a transport guard that skips the model
or from a valid step in which all particles survive. Charged and coupled
walls receive no geometry credit here.

With live particles, optimized CUDA steps credit Warp for the tile reductions
that sum losses and find the smallest surviving count. The reference step
loops over slots per field. Warp CPU can use a single lane even in optimized
mode. The optimized CPU path, reference loop, wet reconstruction and
binomial sampler await implementation sources. The scope suffix distinguishes
Warp CPU (`.cpu`) from CUDA (`.cuda`).

The native CPU statistical loss process currently emits no observations,
including when it runs through explicit CPU fallback. The standalone CPU
decay helper has its own coverage. Other direct kernels and the coupled
statistical pipeline remain outside this coverage.

## Statistical GPU algorithm modes and edge behavior

Statistical GPU runnables, direct carriers, and adaptive condensation owners
accept `algorithm_mode="optimized"` (default) or `"reference"`. Both modes
target the same physical models, conservation laws, and sampling distributions:

- `"optimized"` fuses stage evaluations, reuses parcel-level gas transport and
  incremental row/slice rates, uses FSAL RK23 and analytic local Jacobians in
  adaptive ROS3 condensation, and runs deterministic multi-block reductions for
  large resolved-chemistry boxes on CUDA.
- `"reference"` retains the literal textbook kernels for auditing, A/B parity
  checks, and exact pre-optimization replay.

Keep these implementation edges in mind when choosing a mode or sizing workloads:

- **κ-Köhler startup in adaptive ROS3.** For a dry seed with positive
  κ-weighted solute volume, water activity starts at zero. The analytic
  Jacobian uses its one-sided slope with respect to water volume, the
  reciprocal of that κ-weighted volume. For pure water it also includes
  the initial response to adding a hygroscopic solute. If both water and
  κ-weighted solute volume vanish, the solver uses a zero activity slope.
- **Multi-row split statistical sources:** Optimized `WarpStatisticalSource`
  uses a single-row fast path when an emission fits in one matching or vacant
  point slot. When a single call must split across many point rows (for example,
  filling thousands of slots at `maximum_slot_weight=1.0`), the tiled fallback
  produces identical admitted slots and counts but scans remaining slots per
  row (quadratic in split row count) and can be slower than `"reference"`.
- **Workspace budgets and checkpoints:** Optimized coagulation and resolved
  chemistry include their cached transport and reduction scratch in preflight
  `workspace_bytes` / `max_workspace_bytes` checks. Adaptive GPU condensation
  checkpoints persist `algorithm_mode` directly; prepared GPU plans and
  checkpoints record non-default (`"reference"`, `"mixed_precision"`) modes and
  reject cross-mode resume within the same runtime version. Native CPU
  checkpoints record `algorithm_mode` for runnables with mode-dependent CPU
  implementations (`Coagulation` and `MassCondensation`), while runnables
  whose NumPy path does not branch on `algorithm_mode` (`WallLoss`,
  `Dilution`, `Nucleation`) keep identical CPU identities across modes.
- **Fixed-step condensation modes (`"optimized"`, `"reference"`, and opt-in
  `"mixed_precision"`):** `MassCondensation` and `condensation_step_gpu`
  select `"optimized"` (default, exact FP64 fused proposals, precomputed
  reciprocals and box-gas factors, fused serial or block-cooperative tiled
  reductions, and vectorized NumPy CPU evaluation), `"reference"` (textbook
  multi-stage kernels), or opt-in `"mixed_precision"` (FP32 geometry,
  transition correction, and Kelvin exponential with automatic FP64 fallback
  above Kelvin ratio 80, combined with exact FP64 pressure differences and
  conservative inventory updates). `"mixed_precision"` is rejected on
  statistical GPU condensation and hybrid flux-guard activity providers.
  [Prescribed ventilation](../processes/condensation.md#ventilation-of-falling-drops)
  requires fixed-step NumPy FP64 execution on ordinary particle storage.
  Mixed precision, statistical particles and Warp reject this option.
  Prepared fixed-step GPU condensation supports multi-vapor
  `ActivityIdealMolar` in addition to binary `ActivityBAT` and prepared
  activity providers. CPU `CondensationODE` also accepts
  `algorithm_mode="optimized"` (default) or `"reference"`.
