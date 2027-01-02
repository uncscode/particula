# Scientific processes

Which process could explain the change in a chamber measurement? Start with
the quantity that changed, then check what else the process would do in an
isolated, fixed-volume box.

| Observation | Process to try | Second quantity to check |
| --- | --- | --- |
| Large particles disappear and small ones appear | [Breakup](#break-particles-into-smaller-pieces) | Add the mass below the cutoff to the mass still in the bins. |
| Particle number falls while larger particles appear | [Coagulation](coagulation.md) | Collisions redistribute particle material among survivors. Compare the total particle mass before and after the step. |
| Particle number and an inert gas tracer decay together | [Dilution](dilution.md) | At fixed clean-air flow Q and chamber volume V, both fractions follow exp(−Qt/V). Check that the material mass per surviving particle stays fixed. |
| Suspended particles disappear at rates that depend on size | [Wall loss](wall-loss.md) | Deposition removes suspended particle mass. Check the chamber geometry and compare decay across sizes. |
| Settled dust returns to the air | [Surface particle exchange](wall-loss.md#return-settled-particles-to-the-air) | In a closed room, add the airborne count to the stock per square metre times the surface area for each size. |
| Particles gain material as vapor concentration falls | [Condensation](condensation.md) | In a closed box, compare the particle mass gain with the vapor mass lost over the represented volume. |
| New small particles appear as precursor gas is consumed | [Nucleation](nucleation.md) | Check the number formed, the mass assigned to new particles and the available precursor inventory. |

For coupled chemistry, choose [gas reaction mechanisms](gas-chemistry.md) or
[reactions involving particle materials](resolved-chemistry.md). To combine
processes in time, see [integration and process splitting](numerical-integration.md)
or [parcel experiments](parcels.md) for a changing air history.

For water uptake and activation, [choose an activity model](activity.md)
or [design a size-resolved CCN experiment](ccn-retrieval.md). To infer dry
particle diameter from an electrical mobility measurement, see
[dry PSL mobility sizing](psl-mobility.md).

## Native scientific process calls

Start by [assembling the three containers](../data-model/construction.md#assemble-three-containers).
Pass your particle, gas and environment containers to
`par.Aerosol(particles=particles, gas=gas, environment=environment)`.
The aerosol holds their state. Each CPU strategy holds the physical parameters
for its process and receives the containers it needs at each step.

## Representation and inventory

| Representation | Population storage | Species inventory in kg | Volume |
|---|---|---|---|
| `discrete` | Represented count per bin | Sum of per-particle mass times bin count | Positive represented air volume |
| `continuous_pdf` | Represented number per metre of radius, m⁻¹ | Radius trapezoidal integral of mass times stored PDF | Positive represented air volume |
| `particle_resolved` | Represented count per slot | Sum of per-particle mass times count | Positive represented air volume |

Per-particle species mass is kg. Resolved number density is count/V. Gas
concentration is kg/m^3 in complete gas order, including inert lanes. CPU
strategies require one box. The [batched CPU runnables](#batched-cpu-runnable-execution)
handle multiple boxes through the shared `RunnableABC` driver.

### Pool observations from unequal box volumes

A counter drawing from two boxes weights the air that reaches the inlet.
Suppose the model reports 400 and 100 particles m⁻³ in two well-mixed boxes.
During one observation the inlet draws 0.25 L from the first and 0.75 L
from the second. The expected counts are 0.10 and 0.075 particles, giving
0.175 particles in 0.001 m³, or 175 m⁻³. A fractional expected count is
meaningful even though an individual counter reading is an integer.

For each observation window, multiply each modeled density by the air
volume actually drawn from that box and divide the summed counts by the
total volume drawn. When the flow is constant, the volume drawn is the
inlet flow rate times the window duration. If concentration varies during
the window, accumulate the products over shorter intervals first.
To reconstruct each box's density from raw particle
slots first, see [record raw particles with the sampled air volume](../getting-started/recording-restart.md#record-raw-particles-with-the-sampled-air-volume).

## Explicit calls and configuration

Run this example from the repository root so Python can load the setup script.
Pass `aerosol.particles`, `aerosol.gas`, and scalar values from
`aerosol.environment` to the configured strategy:

```python
import particula as par
from runpy import run_path

example = run_path("docs/studies/tutorials/building-an-aerosol/native_state_access.py")
build_aerosol = example["build_aerosol"]
build_condensation = example["build_condensation"]

aerosol = build_aerosol()
condensation = build_condensation(aerosol.gas).condensation_strategy
coagulation = par.dynamics.BrownianCoagulationStrategy("particle_resolved")
wall_loss = par.dynamics.SphericalWallLossStrategy(
    wall_eddy_diffusivity=1e-3, chamber_radius=0.5,
    distribution_type="particle_resolved",
)
time_step = 1.0
initial_particle_mass = aerosol.particles.species_mass_inventory.copy()
initial_gas = aerosol.gas.concentration.copy()
temperature = float(aerosol.environment.temperature[0])
pressure = float(aerosol.environment.pressure[0])

condensation.step(
    aerosol.particles, aerosol.gas, temperature, pressure, time_step
)
coagulation.step(aerosol.particles, temperature, pressure, time_step)
wall_loss.step(aerosol.particles, temperature, pressure, time_step)
```

These names denote configured process objects, not aggregate methods or a
new orchestration API. Each call preserves its supplied container and primary
array identities. Preflight validates current mutable state before publication;
CPU stochastic draws are not rolled back after consumption. Three successive
calls are three separate transactions, not a whole-sequence rollback guarantee.

Condensation requires an explicit immutable process-owned map, for example
`CondensationSpeciesMap(("inert", "B", "A"), ((2, 0), (1, 1)))`. The map binds
gas A to particle lane 0 and gas B to lane 1. Transport, vapor-pressure and
latent-heat parameters follow **full gas order**; activity/surface composition
follows full particle order. Skip indices refer to gas lanes. Partitioning
remains dynamic; unmapped, disabled and skipped lanes do not transfer.
See [condensation contracts](condensation.md).

Native condensation supports PMF/PDF and arbitrary nonnegative resolved
weights. Its finite-stage limiter accounts for actual representable mass
changes, evaporation, available gas and PDF quadrature. Staggered modes retain
their existing sequential current-gas coupling. Disabling gas updates models
a fixed reservoir and does not establish closed-system conservation.

Complete evaporation retires a resolved particle by clearing its count and
charge after gas/energy accounting. A remaining nonvolatile or unmapped core
keeps the particle active. The resulting free slots are valid for subsequent
coagulation and wall loss; gas-phase charge transport is not modeled.

Native coagulation supports the existing CPU mechanisms, including turbulent
DNS and the charged strategy variants. Resolved merging requires **equal
positive active counts within a box**; unequal weights reject before selection.
Density steps preserve the existing number-density update while keeping per-bin
species masses and charge fixed. Their intended use is uniform composition
across radius or a single effective material with prescribed effective density,
rather than tracking radius-dependent composition. Effective density alone
does not provide per-species transport. When composition varies with size,
individual species and weighted charge need not be conserved, even if total-mass error
converges under grid refinement. This accepted limitation is characterized by
independent tests; conservative species transport is deferred. See
[coagulation contracts](coagulation.md).

Choose `particle_resolved` to track species composition that varies with radius
or more complex interactions involving individual particles' composition,
size, and charge. Resolved particles retain their own species masses as they
evolve and merge. Use the supported process models and their constraints
described here; resolved coagulation requires equal positive active counts.

Native CPU wall loss retains forward Euler for PMF/PDF and Bernoulli whole-
representative removal for resolved counts, including unequal weights.
Account for removed inventory as an explicit sink. V0.3.0 native CPU resolved removal
clears charge together with mass/count, so removed slots satisfy the activation
free-slot contract. Surviving and untouched inactive storage is preserved. This
amends v0.3.0 charge retention without changing the CPU removal law. GPU removal
also clears charge. See [wall-loss contracts](wall-loss.md).

## Configure a discrete strategy from JSON

On the development branch, you can check a standalone strategy description
before creating any builders or loading particle data. The base installation
supports Brownian coagulation and neutral spherical wall loss for discrete
bins. Each factory lists the local names it accepts in JSON.

For a spherical chamber, specify the **radius** in metres and the wall eddy
diffusivity in inverse seconds. Both quantities must be positive and finite.
Use the exact unit strings shown here. The example checks the values that
reach the native strategy.

```python
from particula.dynamics import WallLossFactory

factory = WallLossFactory()
assert "spherical" in factory.available()
schema = factory.schema("spherical")
assert schema["properties"]["version"]["default"] == "1"
config_json = """{
    "type": "spherical",
    "parameters": {
        "distribution_type": "discrete",
        "chamber_radius": "0.5 m",
        "wall_eddy_diffusivity": "0.001 1/s"
    }
}"""
factory.validate(config_json)
wall = factory.from_json(config_json)
assert wall.chamber_radius == 0.5
assert wall.wall_eddy_diffusivity == 0.001
```

`validate` returns `None` on success and raises `ValueError` for invalid
input. Both `validate` and `from_json` take raw text or bytes and reject
duplicate keys. When you already have a Python mapping, use `from_dict`.
It applies the same parameter checks but cannot recover duplicate keys or
precision lost during earlier parsing. Omitting `version` selects `"1"`.
Here the Brownian description pins it explicitly.

```python
from particula.dynamics import CoagulationFactory

brownian = CoagulationFactory().from_dict({
    "type": "brownian",
    "version": "1",
    "parameters": {"distribution_type": "discrete"},
})
assert brownian.distribution_type == "discrete"
```

Both constructors return native strategies without advancing a simulation.
Use `get_strategy` or the builders for other representations and advanced
options. Standalone descriptions reject runnable settings such as
`algorithm_mode` and `sub_steps`. [Simulation recipes](../getting-started/simulation-recipes.md)
have their own operation list and require an explicit version. They accept
`coagulation.brownian` and `condensation.isothermal` in v1. Spherical wall
loss is available here only as a standalone strategy.

## Transfer cloud water to rain in a closed box

Use the standalone CPU strategy on the development branch to compare
instantaneous rain production with the amount produced over a finite interval.
Each box stores cloud water and rainwater in kg per kg of dry air. With zero
initial rain, autoconversion starts only above 0.001 kg/kg. Existing rain
also collects cloud water by accretion, even below that threshold.

These concrete imports run two independent boxes. Only the second starts
with rain. Both calls return new arrays and leave the input state unchanged.

```python
import numpy as np
from particula.dynamics.bulk.factory import BulkMicrophysicsFactory, KesslerBuilder
from particula.dynamics.bulk.strategy import KesslerStrategy
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData

cloud, rain = ("mass", "cloud"), ("mass", "rain")
water = BulkParticleData(
    layout=BulkLayout.for_profile("kessler1969"),
    volume=np.array([0.5, 2.0]),       # m³
    dry_air_mass=np.array([0.6, 1.8]), # kg
    values={cloud: np.array([0.002, 0.0009]), rain: np.array([0.0, 0.0005])},
)
bulk = BulkMicrophysicsFactory()
scheme = bulk.from_json('{"type":"kessler1969","parameters":{}}')
assert scheme == KesslerStrategy() == KesslerBuilder().build()
tendency = scheme.rate(water)                  # kg/kg/s
change = scheme.transfer(water, time_step=60)  # kg/kg
qc = water.values[cloud] + change[cloud]
qr = water.values[rain] + change[rain]
np.testing.assert_allclose(qc + qr, water.values[cloud] + water.values[rain],
                           rtol=2e-15, atol=0)
assert 0 < change[rain][1] < 60 * tendency[rain][1]
```

The default `"integration": "wrf461"` uses the
[WRF v4.6.1 collection step](https://github.com/wrf-model/WRF/blob/d66e442fccc04111067e29274c9f9eaccc3cef28/phys/module_mp_kessler.F#L205-L212).
Its timestep-dependent denominator reduces production in the rainy box.
For a sensitivity calculation, set `"integration": "forward_euler"` inside
`parameters` to multiply the initial rate by the step in seconds. Both
choices use the same continuous law for `rate()`. The coefficients are fixed.
The WRF map rejects autoconversion alone above the available cloud water.
Forward Euler rejects a total transfer above that amount. Shorten the step
if any box fails this check. Zero seconds returns zero changes.

The strategy predicts no drop numbers and excludes vapor exchange, heat
and fallout. It operates directly on the Kessler layout, outside the
`Aerosol` runnable sequence, recipes and prepared GPU execution.

## Direct/prepared Warp boundary

Transfers are explicit and preserve raw values and supported representation
tags. Direct condensation supports discrete density and resolved counts with
an explicit species binding; direct coagulation and wall loss support resolved
counts. Tagged PDF execution rejects. Coagulation retains its eleven supported
mechanism masks and equal-count restriction; no GPU DNS or unsupported mask
support follows from metadata.

Configuration and ownership checks happen during preparation. Frozen prepared
calls retain references and scalar semantics; callers must keep their payloads
valid and re-prepare after layout, mapping or semantic changes. Enqueue does
not revalidate, upload, allocate, read back, synchronize or rebind. Wall-loss
prepared calls also retain the explicit kernel reset flag: persistent replay
requires initialized caller-owned RNG and `initialize_rng=False`.

## Integration and migration boundary

The native integration suite verifies condensation deltas separately in
particles and mapped gas, actual resolved coagulation conservation at
V=.25/1/4, the retained fixed-composition density update and its characterized
limitation, and wall-loss sinks. It keeps gas
and environment protected across particle-only processes. The owning unit
suites provide the wider mechanism, control, rejection and stochastic matrices.

Native runnable composition, execution adapters, dilution/nucleation and
resident/checkpoint integration are available under their bounded contracts.
See the source, communication and resident sections below, the
[migration guide](../migration/v0.3.0/index.md), and the
[complete direct sequence](https://github.com/uncscode/particula/blob/main/docs/studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py).
When updating code that used particle, gas species or atmosphere facades,
follow the [native construction example](../data-model/construction.md#assemble-three-containers)
and select the particle representation explicitly.

<span id="native-source-integration-v030"></span>

## Nucleation and particle counts

`Nucleation(source_config, commit_config)` reads the currently held native
`Aerosol.gas` and `Aerosol.environment` on each equal substep. Its source config
requires an explicit `NucleationSpeciesMap` from
`particula.dynamics.nucleation.species_mapping`: full expected gas names and
unique `(gas_index, particle_index)` pairs. Gas and particle species widths may
be different. Positive injection composition entries must map to a particle
lane and have partitioning enabled; unmapped gas and particle-only species are
preserved. Native CPU source commits require one resolved box.

Potential rates and immutable finalization records retain number-density units.
At commit, admitted event density is multiplied by current physical volume.
`maximum_slot_weight` limits represented **counts** per newly activated slot.
Native final diagnostics expose `event_count_units="count"`; gas transfer and
mapped conservation residuals remain mass densities. Representative-volume
scaling reduces existing counts and provisional source counts with volume;
it preserves pre-existing particle density and gas concentration. Physical
volume evolution is a separate operation. Resampling retains count-weighted
species mass and charge under its existing bounded moment checks.

Each source attempt stages before writing, retains array identities, and
restores attempted particle/gas writes if a CPU writer fails. Earlier committed
substeps remain applied when a later attempt fails. The small
`docs/studies/examples/particle-processes/sources-and-dilution/cpu_nucleation.py` example exercises this native API
at non-unit volume with inert gas in the unified container. The former
`LegacyNucleation` compatibility runnable has been removed. Construct
`Nucleation(source_config, commit_config)` and keep environmental state on
the native aerosol; no constructor-time environment copy or facade cache
synchronization is required.

The direct GPU `nucleation_step_gpu` requires a separately prepared
`NucleationSpeciesBinding` for tagged resolved storage. Create it with
`prepare_nucleation_species_map` from
`particula.gpu.nucleation_species_mapping`, supplying retained full gas names
and the explicit source map. Preparation uploads only lane configuration and
pins exact carrier arrays; replacing storage or metadata requires preparation
again. Full-gas numerical validation outputs use gas width; resampling scratch uses particle width.

GPU source rates/final demand are densities. The existing direct algorithm
requires admitted density times volume to be an integral int32 event count and
activates one unit-count slot per event. It does not adopt the CPU weighted-slot
packing algorithm. Native representative scaling acts on count demand and
volume once, preserves gas concentration, and restores density units before
final gas removal. Prepared repeated enqueue performs no allocation, transfer,
readback or synchronization; device validation gates invalid live state before
primary writers, with explicit observation afterward. Standalone GPU
resampling and representative scaling likewise admit only resolved native
storage, retaining count-weighted moments or count/volume density respectively.

### Native direct communication and physical volume

The concrete GPU communication primitives accept tagged resolved counts.
Particle transport moves the same represented count out of the source and into
its destination, including unequal-volume boxes. Fixed-capacity planning retains
its exact population matching, ascending free-slot allocation and gated commit.
Count-weighted species mass and signed charge are conserved. PMF/PDF particle
transport is unsupported.

`volume_evolution_step_gpu` prescribes physical volume: native particle counts,
per-particle masses and charge remain unchanged, while every gas density scales
by the old/new volume ratio. This differs from representative-volume exhaustion,
which scales native counts and volume together while preserving gas density.
Invalid volumes or unrepresentable count densities gate primary writes. Callers
retain device placement, transfers and synchronization; prepared enqueue uses
pinned storage without allocation or host readback.

## Resident native metadata and diagnostics

Resident setup accepts tagged PMF and resolved populations and preserves their
raw storage. It pins the population type, complete gas names, and separate
particle-material and gas widths. Registry validation and capture signatures
reject changed semantics or bindings; dispatch does not infer or rebind maps.
Condensation and nucleation requests require their explicit uploaded mappings.
Gas updates, thermodynamics and gas-shaped scratch use the full gas width.

Native number diagnostics report number density (resolved counts divided by
physical volume). Total-species-mass diagnostics require an explicit
`CondensationSpeciesMap` in `ResidentDiagnosticRegistration.species_map` with
the session's gas order and every particle material mapped. Outputs are
extensive kg in gas order: gas concentration times volume plus mapped particle
inventory. Unmapped particle-only material is supported by process calls, but
this bounded gas-order total-mass diagnostic rejects it rather than dropping
its inventory. Two-snapshot diagnostics do not require a mass map.

## Batched CPU runnable execution

`MassCondensation`, `Coagulation`, `WallLoss`, `SurfaceParticleExchange`,
`Dilution`, and `Nucleation` use the shared `RunnableABC` box loop. Each
process substep stages independent state, advances each box, and publishes
into the original arrays only after every box succeeds. Earlier completed substeps and
processes remain committed if a later one fails. Concurrent mutation is not
supported. A `RunnableSequence` orders work as substep, process, then boxes.

`Breakup` uses the same box loop and commits the fines counters together
with the new bin counts after each successful substep.

One `ParticleData.distribution_type` applies to the entire batch. Each box
may have its own positive represented air volume for all three kinds.
[Population units and migration](../migration/v0.4.0/index.md) Strategies with a declared kind
must match it. Nucleation accepts resolved populations only. No implicit type
conversion, cross-box transport, or per-box physics configuration is added.
Material densities, gas names, species maps, and process configuration are
shared; gas inventories, temperature, pressure, and represented air volumes are per box.

Runnable rates preserve the box axis even when B=1:

| Runnable | Rate shape |
|---|---|
| Mass condensation | `(B, N, Sp)` |
| Coagulation (PMF/PDF), wall loss, surface particle exchange (discrete), dilution | `(B, N)` |
| Nucleation | `(B,)` |
| Breakup (discrete) | `(B, N)` |

Direct strategy rates and kernels keep their single-box shapes. Resolved
coagulation still has no continuous number-rate API. Existing PMF/PDF
coagulation composition limitations are unchanged. Latent condensation exposes
`MassCondensation.last_latent_heat_energy` in J as `(B,)` for the most recent
successful substep. The strategy scalar remains available for single-box use;
its value is `None` after multi-box runnable execution to avoid reporting only
the last box.

Stochastic multi-box calls require `CPUExecutionContext(root_seed, box_ids)`
from `particula.execution`. Pass it with `execute(..., context=context)`;
sequences and CPU adapter execution-state records also accept the context.
Each process namespace and logical box ID has a persistent independent NumPy
stream. Reuse the context to continue; create a new one to reset. Reorder arrays
and use `context.with_box_ids(new_order)` together. Views share continuation;
new IDs initialize lazily, and temporarily absent IDs retain their state.
Failed and zero-duration substeps do not advance caller-owned streams.
Single-box calls without a context retain existing strategy seed configuration.
There is no implied equivalence to resident GPU RNG or checkpoint state.

## Break particles into smaller pieces

Use `par.dynamics.Breakup` when each particle can break on its own.
Start with neutral `discrete` bins in order of increasing particle mass.
All CPU boxes must share the same grid and rates. Within a box, the material
mass fractions must be the same in every bin, including empty bins, so
moving counts preserves the composition. Keep the grid, composition and box
order fixed. Use a fresh process for each simulation.

For example, let a particle of mass $M$ break uniformly into two pieces.
The expected number of pieces per kg of daughter mass is $2/M$ between
zero and $M$. In this example the largest parent breaks at 1 s⁻¹ and
smaller parents break in proportion to their mass. Start with one
particle and a cutoff at 1% of its mass. Check the inventory after 99 seconds.

```python
import numpy as np
import particula as par

particles = par.particles.create_particle_data_from_radii(
    radii=1e-6 * np.cbrt(np.geomspace(0.01, 1.0, 40)),
    population=[0] * 39 + [1], distribution_type="discrete",
)
gas = par.gas.GasData(
    name=["air"], molar_mass=np.array([0.029]),
    concentration=np.array([[1.2]]), partitioning=np.array([False]),
)
environment = par.gas.EnvironmentData(
    temperature=[298.15], pressure=[101325.0], saturation_ratio=[[1.0]],
)
sample = par.Aerosol(particles=particles, gas=gas, environment=environment)
mass = particles.total_mass[0]  # kg per particle
initial = particles.species_mass_inventory.sum(axis=1)
breakup = par.dynamics.Breakup(
    mass=mass,
    breakup_rate=mass / mass[-1],
    daughter_density=lambda daughter, parent: 2 / parent,
    daughter_yield=np.full_like(mass, 2.0),
)
breakup.execute(sample, time_step=99.0, sub_steps=396)
remaining = particles.species_mass_inventory.sum(axis=1)
np.testing.assert_allclose(remaining + breakup.fines_mass, initial,
                           rtol=1e-12, atol=0)
print(particles.population.sum(axis=1), remaining / initial, breakup.fines_number)
```

The bins hold 36.84 pieces on average and 73.58% of the mass.
The continuum prediction above the same cutoff is 36.79 pieces and
73.58%. Each Euler substep removes the fraction `breakup_rate * time_step / sub_steps`
of each bin. A fraction above one rejects the step even if daughters would
refill the bin. Decrease the substep until your result stabilizes.
Monitor mass over the full run. If a change is smaller than the spacing
between floating-point counts in a bin, its stored count may not change
even as other bins gain pieces. Roundoff can accumulate over many tiny steps.
`breakup.rate(sample)` gives the net change in each resolved bin in m⁻³ s⁻¹.

The daughter function receives a 2-D array of sample masses and a scalar
parent mass in kg. Return a scalar or a matching array of pieces per kg.
Use a smooth density. 64-point Gauss–Legendre quadrature on each mass
interval must recover the parent mass within a relative tolerance of 10⁻¹².
Below the cutoff the calculation uses 16 equal intervals, then halves
the lowest interval repeatedly down to 2⁻¹⁰⁴ times the cutoff and
integrates the last interval to zero. A law with infinitely many pieces
is unsupported. If that last interval contributes more than 10⁻¹² of the
estimated fine count, the process rejects the law because it cannot
resolve the count near zero. This check can reject finite but steep
densities. It cannot prove that the integral converges. Check that the
law has a finite number of daughters before using it.

Narrow peaks can escape the samples. One missed fine fragment
can change the count without noticeably changing the mass. Supply
`daughter_yield` when you know the expected number of pieces per burst
for each parent. The process then checks that integral to the same relative
tolerance. Use a grid and cutoff that resolve the features of your law.

Each resolved piece contributes to the two neighboring bins in proportions
that preserve its mass and count. Smaller pieces leave the simulation.
`fines_number` and `fines_mass` accumulate those crossings in pieces and kg
per box across calls. Both arrays are empty until the first positive step.
Save both separately from the aerosol. Fines never
break again, so adding their count to the remaining count can underestimate
the [continuum count in Theory §5.5](../../theory/dynamics/breakup-fragments.md#theory-5.5.3).
Lower the minimum mass to check that effect. Refine the spacing separately
to check counts above a fixed measurement threshold.

## Custom Python processes

Use `BoxProcess` for a reusable class or `FunctionProcess` for a Python
function. Both compose with native processes through `|`. Declare the arrays
that the process reads and writes. Implement `validate(aerosol)` for required
species, representation and parameter checks, and
`advance(aerosol, *, time, time_step, context)` for one box. Both callbacks
return `None`.

```python
from particula import FunctionProcess


def warm_box(aerosol, *, time, time_step, context):
    # Temperature is K, time and time_step are seconds.
    aerosol.environment.temperature[:] += 0.01 * time_step


warming = FunctionProcess(
    warm_box,
    name="experiment.warming",
    reads=("environment.temperature",),
    writes=("environment.temperature",),
)
warming.execute(aerosol, time_step=10.0, time=120.0)
```

Callbacks receive normal native containers with their leading box axis kept.
They may execute arbitrary Python or call another scientific library. Particula
stages the entire batch and publishes declared values only after every box
succeeds. Invalid values, undeclared writes, species changes, replaced arrays
or containers, and changed shapes reject. Earlier completed processes and
substeps remain committed. External side effects and hidden mutable callback
state are outside this rollback boundary. The custom process owns scientific
source, sink and conservation accounting.

`time` is the start of the complete call. Each substep advances it by
`time_step / sub_steps`; all processes in one cycle receive the same interval.
Supply the next start time on repeated calls. A zero duration validates but
does not invoke advancement. Legacy overrides keep their own semantics.

For stochastic callbacks, set `stochastic=True`, pass a `CPUExecutionContext`,
and use `context.rng` inside the callback. `context.box_id` identifies the
logical box. Random draws commit with successful numeric publication; failed
substeps consume no caller-owned stream state. Use distinct process instance
names within a sequence. Continuation state should live in managed state rather
than mutable closures.

Writable native destinations are particle masses, concentrations, charge and
valid volume; gas concentrations; and environment temperature and pressure.
Shared material/species metadata is read-only. The public interface does not
make arbitrary Python functions GPU kernels; explicit GPU translation is a
separate capability.

### Explicit Python execution in a GPU sequence

Wrap a `BoxProcess` or `FunctionProcess` in `CPUTransfer` to select a host round
trip inside a prepared GPU sequence. The
[custom CPU/CUDA process example](../../studies/examples/custom-processes/custom_process_backends.py)
demonstrates explicit CUDA preparation, transfer execution and checkpoint/resume
on a GPU. The ordinary CPU examples on this page require no GPU.

Each transfer waits for preceding GPU work, downloads the full native and
registered state, runs the CPU process with the current simulation time, and
validates every box. Only declared writes return to the existing device arrays.
A rejected callback publishes none of its candidate values; earlier GPU work
remains, and the prepared simulation faults. Host RNG words are checkpointed
independently of native GPU random streams. Sequences with transfers reject
CUDA graph capture before recording. Unwrapped Python processes require an
explicit registered GPU adapter to prepare.

A condensation process supplies thermodynamic refresh when a custom process
changes gas concentrations or temperature. A sequence with saturation readers
and such writers rejects preparation if it has no refresh provider, including
when the reader precedes the writer and would see stale state on the next step.
Declared custom saturation readers also refresh after preceding native updates.
Combining these readers with native gas-changing dilution or nucleation requires
a refresh provider, regardless of their order in the repeating sequence.

Declare immutable `parameters`, `extension_id`, and `version` on the CPU process
when configuration affects its behavior. These join its instance name, reads,
writes and representation support in checkpoint compatibility checks. Resume
requires a compatible caller-supplied process; checkpoints do not serialize
Python code, external library state or mutable callback closures.

Custom runnables that override `execute` or `rate` retain their own semantics.
To adopt the public batching contract, implement `BoxProcess` or wrap a function
with `FunctionProcess`; custom code owns additional external state.
Legacy custom dilution strategies retain their original delegation path and
cannot accept an execution context. `Equilibria` still uses auxiliary inputs
and result attachments; native inventory mapping is a separate migration gap.

See the [Aerosol Tutorial](../../studies/tutorials/building-an-aerosol/native_aerosol.py) for
an executed two-box example with distinct volumes and stable box IDs.

Run the [timed CPU chemistry example](../../studies/examples/custom-processes/timed_box_chemistry.py)
for a complete two-box SciPy process, a scheduled function callback, registered
source accounting and analytical checks.
