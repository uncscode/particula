# Nucleation Strategy System

Use nucleation when precursor vapor forms new particles. Start with the
[closed-box CPU example](../../studies/examples/particle-processes/sources-and-dilution/cpu_nucleation.py):
it begins with empty slots, forms particles, and checks the combined gas and
particle mass. Each occupied slot can represent many nuclei. Sum the slot
populations to recover the number formed in this initially empty box.

## Complete direct-process context

The [explicit-transfer sequence](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py)
ends with a zero-duration nucleation call to check how the process receives
the state left by wall loss. To observe actual precursor consumption and
particle formation, run the [positive-duration direct nucleation example](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_nucleation.py).
For supported runnable configurations, see [prepared GPU simulations](../gpu/prepared.md).

## Public API, equations, and units

Use public process imports and the concrete species-map configuration. `EnvironmentData` supplies each box’s thermodynamic input;
`ExhaustionControls` selects fixed-capacity recovery behavior.

```python
import numpy as np

from particula.dynamics import (
    ActivationNucleationBuilder,
    Nucleation,
    NucleationCommitConfig,
    NucleationSourceConfig,
)
from particula import Aerosol
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from particula.dynamics.nucleation.species_mapping import NucleationSpeciesMap
from particula.particles.exhaustion import ExhaustionControls
```

Activation uses $J=A C S$ and kinetic nucleation uses $J=K C^2 S$, where
$C$ is precursor number concentration [#/m³], $A$ is [s⁻¹], $K$ is [m³/s],
and $S$ is a caller-provided dimensionless survival factor. Input precursor
mass concentration [kg/m³] is converted with $C=cN_A/M$. These strategies
return a potential rate [#/m³/s]; they do not mutate state.

`NucleationSourceConfig`, `NucleationSourceConfigBuilder`, the activation and
kinetic strategies/builders, `NucleationFactory`, `Nucleation`, and
`NucleationCommitConfig` are exported by `particula.dynamics`. Demand planning/source transaction records
and `finalize_particle_source`, `commit_particle_source`, and
`ParticleSourceCommitConfig` are concrete-only implementation details in
`nucleation.particle_source`, not supported package imports.

Build an immutable potential-rate strategy through the public builder or
factory, then select its precursor lane in `NucleationSourceConfig`:

```python
particles = ParticleData(
    masses=np.zeros((1, 3, 1)), population=np.zeros((1, 3)),
    charge=np.zeros((1, 3)), density=np.array([1000.0]),
    volume=np.array([0.25]), distribution_type="particle_resolved",
)
gas = GasData(
    name=["precursor", "inert"], molar_mass=np.array([0.1, 0.04]),
    concentration=np.array([[1e-12, 2e-6]]), partitioning=np.array([True, False]),
)
environment = EnvironmentData(
    temperature=[298.15], pressure=[101325.0], saturation_ratio=[[1.0, 1.0]],
)
aerosol = Aerosol(particles=particles, gas=gas, environment=environment)
strategy = ActivationNucleationBuilder().set_parameters(
    {
        "coefficient": 1.0e-2,
        "coefficient_units": "s^-1",
        "coefficient_provenance": "configured source",
        "precursor_number_concentration_lower": 1.0,
        "precursor_number_concentration_lower_units": "1/m^3",
        "precursor_number_concentration_upper": 1.0e30,
        "precursor_number_concentration_upper_units": "1/m^3",
        "temperature_lower": 200.0,
        "temperature_lower_units": "K",
        "temperature_upper": 400.0,
        "temperature_upper_units": "K",
        "injection_composition": [1, 0],
        "formation_diameter": 1.0,
        "formation_diameter_units": "nm",
    }
).build()
source = NucleationSourceConfig(
    strategy=strategy, precursor_index=0,
    species_map=NucleationSpeciesMap(tuple(gas.name), ((0, 0),)),
)
```

## Cite the potential rate

To record which concentration law you evaluated, call the strategy directly
inside an explicit collector. The example above uses an illustrative
coefficient and domain.

```python
from particula import citations

with citations.collect() as calls:
    rate = strategy.potential_rate(1e-12, 0.1, 298.15)
print(rate, calls.cite())
```

The activation calculation selects the linear term in
[Kulmala et al. (2006), Eq. (12a)](https://doi.org/10.5194/acp-6-787-2006).
Doubling $C$ doubles this rate. With a kinetic strategy it quadruples the
rate and selects [Sihto et al. (2006), Eq. (6)](https://doi.org/10.5194/acp-6-4079-2006).
Use the fitted $K$ directly after unit conversion. The kinetic builder
multiplies values in cm³/s by $10^{-6}$ to obtain m³/s.

Both studies concern sulfuric acid. Check the precursor, formation size,
coefficient and domain for your application. After input validation, zero
precursor, coefficient or survival skips the law. Otherwise, the strategy
first rejects concentrations or temperatures outside their inclusive
intervals. It then checks the optional saturation interval. Values below
that interval skip the law and values above it raise an error. Skipped
and rejected calls select no paper.

The citation covers the potential rate before gas limitation. A supplied
survival factor gives no evidence of how it was obtained. The survival
helpers leave the collector unchanged, including when the sink evaluates
Brownian kernel blocks internally. Internal rate calls
during process queries and particle injection are outside this direct
collection boundary. The rate papers provide no attribution for species
mapping, slot allocation or statistical particle admission.

## Choose the saturation used by a gate

For a gas-derived gate, include one `MassCondensation` in the cycle. Its
vapor-pressure law must cover the full gas order and give a positive pure
vapor pressure for the precursor. A map with no transfer pairs supplies
the law without moving mass. For ideal gas concentration $c$ (kg/m³),
molar mass $M$ (kg/mol), temperature $T$ (K) and pure vapor pressure
$p_\mathrm{sat}(T)$ (Pa), the dimensionless ratio is
$S=cRT/(M p_\mathrm{sat}(T))$, where $R$ is the molar gas constant.

A runnable sequence or `CPUSimulation` refreshes each source's precursor
immediately before its gate and all gated precursors at the cycle boundary.
With separate vapor-pressure laws, a later source can therefore use the
temperature set by an intervening process. A single vector law still takes
the full gas mixture. Prepared condensation refreshes all gas columns.
For a gated precursor, both paths compute partial pressure first and then
divide by pure vapor pressure. This keeps rounding consistent at the
inclusive lower bound.

Order matters. At fixed temperature, fourfold dilution
takes $S=2$ to $0.5$. A gate with lower bound 1.8 then admits no births.
If nucleation goes first it can admit births once, before dilution closes
the gate for the next cycle.

In a native runnable sequence, keep `environment.saturation_ratio` in
independent, writable `float64` storage with one column per gas species.
If a source fails, its refresh rolls back with it. Earlier successful
processes in the sequence keep their updates. At zero duration the
sequence validates the source configuration without evaluating or
writing its gas-derived saturation ratio.

For an externally imposed ratio, use
`Nucleation(source, commit, prescribed_saturation=True)`. The gate reads
`environment.saturation_ratio` in full gas order even when the gas
changes. Prepared condensation owns that array and rejects this combination.
Without a provider, cycles require this explicit choice even for a single
gated source, since the source can deplete its own precursor. Ungated
sources need no provider. Direct `Nucleation.rate()` and
`Nucleation.execute()` calls use the supplied ratio. Refresh it yourself
between separate calls if it represents the gas.

Rerun affected gas-derived calculations from before the first stale gate.
Check particle number and each precursor inventory. A closed mass balance
alone cannot detect extra births. Recreate checkpoints with the chosen
gate policy.

## Estimate survival to a larger diameter

Suppose a coefficient describes formation at 1.5 nm and you want the steady
rate at 3 nm. Multiply the smaller-size rate by the fraction that survives
growth between those diameters. Skip this correction if the coefficient
already describes formation at 3 nm.

Here the clusters grow at 2 nm/h through a fixed lognormal background of
2,000 particles per cm³. Both populations are spheres of density 1,500 kg/m³.
The Brownian sink counts only collisions with that background, assumes every
collision sticks and excludes collisions among the new clusters.

```python
import numpy as np
import particula as par

diameter = np.linspace(1.5e-9, 3e-9, 151)  # m, include both limits
background = np.geomspace(10e-9, 1000e-9, 401)  # m
spectrum = par.particles.get_lognormal_pdf_distribution(
    x_values=background,
    mode=np.array([100e-9]),
    geometric_standard_deviation=np.array([1.6]),
    number_of_particles=np.array([2000e6]),
)  # number per m³ of air per metre of diameter
sink = par.dynamics.get_brownian_coagulation_sink(
    probe_diameter=diameter,
    background_diameter=background,
    number_per_diameter=spectrum,
    particle_density=1500.0,  # kg/m³
    temperature=298.15,  # K
    pressure=101325.0,  # Pa
)  # s⁻¹, one value per probe
probability = par.dynamics.get_nucleation_survival_probability(
    diameter, sink, growth_rate=2e-9 / 3600,  # m/s
)
assert np.isclose(probability, 0.1536, atol=5e-5)
```

About 15% reach 3 nm. To apply this once, set `"survival_factor": probability`
and `"survival_factor_units": "dimensionless"` in the activation or kinetic
builder parameters. The default factor remains 1. Neither helper changes the
strategy or advances the aerosol. For injection, choose the composition
separately. Its molecule counts and the species molar masses set the mass
per event.

Both grids here use **geometric diameter** in metres. The builder records
`formation_diameter` as the **mobility diameter** corresponding to the target.
This example assumes the two coincide for the spheres. When they
[differ](../../theory/dynamics/nucleation-survival.md#theory-5.1.3-p39),
convert measured limits, growth and the background spectrum to geometric
diameter for this calculation and use the corresponding mobility diameter
in the builder.

The sink helper converts geometric diameter to radius
for the kernel and integrates over the supplied background range by the
trapezoidal rule. Supply $dN/dD$ per air volume. For a concentration density
per radius, use $D=2r$ and $dN/dD=(dN/dr)/2$. Bin counts and densities per
logarithmic interval need conversion first.

The [survival integral](../../theory/dynamics/nucleation-survival.md#theory-5.1.3)
uses the first and last points of a strictly increasing grid. Supply a
nonnegative sink in s⁻¹ and positive diameter growth in m/s, each constant
or sampled at every diameter. Between samples the helper treats their ratio
as a power law in diameter, using linear interpolation when either endpoint
has zero sink. Refine the grid where growth or scavenging changes rapidly.

## Getting started

Use the [supported CPU example](https://github.com/uncscode/particula/blob/main/docs/studies/examples/particle-processes/sources-and-dilution/cpu_nucleation.py) as
the runnable starting point.
It constructs native `Aerosol`, unified `GasData` with precursor and inert lanes,
fixed resolved particle capacity, aligned `EnvironmentData`, and
the public `NucleationCommitConfig`. Its commit controls use
`ExhaustionControls()` and per-box `float64` `requested_scale`,
`minimum_scale`, and `minimum_volume` sidecars (one element in this example). Do not replace that setup with
imports from `nucleation.particle_source`.

## Execution, fixed capacity, and accounting

The runnable retains the native aggregate and its containers by identity.
It supports resolved batches with fixed-capacity slots in each box. The shared
driver slices exhaustion controls and stages volume changes per box. A failed
box rejects the entire current substep. Full ordered
gas names and explicit gas-to-particle pairs define the source mapping; gas
and particle widths may differ. Every positive injection lane must be mapped
and partitioning-enabled; other gas lanes remain unchanged. It does not resize
or compact slots. It divides the duration into equal sequential substeps and
re-reads current gas after each successful substep:

```python
nucleation = Nucleation(
    source,
    NucleationCommitConfig(
        maximum_slot_weight=1e20, source_charge=0.0,
        exhaustion_controls=ExhaustionControls(),
        requested_scale=np.array([1.0]), minimum_scale=np.array([1.0]),
        minimum_volume=np.array([0.01]),
    ),
)
result = nucleation.execute(aerosol, time_step=1.0, sub_steps=2)
assert result is aerosol
```

Demand planning is nonmutating. Source transaction rejects invalid preflight atomically. Runnable execution makes
each attempted substep a transaction, but is not whole-call atomic: earlier
successful substeps remain if a later substep fails. Zero-duration and
zero-admitted-demand paths are no-ops after their applicable validation.
`Nucleation.execute()` returns the mutated `Aerosol`; it does not return demand planning/source transaction
diagnostic records. The concrete-only demand planning/source transaction transaction diagnostics include
potential, admitted, gas-limited, represented, and reduced events; limiting
species; requested, activated, and released slots; policy/scale; gas mass
removed; and conservation residual. Particle inventory is
concentration-weighted. Per-box/per-species particle-plus-gas conservation uses
`rtol=1e-12, atol=1e-30`.

For small transfers, compare each mapped gas decrease with the gain in
particle mass per air volume (kg/m³). A large initial gas reservoir can
hide a missed debit in the combined mass check. Within one resolved CPU
`Nucleation.execute()` call, each box carries the rounding error for each
gas species into the next substep. Rates read the stored concentration.
When subtraction rounds up, admission normally uses the next lower
float64 value as the available inventory.

A small event density times the mass per event can round to zero.
Near exhaustion, rounding the debit before subtraction can also hide
remaining gas or leave gas that the new particles already consumed.
This can happen even at ordinary concentrations. Near exhaustion or
when float64 spacing becomes subnormal, the source calculates the debit
from the stored counts of the new particles, their mass per particle and
the final volume without rounding intermediate products or quotients.
It rounds the debit and the remaining gas independently. A subdivided
call uses the unrounded balance to limit subsequent births.

Splitting admitted events among equal float64 counts can slightly
overdraw the gas even when the requested event density is affordable.
The source treats this rounding error as exhaustion only within the same
relative tolerance of 1e-12 used at a rounded gas limit.

The smallest event capacity across the reacting gases limits births
when it is at or below the potential event count. For each gas sharing
that exact minimum, a remainder that rounds to zero within tolerance
counts as exhaustion. Other gases keep their positive balances for the
next substep even if the stored concentration rounds to zero. A positive
remainder that rounds above zero is always available for another
substep.

The same tolerance applies to the combined error from rounding the
admitted event density and splitting it among slots. Even a normal event
density can produce subnormal counts in a small volume. When the event
density, slot weight or final volume is subnormal, the source uses the
stored counts and final volume to calculate the debit for every reacting
gas. If the admitted density or the stored counts cannot represent the
transfer within tolerance, the substep fails before publishing particles
or gas.

The conservation check independently sums particle mass density before
and after the transfer, including particles already in the box. In very
small volumes it combines the binary exponents of count, mass and
volume so that rounding the mass in the box to zero cannot hide a
measurable mass density.

Event densities, slot counts and published concentrations still use
float64. A new call starts from the stored gas alone, so a transfer below
half a spacing can still leave that concentration unchanged.

For resolved particles, the CPU multiplies admitted event density by the
current volume. `maximum_slot_weight` is a hard limit on the count in each
new slot. The source rounds the ratio of represented count to this limit
up to the next integer whenever there is any remainder, even if float64
division hides it. The gas and density tolerance does not apply to this
limit. The same rule applies after representative-volume scaling.

If a box needs more slots than it has free, the source selects resampling
when enabled and the active slots can cover the shortfall while retaining
at least one representative. If resampling is disabled or cannot release
enough slots, the source uses representative-volume scaling when enabled.

The source checks the proposed remap **after** selecting the policy. If a
moment or diversity error exceeds its bound, the substep raises `ValueError`
and leaves all boxes unchanged. It does not retry with scaling, even when a
smaller sample would fit. For example, combining two pure particles of
different species into one mixed particle can conserve both species' masses
yet exceed `diversity_absolute_error`.

To keep the original particles separate, you can disable resampling and
enable representative-volume scaling in a box without registered particle
fields. This changes the represented sample size. Scaling multiplies existing
counts, source counts and volume by the same factor, preserving pre-existing
particle density and gas concentration. The source adds the new particles to
that scaled inventory. If scaling would change an existing slot’s number
density beyond the relative conservation tolerance, or if the new slots
still do not fit, the substep fails without truncating demand.

## Scope, dependencies, and example

This contract does not claim universal empirical validity, implicit survival or
growth correction, full Vehkamäki physics, GPU execution, dynamic slots,
automatic scheduling, hidden CPU/GPU transfer or fallback, or performance.
The survival relation is an explicit caller factor, not an implicit
Kerminen--Kulmala calculation. [Section 5.1](../../theory/dynamics/nucleation-survival.md#theory-5.1.3)
shows how to calculate one, written $P$ there.

See [Fixed-Capacity Slot Exhaustion Primitives](../gpu/slot-exhaustion.md),
the [equations](../../theory/dynamics/nucleation-equations.md), and the
[supported CPU example](https://github.com/uncscode/particula/blob/main/docs/studies/examples/particle-processes/sources-and-dilution/cpu_nucleation.py).

## Direct-Warp low-level step

Direct GPU nucleation ships a bounded direct-Warp nucleation step. Import only its supported
low-level entry point:

```python
from particula.gpu.kernels import nucleation_step_gpu
```

`NucleationConfig`, demand planning/capacity staging records, exhaustion resolution controls,
`NucleationScratchBuffers`, `NucleationFinalizedDemandBuffers`,
`NucleationDiagnosticBuffers`, `NucleationExhaustionBuffers`, and helpers are
concrete-only imports from `particula.gpu.kernels.nucleation`. Nested
`ResamplingBuffers` is concrete-only in `particula.gpu.kernels.exhaustion`.
They are deliberately not package exports. The CPU `Nucleation` execution method
remains the supported high-level CPU process; it is not a GPU fallback.

Callers explicitly convert `ParticleData`, `GasData`, and `EnvironmentData`,
place arrays on one Warp device, and call `wp.synchronize()` before host
inspection. Fixed schemas use `B` boxes, `N` particle slots, and `S` species:
particle masses are `(B, N, S)`, particle concentration/charge are `(B, N)`,
gas concentration is `(B, Sg)`, partitioning is `(B, Sg)`, and temperature
is `(B,)`. Native particle width `Sp` may differ from full gas width `Sg`.
Direct and prepared calls require explicitly tagged resolved inputs and reject
untagged, discrete, and continuous-PDF metadata before particle-array access.
Each call requires a `NucleationSpeciesBinding` prepared with
`prepare_nucleation_species_map` from
`particula.gpu.nucleation_species_mapping`, using preserved full gas names and
the explicit source map. Preparation binds the exact transferred arrays;
replacement or restart needs fresh preparation. The direct GPU path uses
integral int32 event counts and one unit-count slot per event; it does not
implement the CPU weighted-slot packing scheme.
Sidecars are caller-owned, same-device, contiguous `wp.float64` or `wp.int32`
arrays with documented `(B,)`, `(B, N)`, `(B, S)`, and `(B, N, S)` schemas.
Full-gas demand/transfer sidecars use gas width; resampling scratch uses
particle width. Exhaustion resolution owns nested slot exhaustion resampling/scaling sidecars; see
[fixed-slot exhaustion](../gpu/slot-exhaustion.md) for their fields.
Preflight and phase handoffs may perform bounded aggregate device-status
readbacks for validation; these are not CPU state transfers or a fallback.

After read-only preflight and inventory admission, the direct step stages
counts and free-slot prefixes. It selects enabled resampling when the
releasable slot count covers the entire shortfall. Only the remaining
exhausted boxes can use representative-volume scaling if enabled.
Commit fuses selected-slot activation and gas transfer. Free-index tails
are `-1` and demand is never silently truncated.
A valid configured gate, no-admission, or zero-work result is a successful
no-op, not an error or hidden recovery.

Invalid input rejected before volume scaling primitive entry preserves particle/gas state.
Resampling--volume scaling can write documented sidecars before a later rejection. Once slot exhaustion is
entered, or a policy integration writer launches, rollback is not promised. Success returns the
identical particle and gas containers.

This boundary excludes hidden CPU↔Warp state transfer, CPU fallback,
resize/compaction, GPU `Runnable`, scheduler/backend selection, direct-process integration
orchestration, expanded physics, graph capture, autodiff, and performance
guarantees. Fixed-slot management fixed-slot activation, slot exhaustion primitives, and CPU nucleation are dependencies; direct-process integration is only a downstream explicit-transfer
integration consumer. See the [equations](../../theory/dynamics/nucleation-equations.md),
[direct example](https://github.com/uncscode/particula/blob/main/docs/studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_nucleation.py), and
[GPU support guide](../gpu/support.md).

Focused validation:

```bash
python docs/studies/examples/particle-processes/sources-and-dilution/cpu_nucleation.py
python -Werror docs/studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_nucleation.py
pytest examples_tests/nucleation_example_test.py -q -Werror
pytest examples_tests/gpu_direct_nucleation_example_test.py -q -Werror
pytest particula/dynamics/nucleation/tests/ \
  particula/dynamics/tests/nucleation_runnable_test.py \
  particula/integration_tests/nucleation_process_test.py -q -Werror
npm --prefix website run build
```

## Birth and emission into statistical particles

A statistical parcel can start empty. Activation and kinetic nucleation use
the configured precursor and the full gas-to-particle species map. Each accepted
event adds its injection mass and charge at a single mass point. The source
converts formation density to physical count with the parcel volume and debits
the mapped vapors for the admitted count. Fractional counts are supported.
After native execution, `process.last_statistical_source` reports the number,
dry species mass, water and charge admitted across the committed substeps.

Matching source points can share a row up to `maximum_slot_weight`. Other
products need free slots in the configured particle table. A capacity failure
raises before that substep debits any box. Allow room for new products when
growth or coagulation moves previously injected members away from the source
mass. Each statistical parcel retains its physical volume. The resolved
resampling control does not regroup nearby statistical rows during admission.
Each occupied source row needs at least the smallest positive normal float64
count. If the remaining demand cannot fit a representable row, the whole
admission fails before any gas debit. Use a separate direct regrouping step
when reserving space for future pulses.

For each vapor, the decrease in gas concentration must agree with the
admitted mass per air volume to within 0.01% of the requested debit.
For example, subtracting 10⁻²⁵ kg/m³ from 10⁻⁶ kg/m³ leaves the stored
float64 concentration unchanged. Both native and prepared statistical
runs reject that step. A prepared run reports the failure at synchronization
or observation. A longer source interval can make a small debit measurable
if the process still resolves changes in forcing over that interval.

An external pulse has a supplied mass and leaves the gas inventory untouched.
The example fits the resolved parcel created above, then adds 100.5 physical
members carrying dry material and liquid water. The last mass column is water.

```python
from particula.dynamics.nucleation.statistical_source import emit_statistical_particles
from particula.particles import StatisticalParticleData

fitted = StatisticalParticleData.from_resolved(
    particles, species=("precursor",), capacity=4, buffer_capacity=2,
)
ledger = emit_statistical_particles(
    fitted, number=100.5, member_mass=[2e-20, 5e-21],
    charge=-1, maximum_slot_weight=200,
)
assert ledger.number[0] == 100.5
```

The returned ledger records physical number, dry mass by species [kg], liquid
water [kg], and signed charge in elementary charges for each box. The pulse
has zero duration. A prepared nucleation owner exposes the same operation as
`owner.emit(...)`. [Statistical sources and losses on Warp](../gpu/support.md#statistical-sources-and-losses)
