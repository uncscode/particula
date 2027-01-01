# Native aerosol construction and replacement

This guide describes native construction used by the supported migrated
examples. Native CPU processes and runnables consume these held containers;
see [dynamics migration](../migration/v0.3.0/dynamics.md) for configuration and runnable batching.
The [access walkthrough](ownership.md) demonstrates executable replacement and
rejection checks. See also [container foundations](index.md) and the [0.4.0 upgrade guide](../migration/v0.4.0/index.md) for importing measured densities.

## Assemble three containers

```python
import particula as par

particles = par.particles.create_resolved_particle_data(
    masses=[[0.5e-18, 1.5e-18], [2e-18, 3e-18]],
    density=[1000.0, 1200.0],
    population=[8.0, 0.5],  # represented counts, including fractional weights
    volume=0.25,  # physical m^3
)
gas = (
    par.gas.GasDataBuilder()
    .set_names(["water", "inert", "organic"])
    .set_molar_mass([0.018, 0.028, 0.1])
    .set_partitioning([True, False, True])
    .set_concentration([1e-8, 7e-8, 3e-8])  # kg/m^3, in full gas order
    .build()
)
environment = par.gas.EnvironmentData(
    temperature=[298.15], pressure=[101325.0],
    saturation_ratio=[[0.7, 7.0, 1.3]],
)
aerosol = par.Aerosol(
    particles=particles, gas=gas, environment=environment,
)
assert aerosol.particles is particles

# Equivalent fluent construction; repeated builds share supplied containers.
builder = (par.AerosolBuilder().set_particles(particles)
           .set_gas(gas).set_environment(environment))
second = builder.build()
assert second.gas is gas
```

The constructor is keyword-only. All three builder inputs are required; no
containers or physics configuration are synthesized. Builder setters retain
references, and `build()` validates through the constructor. Optional `*_units`
builder-protocol arguments are ignored with a log warning because these are
already constructed containers, not quantities to convert.

Admission first checks container types, array structure, compatible box counts,
unique/nonblank gas names, and full gas/environment width; it then calls
`ParticleData.validate_representation()` for the explicit kind, float64 schema,
finite/nonnegative particle values, material density, volume and PDF grid.
All-false gas masks and unequal particle/gas species counts are valid. No gas
lane is dropped. Chemical mapping and gas/environment ordering provenance stay
process-owned: unnamed same-width permutations cannot be detected here.

### Check the mass of a mixture

Each row of `masses` above describes one physical particle. In the first
row the two materials occupy 0.5 × 10⁻²¹ and 1.25 × 10⁻²¹ m³, respectively,
after division by their densities. Their combined volume gives a radius
of 74.76 nm in `particles.radii[0, 0]`. If your starting measurements are
a radius and volume fractions, [reverse this calculation](../../studies/validation/material-properties/mass-precision.md#construction-rule)
to obtain the two mass columns.

To check the first species across the box, multiply each row’s first
mass by its represented count. The two slots contribute
8 × 0.5 × 10⁻¹⁸ kg and 0.5 × 2 × 10⁻¹⁸ kg. Their sum is
5 × 10⁻¹⁸ kg in `particles.species_mass_inventory[0, 0]`. Dividing by
the 0.25 m³ air sample gives 2 × 10⁻¹⁷ kg/m³ in
`particles.species_mass_density[0, 0]`. Applying those counts to the
input masses would also change the particle radii.

See [how density changes which size carries most of the mass](../../theory/properties/modes-moments.md#theory-3.2.3)
when the particle sizes and counts stay fixed.

## Replace state without partial publication

```python
# Compatible individual replacements retain candidate identity.
aerosol.particles = particles.copy()
aerosol.gas = gas.copy()
aerosol.environment = environment.copy()

# All three arguments are required, including for a coordinated layout change.
aerosol.replace_data(
    particles=particles, gas=gas, environment=environment,
)
```

Each operation validates the complete proposed triple before publishing any
references, including same-object assignments. Invalid candidates leave both
old and candidate state unchanged. Coordinated replacement can change box or
gas/environment widths when individual replacements would be incompatible.
It returns `None`; it selects caller-supplied state and does not rescale it to
conserve an old inventory. Validation atomicity is not a threading guarantee.

Reads return the actual held objects. Raw arrays remain writable, so direct
mutations are immediately visible and require subsequent validation before
interpretation. Callers request detached data explicitly through container
`copy()` methods. Derived particle population properties compute fresh values.
Replacing CPU state does **not** refresh/rebind prepared or resident GPU state;
its owners retain their original bindings and must explicitly recreate or
reprepare them through their existing APIs.

## Initialize particles without facades

All four functions are exported from `particula.particles` and return owned,
writable float64 arrays. They use the existing `ParticleDataBuilder` for final
admission. Pass a measured density or explicit extensive population according
to the factory signature.

| Function | Inputs and storage |
|---|---|
| `create_particle_data_from_radii` | Single material, positive radii and scalar/per-node density weights; explicit `discrete` or `continuous_pdf`; mass = 4πρr³/3 |
| `create_lognormal_binned_particle_data` | Existing lognormal PDF/PMF generators; explicit kind; scalar/per-node charge |
| `create_resolved_particle_data` | Scalar or `(N,)` single-species mass, `(N,S)` or `(B,N,S)` mass; explicit density, optional counts, charge and physical volume |
| `create_lognormal_resolved_particle_data` | Existing sampled mixture, single material, one count per sampled slot |

In a sampled lognormal mixture, each mode's number concentration sets its
share of the requested sample slots. The sampler assigns whole slots first
and distributes the rest to the modes with the largest fractional remainders.
Each sampled slot represents one particle, so the final number density is
the sample count divided by the represented volume.

The resolved factory samples the full size range. When you call
`par.particles.get_lognormal_sample_distribution` directly, you can restrict
sizes to `lower_bound < size <= upper_bound` in the same units as the modal
scales. Each mode draws its allotted samples from its own distribution within
that interval. For example, with relative counts 9 and 1 and 1,000 samples,
the first mode supplies 900 sizes even if most of its particles would fall
below the lower limit.

Direct mass/species construction also remains available through
`ParticleDataBuilder`; there is no need for a facade or strategy selection.

### Distribution and volume rules

| Kind | Writable population | Represented air volume V | Number density |
|---|---|---|---|
| `discrete` | Number per bin | Positive finite m³ | Sum bin counts and divide by V |
| `continuous_pdf` | dN/dr, m⁻¹ | Positive finite m³ | Integrate dN/dr over the radius nodes and divide by V |
| `particle_resolved` | Represented number per slot | Positive finite m³ | Sum multiplicities and divide by V |

PDF nodes are positive, finite, strictly increasing metres with at least two
nodes. Integration uses the supplied interval without extrapolation. Zero PDFs
retain their grid. Empty discrete/resolved populations are supported; sampled
presets require a positive integer sample count.
At initialization only, non-SI reference-volume conversion roundoff within four
float64 ulps of one is canonicalized to exactly one; direct SI admission stays
exact. Canonical SI units work without Pint. Other unit spellings and
conversions use the existing optional Pint conversion utility.

For resolved inputs, `concentration_units="count"` is the default and does not
rescale supplied weights. Explicit `"1/m^3"` or `"1/cm^3"` inputs multiply the
converted density by each box's volume once. Omitting concentration creates unit
counts and requires count units. For eight represented particles, densities at
V=0.25, 1 and 4 m³ are 32, 8 and 2 m⁻³; their extensive particle mass is unchanged.
Fractional weights are valid storage but do not imply support by every process.

### Initialize from a spectrum reported per decade

A size spectrometer may report a density per decade of diameter for each
channel. Recover the number per channel from its original diameter edges
before constructing discrete bins. For spherical particles whose reported
diameter is volume equivalent, half the representative diameter gives the
radius used for per-particle mass. Here the representative diameter is the
geometric midpoint of each channel.

```python
import numpy as np
from particula.particles import create_particle_data_from_radii

edges_m = np.array([20, 40, 160]) * 1e-9
per_decade = np.array([1000., 500.])  # particles per m³ of air per decade
bin_density = per_decade * np.diff(np.log10(edges_m))
spectrum = create_particle_data_from_radii(
    radii=np.sqrt(edges_m[:-1] * edges_m[1:]) / 2,
    distribution_type="discrete", concentration=bin_density,
    concentration_units="1/m^3", volume=0.25,
)
np.testing.assert_allclose(spectrum.slot_concentration_density, [bin_density])
np.testing.assert_allclose(spectrum.number_density, [602.0599913])
```

Here the reported heights are channel averages. The midpoint sets the
representative particle size. The [channel width](../../theory/properties/size-distributions.md#theory-3.1.3-eq1)
converts each average to a concentration.

Both channels contribute about 301 m⁻³. The second has half the height but
twice the logarithmic width. If your export already gives integrated number
per channel, supply that density directly. Retain the original channel edges
with your inputs so you can reconstruct the published per-decade spectrum.

### Defaults, shapes and sampling

Binned defaults are `logspace(-9, -4, 250)` metre nodes, modal scale radii
`[100e-9, 1e-6]` metres, GSD `[1.2, 1.4]`, modal densities `[1e10, 1e9]` m⁻³,
material density 1000 kg/m³, and zero charge. Supplied nodes/modes use
`radius_units`; omitted defaults remain SI. GSD must exceed one, because the
existing finite-width lognormal generator does not represent a delta function.
Each mode keeps its requested number concentration on the supplied grid,
even if the grid covers only a tail. The PDF uses the trapezoid integral
over radius. The PMF weights each mode by bin width and normalizes its bin
counts before adding the modes. If a mode's sampled density has zero or
nonfinite trapezoid area, both generators and the binned factory raise
`ValueError` with the zero-based mode index. Extend the grid to cover the
mode or add nodes near its scale radius.

The factory multiplies each concentration by the air volume before
distributing counts over the nodes. It rejects modal number densities or
represented counts outside the normal float64 range. Both generators check
that the integrated or summed count matches the request for each mode and
for the mixture, with a relative tolerance of `1e-12`. Before combining
the modes, the factory converts each profile back to number density and
checks its concentration. It then checks the total number density of the
stored mixture using the same tolerance.

Lognormal discrete PMFs require at least three positive, strictly
increasing nodes because the generator extrapolates the last bin
width from two intervals. Lognormal PDFs require two nodes. Direct radius
initialization still accepts two discrete bins with caller-supplied weights.
Binned kind is always explicit; legacy `pdf`/`pmf` aliases are not used.

Sampled defaults preserve 20,000 samples, volume 1 m³, and the same modal and
material defaults. Modal densities control relative sampling weights only.
Samples retain unit counts, so physical number density is sample count / volume,
not the sum of the modal input densities. The existing NumPy/SciPy global random
state is used; no new seed API or cross-backend replay guarantee is provided.
Deterministic input validation happens before sampling. Modal densities must
have a finite total: individually finite inputs such as `[1e308, 1e308]` reject
with `ValueError` before the sampler runs or global random state changes.

Resolved density is per species; charge is per particle. Scalar and singleton
forms broadcast. Redundant density population rows or charge species lanes may
reduce only when every discarded value is identical to the retained value.
Differing rows/lanes reject. Canonical `(B,N)` charge shape takes precedence;
no values are discarded in that form. Radius helpers require a single material;
use explicit species masses for mixtures. Inputs are never modified.

## Explicit execution boundaries

Native discrete and resolved particle uploads preserve their tag, volume and
extensive population. Radius-PDF upload is unsupported; never strip metadata to
bypass validation. Gas names remain externally owned, and native condensation
and nucleation require explicit exact-carrier species bindings. Direct and
resident examples show their concrete preparation APIs and synchronization.

A CPU aggregate replacement cannot rebind existing device arrays or a prepared
resident request. Explicit restart uses a fresh same-device binding and schema-v6
canonical checkpoint bytes; CPU inspection is not continuation authority.
There is no implicit transfer, fallback, migration or recovery. CPU dynamics runnables iterate batched storage; direct strategies retain
their single-box contracts and existing numerical restrictions.

Legacy facades and conversion bridges have been removed from this development
tree. CPU-Warp population transfers and resident construction require explicit
supported distribution metadata; untagged checkpoint records reject before
restart setup. V0.3.0 final validation and review remain separate from release
publication.

## Statistical particle storage

The [two-box tutorial](../../studies/tutorials/building-an-aerosol/statistical_particle_exchange.py)
shows how to compress a resolved population, transfer particles between
two fixed-volume boxes, check each species mass and resume from a CPU
checkpoint. Choose statistical particles for population distributions and
bulk chemistry. Keep resolved particles for individual histories or
diameter crossing times.

Fit a tagged resolved population with `StatisticalParticleData.from_resolved`.
Supply the dry material names in particle-column order. If the input includes
liquid water, identify its column explicitly. The fitter preserves water and
signed charge separately. Each box chooses its own hard dry-mass window.

```python
import numpy as np
from particula.particles import StatisticalParticleData, create_resolved_particle_data

# Compress 32 equal-count members into four statistical rows.
dry_mass = np.linspace(0.9e-18, 1.1e-18, 32)  # kg per member
organic_fraction = np.linspace(0.1, 0.4, 32)
resolved = create_resolved_particle_data(
    masses=np.column_stack((
        dry_mass * (1 - organic_fraction),  # sulfate
        dry_mass * organic_fraction,
        dry_mass * 0.2,                     # liquid water
    )),
    density=[1770.0, 1400.0, 1000.0],  # kg/m³, in column order
    volume=1.0,  # m³ of air
)
particles = StatisticalParticleData.from_resolved(
    resolved,
    species=("sulfate", "organic"),
    water_index=2,
    capacity=4,
    attempts=20,
)
curves = particles.get_distributions(
    box=0, diameter=[50e-9, 100e-9, 1e-6], fraction=[0.001, 0.01, 0.5, 1.0]
)
```

`curves["number"]` contains extensive counts below each dry diameter in metres.
`curves["species_by_fraction"][species_index]` gives the cumulative kilograms
of that dry species in members whose fraction is at or below each threshold.
Divide that row by `particles.species_mass_inventory[0, species_index]` to obtain a normalized CDF for
a present species. These integrals use the fitted mass triangles and chemistry
ranks. A seeded `particles.materialize(0, seed=42)` additionally applies the
calibrated redraw corrections and returns a detached resolved box with water
in the last column. Observing a draw leaves the physics stream unchanged.

After condensation, each sampled member represents a share of its flank's
physical count. Use the returned `population` weights when computing totals.
For example, two exact members representing 1,024 particles each still give
two diagnostic slots after detachment and a water increase with `subgroup`
or `row` quadrature. Compression adds the draw budgets of the flanks it
combines. Retaining more chemistry ranks or refining flanks can increase
the sample size, even at the same physical number.

When growth leaves all members alive, projecting to one point per
subgroup preserves each subgroup's physical count, including fractional
counts. This also applies after detaching a parcel without exchange.
Individual flanks can still have fractional counts even when their subgroup
total is integral. [Binomial dilution](../processes/dilution.md#dilution-of-a-statistical-parcel)
requires a whole count in every participating flank.

Compression raises `OverflowError` if one combined budget exceeds the
unsigned 64-bit range. Separate budgets can still fit in storage even when
their sum exceeds the NumPy index range. In that case `materialize` raises
`OverflowError`. The prepared coupled solver stores signed 64-bit labels
and rejects any individual budget above that range. For large samples,
use `get_distributions` to inspect the population without allocating a
slot for every draw.

To document how the rows were made, collect the fit and the checkpoint
read separately. Use the same 32 members from above. Both populations
have identical stored counts, but only the fit ranks the input masses.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from particula import citations
from particula.particles.statistical_archive import (
    load_statistical_particles,
    save_statistical_particles,
)

with citations.collect() as fit:
    fitted = StatisticalParticleData.from_resolved(
        resolved, species=("sulfate", "organic"), water_index=2, capacity=4
    )
with TemporaryDirectory() as directory:
    path = Path(directory) / "particles.npz"
    save_statistical_particles(path, fitted)
    with citations.collect() as read:
        restored = load_statistical_particles(path)

np.testing.assert_array_equal(restored.population, fitted.population)
print(fit.cite())
assert read.cite().snapshots() == ()
```

The fit report identifies the ranking routine and the mixing entropy
used to calibrate rows. It lists the custom fitting algorithm as pending.
If all members fit in the core, exact storage skips calibration. A new
diagnostic draw from compressed rows uses the entropy again, while direct
CPU exchange moves existing weights. Neither operation repeats the fit.
Lognormal initialization and spectrum conversions have separate observations.
For explicit diameter edges, collect the public `particula.particles`
queries. The archived study runner and internal optical grid constructor
use the underlying `properties.number_spectrum` functions directly.
Those direct calls remain unobserved.
Collection is opt-in and the checkpoint stores no citation report.

The core and buffer defaults are 512 and 384 rows per box. A box whose active
slots fit in the core retains exact per-member masses and source weights.
Larger initial fits require equal positive source weights. Multi-charge
distributions (for example `-5..+5` charge ladders) separate distinct charge
states into charge-pure subgroups within each size/composition row via
`max_subgroups_per_row` (defaulting to 4 for neutral and 3-class fits, and
expanding automatically for wider charge ladders) so core-row capacity is not
exhausted. Positive row weights and active endpoint multiplicities must remain
finite and at least `np.finfo(np.float64).tiny`. A hard window that cannot fit
the budget raises an error if no candidate is feasible.

When moving a resolved workflow to statistical particles, keep the represented
air volumes and dry material order fixed. Use the fit as a new initial state.
A resolved checkpoint still resumes the resolved solver. Prepare a fresh
simulation after changing the representation, core capacity or buffer size.

- Set `capacity` to control the initial row budget and `buffer_capacity` for
  additional rows. Neither sets the number of internal integration nodes.
- Each value in `windows` limits the ratio of the largest to the smallest
  dry mass in a group. The default fit compares `1.05**3`, `1.10**3` and
  `1.20**3`. Set `attempts` to change the budget of 20 direct split and
  merge attempts per feasible candidate.
- Keep the particle registry and physical box IDs with the data. Treat the
  fitted packet as internal storage. For a new diagnostic, use the cumulative
  distributions above or the [recording interface](../getting-started/recording-restart.md#record-a-statistical-population).

Before a long run, compare the normalized CDF of each dry species with the
same curve from the resolved input. A fit can conserve the entire mass of a
trace species and still place it in particles with different compositions.
If cloud activation matters, also compare the fraction of particles that
activate at each supersaturation of interest. Repeat these checks after
changing the row budget or mass window.

See the [statistical particle capability matrix](../gpu/support.md#statistical-particle-capability-matrix)
for the live list of qualified and explicitly rejected process/backend
combinations.

Use the ordinary `Aerosol` constructor or `AerosolBuilder.set_particles` to
retain this container. Use `StatisticalParticleDataBuilder` to bind existing
fitted boxes to explicit materials and volumes. The concrete
`particula.particles.statistical_archive` module saves and restores a CPU
population checkpoint, including buffered rows and RNG counters. Analysis
snapshots can be reopened with `checkpoint=False`. Explicit device copies use
`particula.gpu.to_warp_statistical_particles` and
`particula.gpu.from_warp_statistical_particles`. The fit also supports
[birth and emission](../processes/nucleation.md#birth-and-emission-into-statistical-particles),
[wall deposition](../processes/wall-loss.md#wall-deposition-of-statistical-particles),
[dilution](../processes/dilution.md#dilution-of-a-statistical-parcel),
[weighted coagulation](../processes/coagulation.md#coagulation-with-statistical-particles),
[fixed-step condensation and evaporation](../processes/condensation.md#fixed-steps-with-statistical-particles),
[adaptive box condensation](../processes/numerical-integration.md#statistical-particles-in-an-adaptive-box)
and [wet rising parcels](../processes/parcels.md#start-a-rising-parcel-from-statistical-particles).

### Regroup a fitted parcel or exchange particles between parcels

Use `StatisticalParticleTransport.from_populations(particles)` to regroup one
parcel directly. Supply a second independent fit to exchange material. Give
each material a common integer `registry` ID at fit time if the parcels have
different species or store them in different orders. The session orders its
dry species by ID. Shared IDs must agree on name and density.

For two boxes of [one closed network](../gpu/support.md#closed-statistical-exchange),
pass the **same population object** twice and select distinct box indices
with `boxes=(0, 1)`. You can also select disjoint pairs from the same
unchanged population. Each session reserves IDs for all unlabelled subgroups
in physical box ID order, including boxes outside that pair. Detach the
parcels and put the network back together with the matching physical box IDs,
air volumes and material order before advancing it.

Two separate input populations, including independent copies, have distinct
parents even when their local subgroup numbers match. If no parent spans
both outputs, detachment leaves the subgroups unlabelled. You can combine
such outputs from several sessions into a new network with distinct physical
box IDs. If a parent spans both outputs, the assigned IDs are local to that
pair. Keep those outputs together. Combining labelled pairs from unrelated
sessions can make independent parents appear identical. To transport
several pairs for one network, assemble the network before splitting them.

When two fractions of one parent arrive in the same parcel, detachment
keeps their flanks in one subgroup in the first row holding that parent.
Rows left empty by this step disappear from the detached box. This lets
coagulation count distinct partners correctly. For example, two halves of
one member together still have no partner within that subgroup.

This example uses the fit above as the donor and starts the receiver empty.

```python
from particula.particles import StatisticalParticleTransport

empty_resolved = create_resolved_particle_data(
    masses=[[0.0, 0.0, 0.0]], density=[1770.0, 1400.0, 1000.0],
    population=[0.0], volume=2.0,
)
empty_fit = StatisticalParticleData.from_resolved(
    empty_resolved, species=("sulfate", "organic"), water_index=2, capacity=4,
)
pair = StatisticalParticleTransport.from_populations(particles, empty_fit)
pair.exchange(donor=0, fraction=0.125)
check = pair.regroup(parcel=1)
inventory = pair.get_inventory(1)
rows = pair.get_row_inventories(1)
assert np.isclose(inventory["number"], 4.0)
assert np.isclose(inventory["number_density"], 2.0)  # particles per m³
```

A transfer moves the specified fraction of **each donor subgroup's physical
multiplicity**. Each parcel keeps its air volume. Subgroups retain the fitted
mass triangle and the source calibration for conditional chemistry. A
subsequent transfer of an existing subgroup updates its multiplicity. The
session therefore stores at most the original set of compact subgroup shapes
across the pair. A parcel can hold contributions from both fits. Direct
regrouping changes which subgroups share a row, so their integrated
distributions survive repeated regrouping to floating-point precision. Error
introduced by the initial fit is still present.

For repeated transfers, keep calling `pair.exchange(...)` on the same
session or resume its transport checkpoint. Rebuilding a session from
detached boxes after every transfer can accumulate duplicate flanks even
when the number of parents stays fixed. Coagulation then has more pairs
to evaluate and can raise `OverflowError` when it exceeds its pair budget.

Use `pair.to_statistical_particles(1)` to detach the receiver for further
calculations. The independent population keeps the session's dry species
order and all distinct fitted compositions within each subgroup. Match
material inputs such as CCN hygroscopicities to that order. To check the
transfer, compare `species_by_fraction` from `get_distributions` on parcel 1
of the session and box 0 of the detached population using the same cutoffs.
Total species masses alone cannot reveal how salt is distributed across
particles. If many particles have exactly the cutoff composition, also
compare just below and above it. Rounding when converting fitted fractions
to endpoint masses can move a large jump across an inclusive cutoff.

Transport requires each positive endpoint count to remain at least the
smallest normal float64 value, about 2.23 × 10⁻³⁰⁸. A compact fit can meet
this limit for a subgroup but fall below it when split among ranks and
flanks. In that case `from_populations` raises `ValueError`.

Refining a flank also requires every live endpoint to meet this limit
both in storage and after applying the row weight. For example, a uniform
flank with three times the minimum count cannot supply four equal
endpoints. Coagulation can now raise `ValueError` when computing the rate
or starting a step, before it changes the population. Try a smaller
`statistical_flank_intervals` value if a coarser resolution is suitable.

Even when the subgroup total is sufficient, an individual subdivision
can fall one float64 spacing below its required stored count. Refinement
rejects that subdivision. Taking count from another flank could change
the represented composition.

At this limit, two endpoint counts can each round to the smallest normal
value while their weighted subgroup total rounds just below twice that
value. Detachment can retain a non-unit row weight to preserve both the
endpoints and the total. Use `population` to read the physical row counts.

Each detached row needs one weight for all its subgroups. At the float64
limit, separately weighted subgroups can have incompatible rounded totals
even after a successful exchange. The sum of stored counts must also be
finite before applying the row weight, because population readers sum
subgroups first. If the bounded search finds no common weight that keeps
this sum finite, preserves the totals and keeps active endpoints normal,
`to_statistical_particles` raises `ValueError`. The transport session
remains available with its original weights.

Even when each subgroup fits separately, the receiver's total count and
number density (count divided by its air volume in m³) must remain finite.
If either overflows or an endpoint in either parcel falls below the limit,
NumPy and Warp both raise `OverflowError` from `exchange` and leave both
parcels unchanged.

Detaching a parcel scales individual endpoints before summing by row.
This can round differently from scaling whole subgroups. Near the float64
maximum, `exchange` reserves a relative margin of `(n - 1) * eps` for the
receiver's count and density when `n > 2`. Here `eps` is float64 machine
epsilon. Count one term per active subgroup in `n`, plus each positive
endpoint in a split subgroup. For a fitted subgroup, allow up to four
endpoints per chemistry rank.

Even for two unsplit subgroups, a fused multiply-add can round differently
from separately scaling and summing the counts. If a count and its weight
both differ from one, the two-term check reserves one float64 step below
the maximum, or two steps for air volumes below 1 m³. Two unit counts
can still sum to the exact maximum after weighting. These margins can
reject a finite sum close to overflow. A zero fraction or an empty donor
leaves both parcels unchanged without checking the receiver's range.

When new subgroups arrive, the receiver packs them by charge, wet size class,
dominant dry material and dry representative diameter. Two wet size boundaries
are 2 and 100 µm for water-bearing subgroups. Each mapped row admits at most
eight compact subgroups by default. Its largest representative dry diameter
can be at most 1.10 times its smallest. This bound applies to the
mass-weighted subgroup representatives. Individual draws from their triangles
can extend beyond it. Configure these limits with `subgroups_per_row` and
`diameter_ratio`. Overflow rows consume the receiver's existing buffer budget.
If the incoming mixture exceeds capacity, `exchange` raises `OverflowError`
and both parcels retain their pre-transfer state.

The adaptive controller starts at the initial cloud allocation. It counts the
fraction of represented particles in water-bearing subgroups with mean wet
diameter at least 2 µm. Divide that fraction by 0.08, cap at one, and apply
the smoothstep function `x*x*(3-2*x)` to obtain the target. A check triggers
when `40 * abs(target - applied)` reaches the threshold (default 40 points).
Each update covers a quarter of the remaining distance until the gap falls
below the threshold. Passing `threshold=0` disables adaptive moves. The
controller requests up to `ceil(core_rows * 0.40 * abs(change_in_applied))`
moves. It can report fewer completed moves when the current rows have no
compatible merge or beneficial split. Incoming material still undergoes a
capacity check on every admission.

For GPU execution, construct `WarpStatisticalParticleTransport(pair,
device="cuda:0")` from `particula.gpu.statistical_transport`. The same
`exchange` and `regroup` methods run the numerical transfers and row planning
on the selected device. A session advances sequentially. Independent sessions
can advance on separate schedules. Call `to_cpu()` for row inventories,
distribution diagnostics or restart. The concrete
`particula.particles.statistical_transport_archive` module provides
`save_statistical_transport` and `load_statistical_transport` for both the
original source calibrations and the current multiplicities, boundaries and
controller state. Use the restored transport session to continue exchange.
A pair selected from the same population requires a version 2 transport
checkpoint to retain shared origins. Version 1 checkpoints treat the source
boxes as independent. To recover a shared network from an older run, start
from the original population and replay its transfers.
