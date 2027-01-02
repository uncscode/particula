# Coagulation Strategy System

A collision turns two particles into one and carries their material into the
product. To check a coagulation-only run, follow both total particle number
and material mass. The [discrete Brownian example](../../studies/tutorials/coagulation-populations/coagulation_1_pmf_pattern.py)
weights each bin by its single-particle mass and reports the relative mass
drift. Use that check when varying the bin range or timestep.
For a transported population with unequal counts, [grow and collect
super-droplets on the CPU](#grow-and-collect-super-droplets-on-the-cpu).

## Complete direct-process context

For a resolved Warp population, [choose the collision mechanisms and work limits](../gpu/direct/coagulation-configuration.md)
before advancing the particles. The [explicit-transfer sequence](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py)
keeps collision buffers and random-number state on the device between calls.
See [prepared GPU simulations](../gpu/prepared.md) to run a supported configuration
through the simulation interface.

## Overview

The coagulation strategy system lets you model particle collisions using the same object-oriented patterns as condensation and wall loss. Instead of calling standalone kernel functions, you work with strategy objects that operate on native `ParticleData`, support multiple distribution types, and expose a consistent `kernel` / `rate` / `step` interface. Strategies cover Brownian motion, electrostatic enhancement, turbulence (shear and DNS), gravitational sedimentation, and user-defined combinations.

This feature is built around user-facing APIs exposed via `particula.dynamics`:

- `CoagulationStrategyABC` – abstract base class defining kernel, gain/loss/net rate, and `step` for discrete, continuous, or particle-resolved distributions.
- `BrownianCoagulationStrategy`, `ChargedCoagulationStrategy`, `TurbulentShearCoagulationStrategy`, `TurbulentDNSCoagulationStrategy`, `SedimentationCoagulationStrategy` – concrete physical models.
- `CombineCoagulationStrategy` – sums multiple kernels of the same distribution type for combined physics.
- Builders for each strategy plus mixins for distribution type, turbulent dissipation, fluid density, and charged-kernel validation.
- `CoagulationFactory` – factory for selecting a coagulation strategy by name with builder defaults.
- `Coagulation` runnable – delegates to a coagulation strategy, splits `time_step` across `sub_steps`, and composes with other runnables using the `|` operator.

For ordinary populations, the `Coagulation` runnable requires a native `Aerosol` holding `ParticleData`,
`GasData` and `EnvironmentData`. Each equal substep reads the current held
population and environment. Strategies must return the same particle container;
the runnable rejects replacement results. Gas state remains held independently.
The runnable's `rate` forwards the strategy's native rate without changing its
population measure. Non-native aggregates reject before strategy dispatch.

See the [Brownian kernel and distinct-pair derivation](../../theory/dynamics/brownian-coagulation.md)
for the Fuchs matching distance and the same-bin pair count. The
[validation study](../../studies/validation/coagulation/brownian-kernel/index.md)
compares the alternative kernel conventions and replays the CPU sampler.
[Section 5.2](../../theory/dynamics/coagulation-statistics.md) shows how a kernel sets
the halving time and what the surviving particles contain.

## Algorithm modes and execution backends

Coagulation separates **execution backend** from **numerical implementation
mode**:

- **Native NumPy CPU**: runs directly through `Coagulation.execute(...)`,
  `Coagulation.rate(...)`, strategy methods, standalone `get_*` kernel
  functions, and `CPUSimulation` without launching Warp.
- **Warp CPU (`device="cpu"`)**: runs the Warp kernels compiled for the CPU
  host via `Coagulation.prepare(..., device="cpu")` or direct
  `particula.gpu.kernels` calls.
- **CUDA (`device="cuda:0"`, etc.)**: runs the same Warp kernels on an NVIDIA
  GPU.

On both native NumPy CPU and Warp GPU execution, `Coagulation` accepts
`algorithm_mode`:

```python
import particula as par

charged_strategy = par.dynamics.ChargedCoagulationStrategy(
    distribution_type="discrete",
    kernel_strategy=par.dynamics.HardSphereKernelStrategy(),
)
coagulation_opt = par.dynamics.Coagulation(
    coagulation_strategy=charged_strategy,
    algorithm_mode="optimized",  # default; or "reference"
)
```

- **`"optimized"` (default)**: algebraically equivalent fast implementation of
  the same physical model and sampling law. On native NumPy CPU this reuses
  per-particle transport properties, evaluates exact zero-charge-product limits
  for all five charged models (hard sphere, Dyachkov 2007, Gatti 2008,
  Gopalakrishnan 2012, and Chahl 2019), computes symmetric upper-triangular
  tiles in L2-cache-friendly blocks to reduce memory allocations, contracts
  discrete and continuous loss rates without outer-product temporaries,
  vectorizes direct particle-resolved pair lookups, pre-indexes particle bins,
  and incrementally updates strictly pairwise statistical kernel rows. Inputs
  outside the qualified finite normal range automatically fall back to the
  reference formulation.
- **`"reference"`**: preserves the original textbook implementation intact for
  scientific readability, equation-by-equation auditing, and interleaved A/B
  benchmarking (`scripts/assess_cpu_coagulation.py`).

Standalone NumPy CPU functions (`get_*_via_system_state`,
`get_brownian_kernel`, `get_coagulation_loss_rate_*`, and
`get_particle_resolved_coagulation_step`) and built-in Brownian, charged, and
combined strategy `kernel` methods also accept the keyword-only
`algorithm_mode` selector. `CPUSimulation` checkpoints record `algorithm_mode`
so saved states cannot silently resume under a different numerical path.

### Qualified CPU optimization domain and mode differences

For built-in charged coagulation kernels on native NumPy CPU,
`algorithm_mode="optimized"` runs the fast transport-reusing tiled path inside
the following physical domain and automatically delegates to `"reference"`
outside it:

| Quantity | Qualified `"optimized"` range | Units |
| --- | --- | --- |
| Particle radius $r$ | $10^{-11} \le r \le 1.0$ | m |
| Particle mass $m$ | $10^{-27} \le m \le 10^{6}$ | kg |
| Charge magnitude $|q|$ | $|q| \le 10^{9}$ | elementary charges |
| Gas temperature $T$ | $50 \le T \le 10^{5}$ | K |
| Gas pressure $P$ | $10^{-2} \le P \le 10^{9}$ | Pa |
| Active diffusive Knudsen number $\mathrm{Kn}_D$ | $\mathrm{Kn}_D \le 10^{12}$ | dimensionless |

Even within those bounds, `"optimized"` also falls back to `"reference"`
automatically in locally ill-conditioned or discontinuous regimes so collision
rates stay faithful to the reference equations:

- Tiny nonzero Coulomb potentials ($0 < |\phi| < 10^{-4}$), which can
  arise when fractional charges nearly cancel. Both modes evaluate the
  continuum factor as `phi / -expm1(-phi)` in this range. It approaches
  one from above for attraction and from below for repulsion.
- Discontinuous regime cutoffs in Gopalakrishnan (2012) ($\phi \approx 0.5$ or
  $\min(\mathrm{Kn}_D, 1.5\,\mathrm{Kn}_D/\phi) \approx 2.5$).
- Near-singular generalized extreme value exponents in Chahl (2019)
  ($|c_3(\phi)| < \sqrt{\varepsilon_{\mathrm{fp64}}}$ near
  $\phi \approx 16.90065$).
- Cancellation-dominated Gatti (2008) regimes (very large $\mathrm{Kn}_D$ where
  $1 - (1 + x)e^{-x}$ approaches floating-point roundoff, or neutral pairs at
  extremely small $\mathrm{Kn}_D$ where the reference $10^{-16}$ clamp changes
  the decay).

Where `"optimized"` and `"reference"` can still differ legitimately:

- **Floating-point rounding:** Reordered transport and tiled arithmetic agrees
  identically for Brownian kernels ($0$ difference) and within $\sim 10^{-14}$
  relative error for most charged matrices, rising to $\sim 10^{-11}$–$10^{-10}$
  close to Chahl (2019)'s steep exponent transition.
- **Shared-seed stochastic draws:** In `particle_resolved` and `statistical`
  coagulation, a 1-ULP difference in a pair rate can occasionally fall on
  opposite sides of a uniform RNG acceptance threshold under the same seed,
  even though both modes sample the same collision law and agree statistically
  across seeds. Select `algorithm_mode="reference"` when bit-for-bit replay of
  the unoptimized textbook formulas is required.
- **Strong repulsion warnings:** For strongly repulsive pairs ($\phi < -184$),
  `"optimized"` skips unused branches that return $0$ without emitting the
  divide-by-zero or $\log(0)$ NumPy warnings triggered by masked branches in
  the reference Gatti and Chahl expressions.

## Coagulation with statistical particles

A fitted statistical population carries physical multiplicities and distributions
within its rows. Configure the material collision law with
`distribution_type="particle_resolved"` and pass the statistical aerosol to
the `Coagulation` runnable. The fitter and process use the same dry-species
order, a separate liquid-water inventory, and signed charge per member.

```python
from particula import Aerosol
from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.gas import EnvironmentData, GasData
from particula.particles import StatisticalParticleData, create_resolved_particle_data

resolved = create_resolved_particle_data(
    masses=[[1e-18, 3e-19], [2e-18, 1e-19]],
    population=[20., 8.], density=[1770., 1400.], volume=1e-13,
)
particles = StatisticalParticleData.from_resolved(
    resolved, species=("sulfate", "organic"), capacity=2, buffer_capacity=4,
)
aerosol = Aerosol(
    particles=particles,
    gas=GasData(name=["air"], molar_mass=[0.029],
                concentration=[[0.0]], partitioning=[False]),
    environment=EnvironmentData(temperature=[298.], pressure=[101325.],
                                saturation_ratio=[[0.0]]),
)
coagulation = Coagulation(
    BrownianCoagulationStrategy("particle_resolved"),
    statistical_sampler="full_pairs",
    statistical_flank_intervals=1,
    statistical_max_events=4096,
    statistical_max_pair_evaluations=1_048_576,
)
initial_number_rate = coagulation.rate(aerosol)  # per box, m⁻³ s⁻¹
coagulation.execute(aerosol, time_step=0.1)     # seconds
```

Each oriented flank supplies a quadrature member with its integrated mean wet
component masses. Extra flank intervals refine these masses and increase the
number of possible pairs. The default `full_pairs` sampler evaluates each unordered pair's kernel, in m³/s,
at the two wet sizes, compositions and charges. For different subgroups of
counts $n_i$ and $n_j$, the physical collision rate is $K_{ij} n_i n_j / V$.
Within a subgroup of total count $N$, the sampler applies the distinct-member
factor $\max(1-1/N,0)$ across all its flanks and halves the diagonal. A
one-member subgroup therefore contributes zero internal collisions at every
flank resolution. A box containing at most one represented member has zero
collision propensity.

For the built-in Brownian law, select `statistical_sampler="size_first"` to
advance a parcel with many size and composition states. The sampler groups
occupied states in up to 32 intervals of log wet radius and proposes collisions
using upper bounds on the Brownian kernel for each pair of intervals. It draws two parent states within the proposed sizes and
accepts with their actual collision rates. A rejected proposal advances the
waiting time. The two accepted states supply their full species masses, water
and signed charge to the daughter. Keeping this conditional link preserves
size–composition correlations. Brownian rates depend on wet mass and radius;
stored charge is carried through the collision. For a charge-dependent
collision law, use `full_pairs`.

At the default batch size of one, both samplers target the same event
distribution for a given flank resolution.
Their random streams consume different numbers of draws, so trajectories for
the same seed can differ. A newly formed daughter is immediately eligible in
either sampler.

By default, a sampled event transfers one physical member from each parent
when available.
Fractional parents transfer the smaller available count, capped at one; a
diagonal pair can transfer at most half the cohort. Dividing the physical
collision rate by this transfer sets the event frequency. Parent-count debits
must represent the transfer to within a relative tolerance of 10⁻¹⁰; an
unrepresentable debit rejects the substep before publication. This choice preserves
the expected number loss with fractional counts. The signed bulk number
rate returned by `rate` includes the transfer amount. Exponential waiting
times and pair selection use separate random draws.

Within a CPU substep, both samplers track fractional debits using the exact
values of the starting binary64 cohort counts. A depleted cohort leaves the
race immediately. A positive remainder stays eligible even when it is very
small, because dividing by the transfer can give it a finite event frequency.
The rates and stored counts still use binary64. Each new substep starts from
the stored counts.

Each daughter carries the sum of the parents' dry species, water and signed
charge. It can collide again in the same step. Surviving flanks retain their
shape with reduced multiplicity. Daughters enter the buffer; when the row
budget is full, the reconstruction retains each additional daughter's
composition and charge as a distinct subgroup. It chooses the core row
closest in log wet mass. For a surviving row, the comparison uses the
count-weighted mean wet mass per member (kg). A row with very few members
can still be the closest match even when its total wet mass rounds to zero
in binary64.

Row capacity bounds the number of rows. Distinct daughter cohorts can still
increase both storage and pair work. Inspect the number decrease alongside
each species inventory, water and charge when choosing a timestep and work
limits.

If each cohort starts with a whole number of members and each transfer is
integral, CPU coagulation preserves whole counts even when daughters share
a row. You can then use binomial dilution or wall loss within the
[per-flank sampling limits](wall-loss.md#wall-deposition-of-statistical-particles).
An integer row total alone is insufficient because individual flanks can
have fractional counts.

After a CPU collision, each surviving member's charge and the daughter's
charge must fit in a signed 64-bit integer measured in elementary charges.
If either falls outside that range, the process raises `OverflowError`
and leaves the current substep uncommitted.

### Grouping collisions at high multiplicity

For cohorts with large multiplicities, set `statistical_max_batch_size=8` on the
`Coagulation` constructor above to try up to eight binary collisions per
accepted event. This approximation requires `StatisticalParticleData` with
`full_pairs` on NumPy CPU or [Warp CPU and CUDA](../gpu/support.md#statistical-coagulation).
Both kernel evaluation modes support it. The `size_first` sampler and
ordinary particle populations reject a cap above one. The cap must be an
integer from 1 through $2^{53}$.

For two cohorts the available count is the smaller multiplicity. For a
self-pair it is half the multiplicity. The sampler takes the largest whole
batch $b$ within that availability and the cap, or the available fraction
when less than one pair remains. For example, counts of 13 and 8.25 with
a cap of 8 can produce eight identical daughters in one jump, leaving 5
and 0.25 parents. Each daughter contains one member of each kind. All
survivors and daughters compete again immediately. A lone collector still
takes one partner at a time.

For a physical pair rate $R$ in collisions per second, the jump rate is
$R/b$. The mean instantaneous number loss stays at $R$, so `rate()` is
unchanged. The contribution to number variance per second is $bR$.
Larger jumps can also shift later means as the population evolves.
Compare ensembles at decreasing caps down to 1 before relying on a size
tail or a rare collision. Shorter timesteps alone do not remove this error.

Each batch spends one event from `statistical_max_events` and uses one
waiting ticket and one pair ticket. A wait past the end still uses a ticket.
Keep the cap and substeps fixed when replaying a particle archive. Pair
limits, daughter storage, charge checks and substep rollback still apply.

### Pair and event budgets

For `size_first`, `statistical_max_pair_evaluations` caps candidate trials per
box and substep, including rejections. An exhausted budget rejects the substep.
The public `rate()` diagnostic evaluates the exact weighted physical number
loss with either sampler and still requires the entire upper triangle to fit
the pair limit. It can therefore exceed the limit on a parcel that
`size_first` can advance.

For `full_pairs`, the pair limit applies to one evaluation of the live upper
triangle. The accepted-event limit applies per box and substep in both modes. Shorter intervals reduce expected
events; the instantaneous pair count depends on the population and flank
resolution. With $C$ live cohorts the bound is $C(C+1)/2$. The default admits
at most 1,447 cohorts, which can be fewer than the flanks in a 512-row fit.
Detaching a parcel retains distinct fitted chemistry ranks, each with its
own flanks. Check the pair budget again after detachment. Even when the row
count stays fixed, a compact fit that passed the check can yield a detached
population that raises `OverflowError` before the first collision.
Increasing the limit raises the cost of each event. The native CPU reference
builds a dense live-cohort kernel, while Warp evaluates the pairs on demand.
By default, each event consumes at most one physical collision. A dense box
can exhaust the event budget even with few stored rows. CPU strategies include Brownian, charged, settling, turbulent
shear, turbulent DNS, van der Waals and supported combinations. See the
[device execution and restart contract](../gpu/support.md#statistical-coagulation)
for Warp mechanisms and adaptive work limits.

## Grow and collect super-droplets on the CPU

After a host transports the particles and air, call
`advance_super_droplet_interval` once for the batch. Particula first
[integrates water exchange](parcels.md#advance-growth-after-transport)
across the full interval. It then freezes the resulting wet masses, air
temperature and pressure for one [Brownian](../../theory/dynamics/brownian-coagulation.md)
collection pass of the same duration in each cell. Only growth exchanges
vapor and heat with the air. The two operations advance one clock together.

This small NumPy example uses a constant blank air history and a seed
chosen to show a collision. Two slots initially represent five and two
droplets in a tiny sample. Check that collection leaves five droplets
and that the change in their total liquid mass balances the vapor transfer.

```python
import numpy as np
from particula import Aerosol
from particula.dynamics.forced_parcel import (
    IntervalControls, IntervalForcing, ParcelBatch, WaterParcel,
)
from particula.dynamics.super_droplet_interval import advance_super_droplet_interval
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from particula.util.constants import GAS_CONSTANT

water = WaterParcel(
    kappa=0.48, dry_density=1450., dry_lane=0, liquid_lane=1,
    gas_names=("water",), vapor_lane=0, rd=287., rv=461.505, cp=1004.5,
)
drops = ParticleData(
    masses=np.array([[[6e-21, 2e-21], [4e-20, 4e-21]]]),  # kg per droplet
    population=np.array([[5., 2.]]), charge=np.zeros((1, 2)),
    density=np.array([1450., 1000.]), volume=np.array([1e-16]),  # m³
    distribution_type="particle_resolved",
)
temp = np.full((2, 1), 289.)  # K
q = np.full_like(temp, 0.011)  # kg vapor per kg dry air
rho = np.ones_like(temp)  # kg dry air per m³
pressure = rho * (water.rd + water.rv * q) * temp
es = 611.2 * np.exp(2.5e6 * 0.01801528 / GAS_CONSTANT * (1/273.15 - 1/temp))
rh = rho * q * water.rv * temp / es
opening = ParcelBatch(
    state=Aerosol(
        particles=drops,
        gas=GasData(
            name=["water"], molar_mass=np.array([0.01801528]),
            concentration=(rho * q)[:1], partitioning=np.array([True]),
        ),
        environment=EnvironmentData(temp[0], pressure[0], rh[:1]),
    ),
    epoch=0, time_s=0., cell_id=np.array([7]),
    occupied=drops.population > 0, class_id=np.array([[42, 19]]),
)
blank = IntervalForcing(
    epoch=0, cell_id=opening.cell_id, volume=drops.volume,
    dry_mass=rho[0] * drops.volume, time_s=np.array([0., 0.0003]),
    temperature=temp, q=q, density=rho, pressure=pressure,
)
streams = {7: np.random.default_rng(25)}
trial = advance_super_droplet_interval(
    opening, blank, process=water, rng_by_cell=streams,
    controls=IntervalControls(end_s=0.0003, max_step_s=0.00003, method="rk23"),
)
np.testing.assert_array_equal(trial.particles.population, [[3., 2.]])
change = trial.particles.species_mass_inventory - drops.species_mass_inventory
np.testing.assert_allclose(change[:, 1], -trial.vapor_kg, rtol=1e-13, atol=0)
next_q = q[-1] + trial.vapor_kg / blank.dry_mass
next_temp = temp[-1] + trial.heat_net_J / (blank.dry_mass * water.cp)
```

Each member of the smaller group collected one member of the larger
group. The two products carry the sum of both parents' dry and liquid
masses. For equal counts the two slots share the products, with the
smaller half at the lower slot index. A pair of singletons frees that
lower slot. IDs label slots, so both occupied halves keep their IDs.
Read `trial.occupied` to distinguish a free slot (cleared to ID zero)
from an occupied slot whose ID is zero.

On acceptance use the corrected air above, `trial.particles`,
`trial.occupied`, `trial.class_id` and `trial.rng_by_cell` together.
The signed transfers are kg of vapor and J of heat **to the air** in
`trial.cell_id` order. Apply them once. Keep the generator for each
cell ID even if the rows change order. Give each cell its own stream,
including empty cells. On veto discard the trial. Neither success nor
failure changes the opening or spends its random draws.

Use neutral resolved slots with integral counts below $2^{53}$, one
dry material and water. The 273.15–308.15 K and 30 µm wet radius limits
apply even with phase exchange off and include collected products.
This NumPy path uses a uniform matching of distinct slots with unit
collection efficiency and at most one collection per matched pair.
It omits within-slot collisions. The grouped upper bound must be at
most one and positive sampled probabilities must reach $2^{-53}$.
An unsupported pass fails the whole batch. Reduce the host interval
if the bound exceeds one. Reducing only the growth step leaves the
collection duration unchanged. Check sensitivity to the split interval
before interpreting results. The separate [resident collection
solver](#keep-weighted-super-droplets-on-a-warp-device) supports charged
particles and multiple collections with different pairing rules.

## Multiple collections with a tabulated kernel

For a box described by radii (m) and represented counts per slot, use
`get_super_droplet_coagulation_step` from
`particula.dynamics.coagulation.particle_resolved_step.super_droplet_method`.
This standalone NumPy step returns new arrays. The resident solver below uses the same pairing law. Native statistical
`Coagulation` samplers above group binary events separately.

The default rejects a sampled probability above one. Set
`multiple_collection=True` when each member of a small group can collect
several members of a much more numerous group during one step. Each slot
still participates in at most one successful pairing. With counts $a \ge b$,
kernel $K$ (m³/s), box volume $V$ (m³), timestep $h$ (s) and ratio $F$ of
possible pairs to original trials in this bin pair, the expected collections
per product are $p = F K a h / V$. A single uniform draw rounds $p$ up
with probability equal to its fractional part and down otherwise.
For $p \le 1$ this gives the same decision and generator advancement as
the default with the same inputs and seed, provided the donor debit
is representable.

For example, with counts 20 and 3 and $p=2.25$, each of the three collectors
takes two donors, or three with probability 0.25. The donor slot retains
14 or 11 parents. Each product gains the volume of the collected donors,
so total represented volume stays constant while number falls by 6 or 9.
At exact exhaustion the two slots share the products. Whole counts split
by integer division and remainder, fractional weights split evenly and
an empty slot has zero radius.

**Reduce the step if the rounded-up batch could exhaust more donors than
exist.** The step rejects $\lceil p \rceil b > a$ before drawing that batch.
It also rejects nonfinite intensities and unrepresentable updates. Input
arrays remain unchanged on failure, but earlier random draws are consumed.
Restart with a shorter step across the ensemble. Retrying only rejected
draws at the same step favors feasible matches. Fractional batch products
within one floating-point step of exhaustion count as exhausted only if
the discrepancy is smaller than one donor. The
realized donor loss must agree with the debit within one part in ten million.

This variant of the [Shima et al. collection rule](https://doi.org/10.1002/qj.441)
holds the pair kernel and initial multiplicities fixed within a batch.
It omits collisions within a slot and competing matches after success.
A slot with many competing bins may miss most of its collections when
the first match is certain. Keep the combined intensity across competing
matches small and check convergence even if each batch fits.
Compare number loss and the size distribution against repeated shorter
steps, especially when depletion is appreciable or the kernel changes
rapidly with growth. A feasible batch alone gives no accuracy guarantee.

### Keep weighted super-droplets on a Warp device

Use this standalone reference solver when each represented droplet carries
dry species, water and signed charge. Rows are independent boxes. Columns
are fixed slots with counts up to $2^{53}$. Supply dry masses in kg per
droplet with species last, water in kg per droplet, charge in elementary
units and density in kg/m³ for each dry species followed by water. Empty
slots must contain only zeros. Wet volume is the sum of each mass divided
by its density. Keep the species order fixed across restarts.

Here a collector group of weight two takes two donors per member. The
direct call accepts a duration in seconds. Restoring the checkpoint and
calling `step()` exercises the prepared duration on the same buffers.

```python
import numpy as np
from particula.gpu.kernels import super_droplet_step_gpu
from particula.gpu.kernels.super_droplet import (
    PreparedSuperDroplets,
    SuperDropletState,
)

initial = SuperDropletState(
    multiplicity=np.array([[8., 2.]]),
    masses=np.array([[[1e-18], [4e-18]]]),
    water=np.array([[1e-18, 2e-18]]),
    charge=np.array([[1., -1.]]),
)
plan = PreparedSuperDroplets(
    initial, density=[1400., 1000.], volume=[4e-15],
    kernel_radius=[1e-9, 1e-6], kernel=np.full((2, 2), 1e-15),
    time_step=1., multiple_collection=True, seed=53, device="cpu",
)
start = plan.checkpoint()
super_droplet_step_gpu(plan, 1.)
np.testing.assert_array_equal(plan.snapshot().multiplicity, [[4., 2.]])
plan.restore(start)
plan.step()
np.testing.assert_array_equal(plan.snapshot().charge, [[1., 1.]])
```

Select `device="cuda:0"` for physical CUDA. Call `plan.capture()` once
before the first prepared step to record a native CUDA graph without
advancing. Later `step()` calls replay it. Direct calls always launch
the two kernels. Neither path downloads data per step. Use one thread
and the original stream. This API operates independently of the native
process pipeline, statistical `size_first` and the private dry Brownian
window. It has no optimized mode or performance qualification.

| Kernel choice | Warp CPU and CUDA reference behavior |
| --- | --- |
| Symmetric square table in m³/s | Bilinear lookup at wet radii clamped to the grid. The table stays fixed. |
| Native mechanisms | Recompute wet mass, radius and charge for each sampled pair at step entry. Stokes settling uses each member's effective density. |
| Drag settling, turbulent DNS or arbitrary Python strategies | Unsupported. Supply a table only for a law that depends solely on radius under fixed conditions. |

For mixed-density particles, settling rates can differ from those of the
NumPy `SedimentationCoagulationStrategy`. That strategy uses the box mean
effective density for all particles, while the resident solver uses each
member's effective density.

For native rates import `SuperDropletKernel` from the same module as
`PreparedSuperDroplets` and replace the table argument with, for example,
`SuperDropletKernel(("charged_hard_sphere",), 298., 101325., 0.012, 1.17, charged_model="dyachkov2007")`.
The four air inputs are temperature (K), pressure (Pa), dissipation (m²/s³)
and air density (kg/m³), shared by all boxes. The grid still selects bins.
Use `hard_sphere`, `dyachkov2007`, `gatti2008`, `gopalakrishnan2012` or
`chahl2019` for charged rates. Other mechanism names are `brownian`,
`sedimentation_sp2016`, `turbulent_shear_st1956` and `van_der_waals`.
A tuple explicitly sums rates, including two thermal contributions if
you select both neutral and charged Brownian. Dispersion requires
`hamaker_constant` (J) and `relative_permittivity` and excludes both
Brownian choices. The native rate functions retain their existing physical
domains and zero-rate handling. A batch freezes pair properties for all
$k$ collections. A sequential resolved solver can change rates after each
binary collision.

Each box shuffles occupied bin pairs, then shuffles slots without
replacement inside each bin. Interior edges belong to the lower bin.
Within one bin of $n$ slots, divide $n(n-1)/2$ by $\lfloor n/2\rfloor$
for the trial factor. Across bins of sizes $n,m$, divide $nm$ by
$\min(n,m)$. Skip already successful slots without changing that factor.
SplitMix64 supplies 53-bit uniform tickets per box. Equal seeds reproduce
the same device stream for the same plan and input order. NumPy uses a
different generator. A zero duration consumes no draws.

Call `check()` after queued steps or inspect a detached `snapshot()`.
An infeasible trial, nonfinite intensity or unrepresentable update
rejects the whole step across boxes, including random advancement.
Both debit and per-component addition must recover their contributions
within a relative tolerance of $10^{-7}$. Later queued steps cannot commit
until inspection raises `ValueError` and clears the error. Earlier successful
steps remain. This guarantee covers numerical rejection, not device faults.
A trusted `checkpoint()` preserves exact particle and RNG bytes for
`restore()` on a matching device, Warp version, layout, forcing, kernel,
volume, density, collection mode and prepared duration. Restore retains
existing graph bindings.

A shorter interval can help when a trial would consume more donors than
the box contains. It cannot fix a single addition that loses precision.
For each dry species, water and charge, compare the amount already in the
collector with the total gain from the batch. When the smaller nonzero
magnitude is roughly $10^{-9}$ of the larger or less, binary64 rounding
can violate the recovery tolerance. The exact threshold depends on the
values. Even one submicron donor joining a millimeter drop can trigger
this rejection. Check the component magnitudes before retrying.

Run the [large-drop tail study](../../studies/validation/coagulation/native-sampling/resident_super_droplets.py)
to see how timestep and slot count affect sampling at fixed physical time.

<span id="native-kernel-and-rate-contract-v030"></span>

## Native kernel and rate contract

The six concrete CPU strategy families accept explicitly tagged `ParticleData`
for kernel evaluation: Brownian, charged, sedimentation, turbulent shear,
turbulent DNS and compatible combinations. Configuration stays on strategies.
Every native entry revalidates representation and physical state, requires one
box and matching `distribution_type`, and checks scalar temperature/pressure.
Mutated mechanism controls and combined child distributions are checked again.
Non-native objects and untagged populations reject at kernel, gain/loss/net-rate
and step boundaries; distribution meaning is never inferred. Combined kernels
validate the full population once, evaluate child material laws internally,
and restore zero interaction rows and columns for empty slots. This also
applies to nested combinations; private material storage is not a supported
population-execution input.

Kernel values have units m³/s and use per-particle material mass, geometry and
charge. They do not multiply physical mass by population count. Zero-mass,
zero-count slots retain zero rows/columns in the original slot layout; occupied
zero-mass particles reject. Existing CPU sedimentation and DNS retain their
arithmetic mean of per-particle mass divided by additive material volume. DNS retains its
existing ambient-pressure convention; this migration does not change its law.

| Native quantity | Interpretation |
|---|---|
| Resolved population | Count per slot, divided by V for m⁻³ |
| Discrete PMF population | Count per bin, divided by V for m⁻³ |
| Radius PDF population | Represented number per metre of radius, divided by V for m⁻⁴ and integrated on the increasing `radius_grid` |
| Discrete gain/loss/net rate | Number-density change, m⁻³ s⁻¹ |
| Radius-PDF gain/loss/net rate | Radius-density change, m⁻⁴ s⁻¹ |
| Friction factor | kg/s |

PDF quadrature uses the declared `radius_grid`. Physical kernel radii follow
from the current masses and material densities. Gain requires at least four
increasing positive nodes for a nonzero population. Empty populations have
zero rates. Supply a symmetric, real, finite, nonnegative pair kernel with
one row and column per node.

**After condensation or evaporation**, keep integrating the PDF on its
original grid. Growth can change the physical radius by a different factor
at each node. Adding cubes of the original coordinates would then give the
wrong product volume. In 0.6.0 this could cause substantial material loss
during subsequent coagulation even for a single species. Rerun affected
sequences from before the first such coagulation step.

When physical radii are no longer proportional to the grid, the CPU strategy
uses the [fixed pivot technique](https://www.sciencedirect.com/science/article/pii/0009250996884892).
It weights the PDF by the original trapezoidal widths to count collisions
and adds the parents' material volumes. A product one quarter of the way
between two volumes contributes three quarters of a birth to the smaller
node and one quarter to the larger. This linear split preserves one birth
and its volume, so it conserves represented mass for uniform composition.
Dividing births by the original widths returns a rate per metre on the
unchanged grid. Refine the grid to check the shape of the size distribution.
Empty nodes also need physical volumes because they can receive births.
For a single material, [fixed-step condensation](condensation.md#empty-nodes-between-pdf-modes)
moves interior empty destinations with the neighboring occupied volumes.
If material volumes are zero, repeated or out of order, gain and stepping
reject a nonempty PDF before updating it.

Discrete bins and PDFs whose physical radii remain proportional to the grid
use the cubic spline gain integral. It counts only parents on the represented
radius interval. For a product of radius $r$,
the smaller parent ranges from $r_{\min}$ to $r/\sqrt[3]{2}$. Gain is zero
at and below $\sqrt[3]{2}\,r_{\min}$ because the interval has no width.

**Upper cutoff.** Both methods stop at the last product radius $R$.
They differ in how they represent the parents.

- The fixed pivot method above adds the volumes of two exact nodes.
  If their sum exceeds the largest pivot, both parents contribute to
  loss and the product contributes no gain.
- Spline gain reconstructs a continuous pair density from either input.
  For discrete bins it first divides each bin concentration by its
  radius width. The last sample describes a density that can extend below $R$.
  For a smaller parent $x$, partners up to $(R^3-x^3)^{1/3}$ can still
  produce represented births. Only partners above that limit overflow.
  A birth density at $R$ therefore contributes with the last half-interval
  weight. No overflow is deposited at the endpoint.

For example, adding a 5 nm particle to a particle exactly at 8 µm puts
the product above an 8 µm cutoff. But the partner that gives a product
exactly at the cutoff lies about $6.5\times10^{-16}$ m below it.
Treating the entire last bin as particles at exactly 8 µm can greatly
overestimate the outflow of the reconstructed density. Conversely, the
spline cannot represent an isolated point mass reliably. Check both number
and material mass under refinement and extend the grid past occupied modes.

**Separated size modes.** A 5 nm particle merging with a 1.5 µm particle
adds little volume to its partner, but the collision still removes one
particle. Missing the birth removes nearly the whole large particle's mass.
In 0.6.0, evenly spaced samples of the smaller parent could skip an entire
mode on a log grid. Rerun affected discrete and radius-PDF simulations from
their initial populations before interpreting a mass source or sink.

For a smaller parent $x$, the partner radius is $y=(r^3-x^3)^{1/3}$.
Changing variables from $y$ to $r$ gives the factor $r^2/y^2$ in the
birth integral. Kernel symmetry lets us count each pair once by integrating
only the smaller parent. The CPU calculation starts with as many equally
spaced samples of $x$ as there are input nodes. If one step is wider than
the two intervals around an input node combined, the calculation uses the
original nodes across those intervals instead. It integrates by trapezoids
with the actual spacings in metres. This preserves the local radius weights
where the small mode would otherwise be missed.

In the [two-mode regression](https://github.com/uncscode/particula/issues/2701),
all initial products fit. At 100, 200, 400 and 600 nodes, both representations
keep the initial number loss within 0.1% of $N^T K N/2$ and the one-second
relative mass change below $3\times10^{-10}$. Here $N$ is number density
per bin, or the PDF times the radius weights. These bounds apply to that
example. Spline interpolation and product-grid integration still introduce
error, especially for narrow peaks.

For discrete gain, split each radius interval equally between its two
nodes. An interior bin spans the arithmetic midpoints with its neighbors.
Each endpoint gets half the adjacent interval, so the widths sum to the
represented radius range. These are the trapezoidal weights for integration
in radius, including on a logarithmic grid. Divide each bin concentration
by its width before interpolating the collision density and multiply the
result by the product bin's width. Loss already sums per-bin concentrations.

**Check the spacing beside empty intervals.** Condensation can move an
occupied discrete bin very close to an empty neighbor. A [radius PDF
with a narrow interval](https://github.com/uncscode/particula/issues/2828)
can have the same sharp jump even before growth. The cubic spline can
overestimate births on either grid.

For discrete bins, $N_i$ is the number density in bin $i$. For a radius
PDF, multiply the density and the birth rate at each node by its
trapezoidal width on `radius_grid` before summing. This gives the number
density $N_i$ and birth rate per node. With kernel $K$, collisions occur
at rate $N^T K N/2$ and remove parents at rate $N^T K N$. If integrated
spline births exceed that removal rate, or the balance overflows, the CPU
raises `ValueError` before applying the coagulation substep to any box.
Earlier steps can already have changed the masses and gas.

Refine the grid at the edge of the gap. If growth brought bins together,
restart from before growth and vary the growth step. Shortening only the
coagulation step scales the same erroneous rate. Keep empty bins empty
when preparing the initial population.

**Limits of the check.** The check covers only the global number balance
in each box. Each collision can produce at most one birth, yet the spline
can predict between one and two births per collision while the total
number still falls. Losses in a dominant mode can hide excess births
and spurious mass creation in a smaller mode. Compare the mass residual
with the mass of the colliding parents, even when condensation transfers
much more mass.
In the [two-mode example](https://github.com/uncscode/particula/issues/2751)
with 128 bins and 95% of the first gap interval closed, particle number
falls but the first coagulation step adds about 85% of the mass processed
by collisions.

Both spline checks and the discrete reference loss multiply the two node
number densities first. If that product underflows or overflows, they
combine the binary exponents of both densities and the kernel before
restoring the scale.
This protects a representable pair rate. The spline inputs, optimized
loss contraction, weighted rates and totals still need to fit in floating
point range.

The 0.5.0 release used forward spacings, which can undercount births on
expanding grids. The midpoint widths described here are a change since
that release. Rerun affected discrete simulations from their initial
populations before comparing number or mass histories. The midpoint rule
still approximates the birth integral. Resolve the peak and both tails,
especially when the first or last bin carries appreciable material.

Even on a regular grid, a narrow peak can trigger rejection or produce
spurious mass gain. For example, put all 10¹² particles per m³ at the
first of eight log-spaced radii from 10 to 100 nm. With a constant kernel
of 10⁻¹⁵ m³/s, one 10 s step adds about 5.0% to total particle volume even
though every collision product fits on the grid. The narrow endpoint cell
amplifies interpolation error for this unresolved peak. Extend the grid
and resolve the distribution before interpreting the result.

To check a broader peak, repeat the [one-hour Brownian simulation](https://github.com/uncscode/particula/issues/2283)
with the midpoint widths. Start with 10¹² particles per m³, a lognormal mode
at 20 nm radius, geometric standard deviation 1.5 and density 1,000 kg/m³.
Use log-spaced radii from 2 to 500 nm and take 360 steps of 10 s at 298.15 K
and 101325 Pa. At this uniform density, mass and volume change by the same
fraction.

| Radius nodes | Volume change after one hour |
| ---: | ---: |
| 16 | +0.975% |
| 32 | −1.809% |
| 64 | −0.413% |
| 128 | −0.0994% |
| 256 | −0.0245% |

Why does volume increase at 16 nodes? The coarse grid gives substantial
interpolation and integration errors. To estimate how much material crosses
the upper cutoff in the reconstructed distribution, fit the same cubic
spline to $K_{ij} f_i f_j$, where $f_i$ is number density per unit radius.
Integrate its positive part over $x^3+y^3>R^3$ inside the represented
parent square.
Weight by the combined volume and half the step duration for ordered pairs.
Sum over all 360 steps.

For the 16-node trajectory, this integral gives about **3.68%** of the
initial volume. Counting whole nodal pairs above the same cutoff would give
46%. The latter calculation treats every collision involving the last node
as an escape. Neither estimate is an exact budget for the numerical update,
which uses separate quadratures for births and losses. A small net change
can therefore hide large errors. At 32 nodes the spline estimate is below
0.000001% of the initial volume. From 32 to 256 nodes the net volume error
falls roughly fourfold with each doubling.

Gain/loss/net-rate APIs remain discrete/PDF operations. Native resolved kernel
support does not introduce deterministic resolved rate APIs. The examples below
use native state. Independent native fixtures are in
`particula/dynamics/coagulation/coagulation_strategy/tests/native_rates_test.py`.

### Native CPU stepping and conservation

`step` requires explicitly tagged `ParticleData`, including on zero-duration
calls. Non-native objects and untagged populations reject before numerical
dispatch; the method never infers a distribution type. It preserves the input
container and its arrays. It validates
representation, writable/nonoverlapping destinations, environment and current
process controls before publishing a staged update. Rejected numerical
proposals leave caller arrays unchanged. Density, volume and the explicit PDF
radius grid are protected. These direct strategy methods remain single-box.
The `Coagulation` runnable stages and iterates all boxes, with explicit
`CPUExecutionContext` required for stochastic multi-box execution; see
[batched CPU execution](index.md#batched-cpu-runnable-execution).

Discrete/PDF stepping preserves the existing explicit number gain/loss
update on a fixed composition grid. It multiplies the density increment by the box's represented air volume
before updating raw population. Per-bin masses and charge stay fixed. Negative or nonfinite proposed
concentrations reject before publication, without clipping.

**Intended use:** this fixed-composition PMF/PDF method is suited to particles
with uniform composition across radius, or to a population represented as a
single effective material with a prescribed effective density. It is generally
not appropriate for tracking composition that varies with radius. An effective
density is a bulk material approximation, not a replacement for transporting
individual species between bins. Uniform composition does not remove the
method's finite-domain and discretization errors.

Use `particle_resolved` when species composition varies with radius or when
tracking more complex interactions that depend on individual particles'
composition, size, and charge. It retains per-particle species masses as
particles evolve and merge. See the
[native scientific process guide](index.md) for supported
process calls and constraints, including equal positive active counts for
resolved coagulation.

**Known limitation:** gained particles inherit the destination bin's fixed
composition rather than the combined donor composition. With composition
varying across particle size, this method does not generally conserve each
species or weighted charge. Refining the radius grid or reducing the timestep
does not resolve that composition error, even when total-mass error converges.
V0.3.0 deliberately preserves this method; conservative species/charge transport
is deferred and is not part of the supported density-step contract.

For an illustrative two-species, equal-density (1000 kg/m^3), constant-kernel
(1e-15 m^3/s) lognormal case, the PMF and PDF species defects at 1024 nodes
are approximately +7.79% and -12.20% **of gross transferred species mass**, while
total-mass error converges. These are fixture-specific results, not universal
error bounds or percentages of the starting inventory. The fixture spans
1e-9 to 1e-6 m, has geometric mean 1e-7 m, log standard deviation .35 and
number density 1e10 m^-3; its first species fraction is
`clip(.5 + .3*log(r/1e-7), .05, .95)`. The independent refinement regression
retains both the nonzero species defects and the decreasing total-mass error.

Resolved stepping uses the existing binned/direct selector with equal positive
active counts within the box. Unequal active weights reject before drawing;
this selector's merge cannot conserve them. Collision scheduling includes
`common_count * time_step / volume`. Temporary kernel bins carry summed counts
and count-weighted material means at the original physical volume; authoritative
merges use original slot material and charge. Inactive slots do not participate.
The step stages per-species mass, count and charge, preserving weighted species
and charge inventories. Selection consumes the strategy's existing RNG;
rejection after draws does not promise RNG rollback or cross-backend seeded
equality.

On the native CPU, the binned selector interpolates between representative
radii in adjacent occupied bins. At either end of each occupied range,
including next to an empty bin, it holds the nearest tabulated rate fixed
out to the last active radius on that side. This avoids mixing rates across
gaps between modes. Charged strategies also treat a change in the sign of
the median bin charge as a boundary, including transitions to or from zero.
If all particles occupy one bin, every pair uses that bin's rate. A coarse
grid can still miss variation within a bin, especially when particles of
similar size carry different charges. Check sensitivity to
`particle_resolved_bins_per_decade` when that variation matters.

Both CPU modes set the binned trial count from the largest interpolated
rate among distinct active slots in each bin pair at the start of the step.
The smallest and largest radii alone can give a repulsive pair even when
other pairs attract. Within an interpolation cell, the rate varies linearly
in each radius with the other held fixed. Checking the occupied extremes
on both axes therefore bounds every pair in exact arithmetic. Within a
single bin the sampler also checks the next slot at each end to exclude
self-pairs. It uses constant cells exactly. Both modes use float64 radii
and tabulated rates for grid membership, interpolation and sampling.
The binned selector requires real scalar volumes and timesteps. When a pair
is eligible, it rejects finite inputs outside the float64 range before
sampling. A zero timestep remains a no-op. Native binned selection checks
each term of a combined kernel for float64 range before addition. It sums
the original terms as in the public kernel query and converts the total
to float64 for the lookup. Rounding each term first can change the trial
count. In the standalone binned selector,
nonfinite table entries contribute zero. Near underflow or overflow,
the sampler sums the weighted rates exactly using the float64 interpolation
coordinates and rounds the sum once. This keeps a positive rate from
disappearing when the individual terms are too small to represent.

For the maximum pair rate $K$ in m³/s, $N$ possible pairs, effective duration
$\Delta t$ in seconds (including the common slot weight), and volume $V$
in m³, the binned sampler rounds $K N \Delta t / V$ up to a whole number
of trials. It uses the exact ratios of the float64 factors, keeping the
timestep and common weight exact through the ceiling. Even a small excess
over an integer needs another trial. For float64 acceptance near underflow,
native stepping scales duration and selector volume by the same power of
two to retain up to 53 significant bits. Physical volume stays unchanged.
If the scaled volume overflows, the step raises before drawing.
The standalone binned selector also accepts a `fractions.Fraction` duration
in float64 range. It keeps that fraction exact for the trial ceiling.
For acceptance it scales subnormal fractions into the normal range before
conversion and restores the exponent in the probability calculation.
Earlier collisions can reduce $N$ by consuming donors. If the initial or
reduced count puts the result near an integer, both modes recompute the
weighted rates at the original occupied extremes and round each sum once.
Negative tabulated rates are invalid.

Use representable float64 substeps. `Coagulation.execute` converts the
total duration to float64 before dividing it into substeps. An extended
precision value below the smallest positive float64 can therefore round up
before the binned strategy sees it. Calling the strategy's `step` directly
with that value and an eligible pair raises instead. Direct callbacks and
explicit pair-rate matrices still use float64 weighted durations, which can
round to zero for extremely small positive values.

With `use_direct_kernel=True`, supported charged CPU strategies use the
original slot properties. Oppositely charged particles can attract even when
all radii coincide, for example after volatile coatings evaporate. Both CPU
modes use the largest rate among distinct active slot pairs in each bin pair
to schedule trials. The direct selector groups slots using the sorted
mean radii of occupied bins. If two means round to the same value,
the selector can still evaluate slot pairs without interpolation.
Both modes scan pairs in tiles, so the work grows quadratically with
the active slot count without storing a full slot matrix.

If a bin pair needs more trials than ten times the larger bin's slot count,
both selectors raise `ValueError` before drawing for that step. Reduce the
timestep or increase `sub_steps` and check convergence. Several proposals
can still share a recipient, so accepted trials and distinct mixed particles
can differ. Rerun earlier binned or direct mixed-charge simulations from
before the affected interval if collision counts matter. A balance of mass
and signed charge alone cannot detect missed collisions.

Focused native stepping checks:

```bash
pytest particula/dynamics/coagulation/coagulation_strategy/tests/native_coagulation_step_test.py particula/dynamics/coagulation/coagulation_strategy/tests/native_coagulation_limitations_test.py -q --no-cov
```

## Key Benefits

- **Consistent dynamics workflow**: Same strategy-based API (`kernel`, `rate`, `step`, `distribution_type`) and runnable integration as condensation and wall loss.
- **Builder/factory parity with validation**: Fluent builders enforce distribution type, turbulent parameters, fluid density, and charged kernel strategy selection with optional unit conversion.
- **Coverage of major coagulation regimes**: Brownian, charged/electrostatic, turbulent shear, turbulent DNS, and sedimentation kernels plus additive combinations.
- **Distribution-type flexibility**: Works with "discrete", "continuous_pdf", and "particle_resolved" modes so you can reuse existing particle builders.
- **Pipeline ready**: `Coagulation` runnable uses `sub_steps`, rejects negative native density proposals, and chains with other runnables via `|` for end-to-end simulations.

## Who It's For

This feature is designed for:

- **Chamber and box-model users**: Running time-dependent simulations where coagulation competes with condensation, wall loss, dilution, or emissions.
- **Particle-resolved modelers**: Requiring discrete collision pairs, kernel radius binning, and stochastic pair selection.
- **Turbulence and charged-aerosol researchers**: Exploring electrostatic enhancement or turbulence-driven collision rates without re-implementing kernels.
- **Model developers**: Extending with new kernels while reusing validation, distribution handling, and runnable plumbing.

## Capabilities

### Unified coagulation API in `particula.dynamics`

Coagulation is exposed alongside other dynamics components:

```python
import particula as par

# Abstract interface
par.dynamics.CoagulationStrategyABC

# Concrete strategies
par.dynamics.BrownianCoagulationStrategy
par.dynamics.ChargedCoagulationStrategy
par.dynamics.TurbulentShearCoagulationStrategy
par.dynamics.TurbulentDNSCoagulationStrategy
par.dynamics.SedimentationCoagulationStrategy

# Combination and factory
par.dynamics.CombineCoagulationStrategy
par.dynamics.CoagulationFactory
```

Choose a method by the result you need. For a single native CPU box, use
`kernel(particle, temperature, pressure)` for pair coefficients in m³/s.
Discrete and radius-PDF strategies also supply deterministic gain, loss and
net rates. Resolved particles use stochastic pair selection. To advance the
population, call `step` or use the runnable below. See the
[rate units and grid requirements](#native-kernel-and-rate-contract)
before using a small kernel test as an initial population.

### Runnable entry point: `Coagulation`

`Coagulation` is a `RunnableABC` exported as `par.dynamics.Coagulation`. It operates on an `Aerosol`, delegates `step` to the provided coagulation strategy, splits `time_step` across any `sub_steps`, and composes with other runnables using `|`:

```python
import numpy as np
import particula as par

particles = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete",
    radius_bins=np.geomspace(50e-9, 500e-9, 64),
    mode=[100e-9], geometric_standard_deviation=[1.5],
    number_concentration=[1e8],
)
gas = par.gas.GasData(
    name=["organic"], molar_mass=np.array([0.180]),
    concentration=np.array([[1e-6]]), partitioning=np.array([True]),
)
environment = par.gas.EnvironmentData(
    temperature=[298.15], pressure=[101325.0], saturation_ratio=[[1.0]],
)
aerosol = par.Aerosol(particles=particles, gas=gas, environment=environment)
coagulation = par.dynamics.Coagulation(
    coagulation_strategy=par.dynamics.BrownianCoagulationStrategy(
        distribution_type="discrete",
    ),
)

# Sub-steps split time_step internally
updated = coagulation.execute(
    aerosol,
    time_step=60.0,
    sub_steps=240,
)

# Chain with wall loss or condensation in one pipeline
wall_loss = par.dynamics.WallLoss(
    wall_loss_strategy=par.dynamics.SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type="discrete",
    ),
)
pipeline = coagulation | wall_loss
updated = pipeline.execute(aerosol, time_step=60.0, sub_steps=240)
```

### Brownian coagulation strategy

`BrownianCoagulationStrategy` implements the classical Brownian kernel using `get_brownian_kernel_via_system_state`. It works across discrete, continuous, and particle-resolved distributions.

Typical initialization:

```python
brownian = par.dynamics.BrownianCoagulationStrategy(
    distribution_type="discrete",
)
```

#### Brownian mobility for open aggregates

Use the same [soot calibration as for wall loss](wall-loss.md#use-a-measured-mobility-diameter-for-soot).
The exponent of 2.3 is illustrative. Omitting the mobility law keeps the
compact sphere for both diffusion and contact.

```python
import particula as par

soot = par.particles.create_resolved_particle_data(
    masses=[[2.17e-18], [2.17e-18]], density=1800.0, volume=1e-6
)
law = par.dynamics.MassMobility(
    reference_mass=2.17e-18, reference_diameter=250e-9, exponent=2.3
)
brownian = par.dynamics.BrownianCoagulationStrategy(
    "particle_resolved", mobility_diameter=law
)
print(brownian.kernel(soot, 298.15, 101325.0)[0, 1])  # m³/s
```

For two 2.17 fg particles with 250 nm mobility diameter, the kernel
falls from 1.213 × 10⁻¹⁵ to 9.780 × 10⁻¹⁶ m³/s. The measured diameter
sets slip and diffusion. Thermal speed still uses the mass of one
particle. The spherical encounter model also uses half the mobility
diameter in the Fuchs collection term and adds the two mobility radii
for contact. This is a geometric assumption. A drag measurement alone
cannot establish the collision distance of two open aggregates.

To check drag and contact, call `friction_factor` and `diffusive_knudsen`
on the Brownian strategy with positive-mass rows only. Both use its
mobility radius. The combined strategy's own diagnostics use material
radii, even when a Brownian child has a mobility law.

The Brownian kernel ignores charge. With a mobility law,
`diffusive_knudsen` also reports neutral transport even if the rows
carry charge. Without the law it retains the original Coulomb correction.
Calling `coulomb_potential_ratio` directly always uses material radii.

The CPU strategy recalculates mobility from current per-particle mass,
including after growth or a collision. Fixed bins and PDFs retain their
material coordinates. Resolved sampling uses a matrix of all active
slot pairs because equal material volumes can have different masses.
Memory therefore grows with the square of the active count. Resolved
rates are fixed for each substep. The sampler rejects a substep if the
estimated trials for a bin pair exceed ten times the larger bin count
in active slots. Increase `sub_steps` in `Coagulation.execute` to shorten
each interval.

Statistical particles require `full_pairs` and rebuild the kernel after each event.
The `size_first` sampler and prepared Warp runs reject this option.
Builders and factories accept the same calibration as for neutral wall
loss. Other collision mechanisms keep their own size laws.

### Charged coagulation with kernel strategies

`ChargedCoagulationStrategy` wraps electrostatic kernel strategies (e.g., `HardSphereKernelStrategy`, `Coulomb*` variants). Provide a `ChargedKernelStrategyABC` instance:

```python
charged_kernel = par.dynamics.HardSphereKernelStrategy()
charged = par.dynamics.ChargedCoagulationStrategy(
    distribution_type="discrete",
    kernel_strategy=charged_kernel,
)
```

Use the builder for validation and readability:

```python
charged = (
    par.dynamics.ChargedCoagulationBuilder()
    .set_distribution_type("discrete")
    .set_charged_kernel_strategy(par.dynamics.HardSphereKernelStrategy())
    .build()
)
```

### Turbulent shear coagulation

The [two-radius example](../../contribute/architecture/design-patterns.md)
evaluates the Saffman–Turner (1956) kernel once. To recalculate it as
the population evolves, choose the strategy for your distribution. The
following two constructions are alternatives for a radius PDF. Both use
a dissipation of 0.001 m²/s³ and an air density of 1.225 kg/m³.

For the discrete aerosol in the runnable above, change `"continuous_pdf"`
to `"discrete"` in the construction you choose. Keep the particle counts
and radius grid unchanged.

```python
turb_shear = par.dynamics.TurbulentShearCoagulationStrategy(
    distribution_type="continuous_pdf",
    turbulent_dissipation=1e-3,
    fluid_density=1.225,
)
```

The builder takes explicit units for both physical inputs. The values
here are already in SI.

```python
turb_shear = (
    par.dynamics.TurbulentShearCoagulationBuilder()
    .set_distribution_type("continuous_pdf")
    .set_turbulent_dissipation(1e-3, "m^2/s^3")
    .set_fluid_density(1.225, "kg/m^3")
    .build()
)
```

At fixed dissipation and air viscosity the shear kernel grows with the
cube of the radius sum. For a check on an evolving population, see the
[Saffman–Turner mass spectrum comparison](../../studies/literature/shear-drop-spectrum/index.md).

### Turbulent DNS coagulation

`TurbulentDNSCoagulationStrategy` follows Ayala et al. (2008) DNS fits. Requires turbulent dissipation, fluid density, Reynolds lambda (dimensionless), and relative velocity [m/s]:

```python
turb_dns = par.dynamics.TurbulentDNSCoagulationStrategy(
    distribution_type="discrete",
    turbulent_dissipation=0.01,
    fluid_density=1.225,
    reynolds_lambda=74.0,
    relative_velocity=0.5,
)
```

Factory configuration dict example (via `CoagulationFactory`):

```python
factory = par.dynamics.CoagulationFactory()
turb_dns = factory.get_strategy(
    strategy_type="turbulent_dns",
    parameters={
        "distribution_type": "discrete",
        "turbulent_dissipation": 1e-2,
        "turbulent_dissipation_units": "m^2/s^3",
        "fluid_density": 1.225,
        "fluid_density_units": "kg/m^3",
        "reynolds_lambda": 150.0,           # dimensionless
        "relative_velocity": 0.6,
        "relative_velocity_units": "m/s",
    },
)
```

### Sedimentation coagulation

The faster particle sweeps out a volume of air relative to the slower one.
At unit collision efficiency the kernel is $\pi(r_i+r_j)^2 |v_i-v_j|$ in
m³/s (Seinfeld & Pandis, 2016, Eq. 13A.4). This geometric estimate alone
cannot establish a measured collection rate.

`SedimentationCoagulationStrategy("discrete")` keeps the original
`settling_model="stokes"` at every size. This slip-corrected law neglects
buoyancy and is best suited to small Reynolds numbers. For rigid spheres
denser than air, use
`par.dynamics.SedimentationCoagulationStrategy("discrete", settling_model="drag")`.
The builder accepts `set_settling_model("drag")` and the `"sedimentation"`
factory accepts the same `settling_model` key.

Both laws use temperature (K) for viscosity and pressure (Pa) for the mean
free path. Drag also uses ideal dry-air density $p M_{air}/(R T)$ for buoyancy
and Reynolds number. The existing `get_particle_settling_velocity_with_drag`
solver keeps slip below a diameter-based Stokes Reynolds number of 0.1.
At or above that threshold it solves a no-slip force balance, with a
continuous drag transition from Re = 0.2 to 1.

The slip cutoff at 0.1 can give nearly equal drops a finite speed
difference. For example, at 273.15 K and 60,000 Pa, water spheres of
diameters 41.26325 and 41.26328 µm straddle the cutoff. The larger one
falls about 0.00033 m/s more slowly. The resulting kernel near
1.77 × 10⁻¹² m³/s reflects the switch in the model. Identical drops
still have zero relative speed.

For 0.1 and 1 mm **diameter** drops of density 1000 kg/m³ at 273.15 K
and 60,000 Pa, the Stokes kernel is 2.988 × 10⁻⁵ m³/s. Drag gives
4.148 × 10⁻⁶ m³/s. The Stokes estimate is 7.20 times as large.
To compare the two, pass **radii** in metres and per-particle densities to
`get_sedimentation_kernel_sp2016_via_system_state` in
`particula.dynamics.coagulation.sedimentation_kernel`. Use the same
`settling_model` keyword and set `calculate_collision_efficiency=False`
for unit efficiency. For externally supplied speeds, use
`get_sedimentation_kernel_sp2016` with the same efficiency controls.

#### Settling of nonspherical particles

Use `shape_factor` to change the settling speeds in a native CPU
`SedimentationCoagulationStrategy` or in the system-state kernel.
The factor χ compares drag with that of an equal-volume sphere at the
same speed. Pass volume-equivalent radii in metres. The collision area
and the radii passed to the efficiency function stay unchanged.
The [wall-loss rules for fixed bins and resolved particles](wall-loss.md#let-nonspherical-grains-settle-more-slowly)
also apply here, including the builder, factory, restart and Warp limits.

All four `par.particles.get_particle_settling_velocity*` helpers accept
the same keyword. In Stokes flow, χ divides the speed. With
`settling_model="drag"`, χ multiplies drag at each trial speed and the
shape-adjusted Stokes speed determines the slip cutoff. The finite-Re
extension assumes that χ stays constant over the speeds considered.
Close to the cutoff, increasing χ can restore slip and briefly increase
the predicted speed. For the 41.26328 µm water drop above, changing χ
from 1 to 1.001 raises the speed from 0.05402 to 0.05429 m/s. This jump
comes from the model switch.

To retain slip throughout a separate calculation for dense particles
in dilute suspension, pass `drag_model="schiller_naumann_dense"` to
`get_particle_settling_velocity_with_drag`. This option neglects buoyancy,
uses the Schiller–Naumann factor $1 + 0.15\,\mathrm{Re}^{0.687}$ up to
Re = 1000 and bypasses the standard slip cutoff. Supply the resulting
speeds to `get_sedimentation_kernel_sp2016` for this choice of drag.

For example, take a 40 µm volume diameter, grain density 2650 kg/m³,
air density 1.2 kg/m³, viscosity 1.8 × 10⁻⁵ Pa s, a 66 nm mean free
path for Cunningham slip and gravity 9.81 m/s². The dense-particle
option gives 12.06 cm/s for a sphere and 8.73 cm/s for χ = 1.4.
Dividing the spherical speed by 1.4 gives 8.62 cm/s because it misses
the change in Reynolds number. The standard law gives 12.29 and
9.02 cm/s under the same conditions, with buoyancy, no slip above
the cutoff and interpolated drag.

#### Set the collision efficiency

Set `collision_efficiency` to a constant or a function to scale the geometric
kernel to $E_{ij}\pi(r_i+r_j)^2 |v_i-v_j|$. The dimensionless efficiency
is the ratio of effective to geometric collision area. It must be finite
and nonnegative. A small particle can follow the air around a larger one
and miss it, giving a value below one. [Wake capture](../../theory/clouds/droplet-spectra-warm-rain.md#theory-6.2.3-p3)
can raise the ratio above one. The coagulation step treats each accepted
collision as a merger. There is no built-in empirical table.

For a sensitivity check, this illustrative function halves the rate when
one radius is half the other. Replace it with a law appropriate to your
particles. Use `collision_efficiency=0.5` to halve every rate instead.

```python
import particula as par


def size_ratio(smaller, larger):
    return smaller / larger


settling = par.dynamics.SedimentationCoagulationStrategy(
    "discrete", settling_model="drag", collision_efficiency=size_ratio
)
```

The function receives two scalar radii in metres, smaller first, once per
unordered pair in each kernel evaluation, including equal radii. Make it
deterministic so reordering particles preserves pair rates. A constant
avoids the $n(n+1)/2$ Python calls for $n$ radii. The builder accepts
`set_collision_efficiency(...)` and the factory accepts the
`collision_efficiency` key.

- **Standalone CPU kernels** default to `calculate_collision_efficiency=True`.
  Supply a value or function with that setting. Omitting it still raises
  `NotImplementedError`. Passing a value with `False` raises `ValueError`.
  Use a Boolean flag and matching 1D arrays for radii and speeds.
- **Native CPU strategies** default to unit efficiency. Both settling laws
  keep the arithmetic mean effective density of positive-mass entries.
  Discrete bins, continuous PDFs, particle-resolved and statistical full-pair
  calculations accept both forms. Ordinary resolved steps evaluate the law
  on the kernel's interpolation grid. In a combined kernel, the factor
  scales only sedimentation.
- **Restartable CPU runs** with `CPUSimulation` require the same settling law
  and constant setting on resume. They reject callbacks at construction
  because checkpoints cannot identify Python functions. For callbacks,
  use the strategy directly or call `Coagulation.execute` on native CPU.
- **Warp CPU and CUDA** support only Stokes settling at unit efficiency.
  Preparation rejects drag and any supplied efficiency, even an explicit
  `1.0` or a setting inside a combined strategy.

For a worked check of the geometric kernel, see [how much air a falling drop sweeps through](../../theory/dynamics/precipitation-attribution.md#theory-14.2.1-p29). The example supplies the collection efficiency separately.

### Combined coagulation strategies

`CombineCoagulationStrategy` sums kernels from multiple strategies (distribution type must match). Example: Brownian + turbulent shear:

```python
combined = par.dynamics.CombineCoagulationStrategy(
    strategies=[
        par.dynamics.BrownianCoagulationStrategy(distribution_type="discrete"),
        par.dynamics.TurbulentShearCoagulationStrategy(
            distribution_type="discrete",
            turbulent_dissipation=1e-3,
            fluid_density=1.225,
        ),
    ]
)
```

### Support for multiple distribution types

The strategy system operates on the same distribution types used elsewhere in particula:

- "discrete" – radius-binned distributions.
- "continuous_pdf" – radius number-density PDFs (`dn/dr` in m⁻⁴).
- "particle_resolved" – ensembles of individual particles with stochastic pair selection.

Select the distribution type when you initialize the strategy or use a builder
or factory.

### Particle-resolved coagulation

`CoagulationStrategyABC.step` uses a kernel radius grid to sample collision
pairs among active particles. The native step maps the selected pairs back to
their slots in `ParticleData` and merges them in place. For each merge, it adds
the donor’s mass of each species and its charge to the recipient, then zeros
the donor’s masses, charge and population. The recipient keeps its population
weight. All active particles must start with the same weight.

The distribution strategy’s `collide_pairs` method is a separate operation
you can call directly. The native step does not call it.

To trace a merge, inspect `masses`, `charge` and `population` before and after
`step`. Pair selection is stochastic, so the example below can leave all
three arrays unchanged.

```python
resolved_particles = par.particles.create_resolved_particle_data(
    masses=[1e-18, 2e-18], density=1000.0,
    concentration=[1.0, 1.0], volume=1e-6,
)
particle_resolved = par.dynamics.BrownianCoagulationStrategy(
    distribution_type="particle_resolved",
)
resolved_particles = particle_resolved.step(
    particle=resolved_particles,
    temperature=298.15,
    pressure=101325.0,
    time_step=1.0,
)
```

#### Let a product collide again in the same step

Use the sequential direct step for small resolved systems when collection
changes which particle can collide next. For example, two identical collectors
have the same settling speed. Once one collects a smaller particle, their
speeds differ and the collectors can collide with each other.

This example follows a collector and three smaller drops. Each row holds
per-particle mass in kg. For mixed particles include liquid water as a
separate column alongside the dry species.

```python
import numpy as np
import particula as par

radii = np.array([9, 4, 4, 4]) * 1e-6
drops = par.particles.create_resolved_particle_data(
    masses=1000 * (4 * np.pi / 3) * radii**3,
    density=1000.0,
    volume=1e-10,
)
config = par.dynamics.SequentialResolvedConfig(max_slots=4, max_events=3)
rng = np.random.default_rng(42)
events = par.dynamics.sequential_resolved_step(
    drops, time_step=100.0, rng=rng, config=config
)
n = events.counts[0]
print(events.times[0, :n], events.pairs[0, :n])
```

Each event records elapsed seconds and the donor and survivor slot indices.
In this synthetic example slot 0 collects all three donors. The lower index
survives by convention, regardless of size. Trace both indices to follow a
product that later moves to another slot. All species masses and signed
charges add, the donor clears and the survivor retains its weight.

Each active slot represents the same count `w` within one box of air volume
`V` (m³). The simulation therefore samples one member per slot in effective
volume `V/w`. Each distinct unordered pair competes at rate `K w/V` (s⁻¹).
One event removes `w` represented particles, even for fractional weights.
Boxes can have different weights and volumes. Zero counts are inactive.
Unequal positive counts within a box are rejected.

The [Gillespie direct method](https://doi.org/10.1021/j100540a008) samples
an exponential waiting time at the sum of the rates, then selects a pair
in proportion to its rate. After every event the step rebuilds the rates
for the remaining interval. By default it computes spherical radii from
additive material volumes and uses slip-corrected Stokes settling with unit
collision efficiency at 298.15 K and 101325 Pa. Use this law only in the
Stokes regime. Set `temperature` and `pressure` in the config for other fixed
air conditions or set `constant_kernel` in m³/s for a controlled experiment.
Charge is conserved and has no effect on either kernel.

| Execution path | Sequential support |
| --- | --- |
| NumPy | `par.dynamics.sequential_resolved_step` |
| Warp CPU and CUDA | `sequential_resolved_step_gpu` from `particula.gpu.kernels`, with explicitly transferred Warp particles and the same keywords |
| Strategy steps, builders, runnable pipelines, prepared runs, capture and resident checkpoints | Unavailable. Existing selection and replay stay unchanged. |
| Statistical particles including `size_first`, super-droplet methods and extension fields | Outside this direct resolved API |

This step implements one direct event law. There is no `algorithm_mode`
switch. Other kernel combinations and radius tables are outside this path.
See [the kernel coverage work](https://github.com/uncscode/particula/issues/2856)
for the wider comparison.

For replay at a call boundary save a detached copy of particle data, the
config, elapsed time and the host generator's bit-generator type and state.
Restore all of them with the same backend, versions, box order and step
schedule. The Warp step uploads uniforms, runs events on the particle
device, reads back diagnostics and the log, and synchronizes before return.
For positive durations with at least two slots, each box reserves two
uniforms for each of `min(max_events + 1, slots)` trials, even if it has
no live pairs. A zero duration consumes none. Splitting a step changes
the random stream. Compare distributions across schedules.

The default limits are 128 slots including inactive storage and 127 events
per box. A full run can take cubic work in slot count. Exceeding either
limit raises before publishing any box or advancing the generator. The event
limit rejects only if an additional event would occur within the interval.
Device failures during final copies have no rollback guarantee.

To reproduce the small-system check, run
`python -m pytest particula/dynamics/coagulation/particle_resolved_step/tests/sequential_test.py -q -s`.
The independent reference races one exponential clock per pair. For each
kernel, 512 sparse and 512 dense boxes use four seeds per method. Compare
one 10 s step and four 2.5 s steps against the reference at 10 s. The test
requires empirical CDF differences below 0.15 for the first two event times
(including censored outcomes), event count and largest final radius rounded
to picometres. This is a sampling regression for synthetic boxes. It does
not establish accuracy outside the settling law's physical range.

### Builder and factory workflow

Choose one thermal collision model. Ordinary Brownian and charged Brownian
strategies each supply a complete coefficient. Combining them adds both
rates and counts thermal encounters twice. To compare them, evaluate each
on the same population separately.

These two configurations select the same charged model. The builder
accepts the fit through a setter. The factory takes the same object under
`charged_kernel_strategy`. Compare the
[builder map](../../studies/examples/particle-processes/coagulation/charged-particles/coagulation_with_charge_objects.py)
with the [factory map](../../studies/examples/particle-processes/coagulation/charged-particles/coagulation_with_charge_functional.py)
to check a pair of entries before advancing a distribution.

```python
import particula as par

fit = par.dynamics.CoulombGatti2008KernelStrategy()
charged = (
    par.dynamics.ChargedCoagulationBuilder()
    .set_distribution_type("discrete")
    .set_charged_kernel_strategy(fit)
    .build()
)
from_factory = par.dynamics.CoagulationFactory().get_strategy(
    "charged",
    parameters={
        "distribution_type": "discrete",
        "charged_kernel_strategy": fit,
    },
)
```

CPU snippets share
imports and the native aerosol constructed in the runnable section above;
optional GPU snippets only declare their separate low-level interfaces.
That runnable fixture uses an explicitly truncated 50–500 nm, 64-bin PMF
with a 100 nm mode, GSD 1.5 and 1e8 m⁻³ number density. Its finite interval is
an illustration, not a converged distribution or atmospheric calibration.
The 60/120-second runs use 0.25-second substeps to keep this fixture's native
proposals admissible. This does not establish a general timestep bound.

## Getting Started

### Quick start: Brownian coagulation on a discrete distribution

Run this block on its own with [Particula installed](../getting-started/installation/index.md).
It builds the population, evaluates the initial rate and advances one
10 s step. Record the initial number density before stepping because
the strategy updates the supplied particles in place.

```python
import particula as par

# 1. Build a radius-binned particle distribution
particle = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete",
)

# 2. Configure Brownian coagulation
brownian = par.dynamics.BrownianCoagulationStrategy(
    distribution_type="discrete",
)

# 3. Compute instantaneous kernel and rates
T = 298.15  # K
P = 101325.0  # Pa
kernel = brownian.kernel(particle, temperature=T, pressure=P)
net = brownian.net_rate(particle, temperature=T, pressure=P)

initial_number = particle.number_density[0]

# 4. Advance by one time step
particle = brownian.step(
    particle=particle,
    temperature=T,
    pressure=P,
    time_step=10.0,  # s
)
print(kernel.shape, net.shape)
print(net.sum(), (particle.number_density[0] - initial_number) / 10.0)
```

With the default 250 bins, the kernel has shape `(250, 250)` and the
rate has shape `(250,)`. Sum the bin rates to get the rate of change of
total number density. Both printed rates should be about −9.18 × 10⁴
m⁻³ s⁻¹. This checks the update for one explicit step. To check accuracy
over a longer interval, repeat from the same initial population with
smaller steps and track [number and mass together](../../studies/tutorials/coagulation-populations/index.md).

### Prerequisites

For the workflows below, run the
[runnable setup](#runnable-entry-point-coagulation) through the construction
of `aerosol`. It defines `np`, `par`, `gas` and the environmental state.
The standalone quick start above only constructs particles.

## Typical Workflows

### 1. Build native ParticleData

Use preset builders or custom particle-resolved constructors:

```python
particle = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete", volume=1.0,
    radius_bins=np.geomspace(50e-9, 500e-9, 64),
    mode=[100e-9], geometric_standard_deviation=[1.5],
    number_concentration=[1e8],
)
aerosol.particles = particle
```

### 2. Configure a coagulation strategy

Pick a physical model and distribution type:

```python
coag_strategy = par.dynamics.TurbulentShearCoagulationStrategy(
    distribution_type="discrete",
    turbulent_dissipation=5e-4,
    fluid_density=1.2,
)
```

### 3. Run through the `Coagulation` runnable (with `sub_steps`)

```python
coagulation = par.dynamics.Coagulation(coagulation_strategy=coag_strategy)
updated = coagulation.execute(
    aerosol,
    time_step=120.0,
    sub_steps=480,
)
```

### 4. Compose with other dynamics in a single pipeline

Order processes explicitly using the `|` operator:

```python
from particula.dynamics.condensation.species_mapping import CondensationSpeciesMap

condensation = par.dynamics.MassCondensation(
    par.dynamics.CondensationIsothermal(
        molar_mass=gas.molar_mass.copy(),
        diffusion_coefficient=2e-5,
        accommodation_coefficient=1.0,
        activity_strategy=par.particles.ActivityIdealMass(),
        surface_strategy=par.particles.SurfaceStrategyVolume(density=1000.0),
        vapor_pressure_strategy=par.gas.ConstantVaporPressureStrategy(1e-3),
        species_map=CondensationSpeciesMap(("organic",), ((0, 0),)),
    )
)
wall_loss = par.dynamics.WallLoss(
    wall_loss_strategy=par.dynamics.SphericalWallLossStrategy(
        wall_eddy_diffusivity=1e-3,
        chamber_radius=0.5,
        distribution_type="discrete",
    ),
)
pipeline = condensation | coagulation | wall_loss
updated = pipeline.execute(aerosol, time_step=60.0, sub_steps=240)
```

### 5. Builder/factory workflow for reproducibility

This separate configuration targets a radius PDF. If you intend to run
it on the bins from step 1, request `"discrete"` here as well.

```python
factory = par.dynamics.CoagulationFactory()
coag_strategy = factory.get_strategy(
    strategy_type="brownian",
    parameters={"distribution_type": "continuous_pdf"},
)
coagulation = par.dynamics.Coagulation(coagulation_strategy=coag_strategy)
```

### 6. Particle-resolved collision loop

```python
resolved_particles = par.particles.create_resolved_particle_data(
    masses=[1e-18, 2e-18], density=1000.0,
    concentration=[1.0, 1.0], volume=1e-6,
)
particle_resolved = par.dynamics.BrownianCoagulationStrategy(
    distribution_type="particle_resolved",
)
resolved_particles = particle_resolved.step(
    particle=resolved_particles,
    temperature=300.0,
    pressure=101325.0,
    time_step=0.5,
)
```

## Use Cases

### Use case 1: Brownian-only chamber decay

**Scenario:** You need size-dependent Brownian coagulation over a 10-minute chamber experiment.

**Solution:** Use `BrownianCoagulationStrategy` with `Coagulation` runnable and `sub_steps` to maintain stability at small `time_step` slices.

### Use case 2: Charged aerosol aging

To isolate the effect of charge, hold radii, masses and gas conditions
fixed. Compare the same pair with one neutral partner, then with like
and opposite signs. Supply signed counts of elementary charges. Converting
an applied voltage into a charge distribution requires a separate model.

If free ions must change the aerosol charge over time, see
[atmospheric ion collisions](../gpu/prepared.md#atmospheric-ion-collisions)
for the attachment law and its restrictions.

### Use case 3: Turbulent industrial flow

**Scenario:** You want turbulence-driven coagulation rates for an industrial duct with known dissipation and Reynolds lambda.

**Solution:** Configure `TurbulentDNSCoagulationStrategy` via `CoagulationFactory` using the measured dissipation, fluid density and Taylor-microscale Reynolds number. Set the velocity offset using the convention below, then advance the population with `Coagulation`.

## Configuration

| Option | Description | Default / Units | Applies To |
|--------|-------------|-----------------|------------|
| `distribution_type` | "discrete", "continuous_pdf", or "particle_resolved" | Required | All strategies & builders |
| `charged_kernel_strategy` | Electrostatic kernel (e.g., `HardSphereKernelStrategy`) | Required | Charged |
| `turbulent_dissipation` | Turbulent energy dissipation rate | Required, m^2/s^3 | Turbulent shear, Turbulent DNS |
| `fluid_density` | Fluid density for the medium | Required, kg/m^3 | Turbulent shear, Turbulent DNS |
| `reynolds_lambda` | Taylor-scale Reynolds number | Required | Turbulent DNS |
| `relative_velocity` | Velocity offset subtracted from each size’s settling velocity | Required, m/s | Turbulent DNS |
| `strategies` | List of strategies to sum | Required | Combine |
| `particle_resolved_kernel_radius` | Kernel-radius grid (optional) | Optional | Particle-resolved modes |
| `particle_resolved_kernel_bins_number` | Number of kernel bins | Optional | Particle-resolved modes |
| `particle_resolved_kernel_bins_per_decade` | Bins per radius decade | `10` | Particle-resolved modes |

## Best Practices

1. **Match distribution type to particle builder:** Keep `distribution_type` consistent with how native `ParticleData` was constructed to avoid unintended kernel application.
2. **Use builders/factory for validation:** Let builders enforce turbulence units, fluid density, and charged-kernel selection; avoid manual instantiation when sharing configurations.
3. **Start with smaller `time_step` and use `sub_steps`:** Especially for particle-resolved or highly turbulent cases to reduce overshoot in collisions.
4. **Combine kernels deliberately:** Use `CombineCoagulationStrategy` when you need additive physics (e.g., Brownian + turbulent shear); ensure all strategies share the same distribution type.
5. **Keep parameters physical:** Validate dissipation rates, Reynolds lambda, and relative velocities against your experiment or CFD results before running long simulations.

## Limitations

- Dimensionless kernels are not implemented for combined, turbulent, or sedimentation strategies; use dimensional forms via `kernel`.
- All strategies in `CombineCoagulationStrategy` must share the same `distribution_type`.
- No built-in high-level orchestrator; you control the time loop and pipeline ordering.
- DNS parameterization assumes applicability of Ayala et al. (2008) fits; verify for extreme regimes.

## Related Documentation

- **Wall loss strategies**: [wall_loss_strategy_system.md](wall-loss.md)
- **Condensation strategies**: [condensation_strategy_system.md](condensation.md)
- **GPU direct example**: [gpu_coagulation_direct.py](../../studies/validation/coagulation/direct-coagulation/gpu_coagulation_direct.py)

## FAQ

### How do I choose between turbulent shear and turbulent DNS?

Choose by the process that brings droplets together. For small droplets carried
by the local fluid shear, the Saffman–Turner kernel uses the contact radius
and the shear scale derived from dissipation and kinematic viscosity. For
inertial droplets whose clustering and relative motion at contact matter,
the Ayala parameterization estimates both contributions. It also needs the
Taylor-microscale Reynolds number and a velocity offset in m/s. For droplets
settling in still air, use `relative_velocity=0.0`, as in the published
comparison. The kernel computes each size’s drift speed as
`abs(settling_velocity - relative_velocity)`. An offset equal to a size’s
settling velocity gives zero drift for that size, which the variance
calculation rejects. The model uses these drift speeds to calculate the
radial relative speed of a droplet pair. To judge the
fit for your droplet sizes and flow, follow the
[cloud-droplet collision comparisons](../../studies/validation/cloud-droplet-collisions/index.md).

### Which settling calculations should I rerun?

The turbulent DNS kernel uses `get_particle_settling_velocity_with_drag`.
Recompute speeds, drift and collision rates if a saved calculation used
the old drag switch and any terminal Reynolds numbers fell between 0.2
and 1 or clustered at 1. Use the diameter and speed through the fluid
to calculate $\mathrm{Re}=\rho_f D v/\mu$. For example, at 60 µm
diameter, particle and air densities of 2500 and 1.2 kg/m³, viscosity
of 1.8 × 10⁻⁵ Pa s and unit slip, the speed changes from 0.2500 to
0.2378 m/s. The default Stokes sedimentation calculation is unaffected.

For an isolated rigid sphere, Particula connects the
[approximate Stokes limit](https://particles.org.uk/particle_technology_book/chapter_5.pdf)
at Re = 0.2 to the [Schiller–Naumann correlation](https://ansyshelp.ansys.com/public/Views/Secured/corp/v271/en/cfx_thry/i1304903.html)
at Re = 1. Between these points it multiplies Stokes drag by
$(\mathrm{Re}/0.2)^p$, where $p=\ln(1.15)/\ln(5)$. This interpolation
matches both forces and keeps terminal speed increasing with diameter
at fixed densities and viscosity. It is a modeling approximation.
The separate switch at a slip-corrected Stokes Reynolds number of 0.1
still drops slip from the force balance and can reduce speed when the
slip factor exceeds one.

### Can I mix charged and turbulent effects?

Yes. Build charged and turbulent strategies with the same `distribution_type`, then sum them via `CombineCoagulationStrategy` (or factory `strategy_type="combine"`) to add their kernels.

### How does particle-resolved stepping differ from discrete bins?

The [particle-resolved step](#particle-resolved-coagulation) samples collision
pairs and merges their species masses and charges directly in `ParticleData`.
Discrete bins and continuous PDFs use gain and loss rates to update the
population in each bin.

## See Also

- [Wall Loss Strategy System](wall-loss.md)
- [Condensation Strategy System](condensation.md)
- [Dynamics overview](../../index.md)

## Dispersion and dielectric polarization

Select `van_der_waals` in the coagulation factory or construct
`VanDerWaalsCoagulationStrategy(distribution_type, hamaker_constant,
relative_permittivity)`. The constant is in joules for the material pair
across air. The second parameter is the common static relative permittivity.
The strategy uses signed numbers of elementary charges from the native state.
It supplies one complete thermal collision rate. Supported companions are
differential settling and turbulent shear. Adding another Brownian law
duplicates the thermal encounter and raises an error.

Discrete bins and radius PDFs retain their existing fixed composition and
prescribed charge per bin. For evolving charge distributions, resolved
collisions use actual slot pairs and merge their signed charges. The CPU
resolved path computes a dense pair matrix for exact bin bounds. It checks
the capture domain for every pair of distinct active slots, including slots
with identical material properties. To inspect that matrix for an active
population, pass `exclude_self_pairs=True` to the strategy’s `kernel`. The CUDA
resolved sampler uses tiled pair scans and equal positive counts per box.
[Pair calculation and measurements](../../studies/validation/coagulation/dispersion/van_der_waals.py) ·
[Theory and assumptions](../../theory/dynamics/interparticle-forces.md) ·
[Qualified ranges](../../studies/validation/coagulation/dispersion/index.md)
