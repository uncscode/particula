# React gas and particle materials in a resolved box

The [glyoxal chamber example](../../studies/literature/evaporation-and-uptake/glyoxal_chamber.py)
uses reversible condensation and particle chemistry to compare organic loss
and imidazole formation during a measured chamber dilution.

Use a version 2 mechanism to transform material inside resolved particles or
to consume a gas through irreversible reactive uptake. Every particle in a
box draws from its own box's shared gas. Homogeneous gas reactions, bulk
material reactions and uptake channels can run in the same coupled solve.
The [worked uptake and aging example](../../studies/examples/custom-processes/resolved_reactive_uptake.py)
starts from a complete aerosol and compares its history with a radius model.

## Describe the reactions and bind existing lanes

This mechanism deposits gas X as fresh material with a net collision
probability of 0.04. Fresh material becomes aged material at 0.35 s⁻¹.
The three reservoirs have the same molar mass. The synthetic element X
makes the elemental budget explicit.

```yaml
version: 2
basis: mol/m^3-phase
species:
  gas:X: {molar_mass_kg_per_mol: 0.04, elements: {X: 1}}
  particle:fresh: {molar_mass_kg_per_mol: 0.04, elements: {X: 1}}
  particle:aged: {molar_mass_kg_per_mol: 0.04, elements: {X: 1}}
reactions:
  - id: stick
    reactants: {gas:X: 1}
    products: {particle:fresh: 1}
    rate: {type: reactive_uptake, gamma: 0.04}
  - id: age
    reactants: {particle:fresh: 1}
    products: {particle:aged: 1}
    rate: {type: constant, k: 0.35, units: 1/s}
```

Save the mechanism as `aging.yaml`. Supply the actual material columns when
binding. Here column 0 holds an inert core. Gas names match exactly by
default. An optional `gas_overrides` mapping connects a mechanism gas ID to
a different simulation name.

```python
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver
from particula.dynamics.chemistry.resolved import ResolvedChemistry

mechanism = ReactionMechanism.load("aging.yaml")
bound = mechanism.bind_resolved(aerosol, {"particle:fresh": 1, "particle:aged": 2})
chemistry = ResolvedChemistry(bound, ChemistrySolver(rtol=1e-8, atol=1e-14))
chemistry.execute(aerosol, time_step=0.5)
```

All particle species require explicit molar masses (kg/mol). The binding
checks mass balance and checks elemental balance where all participating
compositions are supplied. Gas order, molar masses, material mappings and
densities belong to the binding identity. Rebind and prepare again when
reordering or relabeling material columns. Material storage is positional.
Relabeling equal-density columns is observable only through the mapping
supplied by the caller. New product columns must already exist, and may
start at zero mass. Resolved particle counts, charge and inactive slots
retain their values.

## Use statistical particles

For a statistical aerosol with dry columns `core`, `fresh` and `aged` in
that order, bind the same version 2 mechanism to the fitted state. Supply
the actual dry column positions. If water participates, its material index
is the number of dry columns. Liquid water contributes to volume at
1,000 kg/m³ even when it is chemically inert.

```python
from particula.dynamics.chemistry.statistical import StatisticalChemistry

binding = mechanism.bind_statistical(
    statistical_aerosol, {"particle:fresh": 1, "particle:aged": 2}
)
process = StatisticalChemistry(binding, ChemistrySolver(rtol=1e-8, atol=1e-14))
process.execute(statistical_aerosol, time_step=0.5)
```

Each distinct occupied endpoint of the fitted distribution keeps its own
composition. This matters when two reactants are concentrated in different
particles. Multiplying their average concentrations can overpredict how
often they react together. RK23 advances the weighted endpoints and their
shared gas directly, without drawing a new particle population. The number
of reaction sites can be much larger than the number of statistical rows.
The binding survives changes in occupancy. Rebind after changing dry species
order, material identifiers, densities or gas metadata.

Use float64 gas concentrations and a scalar molar absolute tolerance.
Reversible kinetic reactions approach equilibrium over time. The separate
`Equilibria` runnable rejects statistical inputs because it cannot assign
phase totals to weighted particles.

### Prepare statistical chemistry on a device

For a fixed outer interval, prepare one process on Warp CPU (`"cpu"`) or
CUDA. Start from the fitted initial state when comparing with the CPU
example above. The native binding needs no custom process registry.

```python
with process.prepare(statistical_aerosol, device="cuda:0", time_step=0.5) as owner:
    owner.capture()
    owner.step()
    owner.update_environment(temperature=301.0)
    saved = owner.checkpoint()

with process.resume(saved) as owner:
    owner.step()
    advanced = owner.snapshot()
```

On both Warp devices, a purely internal particle mechanism gives each
distinct endpoint an independent adaptive RK23 controller. These endpoints
can advance in parallel. They can take different internal steps from the
NumPy implementation, which uses one common error norm per box. A mechanism
with gas reactions or uptake always uses a shared controller per box.
This preserves competition for the finite gas supply. The shared solve
can be costly for a single parcel with many endpoints.

For gas-only kinetics use [`GasChemistry`](gas-chemistry.md) with RK23 or
ROS3. This leaves the particle distribution and its clock unchanged.
Gas-only preparation supports restart and forcing updates.

### Combine chemistry and condensation

Prepare `(chemistry | growth)` when the chemical products should be
available for growth in the same interval. Reverse the order to let
chemistry see the gas remaining after condensation. On Warp CPU and CUDA,
these processes share the current gas and weighted particle nodes. There
is no intermediate redraw. A particle clock advances once per complete
interval. A gas-only step leaves it unchanged.

The prepared sequence accepts at most one each of `GasChemistry`,
`StatisticalChemistry` and fixed-step `MassCondensation`. Particle chemistry
retains all distinct composition ranks and requires water in the final
material lane. Growth uses its configured flank resolution on those ranks.
Checkpoints require the original process order and material maps. Capture
on CUDA supports particle chemistry with growth. Leave capture off if
`GasChemistry` participates. For a cycle including birth or collisions, use a
[prepared statistical cycle](../gpu/prepared.md#coupled-statistical-cycles)
or [statistical CPU execution](../getting-started/recording-restart.md#statistical-cpu-cycles).

## Concentrations and uptake

For a bulk reaction, the instantaneous material volume is the sum of
$m_j/\rho_j$ over **all** constituents of each particle. At each trial stage
the concentration of species $j$ is $m_j/(M_j V_p)$ in mol/m³ of material.
The product of the molar rate density and $V_p$ is the reaction extent in
mol/s per physical particle. Use the same constant or Arrhenius fields and
per-order rate units as in the [gas mechanism guide](gas-chemistry.md).
Homogeneous gas reactions use mol/m³ of air.
A bulk reaction treats each particle as well mixed and does not refill a
dissolved gas from the air. In a cloud drop,
[that refill](../../theory/chemistry/aqueous-chemistry.md#theory-2.5.3-p23) supplies most of the
SO₂ that reacts.

### Choose the uptake probability

Each `reactive_uptake` channel consumes one gas molecule and adds its
declared particle products. For a well-mixed gas concentration $c_g$ in
mol/m³ of air, the [collision law](https://iupac-aeris.ipsl.fr/guides/NewHetIntroOct2009.pdf)
gives a channel extent of $\gamma_i\,\bar c\,\pi r^2 c_g$ in mol/s per
particle. The mean molecular speed is $\bar c=\sqrt{8RT/(\pi M_g)}$ in m/s
for temperature $T$ in K and gas molar mass $M_g$ in kg/mol.
The radius $r$ in metres follows the current material volume at each solver
stage, including liquid water in statistical particles.

Omit `diffusion_m2_per_s` when gas diffusion is negligible or when your
net `gamma` already includes it. A net probability measured for one drop size
may overestimate uptake by larger drops. To model this size dependence,
supply the gas diffusivity $D$ in m²/s at the prescribed conditions and use
a reaction probability **before gas diffusion losses**. This probability
still accounts for what happens after a molecule reaches the surface, as
[Section 2.5.4](../../theory/chemistry/aqueous-chemistry.md#theory-2.5.4-p28)
explains. For example, a synthetic rate with a 10% probability is

```yaml
rate: {type: reactive_uptake, gamma: 0.1, diffusion_m2_per_s: 1.2e-5}
```

All uptake channels for the same gas must omit $D$ together or specify
the same positive, finite value. It stays fixed as temperature changes.
For each gas, the probabilities must sum to $\Gamma=\sum_i\gamma_i\leq1$.
Binding uses `math.fsum` so reordering channels leaves this total unchanged.
With $D$ supplied, the same $\Gamma$ determines the reduction in surface
concentration shared by all channels for that gas.
Replace $\gamma_i$ in the collision law by

$$
\gamma_{i,\mathrm{net}} =
\frac{\gamma_i}{1+\Gamma\,(0.75+0.283\,\mathrm{Kn})/
[\mathrm{Kn}(1+\mathrm{Kn})]},\qquad
\mathrm{Kn}=\frac{3D}{\bar c r}.
$$

This is the Fuchs–Sutugin correction in
[Pöschl et al. (2007), Eq. 19](https://doi.org/10.5194/acp-7-5989-2007),
using Particula’s 0.283 in place of the rounded 0.28. Small particles
approach the collision rate. For large drops the combined extent approaches
$4\pi rD c_g$, with channel extents proportional to their probabilities.
The box loses gas at the sum of the same extents weighted by represented
counts and divided by box volume.

Explicit adsorption sites, thermal feedback, charge-changing reactions and
particle retirement require additional models. Condensation can run in the
same sequence. Map the condensable vapor
and the reactive gas to their intended physical pathways. In the qualification
case, condensation grows the particle with one vapor before a different gas
reacts on the increased surface area.

## Run, record and resume

RK23 advances a common trial state for gas and every active particle in
each box. Gas absolute tolerance is mol/m³ of air. For a particle it is
mol/m³ of that particle's **initial volume in the current process interval**.
That fixed numerical scale preserves meaning near a zero product inventory.
Physical volume and reaction rates are recomputed at every stage.

When two fast conversions cancel, check the loss of the precursor and the
gain of each trace product separately. For example, equal constant rates
for A → C and C → A leave only A → D at first-order rate $k$. With equal
molar masses and initial A concentration $c_A$, both the loss of A and the
gain of D over time $t$ should equal `-c_A * np.expm1(-k * t)` in kg/m³.
C should stay constant. Reordering the reactions or setting both constant
rates to zero gives a useful check on the result.

At each RK23 stage, NumPy combines the signed rates for each gas with
`math.fsum`, including any uptake alongside homogeneous reactions. If an
intermediate sum overflows, it sums that gas's finite float64 contributions
exactly as fractions and rounds once. Warp groups homogeneous rates by gas
and takes opposing terms when available to avoid intermediate overflow.
It combines partial sums from largest to smallest. If a subtotal exceeds
the overflow midpoint, Warp compares its excess and the remaining terms
with the threshold in the original units. Even the smallest subnormal
term can put the result just below the midpoint, where it rounds to the
largest finite magnitude. An exact tie overflows. Warp subtracts uptake
afterwards.

A nonfinite derivative rejects the trial. Near the float64 limit, NumPy
and Warp reference mode can also reject a finite derivative because an
RK23 stage multiplies the rate before dividing by the coefficient's
denominator and applying the time step. Optimized Warp uses precomputed
coefficients for those stages. Particle reactions still accumulate in
mechanism order, so a weak particle rate can round away before larger
terms cancel.

NumPy and Warp also retain the signed rounding error when adding an accepted
RK23 increment to a gas inventory. The same correction applies to resolved
bulk reactions and, with uptake, to particle inventories in both resolved
and statistical chemistry. Statistical particle endpoints without uptake
have no such correction. A large reactant can lose less than half a float64
spacing per step while a product grows from zero. Carrying the error into
the next update lets those losses accumulate within a process interval
(compensated summation, Knuth, *The Art of Computer Programming*, vol. 2,
§4.2.2). Rejected trials leave the retained errors unchanged.

Every time the solver writes gas concentrations and particle masses back
to storage, it resets these errors. This happens after each of the
`sub_steps` in `execute` and after every prepared step. A small gas loss
can round away entirely. Even when each interval transfers many times
the spacing between adjacent float64 concentrations, repeated rounding
in the same direction can bias the total transfer.

To check convergence, run the same duration with different intervals
between these writes. Keep `max_step` fixed and small enough to resolve
the kinetics. Preserve every required forcing change and process boundary.
Compare gas loss and particle gain separately across runs. For uptake
alone, gas loss in kg/m³ should match the sum of per-particle product
gains weighted by counts and divided by box volume.

When gas conversion competes with uptake, check the gas species and
deposited mass separately. NumPy and Warp use the same
[RK23 midpoint check](gas-chemistry.md#integration-failure-and-restart)
to detect cancellation near one decay lifetime. For a sequence of gas
chemistry followed by uptake, keep that process order in the reference
calculation. Simultaneous reactions can give a different product split.

Use `CPUSimulation` for NumPy recording and checkpointing. Register the
resolved adapter to prepare CUDA. A prepared owner retains rates, trial
states and the shared inventory on its device.

```python
from particula import ProcessRegistry
from particula.dynamics.chemistry.resolved_adapter import ResolvedChemistryAdapter

registry = ProcessRegistry()
registry.register(ResolvedChemistry, ResolvedChemistryAdapter())
with chemistry.prepare(aerosol, device="cuda:0", time_step=0.5,
                       process_registry=registry) as sim:
    sim.capture()
    sim.step()
    saved = sim.checkpoint()
with chemistry.resume(saved, process_registry=registry) as restored:
    restored.step()
    result = restored.snapshot()
```

For resolved **bulk-only** mechanisms, register
`ResolvedChemistryAdapter(independent_bulk=True)` to parallelize adaptive
integration across particles. The default keeps a common controller per
parcel. Independent controllers require extra workspace per particle and
reject mechanisms with a shared gas reaction or reactive uptake. Restore
a checkpoint with the same adapter setting.

CUDA capture is optional. Each replay can take a different number of adaptive
trials inside the fixed launches. The checkpoint records accepted and rejected
trial counts under `work_counts`, per box by default or per slot with
independent controllers. The 256 MiB scratch limit covers stage vectors,
geometry, rate arrays and any per-slot forcing and inert gas workspace.
Resolved mechanisms use two float64 vectors for accepted and trial
rounding errors. Each spans only the gas components for gas-only mechanisms
and all components for bulk reactions or uptake. Homogeneous gas reactions
also require two float64 values per reaction per box for fluxes and partial
sums.
If preparation exceeds the budget, the error reports the required bytes.
A failed interval signals device code 110, and an invalid initial geometry
or rate signals 111. Concentrations and masses publish together only after
all boxes finish.
[Qualification, costs and limitations](../../studies/validation/condensation/resolved-chemistry.md)

## Differentiate a candidate mechanism through a seeded chamber

For a fixed network, `SeededChamber` combines constant first- or second-order
gas and particle reactions, reversible gas exchange, deterministic wall loss,
and a finite-width size response. Use this concrete inverse model to ask how a
change in precursor dose, a reaction rate, or product volatility affects a
measured channel at a particular time. Supply a native mechanism with declared
molar masses, particle densities in kg/m³, seed **volume** fractions, and the
particle species that contribute to suspended organic mass. Each
`VaporExchange` pairs the same compound in gas and particle phases, with
diffusivity in m²/s and mean free path in m. Exchange assumes ideal mole
fraction activity, a flat interface, and unit mass accommodation.

For a configured `chamber`, the following call uses observations at the
instrument sample times in seconds. In this example the mechanism has two
gases, two first-order reactions, and one exchanging compound. Replace the
control values with those for the experiment being fitted.

```python
from particula.dynamics.chemistry.observations import ObservationSeries
from particula.execution.inverse_chemistry import simulate_chamber

series = ObservationSeries.create(sample_times, measured_values, covariance)
fit = simulate_chamber(
    chamber, sample_times,
    dose=[1e-7, 1e-9],       # mol/m³ of air, sorted gas-species order
    rates=[0.5, 0.2],        # native reaction order; both s⁻¹ here
    saturation=[2e-8],       # mol/m³, in VaporExchange order
    seed=[1e10, 1e-7, 1.4, 0.04],
    max_step=0.05, device="cuda:0", observations=series, gradient=True,
)
dose_gradient = fit.gradients["dose"]
```

The seed controls are initial total number concentration (m⁻³), median
diameter (m), geometric standard deviation, and deposition rate at 100 nm
(s⁻¹). Equal-number cohorts sample the initial lognormal size distribution.
The synthetic deposition law scales inversely with particle diameter. Deposition
removes cohort weight and records lost material in the wall inventory.

Rows of `fit.predictions` follow observation times. Columns give each selected
vapor in kg/m³ in `measured_gases` order, suspended organic mass in kg/m³,
then number per bin in m⁻³ including underflow and overflow. A Gaussian
response in natural-log diameter spreads each cohort across bin edges specified
in metres. Supply measurement covariance in these channel units, either shared
across times or separately per time. Use NaN for an unavailable channel and
omit an exactly dependent total. At each time the observed covariance block
must be positive definite. The likelihood treats different times as independent.

`fit.loss` is the Gaussian negative log likelihood. The four entries in
`fit.gradients` give its derivatives by dose, rate, saturation concentration,
and seed control in their input order. To fit vapor alone or a subset of size
channels, mask the other columns. Choose `device="cpu"` for Warp CPU.
The fixed-step midpoint solve lands on each sample time. Refine `max_step`
when a stage leaves the physical domain and check both predictions and
derivatives under refinement. The [coupled qualification and reproduction
commands](../../studies/validation/chemistry/simba-discovery/index.md)
describe the independent CPU reference, CUDA and Warp CPU checks, and
the synthetic validity range.
