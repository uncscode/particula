# Wall Loss Strategy System

A falling particle count in a chamber can come from deposition, dilution or
coagulation. In a wall-loss-only run, track the number remaining at each radius.
Wall loss can shift the size distribution even when each surviving particle
keeps its mass. The [spherical chamber example](../../studies/examples/particle-processes/wall-loss/spherical_wall_loss_strategy.py)
shows the total number and remaining spectrum together.

## Distinguish deposition from dilution

Three calculations can give the same initial rate of −100 particles per
cubic metre per second. For a settling speed of 10⁻⁴ m/s and zero mixing,
choose a sphere of radius 0.75 m and a box of height 1 m. In both cases
the horizontally projected area divided by volume is 1 m⁻¹.
Compare these settling limits with
[clean-air dilution](dilution.md) at the same frequency. Collect each
query separately to see why the references differ.

```python
from particula import citations, dynamics

number = 1e6  # particles/m³
with citations.collect() as sphere:
    ks = dynamics.get_spherical_wall_loss_coefficient(0.0, 5e-6, 1e-4, 0.75)
with citations.collect() as box:
    kb = dynamics.get_rectangle_wall_loss_coefficient(
        0.0, 5e-6, 1e-4, (1.5, 2.0, 1.0)
    )
with citations.collect() as air:
    frequency = dynamics.get_volume_dilution_coefficient(3.0, 3e-4)
    rate = dynamics.get_dilution_rate(frequency, number)

print(-ks * number, -kb * number, rate)
for run in (sphere, box, air):
    print(run.cite())
```

Both wall reports cite [Crump and Seinfeld](https://doi.org/10.1016/0021-8502(81)90036-7)
with different equation locators. Only the sphere includes the stirred
reactor comparison. The dilution report cites Persily’s tracer balance
and carries no wall credit.

These direct coefficient calls take diffusivity and settling speed as
inputs. The spherical and rectangular `_via_system_state` helpers and
their neutral rate queries also credit the default air and particle slip
calculations. A mean free path that rounds to zero earns no path credit.
Mobility contributes when the product of eddy mixing and Brownian
diffusivity is positive.
The upright cylinder coefficient is available from
`particula.dynamics.properties.wall_loss_coefficient`. The exact dilution
step in `particula.dynamics.dilution` takes a frequency as given.

This CPU coverage applies to finite, nonempty native queries. Strategy
execution, charged corrections, coupled films and CPU statistical survival
remain outside it. [Warp statistical loss](../gpu/support.md#cite-a-statistical-loss-step)
has separate evidence for accepted steps. The reports do not certify that
a well-mixed chamber model applies to a particular experiment.

## Complete direct-process context

For a Warp calculation, [choose the direct wall-loss inputs](../gpu/direct/dilution-and-wall-loss.md#direct-gpu-wall-loss)
and retain the random-number state between resolved steps. The
[explicit-transfer sequence](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py)
applies dilution immediately before wall loss. To measure deposition alone,
compare the population immediately before and after the wall-loss call.
See [prepared GPU simulations](../gpu/prepared.md) for supported runnable configurations.

## Overview

The wall loss strategy system lets you model particle deposition onto chamber walls using the same object-oriented patterns as condensation and coagulation. Instead of calling standalone rate functions, you work with strategy objects that operate on native `ParticleData`, support multiple distribution types, and expose a consistent `rate` / `step` interface.

This feature is built around user-facing APIs exposed via `particula.dynamics`:

- `WallLossStrategy` – abstract base class for wall loss models.
- `SphericalWallLossStrategy`, `RectangularWallLossStrategy`, and
  `CylindricalWallLossStrategy` model neutral deposition.
  `ChargedWallLossStrategy` adds electrostatic terms for spherical and
  rectangular chambers. The [coupled strategies](#choosing-a-strategy-and-backend)
  support uniform horizontal fields in all three geometries. Each strategy has a
  corresponding unit-aware builder.
- `WallLossFactory` – factory for selecting a wall loss geometry by name with
  builder defaults.
- `WallLoss` runnable – delegates to a wall loss strategy on `Aerosol`, splits
  `time_step` across `sub_steps`, and delegates native positivity validation to the strategy.

<span id="native-cpu-strategy-contract-v030"></span>

## Native CPU strategy contract

The built-in wall-loss strategies accept explicitly tagged, single-box
`ParticleData` directly. Configuration
remains on the strategy. Each coefficient, rate and step call revalidates the
current representation, physical state, environment, geometry and field values.
Strategy and particle distribution types must agree. Facade execution has
been removed; population-based entry points require native `ParticleData`.
Native runnables retain the held containers; see the composed examples below.

Charged coefficients read the current particle charge arrays. For independent
array calculations, use `compute_coefficient_from_arrays` with explicit charge.
The charge-free `loss_coefficient_for_particles` interface assumes neutral
particles and does not inherit charge from earlier calls.

| Representation | Stored population | Rate measure | Native step |
|---|---|---|---|
| Discrete PMF | Count per bin | m⁻³ s⁻¹ | Forward Euler loss at fixed represented air volume |
| Radius PDF | Represented dN/dr, m⁻¹ | m⁻⁴ s⁻¹ | Forward Euler loss at fixed represented air volume, integrated on `radius_grid` for inventories |
| Particle resolved | Counts at positive physical V | Count/V per second, m⁻³ s⁻¹ | Bernoulli survival of each weighted representative |

Both `rate` and `loss_rate` return signed rates, with negative values for
loss. For the total number rate in m⁻³ s⁻¹, use `rates.sum()` for discrete
bins or resolved slots. For a radius PDF, use
`np.trapezoid(rates, particle.radius_grid)` so each interval contributes
according to its width in metres, even on a nonuniform grid.

Density steps preserve per-particle mass and charge and publish only the
population update. A negative or nonfinite Euler proposal rejects before
mutation; use a smaller timestep. No exponential deterministic solver or
concentration clipping is introduced. The original charged strategy retains
image-charge enhancement at zero potential and its additive drift term.

Resolved survival uses `p = exp(-k * time_step)`. Unequal positive counts are
supported: a representative either retains its entire raw count or is removed.
Changing V changes density accounting, not its per-particle survival hazard.
The existing neutral CPU helper draws for positive-radius slots, including
unoccupied material carriers; charged CPU removal draws for occupied
positive-radius slots. Native zero-time and wholly unoccupied calls perform
validation but draw nothing. Rejections after a draw do not roll back RNG state.

Removed occupied slots have their counts, species masses and charge cleared,
so removed slots satisfy the fixed-slot activation contract. Surviving and
untouched inactive storage is preserved; the operation does not repair
pre-existing inactive material. The current approach clears removed slots without changing the CPU Bernoulli law.
GPU removal also clears charge, with its own RNG lifecycle.

Steps preserve the container and primary array identities. Preflight rejects
unwritable destinations and aliases with protected state or array-backed
geometry/field configuration. Density, volume and the PDF radius grid remain protected. Binned calls also
protect masses and charge; resolved removal additionally writes both. Independent tests
account for removed species and weighted charge, rather than requiring a sink
process to conserve its remaining inventory.

Both CPU strategy suites must be run explicitly, in separate invocations:

```bash
pytest particula/dynamics/tests/wall_loss_strategies_test.py -q --no-cov
pytest particula/dynamics/wall_loss/tests/wall_loss_strategies_test.py -q --no-cov
pytest particula/dynamics/tests/native_wall_loss_test.py -q --no-cov
```

The adjacent `wall_loss/tests` directory is excluded from recursive discovery;
the full package runner cannot substitute for its explicit check.

## Key Benefits

- **Consistent dynamics workflow**: Use the same strategy-based API (`rate`, `step`, `distribution_type`) as for condensation and coagulation.
- **Builder/factory parity with validation**: Configure wall loss using the same unit-aware builder and factory patterns as other dynamics modules, with built-in checks for geometry and distribution types.
- **Direct integration with ParticleData**: Apply wall loss directly to particle distributions without writing glue code.
- **Extensible wall loss models**: Add new chamber geometries or wall loss models as additional `WallLossStrategy` implementations.

## Who It's For

This feature is designed for:

- **Chamber simulation users**: Running time-dependent simulations where wall deposition competes with processes like condensation, coagulation, and dilution.
- **Model developers**: Implementing new wall loss parameterizations while reusing particula's particle and dynamics infrastructure.
- **Experiment interpreters**: Matching chamber experiments with simulations that treat wall loss as a first-class process.

## Capabilities

### Unified wall loss API in `particula.dynamics`

Wall loss is exposed alongside other dynamics components:

```python
import particula as par

# Abstract interface (not instantiated directly)
par.dynamics.WallLossStrategy

# Concrete chamber implementations
par.dynamics.SphericalWallLossStrategy
par.dynamics.RectangularWallLossStrategy

# Builder and factory API (also re-exported via particula.dynamics.wall_loss)
par.dynamics.SphericalWallLossBuilder
par.dynamics.RectangularWallLossBuilder
par.dynamics.WallLossFactory
```

All wall loss strategies share a common shape:

- Initialize with physical parameters (e.g., wall eddy diffusivity, chamber
  radius).
- Call `rate(particle, temperature, pressure)` to compute instantaneous loss
  rate.
- Call `step(particle, temperature, pressure, time_step)` to advance the
  system.

#### Let nonspherical grains settle more slowly

For a dust grain, use the radius of a sphere with the same volume. Set
`shape_factor=1.4` on a native CPU wall-loss strategy if the grain feels
1.4 times the drag of that sphere at the same speed. This illustrative
[dynamic shape factor](https://doi.org/10.1080/027868290903907) divides
the Stokes settling speed by 1.4. The model assumes spherical diffusion
and electrical mobility even for these grains. Dividing the total loss
coefficient by 1.4 would therefore give a different result.

All built-in chamber geometries accept `shape_factor`, as do the wall-loss
rate and system-state coefficient helpers. Builders provide
`set_shape_factor(...)` and factories take the same `shape_factor` key.
Use a finite value of at least one, or a 1D array with one entry per
discrete bin or PDF node, including empty bins. Batched CPU runs use the same
array for each box. Factors stay with bin positions as the population evolves.
Resolved and statistical particles require a scalar because their slots
can change. For CPU restart, keep both the values and the
scalar or array form of non-unit factors. Prepared Warp execution
requires spherical settling (`shape_factor=1`, the default).

For larger grains, see the [finite-Reynolds-number options](coagulation.md#settling-of-nonspherical-particles).
Wall loss uses the Stokes law at all sizes.

#### Use a measured mobility diameter for soot

Keep the material density when you know both particle mass and mobility
diameter. For example, [Song et al. (2022), Table 2](https://doi.org/10.5194/amt-15-3513-2022)
report 2.17 fg at 250 nm. With an assumed material density of 1800 kg/m³,
the same mass fills a sphere only 132 nm across. Entering 265 kg/m³ as
the material density would reproduce the measured mobility at this size
but inflate the volume used for condensation by a factor of 6.8.

Give the neutral wall strategy a mass–mobility relation. This example
uses an illustrative exponent of 2.3. The measurement anchors the curve
at 250 nm regardless of that choice.

```python
import particula as par

soot = par.particles.create_resolved_particle_data(
    masses=[[2.17e-18], [2.17e-18]], density=1800.0, volume=1e-6
)
law = par.dynamics.MassMobility(
    reference_mass=2.17e-18, reference_diameter=250e-9, exponent=2.3
)
wall = par.dynamics.SphericalWallLossStrategy(
    wall_eddy_diffusivity=0.1, chamber_radius=1.0,
    distribution_type="particle_resolved", mobility_diameter=law,
)
print(wall.loss_coefficient(soot, 298.15, 101325.0)[0])  # s⁻¹
print(2e9 * soot.radii[0, 0])  # material diameter in nm
```

At 298.15 K and 101325 Pa, the loss coefficient falls from
1.26555 × 10⁻⁵ s⁻¹ for the default compact sphere to 7.69130 × 10⁻⁶ s⁻¹.
The material diameter stays at 132 nm. Diffusion and Stokes settling use
the drag of the 250 nm sphere. Settling retains the particle's mass and
neglects buoyancy. Keep `shape_factor=1` to avoid correcting drag twice.

Each evaluation uses $D_m = D_0 (m/m_0)^{1/x}$ with reference diameter
$D_0$ in metres, reference mass $m_0$ in kilograms and exponent $x$.
Supply positive finite scalars. The current total mass $m$ includes all
species and water per particle, independent of the represented count.
One law applies across all boxes and compositions. Check it over the
full mass range, including daughters and coated particles. Growth can
change morphology, and the model does not predict restructuring.
Record the calibration range and cite the measurements and exponent
yourself. Particula's automatic citations omit the source of this
user-supplied relation.

Spherical, rectangular and cylindrical neutral CPU strategies accept
`mobility_diameter`, including statistical wall loss. Builders accept
`set_mobility_diameter(law)` and factories take the same keyword.
Charged walls, coupled electric films and prepared Warp runs do not
support this option. Supply the same calibration on CPU restart.
Pass it separately to [Brownian coagulation](coagulation.md#brownian-mobility-for-open-aggregates).
Material volume, composition and condensation continue to use the
original particle data.

#### Charged wall loss support

`ChargedWallLossStrategy` augments neutral wall loss with image-charge and
optional electric-field drift effects. Configure it via
`ChargedWallLossBuilder` or directly:

```python
charged_wall_loss = par.dynamics.ChargedWallLossStrategy(
    wall_eddy_diffusivity=1e-3,
    chamber_geometry="spherical",
    chamber_radius=0.5,
    wall_potential=1.0,        # volts (optional)
    wall_electric_field=25.0,  # V/m (optional drift term)
    distribution_type="discrete",
)
```

##### Check the image multiplier before using a loss rate

**The image multiplier has no established range of physical validity.**
Both the CPU strategy and Warp `mode="charged"` multiply the entire neutral
coefficient by

$$
F=\exp\!\left[\min\!\left(50,\frac{z^2 e^2}{8\pi\epsilon r k_B T}\right)\right].
$$

Here $r$ is particle radius, $ze$ is charge, $\epsilon$ is the fixed air
permittivity and $k_B T$ is thermal energy. The exponent uses the magnitude
of the contact energy of two identical particles in thermal units. The cap
limits the exponential numerically. Neither quantity describes how quickly
particles reach the wall. Zero applied field leaves $F$ unchanged.

[McMurry and Rader (1985)](https://doi.org/10.1080/02786828508959054)
distinguish distance-dependent image attraction from drift in an applied
field in Eqs. (4)–(5). They neglect the image term in their chamber
calculation. [Chen and Lai (2004)](https://doi.org/10.1016/S0021-8502(03)00383-5)
include image drift within the transport layer. Neither paper establishes
the contact multiplier above.

For a quick check, compare the enhanced diffusion-only film speed
$F\,2\sqrt{k_e D_B}/\pi$ with $\sqrt{k_B T/(2\pi m)}$. Here $k_e$ is the
wall mixing parameter, $D_B$ the Brownian diffusivity and $m$ the mass of
one particle. The second speed is the incident flux per unit concentration
for an isotropic Maxwellian at a perfectly absorbing plane. This benchmark
excludes external forces, settling and near-wall concentration changes.
Those effects can change the flux, so the benchmark only flags cases
that need scrutiny.

The CPU emits a `RuntimeWarning` if any evaluated particle with $F>1$
exceeds this benchmark, including empty fixed bins with a defined radius.
The check runs before adding field drift and leaves the coefficient unchanged.
Warp does not issue this warning. A quiet calculation does not validate $F$.

For example, construct a sphere with twice the volume and charge of a
2 nm radius, singly charged particle. This gives $r=2.52$ nm and $z=2$
without assuming a collision frequency. At 1000 kg/m³, 298.15 K and
101325 Pa, with $k_e=10^{-3}$ s⁻¹, a 0.5 m radius chamber and no field
or wall potential, the coefficient rises from $5.52\times10^{-5}$ s⁻¹
for zero charge to $1.12\times10^{15}$ s⁻¹. The equivalent flux per unit
concentration $kV/A=kR/3$ is $1.87\times10^{14}$ m/s against a thermal
benchmark of 3.13 m/s. This flux ratio does not measure particle speed.

An independent scale check uses a perfectly conducting plane, a steady
absorbing layer with diffusivity $D_B+k_e x^2$ at distance $x$ and no
settling. Image drift toward the wall is $D_B b/x^2$, with
$b=(ze)^2/(16\pi\epsilon_0 k_B T)$. For an absorbing wall and unit
concentration far away, the steady flux is the inverse resistance

$$
I=\int_0^\infty
\exp\!\left[-\int_x^\infty
\frac{D_B b}{y^2(D_B+k_e y^2)}\,dy\right]
\frac{dx}{D_B+k_e x^2}.
$$

For $x\ge X$, the inner integral is at most $b/X$. Discarding the
region $x<X$ gives a lower bound on $I$ and an upper bound on speed of
$\exp(b/X)/[\pi/(2\sqrt{k_e D_B})-X/D_B]$ for positive denominator.

The independent check uses rounded air properties, a mean free path of
68 nm and a dynamic viscosity of $1.84\times10^{-5}$ Pa·s. With the
Cunningham slip correction, these give $D_B\approx2.13\times10^{-7}$ m²/s.
Particula's air properties at the same temperature and pressure give
$D_B\approx2.09\times10^{-7}$ m²/s. At $X=50$ µm, the respective upper
bounds are $9.33\times10^{-6}$ and $9.23\times10^{-6}$ m/s. Both are below
$10^{-5}$ m/s. This comparison assumes a plane and an infinite layer.
It does not supply a replacement coefficient for a chamber.

Check the full range of radii and charges reached during a run, including
after growth or charge addition. Reassess affected losses against measured
deposition or a suitable transport model. Rerun dependent results if the
model changes. A shorter step can prevent negative counts while leaving
the same unsupported loss rate.

##### Applied field drift

This strategy and Warp `mode="charged"` use **no-slip Stokes drift**.
The signed velocity is $v_E = z e E/(3\pi\mu D)$, where $z$ is the signed
charge number, $e$ the elementary charge, $E$ the resolved field, $\mu$
the gas viscosity and $D$ the particle diameter. The field includes the
wall potential divided by the chamber radius or shortest box dimension.
The model divides $v_E$ by that same length and adds it to the
image-enhanced neutral coefficient, with a lower bound of zero on the sum.
At fixed temperature the drift is independent of pressure. Diffusion and
settling still depend on pressure, so the total loss can change.

Omitting the [Cunningham slip correction](../../theory/properties/electrical-mobility.md#theory-3.6.3-eq1)
underestimates the drift speed by a factor of $C$. Consider a 100 nm
diameter particle with charge $+e$ in air at 298.15 K and 3000 V/m.
In a 1 m cube at zero wall potential, subtract the zero-field coefficient
at each pressure from the corresponding field-on coefficient and multiply
by 1 m to isolate the drift.

| Pressure (Pa) | No-slip speed (µm/s) | $C$ | Slip-corrected speed (µm/s) |
| ---: | ---: | ---: | ---: |
| 101325 | 27.76 | 2.90 | 80.61 |
| 10132.5 | 27.76 | 22.6 | 627.6 |

The factor applies only to drift speed. For slip-corrected drift, use the
[coupled strategies](#choosing-a-strategy-and-backend) when their assumptions
fit the chamber. They combine drift and diffusion in perfectly absorbing
wall films under a uniform horizontal field and exclude image forces and
wall potential.

### Wall loss in an upright cylindrical chamber

Use `CylindricalWallLossStrategy` or select `"cylindrical"` with
`WallLossFactory`. Set the internal `chamber_radius` and `chamber_height`
in metres and the near-wall eddy diffusion coefficient
`wall_eddy_diffusivity` in s⁻¹. The strategy describes a closed, upright
circular cylinder with well-mixed air outside thin wall boundary layers.
Brownian and turbulent transport contribute to deposition at the curved wall,
and settling redistributes losses between the floor and ceiling. The
coefficient follows the surface integral in
[Crump and Seinfeld (1981), equation 31](https://thesis.library.caltech.edu/3500/3/crump-jg_1983.pdf#page=43).

### Runnable entry point: `WallLoss`

`WallLoss` is a `RunnableABC` implementation exported as `par.dynamics.WallLoss`.
It operates on an `Aerosol` in the runnable pipeline, delegates `rate` and
`step` to the provided wall loss strategy, splits `time_step` across any
`sub_steps`, rejects negative native Euler proposals, and
works with the built-in strategies across all supported CPU distribution
types.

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

wall_loss_strategy = par.dynamics.SphericalWallLossStrategy(
    wall_eddy_diffusivity=1e-3,
    chamber_radius=0.5,
    distribution_type="discrete",
)
wall_loss = par.dynamics.WallLoss(
    wall_loss_strategy=wall_loss_strategy,
)

# Sub-steps split time_step; native negative proposals reject.
aerosol = wall_loss.execute(
    aerosol,
    time_step=60.0,
    sub_steps=240,
)

# Chain with another runnable in a single pipeline
coagulation = par.dynamics.Coagulation(
    coagulation_strategy=par.dynamics.BrownianCoagulationStrategy(
        distribution_type="discrete",
    ),
)
combined = coagulation | wall_loss
aerosol = combined.execute(aerosol, time_step=60.0, sub_steps=240)
```

### Return settled particles to the air

Use `SurfaceParticleExchange` on the CPU when deposited grains can return
to the same well-mixed box. Give it a deposition coefficient and a return
rate for each discrete bin, both in s⁻¹. For settling alone, multiply the
fall speed in m s⁻¹ by the floor area in m² and divide by the air volume in
m³. For wall deposition, use the strategy's positive `loss_coefficient`.
Running `WallLoss` as well would count that deposition twice.

Here a closed spherical chamber starts with clean walls. Reuse the strategy,
gas and environment above. The return rate is illustrative. Check that each
bin keeps its total count as grains move between air and wall.

```python
radius = 0.5  # chamber radius in m
area = 4 * np.pi * radius**2
volume = area * radius / 3
sample = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete", volume=volume,
)
chamber = par.Aerosol(particles=sample, gas=gas, environment=environment)
down = wall_loss_strategy.loss_coefficient(sample, 298.15, 101325.0)
exchange = par.dynamics.SurfaceParticleExchange(
    surface_area=area,
    initial_stock=np.zeros_like(down),
    deposition_rate=down,
    return_rate=np.full_like(down, 1e-5),
)
initial = sample.population.copy()
for _ in range(3):
    exchange.execute(chamber, time_step=600.0)
    on_wall = area * exchange.surface_stock
    np.testing.assert_allclose(
        sample.population + on_wall, initial, atol=0, rtol=1e-12,
    )
```

`population` already counts grains in the box. Divide by `volume` for
grains m⁻³. The process reports `rate(chamber)` in grains m⁻³ s⁻¹ and
`surface_stock` as a detached array in grains m⁻², both shaped
`(boxes, bins)`. Reuse the process to carry the stock forward. For a batch,
supply a separate initial stock row for each box and keep the row order
fixed. All boxes share the area and coefficients. Even empty airborne bins
need a positive mass per grain. The first positive step fixes each bin's
component masses, material densities and charge so returning grains retain
their composition. A later change to any of those properties will cause
the next exchange to fail.

Use one instance per simulation, directly with `execute` or in a
`RunnableSequence`. The surface stock belongs to the process. To continue
from saved airborne data, save `surface_stock` alongside it and pass that
array as `initial_stock` with the same bins, area and rates. CPU checkpoint
and prepared GPU execution do not support this process.

The step solves [Equation 5.4.3.1](../../theory/dynamics/surface-reservoirs.md#theory-5.4.3-eq1)
with constant rates and the primary source off. To include clean-air
exhaust, set `ventilation_rate` to the flow divided by volume in s⁻¹.
Only airborne particles leave. Gas stays unchanged. Leave this rate at zero
if a separate dilution process already removes those particles.

## Direct GPU charged wall loss

The GPU boundary is a low-level, caller-managed fixed-capacity slot operation. It is
not an extension of `WallLoss`, does not create a runnable, and does not
transfer data between CPU and Warp. Import only the direct step from the kernel
package; the configuration intentionally remains a concrete-module import:

```python
from particula.gpu.kernels import wall_loss_step_gpu
from particula.gpu.kernels.wall_loss import NeutralWallLossConfig

config = NeutralWallLossConfig(
    geometry="spherical",
    wall_eddy_diffusivity=1e-3,  # s^-1
    chamber_radius=0.5,  # m
    mode="charged",
    wall_potential=-1.0,  # V
    wall_electric_field=25.0,  # V/m; signed spherical scalar
)
```

The direct boundary supports only `particle_resolved` storage. Its SI inputs
are the near-wall eddy diffusion coefficient [s⁻¹], chamber lengths [m],
temperature [K], pressure [Pa], time [s], signed wall potential [V], and
electric field [V/m]. A spherical configuration requires a positive radius and
no dimensions. A rectangular configuration requires exactly three positive
dimensions and no radius. Its charged mode requires a caller-owned,
same-device `wp.float64` electric field vector shaped `(3,)`.
For a neutral or coupled cylinder, set `geometry="cylindrical"`, `chamber_radius`, and
`chamber_height`. The neutral kernel uses the same surface-to-volume factors
as a square chamber of side equal to the cylinder diameter and the same height.

For charged spherical execution, the signed scalar field is preserved and the
signed potential-derived field is added. For charged rectangular execution,
the three field components are reduced to their Euclidean magnitude before the
signed potential-derived field is added; individual component signs do not
select a drift direction. Nonzero-charge slots use image-charge enhancement
and field drift, including image-charge enhancement when `wall_potential=0`.
Charged zero-charge slots use the exact neutral coefficient and RNG path.

Callers own `WarpParticleData.charge`, device placement, explicit CPU-to-Warp
transfer, synchronization, and any optional persistent `(n_boxes,)` `wp.uint32`
RNG sidecar. Successful positive-time calls mutate the supplied fixed-capacity
particle container in place and return that same container. Selected removed
slots have every mass lane, concentration, and charge cleared; surviving,
unselected storage retains its capacity and other fields. Rejected preflight
calls do not mutate caller-owned particle or RNG state. Rollback is not
promised after a mutation kernel launches.

Native tagged inputs use resolved raw counts, including unequal positive
weights, with positive physical box volumes. The removal probability is
`1 - exp(-k * time_step)` for each eligible representative; surviving counts
are unchanged. Removed species inventory is `sum(mass * count)` and its
concentration is that inventory divided by box volume. No volume factor is
introduced into the per-particle wall-loss coefficient. Native preflight
rejects occupied zero-mass slots, unrepresentable derived geometry/count
density, noncontiguous storage, and overlapping writers or protected inputs.
Explicit resolved population metadata is required at direct, prepared, and
selected-box boundaries. Untagged and PMF/PDF inputs reject before payload
access, including zero-duration calls.

The private prepared boundary freezes array references and scalar arguments.
Its enqueue performs no host setup or transfer, but the frozen kernel's
`initialize_rng=True` flag still requests a reset on each eligible launch.
For persistent replay, supply initialized caller-owned RNG state and prepare
with `initialize_rng=False`. Zero-time and wholly inactive calls do not advance
or reset supplied words. Native resident dispatch uses explicit resolved
metadata and session-owned continuation streams; see the
[resident walkthrough](https://github.com/uncscode/particula/blob/main/docs/studies/tutorials/working-with-gpu/resident/gpu_resident_multi_timestep.py). Direct
caller-owned RNG and resident lifecycle ownership are distinct boundaries.

Warp CPU is the baseline when Warp is installed. CUDA is optional and the
focused suites skip cleanly when it is unavailable:

```bash
pytest particula/gpu/dynamics/tests/wall_loss_funcs_test.py -q -Werror
pytest particula/gpu/kernels/tests/wall_loss_test.py \
  particula/gpu/kernels/tests/wall_loss_parity_test.py \
  particula/gpu/kernels/tests/wall_loss_native_test.py -q -Werror
```

Direct callers own transfers, slot storage and random state. For resolved
CUDA graph capture, use [prepared simulations](../gpu/prepared.md).

### Spherical wall loss strategy

`SphericalWallLossStrategy` models deposition in a well-mixed spherical chamber. It:

- Reuses existing wall loss coefficient utilities for the underlying physics.
- Works with single-box native `ParticleData` whose declared kind matches the strategy.
- Computes size-dependent loss rates and updates particle concentration over time.

The near-wall mixing parameter has units of inverse time. For example,
0.06 min⁻¹ divided by 60 s/min gives 0.001 s⁻¹. Pass that SI value to the
strategy below, or give the builder the original value and `"1/min"`.
A measured particle diffusion coefficient in m²/s describes Brownian
transport and cannot be converted to this parameter by a unit change.
The resulting wall-loss coefficient depends on particle size as well
as mixing and chamber geometry.

```python
wall_loss = par.dynamics.SphericalWallLossStrategy(
    wall_eddy_diffusivity=1e-3,  # 1/s
    chamber_radius=0.5,          # m
    distribution_type="discrete",
)
```

### Rectangular wall loss strategy

`RectangularWallLossStrategy` models deposition in box-shaped chambers. Pair it with `RectangularWallLossBuilder` to validate a (length, width, height) tuple and convert units before constructing the strategy.

### Electric drift through a vertical wall pair

Use `CoupledRectangularWallLossStrategy` when a uniform electric field
points along the length (`"x"`) or width (`"y"`) of a well-mixed box.
The two vertical faces normal to that axis have identical, perfectly
absorbing films. The other two vertical faces retain neutral diffusion.
The floor and ceiling retain coupled diffusion and settling.

```python
import numpy as np
import particula as par

walls = par.dynamics.CoupledRectangularWallLossStrategy(
    wall_eddy_diffusivity=0.05,           # k_e [1/s]
    chamber_dimensions=(1.0, 0.7, 1.4),  # length, width, height [m]
    field_axis="x",
    wall_electric_field=3000.0,          # signed field [V/m]
)
rates = walls.compute_coefficient_from_arrays(
    particle_radius=np.full(3, 50e-9),     # m
    particle_density=np.full(3, 1500.0),   # kg/m³
    particle_charge=np.array([-1, 0, 1]),  # elementary charges
    temperature=298.15, pressure=101325.0,  # K, Pa
)
assert rates[0] == rates[2] > rates[1]
```

For Brownian diffusivity $D_B$ in m²/s, the neutral speed of one face is
$u=2\sqrt{k_e D_B}/\pi$. The signed drift is $v_E=z e D_B E/(k_B T)$
in m/s, where $z$ is the signed charge number and $e$ is the elementary
charge. This uses the same slip-corrected mobility as Brownian transport.
Positive drift favors the face at the larger coordinate.

To see how the two films share the flux, measure fractional diffusive
resistance $s$ from the core ($s=0$) to the wall ($s=1$). With outward
drift $v$, solve $J=vC-u\,dC/ds$ at constant flux, with $C(0)=C_b$ and
$C(1)=0$. The deposition speed is $J/C_b=v/(1-\exp(-v/u))$. Adding
the speeds for $v=\pm v_E$ and dividing by the face separation $L$
gives the pair's contribution in s⁻¹,

$$
k_{\rm pair} = \frac{2u}{L}x\coth x,\qquad x=\frac{|v_E|}{2u}.
$$

Replace the neutral pair $2u/L$ once. As $x$ approaches zero,
$x\coth x=1+x^2/3+O(x^4)$, so zero charge or zero field recovers the
neutral chamber. Strong drift gives $|v_E|/L$. Reversing either sign
exchanges the collecting faces and preserves total loss. The model
excludes image forces and charge evolution. The neutral transport follows
[Crump and Seinfeld (1981)](https://www.sciencedirect.com/science/article/pii/0021850281900367).
The paired films are a rectangular idealization. [McMurry and Rader (1985)](https://doi.org/10.1080/02786828508959054)
considered electrical deposition in spherical chambers.

### Electric drift on curved walls

All three coupled strategies use the same absorbing film. The normal
velocity changes continuously on a curved wall. Let $F(v)$ be the mean
deposition speed on two opposite patches with normal drifts $v$ and $-v$,
so $F(v)=u x\coth x$ with $x=|v|/(2u)$. Each patch sees the projection of
the full velocity onto its own surface normal.

- **Sphere.** For a horizontal field, drift and settling are perpendicular.
  Set $w=\sqrt{v_E^2+v_s^2}$, where $v_s$ is the settling speed in m/s.
  For radius $R$, the coefficient is
  $k=(3/R)\int_0^1 F(w\mu)\,d\mu$, where $\mu$ is the direction cosine.
  Strong drift approaches the projected-area result $3|v_E|/(4R)$.
- **Upright circular cylinder.** For radius $R$ and height $H$, the
  horizontal field acts only on the curved side. The coefficient is
  $k=[4/(\pi R)]\int_0^{\pi/2} F(v_E\sin\theta)\,d\theta+2F(v_s)/H$.
  Strong drift contributes $2|v_E|/(\pi R)$ on the side. Replacing the
  cylinder with a square would change this projection.

The two horizontal axes give identical totals in both curved geometries.
The CPU calculation integrates the full surface using 32-point Gauss–Legendre
quadrature after separating the projected drift. Warp uses the same angular
rule for the cylinder and the equivalent first Debye function for the sphere.
At zero field the coupled sphere and the neutral spherical strategy
evaluate the same surface integral. The neutral CPU strategy uses the
first Debye function, which tends to one as settling vanishes.

### Choosing a strategy and backend

Choose the matching strategy or use the unit-aware factory. Dimensions
are internal lengths in metres. In each case supply `wall_eddy_diffusivity`
in s⁻¹, a signed scalar `wall_electric_field` in V/m and `field_axis`
set to `"x"` or `"y"`.

| Strategy | Factory key | Geometry inputs |
| --- | --- | --- |
| `CoupledRectangularWallLossStrategy` | `coupled_rectangular` | `chamber_dimensions` |
| `CoupledSphericalWallLossStrategy` | `coupled_spherical` | `chamber_radius` |
| `CoupledCylindricalWallLossStrategy` | `coupled_cylindrical` | `chamber_radius`, `chamber_height` |

For example, build a cylinder for a resolved or statistical population.
Native calls read signed charge from the particles. The charge-free array
method assumes zero charge.

```python
import particula as par

cylinder = par.dynamics.CoupledCylindricalWallLossStrategy(
    wall_eddy_diffusivity=0.05,
    chamber_radius=0.4,
    chamber_height=1.2,
    field_axis="y",
    wall_electric_field=-3000.0,
    distribution_type="particle_resolved",
)
deposition = par.dynamics.WallLoss(cylinder)
```

Use `deposition.execute(...)` on native CPU data. For a resolved or
statistical aerosol, call
`deposition.prepare(aerosol, device="cuda:0", time_step=60.0)`
for CUDA or use `device="cpu"` for Warp CPU. The prepared configuration
retains the geometry, axis and signed field for restart. Only the resolved
path supports CUDA graph capture. Discrete and continuous PDF populations
stay on native CPU. See [direct Warp inputs](../gpu/direct/dilution-and-wall-loss.md#direct-gpu-wall-loss)
for caller-managed buffers. The existing `ChargedWallLossStrategy`
retains its image enhancement and separate drift term.

[Fit each wall model to early counts](../../studies/examples/particle-processes/wall-loss/coupled_wall_fit.py)
and compare their predictions for later samples by diameter.

### Builder and factory workflow

Builders and the factory give you a validated, unit-aware way to construct wall loss strategies and keep parity with other dynamics modules. Geometry lengths convert to meters and wall eddy diffusivity converts to 1/s; setters validate positivity and enforce a length-3 tuple for rectangular chambers. Distribution types are restricted to the supported set and default to `"discrete"`.

```python
import particula as par

# Chained builder with unit conversion and validation
wall_loss = (
    par.dynamics.SphericalWallLossBuilder()
    .set_wall_eddy_diffusivity(1e-3, "1/s")
    .set_chamber_radius(50.0, "cm")  # converts to 0.5 m
    .set_distribution_type("discrete")
    .build()
)
```

For rectangular chambers, use `set_chamber_dimensions((L, W, H), units)`; each side must be positive and provided as a 3-tuple.

```python
factory = par.dynamics.WallLossFactory()
rectangular = factory.get_strategy(
    strategy_type="rectangular",
    parameters={
        "wall_eddy_diffusivity": 1e-4,
        "chamber_dimensions": (1.0, 0.5, 0.5),
        "distribution_type": "continuous_pdf",
    },
)
```

`WallLossFactory` is exported via both `particula.dynamics.wall_loss` and `particula.dynamics`, letting you select a geometry by name without manually instantiating builders.

### Support for multiple distribution types

The strategy system operates on the same distribution types used elsewhere in particula:

- "discrete" – radius-binned distributions.
- "continuous_pdf" – radius number-density PDFs (`dn/dr` in m⁻⁴).
- "particle_resolved" – ensembles of individual particles.

You select the appropriate mode at initialization (or via builder/factory parameters) with `distribution_type`, and the strategy adjusts its `step` behavior to match the representation.


CPU snippets share
imports and the native aerosol constructed in the runnable section above;
optional GPU snippets only declare their separate low-level interfaces.
That runnable fixture uses an explicitly truncated 50–500 nm, 64-bin PMF
with a 100 nm mode, GSD 1.5 and 1e8 m⁻³ number density. Its finite interval is
an illustration, not a converged distribution or atmospheric calibration.
The 60/120-second runs use 0.25-second substeps to keep this fixture's native
proposals admissible. This does not establish a general timestep bound.

## Getting Started

### Quick start: wall loss on a discrete distribution

```python
import particula as par

# 1. Build a radius-binned particle distribution
particle = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete",
)

# 2. Configure spherical wall loss
wall_loss = par.dynamics.SphericalWallLossStrategy(
    wall_eddy_diffusivity=1e-3,
    chamber_radius=0.5,
    distribution_type="discrete",
)

# 3. Compute instantaneous wall loss rate
T = 298.15  # K
P = 101325.0  # Pa
rate = wall_loss.rate(particle, temperature=T, pressure=P)

# 4. Advance 10 seconds with 40 equal steps (0.25 s each).
# Native binned wall loss rejects a step that would make a bin negative.
for _ in range(40):
    particle = wall_loss.step(
        particle=particle, temperature=T, pressure=P, time_step=0.25,
    )
```

### Prerequisites

- A native `ParticleData` instance (with an explicit population kind).
- Basic familiarity with particula's dynamics and particle-phase examples.

## Typical Workflows

### 1. Build native ParticleData

Start by constructing a particle distribution using existing builders:

```python
particle = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete", volume=1.0,
    radius_bins=np.geomspace(50e-9, 500e-9, 64),
    mode=[100e-9], geometric_standard_deviation=[1.5],
    number_concentration=[1e8],
)
aerosol.particles = particle
```

Use the native resolved initializer for counts at a physical volume, or
`distribution_type="continuous_pdf"` with a radius grid for a radius PDF.
The strategy kind must match the stored kind. Direct strategy calls are
single-box; `WallLoss` iterates all boxes through the shared transactional
driver. Stochastic multi-box execution requires `CPUExecutionContext`.

### 2. Configure a SphericalWallLossStrategy

Choose physical parameters for your chamber and distribution type:

```python
wall_loss = par.dynamics.SphericalWallLossStrategy(
    wall_eddy_diffusivity=1e-3,
    chamber_radius=0.5,
    distribution_type="discrete",  # or "continuous_pdf" / "particle_resolved"
)
```

At this point you can:

- Inspect `wall_loss.rate(...)` to understand size-dependent loss.
- Call `wall_loss.step(...)` in a loop to model concentration decay.

### 3. Combine wall loss with other dynamics

Wall loss strategies are designed to compose with other dynamics, such as condensation and coagulation, in a single time-stepping loop:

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
wall = par.dynamics.WallLoss(wall_loss_strategy=wall_loss)
workflow = condensation | wall
for _ in range(10):
    aerosol = workflow.execute(aerosol, time_step=1.0, sub_steps=2)
```

This pattern matches how other dynamics strategies are combined in chamber simulations.

## Use Cases

### Use case 1: Standalone chamber wall loss

**Scenario:** You want to understand how quickly particles are lost to the walls of a well-mixed spherical chamber.

**Solution:** Build a radius-binned native `ParticleData`, configure `SphericalWallLossStrategy`, and integrate `step` over the experiment duration to track normalized concentration decay.

### Use case 2: Full chamber dynamics with wall loss

**Scenario:** You are modeling a chamber experiment where condensation growth, coagulation, and wall loss all act simultaneously.

**Solution:** Combine `SphericalWallLossStrategy` with existing condensation or coagulation strategies in a shared time loop. This lets you track how wall loss interacts with growth and collisions without custom coupling code.

## Configuration

| Option                   | Description                                              | Default        |
|--------------------------|----------------------------------------------------------|----------------|
| `wall_eddy_diffusivity` | Near-wall mixing parameter in s⁻¹.  | Required       |
| `chamber_radius`        | Internal radius [m]. | Required for spheres and cylinders |
| `chamber_height` | Internal height [m]. | Required for cylinders |
| `field_axis` | Horizontal field direction, `"x"` or `"y"`. | Required for coupled models |
| `wall_electric_field` | Signed field along that axis [V/m] for coupled models. | Required for coupled strategies |
| `chamber_dimensions`    | Length, width, height of rectangular chamber [m].        | Required (rectangular) |
| `distribution_type`     | `"discrete"`, `"continuous_pdf"`, or `"particle_resolved"`. | `"discrete"` |

## Best Practices

1. **Match distribution type to your builder**: Ensure `distribution_type` matches how your native `ParticleData` was constructed to avoid unintended behavior.
2. **Use builder/factory validation**: Set parameters through the builders or factory to enforce positivity, 3D chamber dimensions, and allowed distribution types with automatic unit conversion.
3. **Use physically reasonable parameters**: Choose `wall_eddy_diffusivity`, `chamber_radius`, or `chamber_dimensions` consistent with your experimental setup.
4. **Compose processes explicitly**: When combining wall loss with other dynamics, keep a clear, ordered time loop so you can reason about which processes act first in each step.

## Limitations

- Image-charge enhancement supports spherical and rectangular chambers. Cylinder
  support covers neutral and coupled deposition in upright circular chambers.
- Factory selection is limited to registered strategy names.
- Does not include a high-level chamber orchestrator; you are responsible for building the main time-stepping loop that combines multiple strategies.

## Related Documentation

- **Hands-on guide**: [Wall loss tutorial](../../studies/examples/particle-processes/wall-loss/wall_loss_tutorial.py)
- [Test opposite charges in three chamber shapes](../../studies/examples/particle-processes/wall-loss/wall_loss_builders_factory.py)
- [Fit chamber mixing with and without electric drift](../../studies/examples/particle-processes/wall-loss/coupled_wall_fit.py)
- [Track size-selective loss in a sphere](../../studies/examples/particle-processes/wall-loss/spherical_wall_loss_strategy.py)
- **Dynamics overview**:
  [Wall loss strategies](index.md#scientific-processes)

## FAQ

### Should I use the function-based or strategy-based wall loss API?

Use `SphericalWallLossStrategy` whenever you are already working with native `ParticleData` and other dynamics strategies. The function-based API remains available for lower-level or legacy workflows.

### How do I add a new wall loss model or geometry?

Subclass `WallLossStrategy` and implement **both** abstract methods. Python
cannot instantiate the subclass if either method is missing.

- `loss_coefficient` takes a single box of `ParticleData` for direct queries.
- `loss_coefficient_for_particles` takes arrays of radii (m) and effective
  densities (kg/m³). Return one finite, nonnegative coefficient (s⁻¹) per
  supplied radius, with the same shape as the radius array.

For a neutral strategy, the native CPU calculation behind `rate` and `step`
calls `loss_coefficient_for_particles` even for discrete bins. Put the loss
law there and reuse it in `loss_coefficient`.

This single-box example uses a constant 0.01 s⁻¹ for two positive-radius
bins. The base class requires `wall_eddy_diffusivity`, but this illustrative
law ignores it. Replace the constant with your chamber model.

```python
import numpy as np
import particula as par


class ConstantWallLoss(par.dynamics.WallLossStrategy):
    def loss_coefficient(self, particle, temperature, pressure):
        return self.loss_coefficient_for_particles(
            particle.radii[0], particle.effective_density[0],
            temperature, pressure,
        )

    def loss_coefficient_for_particles(
        self, particle_radius, particle_density, temperature, pressure
    ):
        return np.full(particle_radius.shape, 0.01)


strategy = ConstantWallLoss(
    wall_eddy_diffusivity=1e-3, distribution_type="discrete"
)
particle = par.particles.ParticleData(
    masses=np.array([[[1e-18], [2e-18]]]),  # kg per particle
    density=np.array([1000.0]),  # kg/m³
    charge=np.zeros((1, 2)),
    population=np.array([[100.0, 200.0]]),  # counts per bin
    volume=np.array([0.5]),  # m³
    distribution_type="discrete",
)
T, P = 298.15, 101325.0  # K, Pa
k = strategy.loss_coefficient(particle, T, P)
np.testing.assert_allclose(k, [0.01, 0.01])
np.testing.assert_allclose(strategy.rate(particle, T, P), [-2.0, -4.0])
strategy.step(particle, T, P, time_step=10.0)
np.testing.assert_allclose(particle.population, [[90.0, 180.0]])
```

The 0.5 m³ sample starts at 200 and 400 particles per m³. Multiplying each
number density by −0.01 s⁻¹ gives rates of −2 and −4 m⁻³ s⁻¹. One 10 s
forward Euler step removes 10% of each bin's count in place.

## See Also

- [Condensation strategies](../../studies/examples/coupled-populations/index.md)
- [Particle phase examples](../../studies/tutorials/building-an-aerosol/particles/index.md)

## Wall deposition of statistical particles

For a statistical parcel, the chamber law acts on each occupied flank of the
fitted distribution. It uses the wet radius calculated from the flank's mean
member masses and material densities. Charged chambers also use that flank's
signed charge. This approximation resolves size-selective deposition between
flanks. It samples the coefficient at one representative size within each flank.

The default `WallLoss(strategy, statistical_survival="expected")` multiplies
each physical multiplicity by `exp(-k * dt)`. A surviving flank retains its
member masses. When its multiplicity reaches zero it can be retired. Set
`statistical_survival="binomial"` for stochastic survival of individual physical
members. This requires integral physical counts in each participating flank.
A fitted row can have integer total multiplicity and fractional flank counts.
For a flank with count `n` and survival probability `p`, binomial survival
has mean `n*p` and variance `n*p*(1-p)`. Expected survival uses no random
draws. Condensation, fractional coagulation and expected losses can all
continue from fractional multiplicities.

After exchange, several flanks can share a row. Native wall loss and dilution
choose a power-of-two row weight that keeps even the smallest occupied
endpoint representable. Both its physical count and its stored count
(physical count divided by the row weight) must be at least
`np.finfo(np.float64).tiny`. If a positive endpoint falls below this limit,
the substep fails before any particle or gas update. A flank whose entire
count rounds to zero retires.

Even when counts fit, rounding each endpoint mass separately can erase
or inflate a trace species or water. This can happen on a single flank
or with weights below one. For affected materials, reconstruction compares
the stored row inventory with the sum of physical endpoint contributions
rounded once. When both totals are normal, the comparison allows for
roundoff in the sum. Converting a normal stored sum to subnormal physical
kilograms can round a second time. The difference must then be at most
one minimum positive float64 unit and at most 2 × 10⁻¹³ of the physical
total. This requires an exact match below 5 × 10¹² such units. A subnormal
stored sum also requires an exact match. A decaying trace can therefore
still stop a step if no weight recovers the required total.

For a small dry diameter moment, reconstruction
prefers a weight that keeps the sum of dry mass times diameter normal
for every previously positive target. This can require a smaller weight
than the one that restores the original stored counts, especially if a
source moment was already subnormal. A companion flank can limit this
choice if its stored count or moment would overflow. When a normal moment
is infeasible, a positive target may retain less precision. If a material
check rules out a weight below one, reconstruction also checks the dry
moment before accepting unit weight. A finite stored mass can overflow
when multiplied by its row weight. If this conversion overflows, reconstruction
checks the physical endpoint sum for each material and rejects an
unrepresentable result. Even finite rows can overflow when added together.
The reconstructed box must have a finite water inventory and a finite
inventory for each dry species. Different dry species can each fit even
when their combined mass exceeds the float64 range.
If no tested binary weight satisfies the checks, the substep fails
before publication. Standalone prepared loss checks affected boxes before
committing the step, so the previous checkpoint remains resumable.

When a per-member mass is too small to average reliably across a flank,
the loss ledger combines endpoint contributions before rounding that
material's removed mass. It applies the fraction removed in the current
step to the original weighted endpoints, including after a restart.
This sum can differ by subnormal units from an inventory that already
rounded each endpoint separately. For example, let each of two point
flanks represent half a member at weight one, with one minimum positive
float64 unit of water per member. The input inventory can read zero because
each half unit rounds to zero. Full retirement reports one unit of water.
For ordinary per-member masses, the ledger
still sums losses by flank. If each individual loss is below half the
smallest positive float64 mass, the ledger can report zero even when
the combined loss would be representable. Near the upper float64 limit,
adding rounded flank losses can also overflow even when the exact sum
would round to a finite mass. Rescaling cannot recover
precision already missing from the initial diameter or inventory.

Binomial mode admits up to 2⁵³ physical members per flank. To bound sampling
work on CPU and GPU, a step requires `n * min(p, 1-p) <= 65_536` per flank
and can draw at most 131,072 rare outcomes there. Exceeding either bound
rejects the substep with its gas, counts and random counters intact. Shorten
the time interval when the bound is reached, or use expected survival when
only the mean trajectory is needed.

After `process.execute(...)`, `process.last_statistical_sink` contains physical
`number`, `dry_species_mass` [kg, box × species], `water_mass` [kg], and
signed `charge` in elementary charges. `gas_mass` [kg, box × gas] is zero
for wall deposition. Values cover the substeps of that execute call.
[GPU execution and restart](../gpu/support.md#statistical-sources-and-losses)
