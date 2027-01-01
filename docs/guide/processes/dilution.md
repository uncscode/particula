# Dilution Strategy System

Use dilution for the loss of suspended particles and gas when clean air
flushes a well-mixed chamber at fixed volume. The CPU runnable advances each
box of a native `Aerosol`. The direct Warp example shows where to include
dilution in a sequence, and the prepared guide lists supported CUDA
configurations. [Explicit-transfer sequence](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py) · [Prepared GPU simulations](../gpu/prepared.md)

## Public API and equation

### Convert a chamber flow reading to a dilution coefficient

Suppose a well-mixed 30 L chamber receives 3 L/min of clean air and exhausts
the same flow at chamber conditions. One chamber volume passes through in
10 minutes, so the residence time is 600 s. Use the physical chamber volume
to calculate the coefficient. The 2 L represented by the particle sample
below determines its number density.

```python
import numpy as np
import particula as par

particles = par.particles.create_resolved_particle_data(
    masses=[1e-18, 2e-18], density=1000.0,
    population=[4.0, 8.0], volume=0.002,
)
gas = par.gas.GasData(
    name=["vapor", "inert"], molar_mass=np.array([0.1, 0.04]),
    concentration=np.array([[3e-6, 5e-6]]),
    partitioning=np.array([True, False]),
)
environment = par.gas.EnvironmentData(
    temperature=[298.15], pressure=[101325.0], saturation_ratio=[[1.0, 0.0]],
)
aerosol = par.Aerosol(particles=particles, gas=gas, environment=environment)

flow_m3_s = 3.0 * 1e-3 / 60
chamber_m3 = 30.0 * 1e-3
coefficient = flow_m3_s / chamber_m3  # 1/600 s⁻¹
residence_time = chamber_m3 / flow_m3_s
strategy = par.dynamics.DilutionStrategy(coefficient=coefficient)
dilution = par.dynamics.Dilution(strategy)
result = dilution.execute(aerosol, time_step=residence_time, sub_steps=2)
assert result is aerosol
remaining = np.exp(-1.0)  # one residence time
np.testing.assert_allclose(result.particles.population, [[4 * remaining, 8 * remaining]])
np.testing.assert_allclose(result.gas.concentration, [[3e-6 * remaining, 5e-6 * remaining]], atol=0)
```

Execution mutates the supplied `Aerosol` and returns that same `Aerosol`
object. For physical chamber volume `V` [m³] and dilution flow `Q` [m³/s],
the scalar coefficient is `alpha = Q / V` [s⁻¹]. The represented particle
sample can occupy a different air volume. Every supported concentration follows
the exact exponential update

`c_new = c * exp(-alpha * time_step)`
([Persily, 1988, §3.1, Eq. 5](https://www.govinfo.gov/content/pkg/GOVPUB-C13-57559f5109827545165a12a9e8d13414/pdf/GOVPUB-C13-57559f5109827545165a12a9e8d13414.pdf)).

After 600 s, about 36.8% of each initial population and
each gas concentration remains. The two 300-second updates each retain
`exp(-0.5)` of the amount present at the start of that substep. Multiplying
those two fractions gives the same result as one 600-second update.

This calculation assumes that the chamber surfaces neither store nor
release the gas. If they do, the time to reach 36.8% also depends on
how much they hold at the start. See how two starting inventories change
the decay in [§1.2.3](../../theory/thermodynamics/residence-times.md#theory-1.2.3-p5).

Here `time_step` is in s. Dilution multiplies the stored population in each
slot by the decay factor at fixed represented air volume. This scales counts
for resolved/discrete slots and represented dN/dr in m⁻¹ for radius PDFs. All lanes of
the unified `GasData.concentration` (kg/m³) decay, regardless of partitioning.
The native runnable applies the coefficient independently to every box.
There is no cross-box transport.
Dilution alone leaves the composition of each particle unchanged, so add a
condensation process if semivolatile material should evaporate as the vapor
thins ([§4.3](../../theory/thermodynamics/organic-partitioning.md)).

### Check a flush while particles grow

During condensation the vapor can fall faster than an inert tracer.
For a species that only exchanges between gas and particles, add its
`gas.concentration` to the corresponding `particles.species_mass_density`
in kg/m³ of air. If the flush removes both phases at the same rate, their
sum follows the tracer decay even while mass moves between phases.

For example, start with 10 µg/m³ in vapor and 4 µg/m³ in particles.
After one residence time the combined concentration should be
14 × exp(−1) ≈ 5.15 µg/m³. If the vapor has fallen to 3 µg/m³, expect
about 2.15 µg/m³ in particles. The particle count still falls to 36.8%
provided growth preserves every particle and dilution is the only loss.
Check the [growth trajectory](../../studies/validation/material-properties/process-references.md#compare-dilution-before-and-after-growth)
separately from this mass balance.

## Compare a flush with physical expansion

A clean-air flush replaces sampled air while the sample volume stays fixed.
Start with 100 represented particles and 1 µg of gas in 0.25 m³. The gas
input is therefore 4 × 10⁻⁹ kg/m³. Over a one-second half-life, the CPU
dilution process removes 50 particles and 0.5 µg of gas.

```python
import numpy as np
import particula as par

sample_particles = par.particles.create_resolved_particle_data(
    masses=[1e-18], density=1000.0, population=[100.0], volume=0.25,
)
sample_gas = par.gas.GasData(
    name=["tracer"], molar_mass=np.array([0.1]),
    concentration=np.array([[4e-9]]), partitioning=np.array([False]),
)
sample_environment = par.gas.EnvironmentData(
    temperature=[298.15], pressure=[101325.0], saturation_ratio=[[0.0]],
)
flushed = par.Aerosol(
    particles=sample_particles.copy(), gas=sample_gas.copy(),
    environment=sample_environment,
)
loss = par.dynamics.Dilution(par.dynamics.DilutionStrategy(coefficient=np.log(2)))
loss.execute(flushed, time_step=1.0)
np.testing.assert_allclose(flushed.particles.population, [[50.0]])
np.testing.assert_allclose(flushed.particles.number_density, [200.0])
np.testing.assert_allclose(flushed.gas.concentration, [[2e-9]], atol=0)
np.testing.assert_allclose(flushed.gas.concentration * flushed.particles.volume[:, None],
                           [[0.5e-9]], atol=0)
```

Expanding the original air sample to 0.5 m³ gives the same final number and
gas densities. The resolved Warp prescribed-volume step retains all 100
particles and 1 µg of gas. With Warp installed, continue from the original
`sample_particles` and `sample_gas` above. Choose `"cpu"` to execute the Warp CPU path, or
`"cuda:0"` to execute on CUDA hardware.

```python
import warp as wp
from particula.gpu import from_warp_particle_data, to_warp_gas_data, to_warp_particle_data
from particula.gpu.kernels.communication import volume_evolution_step_gpu

device = "cpu"
expanded = to_warp_particle_data(sample_particles, device=device)
expanded_gas = to_warp_gas_data(sample_gas, device=device)
volume_evolution_step_gpu(expanded, expanded_gas,
                          wp.array([0.5], dtype=wp.float64, device=device))
native = from_warp_particle_data(expanded)
np.testing.assert_allclose(native.population, [[100.0]])
np.testing.assert_allclose(native.number_density, [200.0])
np.testing.assert_allclose(expanded_gas.concentration.numpy(), [[2e-9]], atol=0)
np.testing.assert_allclose(expanded_gas.concentration.numpy() * native.volume[:, None],
                           [[1e-9]], atol=0)
```

A manual particle-volume edit leaves gas concentration at its previous value.
It therefore gives a different gas inventory when the new volume is applied.
[Replacing a measured particle sample](../migration/v0.4.0/index.md#import-and-replace-a-measured-sample)

## Let a material release vapor during a flush

The vapor concentration can rise while clean air passes through a room.
Ventilation removes airborne vapor, but a material can return stored vapor
faster than the air carries it away. Keep the stored mass `M` in kg outside
`GasData`. Dilution acts on every gas column, so a storage column there
would lose mass even with exchange turned off.

For one vapor at concentration `C` (kg/m³), the flux into the material is
`F = v A C − b M` (kg/s). The exposed area `A` (m²) and uptake velocity
`v` (m/s) set the uptake rate. The return coefficient `b` (s⁻¹) acts on
the stored mass. In a well-mixed volume `V` (m³), exchange alone changes
`C` at `−F/V` and `M` at `F`, conserving `V C + M`.

This synthetic 100 m³ room starts with 100 µg airborne and 1200 µg stored.
Use the CPU helper for one box and one vapor at a time. Keep a separate
mass for each box and vapor. Carry it to the next call and save it
separately if you restart. In each ten-second interval,
take two half steps of exchange around **one** full dilution step. Count
the gas lost during that dilution step as exhaust.

```python
import numpy as np
import particula as par

volume = 100.0
room = par.Aerosol(
    particles=par.particles.create_resolved_particle_data(
        masses=[1e-18], density=1000.0, population=[100.0], volume=volume,
    ),
    gas=par.gas.GasData(
        name=["tracer", "vapor"], molar_mass=np.array([0.04, 0.1]),
        concentration=np.array([[2e-9, 1e-9]]),
        partitioning=np.array([False, False]),
    ),
    environment=par.gas.EnvironmentData(
        temperature=[298.15], pressure=[101325.0], saturation_ratio=[[0.0, 0.0]],
    ),
)
room_conc = room.gas.concentration
vapor = 1
stored = 1200e-9  # kg
exhaust = 0.0
dt = 10.0  # s
flush = par.dynamics.Dilution(par.dynamics.DilutionStrategy(0.5 / 3600))

def exchange(mass):
    room_conc[0, vapor], mass = par.dynamics.get_material_vapor_exchange_step(
        room_conc[0, vapor], mass, volume=volume, area=10.0,
        uptake_velocity=10.0 / 3600, return_coefficient=0.25 / 3600,
        time_step=dt / 2,
    )
    return mass

for _ in range(360):
    stored = exchange(stored)
    before = room_conc[0, vapor]
    flush.execute(room, time_step=dt)
    exhaust += volume * (before - room_conc[0, vapor])
    stored = exchange(stored)

np.testing.assert_allclose(volume * room_conc[0, vapor] + stored + exhaust,
                           1300e-9, rtol=1e-12, atol=0)
print(room_conc[0, vapor] * 1e9, stored / volume * 1e9, exhaust * 1e9)
```

After one hour, the vapor reaches about 1.656864 µg/m³. The remaining
material inventory divided by room volume is 10.626001 µg/m³, and about
71.713 µg left in the exhaust. Only dilution reduces the tracer and particle
count here. Each separate step is exact for constant rates, but their
composition approximates simultaneous exchange and ventilation. Halve
`dt` and double the step count to check both inventories at the same time.
Compare with the [simultaneous solution for this room](../../theory/indoor/indoor-chemistry-surface-reservoirs.md#theory-19.2.1-p20).

For long clean-air flushes, choose a stopping point based on the smallest
inventory of interest. At extremely low concentrations, a float can lose
relative precision even while the stored mass is still representable.
The exchange helper raises `ValueError` if rounding the two outputs changes
their combined mass by more than twice machine epsilon relative to the
initial mass of that exchange step. Dilution alone can still decay to zero.

## Execution, validation, and recovery

`sub_steps` must be a positive, non-boolean Python or NumPy integer. For the
concrete exact-exponential strategy, the shared runnable driver executes equal
`time_step / sub_steps` slices. Each slice commits only after every box succeeds;
earlier successful slices remain committed if a later slice fails. Custom
compatible strategies retain their own validation and execution guarantees.
The coefficient and duration must be finite, nonnegative real scalars;
complex values are rejected, and booleans and non-scalars are rejected.

A zero coefficient or zero duration still triggers validation and leaves the
state unchanged. `DilutionStrategy.step` operates on one box. The `Dilution`
runnable stages all boxes together. Each step validates the proposed changes
before writing and restores attempted writes from snapshots if a CPU write
fails. Held containers and destination arrays retain their identities. Retry
only the failed substep after correcting its inputs.

For [additive particle fields](../data-model/index.md#registered-extension-fields),
both CPU paths record each loss once in
`aerosol.fields.inventory_changes(name)["removal"]`. Multiply each slot's
lost count by its per-particle value and sum across slots, keeping vector
components separate. This gives the amount removed per box. For example,
if 44 fg starts suspended, two half-lives leave 11 fg suspended and 33 fg
in cumulative removal, even if you switch paths between steps. Surviving
particles retain their field values. If a count underflows to zero, dilution
clears that slot's field values after accounting for the loss.

On native CPU and Warp, a **resolved** slot becomes free when its stored
count falls from a positive value to exactly zero. Dilution clears every
individual material mass and the charge in that slot. A later source can
reuse it, including after checkpoint restart. Even the smallest positive
float64 count retains its individual properties. Dilution leaves previously
empty slots and fixed-grid pivots alone. Checkpoints saved with stale mass
or charge in an empty slot still require a rerun from an earlier valid state.

For very long flushes on native CPU, check the **remaining count**.
For example, at 0.25 s⁻¹ for 2,984 s, the fraction `exp(-746)` rounds
to zero in float64. Starting with 10¹⁸ represented particles still leaves
about 1.0383 × 10⁻³⁰⁶. When the fraction is subnormal or zero, native
CPU dilution uses higher precision to retain representable counts and gas
concentrations. Even with a normal fraction, rounding a tiny survivor
down by one float64 spacing can free a slot on the next step. The CPU
update rechecks small subnormal products near rounding midpoints,
including the boundary with zero. Each step uses the values stored by the
previous step. In the example, a 3,200 s step leaves zero particles and
frees the slot. The Warp kernel computes the fraction first, so it can
clear the slot earlier.
This occurred at 2,984 s on Warp CPU. CUDA was not tested for this case.

Dilution preserves density, represented volume, gas names, molar masses,
partitioning metadata, temperature, pressure and saturation ratios.

### Compose dilution with custom CPU processes

If a `FunctionProcess` or `BoxProcess` callback calls `DilutionStrategy.step`,
the callback cannot publish changes to the native additive removal ledger.
Declaring the tracer in `writes` gives access to its values only. A step that
needs to update a protected ledger raises `ValueError` before changing the box.
Remove the dilution call from the callback and run
`(par.dynamics.Dilution(strategy) | custom_process).execute(aerosol, dt)`
to let the callback see the diluted state. Reverse the order if it needs the
initial state. Count the exhaust only once when combining custom budgets
with native removal.

When you call `RunnableSequence.execute` directly, each process commits
separately. If the callback fails after dilution, the aerosol retains its
reduced counts, reduced gas concentrations and recorded tracer removal.
Correct the callback and retry it on that state without repeating dilution.

In a `DilutionStrategy` subclass, delegate to `super().step(aerosol, time_step)`
or another strategy's `step`. The outer runnable records the net loss for
the box and its shared views. Nesting a second native `Dilution.execute`
on that box with additive tracers raises `ValueError` to prevent double
counting.

For a snapshot of the input box, use `copy.deepcopy(aerosol)` at the start
of the override, before any changes or delegation. For the result, copy
the caller's aerosol after the outer `Dilution.execute` returns successfully.
Between delegation and the override's return, the staged box is provisional.
Counts may already have fallen while the removal ledger and retired slot
values still reflect the input. A deep copy at that point preserves the
incomplete budget. Do not serialize staged views, even before delegation.

## Boundaries and example

The CPU runnable applies the same prescribed coefficient independently to
each box. Inlet composition, sources, and transport between boxes require
separate processes.

If the incoming air carries a steady gas concentration `c_in`, add
`c_in * (1 - exp(-alpha * time_step))` to that gas after the dilution step.
Particles that arrive with the air also need their own sizes and composition.
`sub_steps` reuses one coefficient, so more substeps do not follow a changing
flow. For a changing flow, build a new strategy for each step with that step's
mean coefficient, and use the same coefficient in both terms. For a mixed
layer that deepens from `h0` to `h`, the mean coefficient is
`log(h / h0) / time_step`.
[Why the air above matters when a layer deepens](../../theory/dynamics/boundary-layer.md#theory-7.2.3-p21)

`dilute_aerosol` and `get_dilution_step` are concrete-module-only helpers;
they are not public `particula.dynamics` imports. Use the public strategy and
runnable above for supported execution.

The deterministic, hardware-free example uses only this public API:

- [Run the CPU dilution example and compare its decay curves](../../studies/examples/particle-processes/sources-and-dilution/cpu_dilution.py).
- Run: `python docs/studies/examples/particle-processes/sources-and-dilution/cpu_dilution.py`

Focused regression commands are:

```bash
pytest examples_tests/dilution_example_test.py -q -Werror
pytest particula/dynamics/tests/dilution_test.py -q -Werror
pytest particula/dynamics/tests/dilution_runnable_test.py -q -Werror
pytest particula/dynamics/tests/dilution_exports_test.py -q -Werror
pytest particula/dynamics/tests/material_vapor_test.py -q -Werror
```

## Dilution of a statistical parcel

With `StatisticalParticleData`, the default `Dilution(strategy)` applies the
same exponential survival factor to every physical multiplicity and every gas
concentration. Dry and wet member masses stay attached to their surviving
members. The box volume stays fixed. For example, one half-life removes half
of every dry species inventory as well as half of each gas inventory. Particle
endpoints follow the minimum positive count described under wall deposition.
Gas concentrations follow float64 exponential decay through the subnormal range.

Use `Dilution(strategy, statistical_survival="binomial")` to sample individual
member survival when each participating flank has an integral count. Gas still
follows the deterministic dilution law. After a native step, use
`process.last_statistical_sink["gas_mass"]` to read removed kilograms per box
and full-gas species. The analogous `dry_species_mass` ledger uses particle
species order. Divide either by its box volume for kg/m³.
[Survival modes and particle budgets](wall-loss.md#wall-deposition-of-statistical-particles)

To measure the variability of binomial survival, start each NumPy
[`simulate_experiment` run](../experimental-design.md#draw-preparations-and-measurements)
from the same fitted population and vary `run_id`. Compare the survivor counts
in `run.expected` before instrument noise enters `run.observed`. For example,
after one half-life, 336 initial members give a mean of 168 survivors and a
variance of 84 particles² across independent runs. Repeating the seed,
campaign ID and run ID replays the draws. To continue a saved trajectory,
use `CPUSimulation.resume` with its checkpoint.
