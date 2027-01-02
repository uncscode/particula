# Run a parcel experiment

Use a closed parcel to ask how aerosol growth changes the air during ascent.
Use replay to ask how particles respond to a prescribed air history. Connect
several histories when the question concerns transport between parcels.
Use a forced interval to include droplet feedback in a fixed-volume chamber.
If another model transports the particles, [advance growth after
transport](#advance-growth-after-transport) on its updated population.
The [parcel theory](../../theory/thermodynamics/parcel-dynamics.md) gives the
water budgets and frame conventions for closed parcels, replay and transport.
Before adding droplet growth,
[follow the temperature and density of an ideal rising parcel](../../theory/thermodynamics/hydrostatic-balance.md).

## Compare two equilibrium ascents

Can a warmer parcel be denser? Lift the same air twice and compare its
**density temperature** at 70,000 Pa. This is the temperature dry air
would need to have the parcel's density at the same pressure. A lower
value means a denser parcel.

In this synthetic example, launch at 300 K with a dew point of 290 K and
no liquid. Once vapor saturates over plane liquid water, either carry all
the drops or let each drop leave at the temperature where it formed.

```python
from particula.dynamics import get_equilibrium_parcel

for mode in ("retain", "remove"):
    path = get_equilibrium_parcel(
        [100_000, 90_000, 80_000, 70_000],  # Pa
        temperature=300, dew_point=290, liquid=mode,
    )
    print(mode, f"onset at {path.saturation_pressure:.2f} Pa")
    print(f"{path.temperature[-1]:.4f} K, "
          f"density temperature {path.density_temperature[-1]:.4f} K")
    print(f"{path.liquid[-1]:.8f} suspended, {path.exported[-1]:.8f} exported")
```

Both paths reach saturation at 86,335.64 Pa, between samples. The parcel
that keeps its drops arrives slightly warmer (279.4450 versus 279.4198 K).
The suspended water weighs enough to reverse the density comparison.
Density temperature is **279.9022 K** with the drops and **280.8648 K**
without them.

Each water amount is in kg per kg of dry air. At every level, `vapor`,
`liquid` and cumulative `exported` sum to the launch vapor amount.
Retaining liquid adds 0.00356903 kg to the suspended load. Immediate
removal exports 0.00358415 kg. The amounts differ because the drops that
leave carry their enthalpy away and no longer contribute heat capacity
as the parcel cools.

Supply at least two strictly decreasing positive pressures in Pa. Use
`dew_point=temperature` for a saturated launch or `dew_point=None` for dry
air. If the lift ends before saturation, `saturation_pressure` is `None`.
Keep the dew point at or below launch temperature. This warm-cloud
diagnostic limits both the dew point and parcel temperatures to
273.15–308.15 K (0–35 °C), excluding subfreezing and hotter conditions.
It raises `ValueError` if the ascent leaves that range.

The diagnostic uses ideal gases and the
[constant heat capacities and temperature-dependent latent heat](../../theory/thermodynamics/hydrostatic-balance.md#theory-1.4.3)
of the equilibrium calculation. It neglects liquid volume, ice, entrainment
and external heating. It has no aerosol or time axis. For finite droplet
growth rates, use the closed parcel below.

## Record a closed ascent and replay it

The closed parcel in `run_parcel` keeps all its water and particles.
Water can move between vapor and droplets, but no rain falls out.

Start with a subsaturated parcel. Give each dry-radius class its represented
particle count and specify the fixed mass of dry air. The following CPU
calculation records ten seconds of ascent. It writes a CSV and a sibling JSON
in a temporary directory, reloads them, and compares the final radius of each
class in micrometres. A fresh run needs NumPy, SciPy and Warp for this workflow.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from particula.dynamics.parcel import ParcelInitialState, run_parcel
from particula.dynamics.parcel_replay import ParcelTrace, replay

initial = ParcelInitialState(
    dry_radius=np.array([45e-9, 70e-9, 110e-9]),  # m
    number=np.array([2.5e7, 5e7, 2.5e7]),       # particles per parcel
    kappa=0.5, pressure=90_000.0, temperature=288.15,
    vapor=0.0118, dry_air_mass=1.0,              # kg/kg dry air, kg
)
direct = run_parcel(initial, updraft=1.0, timestep=0.05, steps=200)
with TemporaryDirectory() as directory:
    path = Path(directory) / "ascent.csv"
    ParcelTrace.record(direct, parcel_id="lower").save(path)
    trace = ParcelTrace.load(path)

result = replay(trace, max_step=0.0125)
print("Direct wet radii (µm)", direct.wet_radius[-1] * 1e6)
print("Replay wet radii (µm)", result.wet_radius[-1] * 1e6)
```

In the direct run, `timestep` sets the observation spacing. The default CPU
solver uses internal Radau steps. Warp also supports fixed steps and adaptive
RK23 or ROS3. In replay, `max_step` limits the growth step between forcing
records. To measure forcing error, thin the records with `trace.sample_every(2)`
before assigning interval sources. To measure integration error, keep the
records and reduce `max_step`. [Adaptive ascent comparison](../../studies/examples/thermodynamics/adaptive_moist_parcel.py) · [100-second replay and cadence study](../../studies/examples/thermodynamics/parcel-experiments/parcel_replay.py)

### Separate trace spacing from the replay step

In this smooth ascent the replay step has more influence on the final
radius than the spacing of the recorded air samples. Repeat the replay
above with each of the following settings, reading the largest class at
10 s with `wet_radius[-1, -1] * 1e9`.

| Input history | Maximum growth step (s) | Final wet radius (nm) |
| --- | ---: | ---: |
| Original 201 records | 0.0125 | 315.0990 |
| `trace.sample_every(2)`, 101 records | 0.0125 | 315.0990 |
| Original 201 records | 0.00625 | 315.1070 |

Halving the growth step moves the result closer to the direct value of
315.1150 nm. Thinning the trace leaves the result unchanged at the shown
precision. For a brief updraft pulse, repeat the spacing check around the
peak as well. A smaller growth step cannot recover a peak omitted from
the recorded air history.

Use each sample's own air volume to check a native export. The parcel's dry
class counts stay fixed through this ascent, while its volume and wet mass
evolve. The recovered gas kg equal vapor mixing ratio times dry-air mass.

```python
for i in (0, -1):
    snapshot = direct.aerosol_at(i, dry_density=1500.0)
    p = snapshot.particles
    volume = direct.volume[i]
    np.testing.assert_allclose(p.population[0], initial.number)
    np.testing.assert_allclose(p.number_density[0] * volume, initial.number.sum())
    np.testing.assert_allclose(
        p.species_mass_inventory[0], (p.masses[0] * initial.number[:, None]).sum(axis=0),
    )
    np.testing.assert_allclose(snapshot.gas.concentration[0, 0] * volume,
                               direct.vapor[i] * initial.dry_air_mass)
```

### Prescribe a changing updraft

Pass `TabulatedUpdraft` as the `updraft` argument to a forward single-water
parcel. Times start at zero, cover the final output, and use seconds. Speeds
are signed m/s, positive upward. Height and pressure work both use this wind.
This example rises 30 m before returning to its initial height.

```python
from particula.flow.kinematic.parcel_wind import TabulatedUpdraft

wind = TabulatedUpdraft(
    times=np.array([0, 30, 60, 90, 120]),
    speeds=np.array([0, 1, 0, -1, 0]),
)
cycling = run_parcel(initial, updraft=wind, steps=120, timestep=1)
```

Use CPU Radau or forward fixed-step Warp for wind histories. Choose an
output timestep that resolves changes in droplet activation. For an exact
periodic speed, `CirrusWave(amplitude=0.3, period=600)` starts at peak ascent.
The scalar updraft remains available for adaptive Warp and gradients.
[Activation and dry cirrus controls](../../studies/examples/thermodynamics/parcel-experiments/transient_parcel.py)

### Cool and reheat at fixed pressure

Set `updraft=0` to hold pressure fixed. Pass `heating_rate` in watts per
kilogram of **dry air**. Positive values heat the parcel and negative
values cool it. A scalar applies for the whole run. The default is zero.
For a changing rate, supply one value per output interval. Entry `i`
applies from `i * timestep` to `(i + 1) * timestep` in elapsed seconds.

Here a parcel starts near 98% relative humidity. Remove 10 W/kg for 100 s,
then add it back for 100 s. Use one run so the second half starts with the
droplets and vapor left by the first.

```python
import numpy as np
from particula.dynamics.parcel import ParcelInitialState, run_parcel

fog = ParcelInitialState(
    dry_radius=np.array([60e-9]), number=np.array([4e7]), kappa=0.3,
    pressure=100_000, temperature=281.15, vapor=0.00662, dry_air_mass=0.4,
)
rates = np.repeat([-10.0, 10.0], 20)
cycle = run_parcel(fog, updraft=0, heating_rate=rates, timestep=5, steps=40)
print(cycle.liquid[::20] * 1000)  # g/kg dry air at 0, 100 and 200 s
```

Liquid rises to about 0.14 g/kg at 100 s and falls back below 0.001 g/kg.
Condensation releases heat during cooling and evaporation absorbs heat
during reheating. At fixed pressure, the change in `1005 * temperature +
2.5e6 * vapor` equals the accumulated heat in J/kg dry air. With
`phase_exchange=False`, only temperature responds to the heat in this
budget. Divide the accumulated heat by 1005 J/(kg K) to get the change in K.
Parcel volume can change even though pressure is fixed.

Nonzero rates require single-water CPU Radau. With a scalar or changing
wind, the solver adds the external heat to pressure work and latent heat.
Warp and multi-vapor runs reject nonzero rates.

### Cite a heating calculation

Two runs can reach the same temperature with different sources of heat.
To record the parcel calculation above, import `citations` from `particula`,
put the `run_parcel` call inside `with citations.collect() as run:` and
inspect `run.cite()` after the block. The supplied `heating_rate` tells
the solver how much power to add per kilogram of dry air. It gives no
information about the origin of that power.

If you calculate shortwave heating with `get_statistical_heating` from
`particula.dynamics.statistical_heating`, include that call in the same
block to record the optical methods used. The layer energy balance
receives credit only when an absorbing layer gains energy. A dark or
lossless column can still return optical diagnostics.
To impose its temperature tendency in K/s on this parcel, multiply it by
the parcel heat capacity of 1005 J/(kg dry air K). Passing a saved rate
alone leaves those references out. Likewise, replay can credit new water
growth without crediting the ascent that produced a trace.

[Heating individual droplets](../optics/optical-heating.md) solves a
separate particle energy balance. In a native CPU simulation, set
`capture_citations=True` when constructing `CPUSimulation` and inspect
`simulation.cite(mode="observed")` after stepping. Only accepted cycles
with absorbed energy select the illuminated-droplet reference. A dark
droplet can still lose water.

### Slow vapor and heat transfer at small drops

Repeat the ten-second ascent called `direct` with `mass_accommodation=0.1`
and `thermal_accommodation=1.0` in `run_parcel`. Compare the final wet
radii with the original `direct` result. Each coefficient is a
dimensionless fraction in (0, 1]. The first describes vapor sticking and
the second describes heat exchange with air molecules. Omit either one
or pass `None` to retain continuum transport for that process. **Even 1
adds resistance** because only a finite number of molecules strike the
surface each second.

The solver updates the [vapor and heat corrections](../../theory/clouds/kohler-activation.md#theory-6.1.3-eq10)
at each wet radius, with zero jump lengths. That equation shows full
thermal accommodation. For other values, divide the added term in the
conductivity denominator by `thermal_accommodation`. The effect decreases
as droplets grow. At 288.15 K and 850 hPa with both coefficients set to 1,
the growth rate at a fixed driving supersaturation is about 33% of the
continuum rate at 0.1 µm wet radius and 99% at 20 µm. Slower uptake can
raise the peak supersaturation during ascent. The equilibrium curve stays
the same.

Both options require single-water CPU Radau. They work with wind histories,
`heating_rate` and `cpu_rtol`. Warp, RK23, ROS3, gradients and multi-vapor
runs reject them. Multi-vapor `ParcelVapor.accommodation` must remain 1.
Replay and forced intervals still use continuum growth, so replaying a
recorded air history does not reproduce these corrections. If you save
a trace, include both settings in the `provenance` string passed to
`ParcelTrace.record`. The trace does not store them automatically.

### Choose a solver for a slow lift

The default `run_parcel` solver is a high-accuracy CPU reference. SciPy's
Radau solver chooses internal steps to meet tight error tolerances.
A slow ascent with many particles per kilogram of dry air can take many
such steps even when you request few samples. For a constant updraft in
a single-water parcel, try adaptive ROS3 on the CPU with Warp installed.
Its first call can include kernel compilation, so time a second call
separately.

Here two classes of five billion particles each rise 1 km at 0.067 m/s.
Sample every 10 m and compare the final liquid water in g/kg of dry air.
Allow extra time for the reference run.

```python
import numpy as np
from particula.dynamics.parcel import ParcelInitialState, ParcelROS3, run_parcel

start = ParcelInitialState(
    dry_radius=np.array([60e-9, 120e-9]),  # m
    number=np.array([5e9, 5e9]),           # particles per parcel
    kappa=0.5, pressure=100_000, temperature=288.15,  # Pa, K
    vapor=0.0075, dry_air_mass=1.0,        # kg/kg dry air, kg
)
speed = 0.067  # m/s
lift = dict(updraft=speed, timestep=10 / speed, steps=100)
reference = run_parcel(start, **lift)
ros3 = run_parcel(start, **lift, device="warp:cpu", adaptive=ParcelROS3())
relaxed = run_parcel(start, **lift, cpu_rtol=1e-7)
for path in (reference, ros3, relaxed):
    print(f"{path.liquid[-1] * 1000:.5f} g/kg")
```

All three runs give **0.57662 g/kg** to the precision shown. Check the
full wet-radius histories, peak sampled supersaturation and drift in
`vapor + liquid` against the reference before adopting a faster setting
for your aerosol. Agreement at the endpoint can hide differences during
activation.

Adaptive ROS3 cannot follow a `TabulatedUpdraft` or `CirrusWave`. With
single-water CPU Radau, you can raise `cpu_rtol` from the default `2e-10`
up to `1e-7` for a constant or changing wind. This relaxes the relative
and component absolute error tolerances by the same factor. These control
local error and do not guarantee accuracy over the whole lift. Warp and
multi-vapor runs reject `cpu_rtol`.

### Read or supply a trace

Each CSV contains one parcel ID and strictly increasing times. Its header is
`parcel_id,time_s,height_m,temperature_K,pressure_Pa,volume_m3,water_kg_per_kg_dry_air`.
The JSON carries the initial aerosol spectrum, initial wet radii, species
ownership, units, sampling rule and provenance. The supplied trace was generated
by Particula. A researcher preparing an external history can use the CSV/JSON
pair in the replay study download as a template. For an independent
fixed-grid reference, the [cavity study](../../studies/validation/prescribed-flow/cavity_replay.py)
uses face transfers and scalar snapshots from OpenFOAM.

Temperature, pressure, vapor and volume are prescribed. Supersaturation at a
record checks consistency with those inputs. Wet-radius and liquid histories
in the JSON are optional comparisons. Direct `liquid` is kg/kg dry air, while
replay `liquid` is kg per parcel. Multiply the direct result by `dry_air_mass`
before comparing them. In the ten-second example above, the largest class reaches
about 0.3151 µm in both runs.

Positive `water_exchange` means water entered the droplets. In replay,
`water_restored` tracks the net change in total water since the start.
A positive value means the prescribed vapor reservoir supplied water to
the parcel. A negative value means replay removed water to match the
prescribed vapor record. No particles leave with that water. If you need
rain to remove particles, supply a separate removal step.

## Advance droplets through a chamber interval

Use `advance_forced_interval` when you know how the air would
change without droplet exchange. Supply this **blank** history and the
current water mass of each class. Particula integrates growth and
evaporation with vapor depletion and latent heating throughout the
interval. The chamber retains fixed volume and dry air mass. There is
no expansion or pressure work. For temperature feedback, the carrier
uses its prescribed constant-pressure heat capacity `cp` per kg of dry
air. The example uses 1004.5 J/(kg K). This convention differs from a
sealed chamber energy balance based on constant-volume heat capacity.

This example starts with wet particles in a 0.25 m³ chamber holding
0.25 kg of dry air. The air cools and warms while a vapor source raises
the blank mixing ratio `q` (kg water/kg dry air). Each row gives one
time and each column one cell. The helper rebuilds the native air state
from temperature (K) and `q`. Use the carrier constants for pressure and
the parcel law's water gas constant for saturation pressure (Pa).

```python
from dataclasses import replace

import numpy as np
from particula.aerosol import Aerosol
from particula.dynamics.forced_parcel import (
    IntervalControls, IntervalForcing, ParcelBatch, WaterParcel,
    advance_forced_interval,
)
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from particula.util.constants import GAS_CONSTANT

water = WaterParcel(
    kappa=0.5, dry_density=1500.0, dry_lane=0, liquid_lane=1,
    gas_names=("water",), vapor_lane=0, rd=287.0, rv=461.505, cp=1004.5,
)
particles = ParticleData(
    masses=np.array([[[5e-17, 4e-15]]]), population=np.array([[5e7]]),
    charge=np.zeros((1, 1)), density=np.array([1500.0, 1000.0]),
    volume=np.array([0.25]), distribution_type="discrete",
)
dry_mass = np.array([0.25])
rho = dry_mass / particles.volume

def pressure(temp, q):
    return rho * (water.rd + water.rv * q) * temp

def chamber_state(bins, temp, q):
    vapor = rho * q
    es = 611.2 * np.exp(
        2.5e6 * 0.01801528 / GAS_CONSTANT * (1 / 273.15 - 1 / temp)
    )
    rh = vapor * water.rv * temp / es
    gas = GasData(
        name=["water"], molar_mass=np.array([0.01801528]),
        concentration=vapor[:, None], partitioning=np.array([True]),
    )
    air = EnvironmentData(temp, pressure(temp, q), rh[:, None])
    return Aerosol(particles=bins, gas=gas, environment=air)

temp = np.array([[289.0], [288.99], [289.0]])
q = np.array([[0.014], [0.01401], [0.01402]])
batch = ParcelBatch(
    state=chamber_state(particles, temp[0], q[0]), epoch=0, time_s=0.0,
    cell_id=np.array([7]), occupied=particles.population > 0,
    class_id=np.array([[42]]),
)
blank = IntervalForcing(
    epoch=batch.epoch, cell_id=batch.cell_id, volume=particles.volume,
    dry_mass=dry_mass, time_s=np.array([0.0, 0.01, 0.02]),
    temperature=temp, q=q, density=np.broadcast_to(rho, q.shape),
    pressure=pressure(temp, q),
)
trial = advance_forced_interval(
    batch, blank, process=water, device="cpu",
    controls=IntervalControls(end_s=0.02, max_step_s=0.002, method="rk23"),
)
next_q = q[-1] + trial.vapor_kg / dry_mass
next_temp = temp[-1] + trial.heat_net_J / (dry_mass * water.cp)
assert next_q[0] < q[-1, 0] and next_temp[0] > temp[-1, 0]
batch = replace(
    batch, state=chamber_state(trial.particles, next_temp, next_q),
    epoch=batch.epoch + 1, time_s=trial.end_s, event_state=trial.event_state,
)
```

Condensation leaves the air warmer and drier than the blank endpoint.
The signed transfers are totals per cell. Positive `vapor_kg` adds vapor,
and `heat_net_J` is the corresponding latent heat released to the air.
Both use the change in particle water from start to finish. The gross
heating and cooling totals retain each accepted step, even for a cycle
that ends where it started. Their rounded sum can lose a small net
transfer. Apply `vapor_kg` and `heat_net_J` once to the blank endpoint.
The air in `trial.samples` already includes
feedback and serves as a diagnostic.

For the next interval, add the next blank temperature and vapor changes
to the accepted `next_temp` and `next_q`. Start at `batch.time_s`, match its
new epoch and recompute pressure. Keep `event_state` with the particles.
Reuse `next_temp` exactly at the resumed clock. Even one binary64 spacing
of temperature change can invalidate the stored crossing history.
Preserve the accepted particle masses, class IDs, counts and dry air mass.
A class is active strictly above its local κ-Köhler critical wet radius.
`trial.activation` records the initial and accepted endpoint diagnostics.
`trial.events` gives interpolated crossings numbered per class across both
directions. An equality can need the next strict sample to resolve it.
Crossing times must establish an order within each cell. Two classes
with the same crossing time, even identical droplets with different
IDs, cause `IntervalFailure` for the whole batch. The input state stays
unchanged.

### Set up a batch and choose a step

- Use neutral discrete particles with one dry core and one liquid water
  lane, positive κ, 273.15–308.15 K and wet radii up to 30 µm. Supply
  binary64 physical arrays, masses in kg per particle and integer-valued
  counts in the represented volume. Set `occupied` from positive counts.
  Use unique int64 cell IDs and unique int64 occupied class IDs per cell.
  Class totals are packed by cell in input order, then by increasing ID.
  `trial.class_box` and `trial.slot` map them back to native slots.
  Zero-count padding stays unchanged. Empty cells follow the blank with
  zero exchange, as does the whole batch with `phase_exchange=False`.
- Include every original knot. The solver interpolates temperature and
  `q` linearly, derives pressure from the equation of state and lands on
  knots and requested `output_s` clocks. Optional `StageCheck` records
  must match `stage_manifest` in order by ID, time and zero-based segment.
  Coincident checks retain distinct IDs and add no steps.
- The default `fixed_relaxed` advances squared radius at `max_step_s`,
  shortening steps to land on required clocks. It fails on invalid steps.
  Adaptive `rk23` integrates water mass, controls errors in particle water,
  vapor and temperature across the batch and restarts at the ceiling at
  each knot. It retries smaller steps within the configured limits.
  Gross condensation can use only vapor present at the start of the step.
  Neither method clips an excessive transfer or credits simultaneous
  evaporation toward demand. Exact depletion of a positive donor
  requires refinement. This includes condensation that leaves zero
  vapor after applying the cumulative feedback to the current blank.
  If a cell starts with bare cores and zero vapor, RK23 can exhaust its
  retries when vapor arrives from the blank or from evaporating neighbors.
  Even on a finer mesh the first step cannot spend newly supplied vapor.
  The whole proposal then fails and the initial state stays unchanged.
  Use elapsed seconds from a nearby origin. At 1,000 s the spacing
  between binary64 clocks is about 1.14 × 10⁻¹³ s. Short intervals can
  lose precision at that origin. RK23 can shorten a step to resolve the
  stage clocks. It prefers a split that can reach the next required time
  within the controller’s fivefold growth limit. If the search finds
  only shorter first steps, RK23 takes the longest it found and continues
  adapting. Error control can also require more steps. An unresolved
  stage clock on any step fails the interval. The proposed duration may
  be shorter than `min_step_s` only to reach a knot or requested output.
  Clock rounding can slightly shorten or lengthen the recorded duration.
  Policy version 1 rejects a step or RK23 stage offset if its recorded
  duration differs from the requested duration by more than one part
  in a billion.
- `trial.steps` records actual changes in kg by packed class. The carrier
  contribution `background_change_kg` comes from the prescribed knots.
  `residual_kg` records any remaining vapor imbalance. Inspect
  `trial.attempts` for accepted and rejected rate evaluations. Each
  evaluation includes the raw squared-radius tendency in m²/s and
  `liquid_mixing_rate` in kg of water per kg dry air per second.
  Rejected attempts contribute nothing to the transfers. The final
  consistency check includes rounding from both gross heat transfers
  because condensation and evaporation can nearly cancel. Each step
  is checked locally first. Its vapor budget accounts for rounding in
  the cumulative class gains used to reconstruct air at both endpoints.

### Choose a CPU backend

Use `device="cpu"` for NumPy or install Particula's optional
[`gpu` extra](../gpu/index.md#install-warp-for-your-project) and pass
`device="warp:cpu"` for compiled Warp kernels on the CPU. Use the same
native `Aerosol` and forcing for both. For example, replace the call
in the chamber example with

```python
trial = advance_forced_interval(
    batch, blank, process=water, device="warp:cpu",
    controls=IntervalControls(end_s=0.02, max_step_s=0.002, method="rk23"),
)
assert trial.device == "warp:cpu"
assert sum(a.kernel_launches for a in trial.attempts) > 0
```

The Warp path packs occupied classes on the host and binds their arrays
as CPU views. The kernels compute growth, the fixed relaxed update or
RK23 stages and the error estimate. Air reconstruction, donor checks,
adaptive control, events and transfer accounting stay on the host.
Each launch completes before Particula uses its output. Empty and
phase-off batches require no growth launches. The proposed particles
are a detached host copy. This CPU path uses no GPU. Neither forced
Warp backend supports gradients.

### Run the interval on CUDA

The CUDA path supports only `cuda:0`. Select the visible GPU before
initializing Warp. With Warp installed, replace the chamber call with

```python
from particula.dynamics.forced_parcel import to_cuda_batch

resident = to_cuda_batch(batch, device="cuda:0", max_device_bytes=256 << 20)
proposal = advance_forced_interval(
    resident, blank, process=water, device="cuda:0",
    controls=IntervalControls(end_s=0.02, max_step_s=0.002, method="rk23"),
)
trial = proposal.readback()
assert trial.device == "cuda:0"
```

Upload once at the accepted boundary. This creates detached particle, gas
and environment mirrors, validation copies and a host snapshot of the
native batch with its IDs. Keep them unchanged. The call uses the upload
stream, orders it with the caller's current stream and synchronizes before
return. Use a new snapshot for a new epoch. A native host batch alone cannot
select CUDA and there is no device fallback.

The host interpolates the prescribed air, uploads each stage's blank and
controls the adaptive clock from device status and error estimates. CUDA
computes donor limits, air feedback, growth, step updates and signed totals.
Particle inventories, stage records and exchanges remain on the device until
you request the trace. The device proposal is provisional. Only
`readback()` checks the complete ledgers, tracks activation and returns a
host trial for acceptance. As on CPU, apply its transfers once. Discard the
whole proposal on failure or veto.

`proposal.allocated_bytes` counts cumulative device array payload, including
the upload, scratch and retained stages. The default limit is 256 MiB per
snapshot and call. It excludes Warp's allocator cache, compiled code and host
storage. Inspect `trial.operations` for launch sizes, explicit barriers and
bytes copied in each direction. Full readback copies all recorded probes and
can be expensive. The chamber tests check numerical parity, not performance.

Unsupported devices and invalid inputs raise `ValueError`. Warp launch
errors abort the interval without retrying on NumPy. A failed integration,
unresolved crossing or exhausted
`max_trials` or `max_records` limit raises `IntervalFailure` for the whole
batch. Inputs remain unchanged. Only accept a complete, current trial.
To reject it, discard it and keep the previous particles, air, event
history and clock together.

## Advance growth after transport

When a host model has already moved the air and particles, use
`advance_host_interval` for the water exchange step on the CPU. Start
from the **post-transport** air and particle masses. Hold dry density
and represented volume fixed in each cell during this call. For a pure
split step, repeat the opening air at the two forcing knots. Only droplet
exchange then changes the air. Supplying a varying blank applies that
history as well, so leave out changes the host has already applied.

Here the host supplies one weighted droplet slot and one free slot. Reuse
`water`, `chamber_state`, `pressure`, `dry_mass` and `rho` from the
[chamber setup](#advance-droplets-through-a-chamber-interval) for the
same 0.25 m³ cell. The air starts at 289 K with 0.014 kg of vapor per kg
of dry air. Check that condensation dries and warms the cell.

```python
from particula.dynamics.forced_parcel import advance_host_interval

carried = ParticleData(
    masses=np.array([[[5e-17, 4e-15], [0.0, 0.0]]]),
    population=np.array([[5e7 + 0.25, 0.0]]), charge=np.zeros((1, 2)),
    density=np.array([1500.0, 1000.0]), volume=np.array([0.25]),
    distribution_type="particle_resolved",
)
t_air = np.full((2, 1), 289.0)
q_air = np.full((2, 1), 0.014)
opening = ParcelBatch(
    state=chamber_state(carried, t_air[0], q_air[0]),
    epoch=1, time_s=0.0, cell_id=np.array([7]),
    occupied=carried.population > 0, class_id=np.array([[42, 0]]),
)
split = IntervalForcing(
    epoch=opening.epoch, cell_id=opening.cell_id, volume=carried.volume,
    dry_mass=dry_mass, time_s=np.array([0.0, 0.02]),
    temperature=t_air, q=q_air, density=np.broadcast_to(rho, q_air.shape),
    pressure=pressure(t_air, q_air),
)
growth = advance_host_interval(
    opening, split, process=water,
    controls=IntervalControls(end_s=0.02, max_step_s=0.002, method="rk23"),
)
q_after = q_air[-1] + growth.vapor_kg / dry_mass
t_after = t_air[-1] + growth.heat_net_J / (dry_mass * water.cp)
assert q_after[0] < q_air[0, 0] and t_after[0] > t_air[0, 0]
```

On acceptance, adopt `growth.particles` and apply both transfers once,
as above. In `growth.cell_id` order, each entry covers `start_s` through
`end_s`. Evaporation adds vapor (positive kg) and cools the air (negative J).
Empty cells have zero transfers. You can discard the proposal on veto.
An invalid input or failed trial leaves the entire opening unchanged.

Both neutral `discrete` bins and `particle_resolved` slots accept fractional
counts per represented volume. Masses are kg per member. The solver keeps
the counts, dry cores, slot order and padding. Free resolved slots require
zero count, masses and charge. The same two material lanes, 273.15–308.15 K
range, 30 µm wet radius limit, vapor checks and step controls apply here.
Each call can start with new counts, IDs, air density and forcing. Leave
`event_state=None`. The call rejects activation histories and returns no
trajectory. Use `advance_forced_interval` for continuous activation tracking.

## Start a rising parcel from statistical particles

Use `StatisticalParcelHandoff` from `particula.dynamics.statistical_parcel`
to carry the current water inventory of a fitted box into a parcel. Construct it with the aerosol,
a tuple of `ParcelVapor` definitions in native gas order, and the activity
strategy for the wet material order. The vapor named `water` selects the
liquid-water material lane. The remaining materials follow the fitted dry
species order. Each gas requires a matching molar mass and partitioning flag.

Pass `handoff.initial` to `run_parcel`. It starts from the stored wet mass
of every weighted node. Pressure, temperature, gas concentrations and the
initial air volume determine the dry-air mass through the ideal gas law.
The closed wet multi-vapor model then advances these classes with its
existing CPU Radau or adaptive CUDA solver. Initially dry nodes can activate
when the vapor supply allows growth. On CUDA, the wet multi-vapor path
requires a device activity provider and a constant updraft. Parcel ROS3
uses a dense Jacobian with a 32 MiB workspace limit. Check the number
of active quadrature nodes when selecting a method for a large parcel.

With `quadrature="auto"` and one interval per flank, the handoff first
tries the flank nodes. It reserves two coordinates and budgets one per
declared vapor per node, including disabled vapors, up to a target of
1,536 coordinates. If the flanks exceed this target, it uses one node per
subgroup when that fits, otherwise one per row and charge class. Detaching
a transport parcel preserves distinct chemistry ranks and can therefore
change which approximation the handoff selects. Compare
`len(handoff.initial.number)` before and after detachment. To retain the
flanks explicitly, set `quadrature="flank"` and check solver capacity.

Use `handoff.aerosol_at(trajectory, sample)` to export a statistical snapshot
at an output time. The number of physical particles stays attached to each
class, while the air volume changes. For each exchanging vapor, check that
the gas mass change `c(t) V(t) − c(0) V(0)` is equal and opposite to the
change in its particle inventory. To initialize a new box from this
snapshot, retain its updated temperature, pressure and volume.

## Move a named vapor between cells

This two-cell control uses the trace above in both cells so transport and uptake
are easy to isolate. Start with 10 µg of organic vapor in the lower cell,
prescribe a flow of 0.01 m³/s into the upper cell, and let a first-order sink
there transfer vapor to particles. The receiver's gas plus particle inventory
must equal the cumulative mass across the face.

```python
from dataclasses import replace
from particula.dynamics.parcel_cluster import Connection, ParcelCluster, run_cluster
from particula.dynamics.parcel_replay import OrganicForcing

lower = replace(trace, organic=OrganicForcing(name="SOA", initial_gas=1e-8))
upper = replace(trace, parcel_id="upper", organic=OrganicForcing(name="SOA", uptake_rate=0.25))
edge = Connection("lower", "upper", flow=0.01)
cluster = ParcelCluster.regular(
    {"lower": lower, "upper": upper},
    shape=(1, 1, 2), widths=(1.0, 1.0, 1.0), connections=[edge],
)
run = run_cluster(cluster, max_step=0.0125)
receiver = run.parcels["upper"]
received = receiver.organic_gas[-1] + receiver.organic_particle[-1]
np.testing.assert_allclose(received, run.transfers["lower", "upper"][-1], rtol=1e-10, atol=0)
```

For distinct histories, supply a trace for each ID that covers the same start
and end times. Regular layouts assign traces in insertion order, with the last
axis changing fastest. Cell widths in metres define the geometry for particle
crossings. Each trace's physical volume sets the gas concentration used for
exchange. Custom layouts can specify centers, directed connections and optional
axis-aligned bounds. Binned particle exchange requires matching dry-radius
classes, hygroscopicity and an explicit common dry-material density. Inspect
`run.inventories_transferred` for the component inventories by directed connection.
[Unequal-volume exchange and CUDA gradients](../../studies/examples/thermodynamics/parcel-experiments/parcel_cluster.py)

For weak uptake in an initially uncoated, isolated parcel, read the mass
in `bin_organic` directly. Subtracting two nearly equal gas inventories can
hide that gain. After strong uptake, read the remaining vapor in
`organic_gas`. Both fields report kilograms per parcel.

For a scheduled organic addition, supply one rate in kg/s or one total in kg
per trace interval using `OrganicForcing.rates` or `.totals`. A total enters
once at its interval's right endpoint. To resume, call `replay` with
`stop_index`, save the returned `checkpoint`, and pass it back with the same
trace, species order, `max_step` and humidity perturbation. Look up gas lanes
by name in `gas_species` when reading `gas_masses`.

## Follow individual particles

Use `advance_motion` with a `MotionState` when the observable is a crossing
time or an individual's destination. Supply cell bounds, a stable ID and
world position for each particle, an air velocity and per-cell capacity.

In free flight the particle immediately moves with the local air plus a
downward Stokes–Cunningham terminal slip under standard Earth gravity.
For motion relative to the cells, `advance_motion` also subtracts the mesh
velocity. It omits particle inertia and acceleration due to electric forces.

The Reynolds number check tests for creeping flow. A particle can pass
that check even if it has had too little time to reach terminal speed.
For a release from rest or a sudden change in wind, compare the flight
time or the timescale of the wind change with the
[particle response time](../../theory/properties/drag-inertia-settling.md#theory-3.3.2-p2).
Estimate it in seconds by dividing the terminal slip speed in m/s by
9.80665 m/s². If the flight or wind change takes about this long or less,
the initial acceleration can matter. A shorter numerical step cannot
recover it.

Each returned event identifies the particle, time, source, destination and
boundary action. At a retaining wall a particle can slide along the face.
If its velocity relative to the mesh still points through the wall, it
crosses as soon as it reaches a shared patch, even at the end of a step.
If it reaches several patches at their common rim at the same time, the
neighbor with the smallest cell ID receives it.
For example, a particle sliding along a shelf under gravity starts falling
through an opening when it reaches the rim. The receiving cell's velocity
then governs its motion. Exterior faces retain particles by default. Periodic
faces wrap, open faces register departures, and depositing faces record
deposition. In a translating mesh, compare height both above ground and
relative to the moving cells. Carry the returned state into the next interval
to preserve contacts and the geometry phase.

During a slide the solver checks the path against both transverse bounds
of each opening. An event for a different particle leaves that path intact.
Within a call the solver keeps each axis's current flight start as an
exact ratio for arrival comparisons. After transfers between cells with
different winds, the numerators and denominators can require more bits.
Long sequences of crossings can therefore take more than linear time.

Event times use float64. Two events can have the same recorded time even
when one occurs first and determines whether a slot is available. Ordinary
float64 checkpoints can be saved as JSON. An explicit NumPy `longdouble`
duration or a starting time that needs the extra precision keeps the clock
in extended precision. Checkpoints containing `longdouble` fields must stay
in memory. An ordinary step from an exactly representable time returns to
a float64 clock and uses each particle's stored position for routing.
If rounding moves that position onto a rim, a grazing path can cross on
restart even when the uninterrupted path would miss by less than one
coordinate spacing.

When checking periodic motion, count the crossings along the path and
compare the final position with the distance travelled. For example, a
particle starting at x = 0.5 m in a 1 m periodic cell at 1 m/s wraps after
0.5 s and 1.5 s. After 2 s it returns to x = 0.5 m. Stopping at 1.5 s
instead leaves it at x = 0 m, ready to continue from the receiving face.
This also applies when the absolute clock is so large that several events
can share a recorded time. The solver checks travel to the seam and
across intermediate cells from each particle's own flight origin.
It uses that origin to locate the next crossing even when a different
particle exits or slides through an opening. An earlier contact on
another axis can stop the particle before its next wrap. Within a call,
the receiving wind starts at the particle's own impact time, even if a
batch records the wrap early or the new wind runs along the face.
Even when the next wrap lies beyond the checkpoint, the solver checks
travel to walls and outlets on the other axes, including after restart.
Keep the event history when restarting. The solver follows each
particle's shared transfers back to the periodic path. It uses the
current relative wind and retained walls to recognize a receiving flight
even after several turns. This includes a flight aimed at a shared
opening into a cell with a transverse periodic path, even if another
face intercepts the particle first. A wall stops motion normal to the wall.
Drift along it can still carry the particle into a shared opening.

A restart begins at the saved position and time. For example, at an
offset of 2⁵⁰ m, neighboring float64 coordinates are 0.25 m apart.
A particle 0.0625 m short of a face can round onto it. Its checkpoint
can then be identical to one from a different flight. The solver cannot
recover the missing distance, so the receiving wind can act earlier
on restart than in an uninterrupted call. Use local coordinates when
the distance to a face matters at that scale.

Ordinary grouping still allows nearby contacts. A second contact just
outside the local timing window can join a batch only if the first
arrival is close enough to both the checkpoint and that contact.
A retain preserves that decision for unchanged motion when the
particle reaches the endpoint in the batch. A later grouped contact
cannot start another window after the retain. If a particle reaches
only an earlier wall, a peer exiting on the same axis leaves the
particle's later contacts undecided, even if the exit rounds to the
checkpoint. A grouped hit on another axis can set the next batch
time only if its flight continues. A retain preserves that motion.
An exit discards the remaining hits. For example, after an x
contact, a peer's pending y exit can set the next batch time.
That peer's projected z hit after the exit cannot. A transfer starts
a new flight and the solver checks its contacts again.
A peer can set the reported time of a batch. To choose a patch on a
periodic path, the solver evaluates all coordinates at the particle's
first contact or the checkpoint, whichever comes first.

A periodic departure that misses the endpoint keeps its slot occupied.
If a resident touches another wall before leaving, the solver checks
its new path before allowing an entry that depends on that departure.
An open or depositing face can free the slot before the next wrap.
On a periodic path, an earlier entrant cannot use a later departure
outside the simultaneous exchange window, even if the events have the
same recorded time. For a diagonal entry the crossing point determines
which slot is needed. While the entrant waits, it keeps its own slot.
The solver checks each upstream slot until its occupant leaves, even if
the original periodic departure has already occurred on another axis.
It follows the direction of active flights and saved shared crossings,
including turns that start when a transfer reaches a new wind.
A new turn can bring another face of an existing flight into the
exchange, even if the flight already follows a periodic path or
started at a receiving face. Entries into a periodic receiving cell
count even when a gap separates it from the source. This includes
particles approaching in the opposite direction along the wrap
axis, even at a self-wrap or upstream of the seam.
For example, an upstream entry due at +0.515625 s
stays in its source cell at a +0.5 s checkpoint even when both times
round to the same value on the absolute clock.

Transfers committed together on one axis can exchange slots. First the
solver groups contacts into a batch. An earlier hit, even in an unrelated
cell, can end that batch before both transfers qualify. Within the batch,
measure each arrival from the first change in the connected exchange.
An entry into a free slot can set this time. If one transfer has to
wait, check the destination of any earlier contact on another axis
before allowing that contact to proceed. The exposed contact keeps
its place while that slot clears. If it takes the particle to a
different cell, the solver rechecks upstream entries using the
new route and discards the old release time. This recheck starts
downstream and follows the chain back through cells with only one
way out.

Two entries can compete even when the receiving cell starts empty.
Suppose a particle enters at +0.25 s and leaves at +0.375 s on
its way to a periodic face. A second particle arriving from the
side at +0.5 s can reuse that slot. At +0.3125 s it needs another
slot. At exactly +0.375 s, a y entry precedes a z exit and still
needs another slot. Two simultaneous z transfers can exchange
the slot. The first arrival determines when to reconsider later
approaches to this cell. Each particle keeps its own departure time
when the solver checks the slot it leaves behind.

A resident can free a slot along a different axis even when its
velocity toward the periodic face is zero. For example, an exit
through the roof at +0.375 s clears the way for an entry through
the side at +0.5 s. An exit at +0.625 s is too late. If the resident
needs to enter another occupied cell, its occupant must also leave
in time. This applies even if the incoming particle must first turn
into the wind that carries it to the periodic face. A peer can set
an earlier batch time for the exit. Its record still gives the
position at the actual impact.

The solver checks residents of the first cells reachable from a
periodic path, including through a side opening or across a gap.
Their outlets keep the same cutoff after a restart, even if the
possible entrant has already left the domain. If an incoming parcel
turns onto the path, the solver checks the wind at each intermediate
cell before a later transfer can take or free a slot. For example,
if a parcel arrives at +0.5 s and leaves at +0.5625 s, a competitor
at +0.625 s can use the same slot. A resident leaving at +0.5625 s
cannot free that slot for the arrival at +0.5 s. An active transfer
from a side cell also depends on its destination's release, even
before the incoming parcel turns.

The path continues in the same direction through shared faces
after a wrap, even if the landing cell is empty. The next occupied
cell may lie along that path or through a side opening at its end.
In both cases, the resident must reach its outlet in time. Moving
the seam across an empty cell does not change the order of arrivals.
The receiving wind and the remaining travel time determine whether
an approach can compete for a slot. If the projected arrival ties
an eligible entry or precedes it, resolve the turn first. A later
projected arrival leaves the entry in its usual axis order.

A particle that wraps into the same cell can still reach a side
opening. For example, after entering at +0.125 s it might wrap twice
and need a neighboring slot at +0.5 s. An occupant due to leave at
+0.5625 s still holds that slot. A roof contact along the way can
stop or wrap the vertical motion while the particle continues
toward the opening.

At simultaneous x and y wraps, the x contact sees the position
before y wraps. A particle retained at the x wall can also enter
an opening immediately after the y wrap. At a three-way tie this
opening can take precedence over a z outlet. A wall held from
an earlier contact or a saved checkpoint also remains active.
If a grouped x retain comes first in axis order, the y wrap
can expose a narrow strip immediately, even when the unrounded
x contact time is slightly later than the wrap.
For example, a particle can stay on the y wall, wrap in x at
+0.25 s and slide into a shared strip at +0.375 s. A resident
due to deposit at +0.5625 s still occupies the destination then.
The solver checks shared strips at each possible return within the
flight, skipping periods that cannot reach them. Searching for a
narrow opening can still take many steps when wrap periods differ
slightly and the flight spans many returns.

When two approaches reach the same cell, the first turn and the
first arrival can belong to different particles. Both times matter.
An occupant waits for the earlier turn to be resolved. A competitor
must respect the checkpoint even before the other particle reaches
the side opening. This applies even when a particle must first
cross several cells to reach the seam. It includes a wall contact
in the starting cell and a sideways route through an ordinary
cell to a second periodic seam.
Each approach keeps its own settling speed. Motion
parallel to the opening leaves independent entries alone. If a
projected turn delays both axes of a resident, that delay alone
does not change which axis goes first.

If two x transfers need an earlier z exit, the pair waits for that
exit. Measure the window from the first of the three arrivals, even
when the last cell has spare capacity. For example, an exit four
spacings before the first x transfer can support a second x transfer
twelve spacings later. A delay of fourteen spacings exceeds the
window. If the first x transfer precedes the exit, it sets the
start of the window instead.

When both contacts fall after the checkpoint and qualify
only through ordinary grouping, they keep the usual axis order.
An exit on a higher axis cannot free a slot for an earlier axis
in that group.

For ordinary float64 motion, allow 16 float64 spacings of the individual
flight duration (minimum scale 1 s) only when the allowance is shorter
than the flight. Even a modest change in the start time can change
the spacing of the absolute clock and which hits share a batch.
Neither a coarse clock nor a chain of near ties can extend the local
allowance. A restart begins a new flight. For
example, two arrivals about 512 s into a flight and about 9 × 10⁻¹³ s
apart can exchange slots. An exact checkpoint at 500 s leaves about 12 s
of travel. Its smaller allowance can make the same exchange fail a
capacity check.

If a participant's starting coordinate needs more precision than float64,
the entire connected exchange uses exact slot ordering. This also
applies when both arrivals round into the batch just after the cut.
Independent ordinary exchanges keep their own windows through the
checkpoint, even when a particle elsewhere slides along a wall.
During slide tracking, the solver checks that allowance before
rounding the absolute arrival time. At a start time of 2⁵⁰ s, a
flight lasting 16/15 s and a 1 s checkpoint have the same rounded
timestamp. Even if the position rounds onto the face, the transfer
must wait. A resident whose departure misses the cutoff still
occupies its slot. If the resident wraps in the same exchange,
a projected outlet hit after that wrap cannot reserve its old slot.
Wider clocks and clocks in the largest float64 exponent range require
exact slot ordering.

Rounding a position onto a face can still allow an ordinary exchange
between cells. Two positions can both round onto their faces while
the underlying arrivals are too far apart to exchange slots. This
also applies when the two faces are perpendicular. If the batch admits
both transfers, the earlier entry needs a free slot. A full destination
then causes a capacity error and leaves the input checkpoint intact.

For an eligible transfer, the solver checks the ordinary rounded
arrival time when deciding whether to wait for an excluded departure.
Consider a shared transfer four float64 spacings of 1 s after a
0.5 s checkpoint. At a start time of zero, the arrival rounds past
the cut. If the resident cannot leave, the transfer waits and an
eligible alternative can go first. At a start time of 2⁴⁸ s, the
same eligible arrival rounds onto the cut. It needs a slot there,
so it can use spare capacity and fails if the cell is full. Rounding
cannot make an ineligible transfer eligible.

An eligible exchange keeps ordinary axis order. For example, at an
x coordinate of 2⁵² m a displacement of 0.6 m rounds onto a face 1 m
away. If a y contact occurs at that point and the x exchange still
uses the same available patch, x can commit first. A blocked patch or
an extended clock can change this order.

During slide tracking, the local allowance applies to exchanges.
An open or depositing outlet outside that exchange gets no extra
time. For example, start at 0 s and let a y wrap arrive just before
the 0.5 s checkpoint. If a grouped x hit falls four float64 spacings
of 1 s past the checkpoint, a shared x transfer within the exchange
window can still go first. An x outlet at that time misses the
cutoff, so the particle wraps instead. An outlet exactly at the
checkpoint keeps x priority.

For that late x transfer to release a slot off the periodic path,
the impact must land on the shared patch and an incoming transfer
must reach the cell in this batch. A shared strip elsewhere on the
face or a particle still approaching the cell cannot supply the
allowance. If the incoming parcel leaves through an outlet, wraps
or changes cells first, its old trajectory cannot supply a slot.
A retained contact can still allow travel along the other axes.
When one transfer drops out, check the next eligible axis before
rejecting releases farther along the chain. Only the route taken
can supply a slot. For example, if a y transfer is confirmed, a
fallback z transfer from that particle cannot support another
release. Within a batch, a closed exchange can supply its own
slots when those transfers are each particle's first eligible
choice. Resolve any changes in that exchange before rerouting
particles that depend on it. The cutoff applies even when adding
the flight duration to the start time rounds the late hit onto
the checkpoint.

Each pass commits one axis and then checks the remaining contacts
again. During a slide, a y arrival has already committed by the time
a late z transfer could release its slot. That y arrival cannot keep
the late z transfer eligible, so the proposed z transfer cannot justify
a late x release. An on-time z transfer can still support x.
If that partner takes an earlier x transfer instead, its abandoned
z entry cannot support another release. Check each affected release
again using the surviving routes. For example, an earlier z departure
can delay a proposed x entry and expose a y transfer by the same
particle. If the y transfer has a partner, it can support releases
in the y destination. The abandoned x entry supplies no slot.
If the x entry is blocked, a y release hidden behind it must
occur strictly earlier to take its place.
This restriction can change which
cell a parcel wraps into compared with ordinary grouping, where
the side contacts can go first.

When conditional releases depend on one another and lack independent
support, the solver can drop those alternatives together. This can
happen in both symmetric and asymmetric groups.
Resolving large groups of mutually dependent choices can take
quadratic time and storage.

Where a shared patch covers part of a periodic face,
the patch takes precedence at the crossing point. Outside the patch,
a wrap back into the same cell requires enough travel even if rounding
puts the stored position on the face. In the largest float64
exponent range, the solver uses the rounded arrival time to decide
whether the crossing reaches the endpoint.

At a periodic crossing, the source face must overlap the receiving face
on the opposite side of the domain over a positive area. A particle sliding
along a wall can wrap at the edge of that overlap. A cell that touches the
source only along a line or at a point cannot receive it. If several valid
patches contain the crossing point, the smallest cell ID wins the tie.

The [lofting study](../../studies/examples/thermodynamics/parcel-experiments/cluster_lofting.py)
tracks 1,024 particles per layout. It uses Warp on the CPU for particle motion
and Matplotlib for the figures. The `gpu` extra supplies Warp. No GPU is
required. If you already use `standard`, add `gpu` with
`python -m pip install "particula[standard,gpu]>=0.6.0"`.

In a fresh environment, install the two required extras and run the bundled
script from your shell.

```bash
python -m pip install "particula[gpu,plot]>=0.6.0"
docs="$(python -m particula_docs)"
python "$docs/studies/examples/thermodynamics/parcel-experiments/cluster_lofting.py"
```

Look for 704 top exits in the stack and 9,984 group passages in the periodic
row. Call `simulate(replicas_per_stratum=16)` to release
2,048 per layout, or supply `device="cuda:0"` for native CUDA. The release
catalog and final destinations share a row for each ID. Smooth humidity and
flow sensitivities use the replay and exchange paths. Discrete crossing runs
reject gradient requests.

## Use one flow for parcels and stationary grids

Use `FlowFactory` to construct a `uniform`, `sounding`, or `dune` provider.
Each samples east, north and vertical wind (m/s), temperature (K), pressure
(Pa) and vapor (kg/kg dry air). Its `parcel_trace` method takes an initial
world position, times, and a native aerosol template and returns the moving
center and a trace for `replay`. Supply normalized SI sounding columns
`height_m,temperature_K,pressure_Pa,vapor_kg_per_kg_dry_air,east_m_s,north_m_s`.
The profile must cover every sampled level.

This example transports one named gas through a periodic horizontal layer
over 10 seconds. The layer is 5 m thick. Cell IDs follow C-order x, y, z
indexing. Each inventory entry is kg per physical cell. Change the shape to
`(32, 1, 8)` for a vertical section or `(32, 8, 8)` for a volume and set
bounds appropriate to the experiment.

Check the air balance before advancing the tracer. For this periodic wind,
both five-second intervals should give zero net gain in every cell.

```python
import numpy as np
from particula.coupling import FlowFactory, FlowGrid
from particula.coupling.flow_replay import GridReplay
from particula.coupling.flows import DirectionalMixing
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun

wind = FlowFactory().get_strategy("uniform", {
    "velocity": (2, 0, 0), "temperature": 290, "pressure": 100000,
    "vapor": 0.008,
})
grid = FlowGrid((32, 8, 1), ((0, 160), (-20, 20), (0, 5)),
                ("periodic", "periodic", "closed", "closed", "closed", "closed"))
forcing = GridReplay.record(grid, wind, [0, 5, 10],
                            DirectionalMixing((0.5, 0.2, 0)),
                            provenance="uniform wind control")
gain = forcing.net_volume_gain_fraction()
np.testing.assert_array_equal(
    gain, np.zeros((len(forcing.frames), len(grid.volume)))
)
mass = np.zeros((len(grid.volume), 1))
mass[4, 0] = 1e-6
run = GridRun(forcing, InventoryLayout(("organic",)), mass)
for frame in forcing.frames:
    run.advance()
np.testing.assert_allclose(run.budget()["state"], [1e-6])
```

For volume-based forcing, `GridReplay` checks that neighboring cells agree
on shared faces but allows a net gain or loss of air in each cell.
`gain[i, j]` is the air volume entering cell `j` minus the volume leaving it
between `forcing.times[i]` and `forcing.times[i + 1]`, divided by that cell's
physical volume. A value of +1 means one cell volume of net inflow over the
interval. Negative values mean net outflow. Small residuals can come from
roundoff, so use a tolerance appropriate to the precision of your forcing.

For example, a 1 m/s wind blowing along a row of 1 m cubes for one second
fills the last cell with one extra cell volume if the inlet is open and
the outlet is closed. The wall blocks outflow while the upstream face still
admits air. A uniform tracer can then concentrate at the wall even when
its mass budget closes. Check the boundaries if you expect incompressible
flow. Net outflow can be physical when rising air expands.

With fixed `dry_air_mass`, the face transfers are in kg of dry air.
`GridReplay` requires them to balance in each cell and
`net_volume_gain_fraction()` raises `ValueError` for this forcing.

`DirectionalMixing` supplies grid-line diffusivities (m²/s). The terrain
grid uses a diagonal diffusion approximation in layer coordinates.

For stability-class spreading, use `StabilityMixing("D", source_x=...)`
with a flat grid, uniform steady wind along positive x and a nonperiodic
inlet downstream of the source. Initialize the inlet with the plume width
at that distance. The Briggs open-country widths apply from 100 m to 10 km
downwind of `source_x` for averages of about 30 minutes. In classes A and B
the vertical width follows Pasquill's curves only until it reaches 100 m,
at 500 m downwind for A and about 830 m for B.

Compare a steady release with
[`gaussian_plume`](https://particula.science/API/particula/coupling/dispersion/#particula.coupling.dispersion.gaussian_plume),
which uses the same widths. For an instantaneous release with constant
diffusivities, use
[`puff_concentration`](https://particula.science/API/particula/coupling/dispersion/#particula.coupling.dispersion.puff_concentration).

Upwind advection adds numerical spreading that decreases with cell size.
For uniform one-dimensional advection its added variance is
$|U|\,\Delta x\,(1-|U|\Delta t/\Delta x)t$, using the actual substep.

`InventoryLayout` maps named gases, bins and materials to extensive lanes.
Give `GridRun` the initial inventory at its original precision. It raises
`ValueError` if converting to float64 would erase a nonzero gas mass,
particle count or material mass. This keeps an occupied bin from
disappearing before the first interval. If you convert the array first,
including with `InventoryLayout.validate`, the run can only check the
rounded values.

For neutral native discrete boxes, `pack` multiplies each sample's bin
counts by physical cell volume divided by represented sample volume. This
gives counts in the physical cell. Per-particle masses times those counts
give kg per cell, while gas density times cell volume gives kg per gas lane.

Scaling a sample's count and volume by the same factor preserves its
number density. Even when the volume ratio alone rounds to zero or
overflows, `pack` checks the final cell count. Near the float64 range
limits it computes each material mass from the unrounded count. An empty
bin contributes zero count and mass. If a positive cell count or material
mass would round to zero or overflow, `pack` raises `ValueError` before
transport or uptake. The stored masses divided by the stored count must
also give valid per-particle masses. For example, rounding a tiny count
down can make this quotient overflow even when both cell inventories fit.

`unpack` scales cell counts to the target sample volume, divides occupied-bin
mass by cell counts, and retains the template mass coordinates in empty bins.
For gas, both the stored mass in kg and the restored concentration in
kg/m³ must fit in float64. If conversion would erase a nonzero gas mass,
`pack` or `unpack` raises `ValueError`. Before rescaling to native quantities,
`unpack` also rejects a count or material mass that would round to zero
in the grid's float64 inventory.
[Air volumes in particle studies](../migration/v0.4.0/index.md)

Supply `Uptake` for first-order transfer of a named gas into an occupied bin.
After all transport substeps, `GridRun` applies uptake once over the full
forcing interval. Only cells where the bin is occupied at the end of
transport undergo uptake.

For weak uptake, check the receiving material in `run.snapshot()["state"]`
in kg per cell. If that material starts at zero, its mass shows the
transfer even when the gas loss is too small to change the stored gas.
When the exposure (rate times duration) rounds to the smallest normal float64
value or below, `GridRun` uses the original rate, duration and gas mass
to round the transfer once in kg per cell. In this exposure range,
transfers at or below half the smallest positive float64 mass round
to zero. Above this exposure cutoff, intermediate rounding near the
storage limit can change whether an interval passes the per-particle
mass check. A positive transfer can still be too small to change an
existing material inventory.

Even a normal cell mass can round to zero when divided among many
particles. If a newly resolved product would vanish per particle,
`GridRun` raises `ValueError` and leaves the interval uncommitted.
You can retry a live interval with revised forcing. For strong uptake,
read the remaining gas directly.

Consider three equal cells in a row with 8 mg of gas on the left and
seed particles on the right. One 3 s forcing interval contains two 1.5 s
transport substeps. On each substep, neighboring cells exchange a quarter
of their volume. The first seeds reach the left cell on the second
substep. Uptake still acts on the 5 mg of gas remaining there for the
full 3 s. With a 3 s uptake half-life, 2.5 mg of gas remains in the left
cell.

Automatic substeps keep transport stable, but splitting transport and
uptake can still introduce large errors. Fresh gas entering through an
open boundary late in the interval can undergo a full interval of uptake.
Repeat the same physical duration with shorter forcing intervals and
compare the change in your quantity of interest, such as final gas mass
in the inlet cell, with your accuracy target.

### Check very dilute particle bins

For each internal transfer or export, `GridRun` multiplies the donor's
inventory by the fraction of its volume or dry-air mass that crosses
the face. If dividing the carrier transfer among substeps would lose
precision in the subnormal range, the calculation uses the full interval
transfer and divides the donor fraction among substeps. This avoids
losing a finite transfer when the intermediate concentration would round
to zero or overflow.

`GridRun` converts `inlet` and `inlet_mixing_ratio` to float64 before
transport. A nonzero inlet value that would round to zero raises
`ValueError` at construction, even if a large inflow could make the
imported mass representable. CPU and CUDA use the same converted values
for transport and checkpoint matching.

With an explicit inlet, `GridRun.checkpoint` writes schema 2 and records
the stored float64 dtype, including byte order. Use a reader that supports
schema 2. Runs without an explicit inlet still write schema 1.

Schema 1 recorded the original inlet bytes without their dtype. Different
values can have identical bytes, so a matching signature alone cannot
confirm the original inlet. Signatures for native-byte-order float64
inlets are unchanged. Restore an older checkpoint only with its original
native-byte-order float64 inlet or, if none was specified, without one.
For byte-swapped float64, another dtype or an unknown original dtype,
replay from the original forcing.

Each substep still rounds its transfers to float64. For example, if
each of two equal inlet contributions is just above half the smallest
positive float64 value, each rounds up to that value. The import ledger
then records twice what a single rounding of the full interval would
give. Contributions below the halfway point round to zero.

When the carrier entering through a boundary cannot be split exactly
into subnormal float64 shares, `GridRun` computes the fixed inlet
amount from the full transfer and prescribed inlet value, rounding
once per substep. It prepares these amounts once per interval on the
host. CUDA runs upload the adjusted inlet table for that interval
without reading back the evolving grid.

At the edge of a plume, transport can round the count or the material
mass to zero while the other stays positive. Both Particula and host
transport require a positive count and some material in the same bin
for uptake. If only one survives transport, the interval fails even
when uptake could supply the missing mass. A bin with both still
receives full-interval uptake, however small the count.

After uptake, `GridRun` checks that each positive material mass gives
a finite, positive mass per particle. The sum across
materials must also be finite for each particle. With three or more
positive materials, the check reserves a small margin for rounding near
the float64 maximum because summing in a different order can overflow.

If a check fails, `advance()` or `advance_interval()` raises `ValueError`.
The previous interval remains available for inspection and checkpointing.
No count or material is clipped or redistributed. On CUDA the check reads
back one status value per binned interval.

If an older run failed to unpack or restart, return to the last valid
checkpoint and check the plume edge and uptake assumptions before
rerunning. A smaller timestep alone may still produce an unrepresentable
tail. When converting to a different sample volume, `unpack` checks the
final sample count even if the volume ratio alone is outside the float64
range. A positive count that would round to zero or overflow raises
`ValueError`.

### Track resolved releases and restart a run

Prescribed humidity belongs to the flow. For resolved grains, `Release`
takes a native particle record, a terminal slip speed in m/s, and a launch
interval. An interval of -1 starts airborne. Grid cells have stable row IDs
represented as strings on particle records.

The grid bins and resolved releases represent separate populations. A
`"deposit"` floor captures only resolved grains. Each grain retains its
identity and payload at the bed and counts toward `run.budget()["deposited"]`.
For gridded gases and bins the same floor acts like a closed face, so even
vertical mixing removes nothing through it.

A resolved grain escapes at an open outlet and deposits at a collecting
face. Check `run.snapshot()["event_time"]` for the contact time in seconds.
If the grain reaches an internal, closed or periodic face at the same
computed time, the snapshot records the cell it came from and the position
before any wrap. A wind reversal leaves the grain's count, charge and
material masses in the original `escaped` or `deposited` budget.

If none of the faces absorbs the grain, it crosses every internal face
and wraps at every periodic seam reached at the same computed time, even
at the end of a substep. Contact with a closed wall keeps the grain
inside without blocking those crossings. The resulting cell determines
which face exchanges the next mixing calculation can sample.

Within a substep, crossing another layer leaves the computed outlet time
unchanged. Each new substep starts from the stored position, so changing
the step schedule can affect borderline arrivals through rounding. A
position can round to the outlet even when the computed arrival falls
after the substep. Use the recorded fate to check for escape.

The default `SpatialFlow.interval()` subtracts the accepted endpoints at
float64 precision or higher to integrate face transfers. Providers that
override `interval()` control their own clock precision, sampling times
and face totals. `GridRun` keeps the supplied totals and independently
subtracts the accepted endpoints at float64 precision or higher for uptake
and particle transport. Particle motion and mixing use the resulting
duration in float64 seconds.

If an endpoint or duration exceeds the float64 range or a particle substep
rounds to zero, the run rejects the particle interval before changing fields
or particles. A live driver can retry from the same boundary.

For the next interval, use the time returned by `advance_interval()`.
It preserves the original accepted endpoint, including any extra precision
used by the host.

`GridRun` records each new contact within the float64 boundaries of its
substep. A contact and a mixing jump at the same boundary share a
timestamp. At the end of the interval this is `float(frame.end)`, even
if the host uses a wider clock.

Use a local time origin when resolving very short flights. Nearby
contacts can share a timestamp. If a wider clock starts halfway between
two float64 times, a tiny positive flight can still be recorded at the
lower time even when the exact sum would round to the upper one.

For compatibility, checkpoint restore still allows event times up to
`last + 1e-12` seconds, where `last` is the last accepted time. The
allowance can round to zero at large times. Restore also accepts
`float(last)` when a wider clock rounds up beyond that limit. If restore
rejects an older checkpoint because an event was recorded too late,
rerun from the preceding valid checkpoint to regenerate the event.

Grid forcing and checkpoint history now distinguish accepted endpoints
that round to the same float64 second. Ordinary float64 recordings keep
their existing format and identity. If you supply a wider NumPy
`longdouble` clock, use a reader that supports schema 3 with the same
mantissa width and exponent range. Loading on an incompatible host raises
`ValueError`. Supply integer seconds only when they fit exactly in float64.

Older archives saved only float64 times and discarded the precision used
for each endpoint. Even when the boundary values and forcing identity
match, subtracting them in float64 can change the duration and a particle's
fate. If you used a wider clock with an older writer, recreate the forcing
and checkpoints using the original endpoint values at their original
precision before replay or restart.

`forcing.save(path)` writes versioned gridded forcing for
`FlowFactory().get_strategy("grid_replay", {"path": path})`. It retains
geometry, air, diffusivity, actual face transfers and effective mixing over
each accepted interval. Trajectory replay reads the existing CSV/JSON pair
using the `trajectory_replay` strategy and `trajectory(parcel_id)`.
`run.checkpoint(path)` saves aerosol state and the next interval. Construct
a run with matching forcing, releases, bed and uptake to `restore(path)`.
For CUDA, pass `device="cuda:0"` to both recording and execution.
Recording materializes forcing on the host. Transport state stays on device
between observations. A host that owns field transport can supply accepted
`HostTransport` inventories and boundary ledgers at each interval.

Each lane must balance **after conversion to float64** and before uptake.
Across all cells, the previous inventory plus imports must match the
supplied inventory plus exports. The relative tolerance is `1e-11` and
the absolute tolerance is zero. For a very small gas mass, rounding the
export and remainder separately can change their sum by one float64
spacing, enough for `GridRun` to reject the interval.

For a single cell with only an export, round the exported mass to float64
first. Subtract that value from the stored float64 mass to get the
remainder. For example, if `gas_kg` is the stored mass and the host has
computed `requested_kg` in higher precision, use
`export_kg = float(requested_kg)` and `remaining_kg = gas_kg - export_kg`.
Supply those values in `exports` and `inventories`, respectively. If the
budget check fails, correct the split and retry the same interval.

For an external driver, construct `LiveGrid(grid, start, source_id)` from
`particula.coupling.flow_replay` and pass it to `GridRun`. The driver calls
`advance_interval(frame)` when its next accepted time becomes known. Pass
`host=HostTransport(...)` on a host-owned run. Both modes check the same
geometry and conservation rules as offline runs. The binding retains the
accepted forcing until `recording().save(path)`. For a host restart, load the
matching forcing prefix into `LiveGrid(..., history=prefix)` before restoring
the aerosol checkpoint.

### Model ground loss from a gridded layer

Use an `"open"` floor and prescribe a positive outward volume in each
`GridInterval`. For deposition velocity $v$ (m/s), floor area $A$ (m²)
and interval $\Delta t$ (s), set the bottom-face `transfer` to
$v A \Delta t$ (m³). The sign is positive even though the flow is downward.
Gridded mixing cannot cross an open floor. Without outward transfer,
the grid loses nothing through it.

This example represents one well-mixed layer of depth $h$ (m) with a
single aerosol bin. Use short intervals so each removes only a small
fraction of the inventory. Here each interval takes one transport step
and removes a fraction $v \Delta t / h$. The same velocity applies to
all bins and gases in the cell. Check both the remaining mass and the
budget for particle count and mass.

```python
import numpy as np
from particula.coupling import FlowGrid
from particula.coupling.flow_replay import LiveGrid
from particula.coupling.flows import UniformFlow
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun

h, v = 2.0, 0.01  # m, m/s
area = 2.0 * 3.0  # m²
grid = FlowGrid((1, 1, 1), ((0, 2), (0, 3), (0, h)),
                ("closed",) * 4 + ("open", "closed"))
still = UniformFlow((0, 0, 0), 290, 1e5, 0.008)
layout = InventoryLayout(gases=(), bins=("fine",), materials=("smoke",))
initial = np.array([1e6, 1e-9])  # particle count, kg
run = GridRun(LiveGrid(grid, 0, "ground loss"), layout, initial[None, :])

duration = 100.0  # s
steps = 100
dt = duration / steps
for i in range(steps):
    frame = still.interval(grid, i * dt, (i + 1) * dt, mixing=None)
    frame.transfer[0, 4] = v * area * dt  # cell 0, bottom face, m³ outward
    run.advance_interval(frame)

budget = run.budget()
remaining = budget["state"][1] / initial[1]
np.testing.assert_allclose(remaining, np.exp(-v * duration / h), rtol=0.002)
np.testing.assert_allclose(
    budget["state"] + budget["exports"], initial, rtol=1e-12, atol=0
)
```

After 100 s the remaining mass fraction is 0.60577. Increase `steps` to
1,000 and it rises to 0.60645, closer to the continuous prediction
$\exp(-v t / h) = 0.60653$ at this time.
The loss appears in `exports`. This example deliberately allows net
volume outflow from a fixed cell. With fixed `dry_air_mass`, transfers
are in kg of dry air and must balance in each cell, so this one-sided
volume transfer is invalid.

### Changing wind, turbulent spread and finite dust sources

Use the `sounding_sequence` factory entry to drive parcels and fixed grids
from the same set of profiles. Read a CSV with `SoundingSequence.from_csv`
from `particula.coupling.sounding_sequence`, supplying `time_origin` and
`provenance`. Pass the returned object as `{"sequence": sequence}`. For a
dune, pass it as the existing builder's `sounding` parameter alongside the
crest height, width and lid. Record the supplied time origin and source in
the archive provenance. The provider advances as far as the next profile
knot or reversal of a face flux. Always use the accepted time when stepping
an external driver. [Turning wind and wet radius](../../studies/examples/gas-transport/turning_sounding.py)

To compare a resolved puff with a gridded one, give both runs the same
diffusivity and release mass. Enable particle dispersion on the resolved
run and inspect both variance and boundary losses. A `"deposit"` floor
removes particles from the resolved puff only. For a gridded puff, check
the [prescribed ground loss](#model-ground-loss-from-a-gridded-layer)
under `exports`. [Particle and grid dispersion](../../studies/examples/gas-transport/turbulent_puff.py)

For finite bed patches, specify a mass and threshold for each size class.
Use the remaining bed inventory and the airborne, deposited and exported
totals to check what each gust removed. [Two gusts over a dune](../../studies/examples/particle-processes/gust_dust_emission.py)

`SurfaceEmission` samples each replay endpoint at its accepted precision.
For example, a float64 start keeps its precision even if the frame ends
at a `longdouble` time. The flux calculation combines wind samples within
each frame and computes durations at the wider endpoint precision or higher.
For sand motion, interpolation uses the original sounding times even when
a replay endpoint coincides with a sounding. A later wide endpoint leaves
earlier bed withdrawals unchanged.

The `friction_velocity` diagnostic shows the ending frame's sample at a
shared time. Each positive release per interval, patch and class needs
one resolved slot, even if only a trace of dust remains.

If a custom wind provider returns float16 or float32 samples, the
memoryless flux calculation can lose range while computing shear.
It retries affected intervals in float64 and checks threshold contact
using the original binary inputs if the endpoint shear is within four
units in the last place of the squared threshold in float64.
Small drag coefficients and gradual changes in float16 winds can trigger
this often. The rounding can depend on wind direction and can change
the release history even when the total mass changes very little.

When replaying older runs, rebuild the source from the original forcing
and check the required slot count. If the release history or wind
diagnostic no longer matches the checkpoint, rerun from the beginning.

When hopping sand drives [dust emission](../../theory/dynamics/surface-emission.md#theory-dust-from-sand),
set `BedPatch.start_threshold` to the sand's starting friction velocity
and every `DustClass.threshold` to its stopping friction velocity. Supply
both in m/s, with start at least as high as stop. Each patch remembers
motion independently. Set `initially_moving=True` on a patch if sand is
already moving in the band between thresholds. Otherwise it starts at rest.
Read `surface.moving[run.index]` for the motion at a completed boundary.
For restart, rebuild the same source with the original inputs and restore
the grid checkpoint. Omitting the start keeps the single-threshold law.

For an independent CFD comparison, import the pressure-corrected face fluxes
and compare the replay with the scalar transported by the host at the same
time. The example download supplies the frozen cavity data. [OpenFOAM cavity replay](../../studies/validation/prescribed-flow/cavity_replay.py)

### Stratocumulus marker and dry-mass transport

Construct the paper-era field with
`flow = FlowFactory().get_strategy("stratocumulus_eddy")`.
Sample air velocity in m/s at world positions with
`flow.eddy.velocity([[250, 0.5, 500]], 0)`, or use `flow.sample` for
velocity, temperature, pressure and dry-air vapor mixing ratio together.
Use `flow.parcel_trace` to follow a marker with the existing parcel trace
interface. Time is in seconds and the vertical coordinate is height in
metres above the floor.

For a fixed grid, use a periodic east–west domain spanning 0–1500 m,
closed floor and lid at 0 and 1500 m, and a north–south slice of positive
physical thickness. Record the provider with `GridReplay.record` and pass
the result to `GridRun`. For initial tracer mixing ratio $q_i$ in kg/kg
dry air, initialize each cell with $q_i M_{d,i}$ kg using
`forcing.frames[0].dry_air_mass`. This mode uses dry-air kg as the carrier
measure for advection. Retain physical volume when converting native aerosol
concentrations to extensive cell inventories. The example uses zero
unresolved mixing. [Stratocumulus transport example](../../studies/examples/gas-transport/stratocumulus_eddy.py)

### Check a uniform tracer before releasing a patch

Try a constant 1 µg of tracer per kg of dry air. The denser air near the
floor should carry more tracer per cell on this equal-volume grid.
This standalone CPU check uses Warp from `particula[gpu]`. It tests the
total inventory and the mixing ratio in every cell after one minute.

```python
import numpy as np
from particula.coupling import FlowFactory, FlowGrid
from particula.coupling.flow_replay import GridReplay
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun

flow = FlowFactory().get_strategy("stratocumulus_eddy")
grid = FlowGrid(
    (32, 1, 32),
    ((0, 1500), (0, 1), (0, 1500)),
    ("periodic", "periodic", "closed", "closed", "closed", "closed"),
)
forcing = GridReplay.record(grid, flow, [0, 60], provenance="uniform tracer")
dry_kg = forcing.frames[0].dry_air_mass
initial_kg = 1e-9 * dry_kg
run = GridRun(forcing, InventoryLayout(("tracer",)), initial_kg[:, None])
run.advance()
final_kg = run.snapshot()["state"][:, 0]
np.testing.assert_allclose(final_kg.sum(), initial_kg.sum(), rtol=1e-12, atol=0)
np.testing.assert_allclose(final_kg / dry_kg, 1e-9, rtol=1e-12, atol=0)
```

If the total holds but the ratio varies with height, check whether you
assigned equal kilograms to every cell. For a localized release, replace
`1e-9` with a mixing ratio at each cell center. Keep the total mass check
and [compare the patch width with air markers](../../studies/examples/gas-transport/stratocumulus_eddy.py)
in place of the uniformity check.

## Replay a frontal ascent from the KIT archive

Download the example ZIP and run `python example.py` from the extracted
directory with `particula[gpu,plot]` installed. This replay uses Warp on
the CPU. The script looks for `source.csv` and `source.json` under
`docs/data/wcb-trajectory/` and checks the CSV against the digest in the
JSON file. The ZIP includes the 69 hourly records for trajectory index 1
of member ID000, starting ten hours before ascent.

Before building a `ParcelTrace`, check the row with `time = 1` (one hour
after ascent begins). Convert 632.683 hPa to about 63,268 Pa and the time
to 3,600 s. ICON gives the mass fraction of vapor in the entire mixture.
To express vapor per kilogram of dry air, subtract all six water fractions
from one and divide by the remaining dry fraction.

$$
q_d=1-(q_v+q_c+q_r+q_i+q_s+q_g),\qquad r_v=q_v/q_d.
$$

That row gives about 7.055 g of vapor per kg of dry air. The trace stores
this as about 0.007055 kg/kg. Keep the full precision of the source data.
ICON also predicts hail, which the archive omits. Setting hail to zero
gives a lower bound on $r_v$ if hail was present.

With 1 kg of dry air and zero aerosol number, the replay checks volume
and humidity along the recorded ascent. To check the conversion, recover
the original vapor mass fraction at every hour using that hour's condensates.

[Run the warm conveyor belt example](../../studies/examples/thermodynamics/prescribed-clouds/frontal_trajectory.py)
· [KIT archive](https://doi.org/10.35097/ecgs4f56mp3ymjmt)
