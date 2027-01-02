# Record, save and restart a simulation

To plot how an aerosol changes, record the quantities you want at the times
you plan to compare. To continue the calculation later, save a checkpoint
with the state the solver needs for its next step.

The CPU example below follows one condensation run from its first observation
to a saved history and a checkpoint. If you already have a simulation, the
[execution owner table](#select-an-execution-owner) lists the recording and
restart interfaces for each solver.

## Record selected variables at physical times

From the repository root, with Particula installed in your active environment,
start a fresh CPU condensation simulation using the
[first CPU experiment’s setup](first-simulation.md#run-both-cases-to-the-same-checkpoint).
The example starts with 10 µg m⁻³ of organic vapor and records particle number
density, particle mass density and gas concentration through 10 seconds.

```python
from docs.studies.tutorials.first_cpu_workflow import NUMERICS, build_case
from particula.execution.condensation_ode import CondensationODE
from particula.execution.recording import Recorder, run_until

aerosol, strategy = build_case(vapor_ug_m3=10.0)
simulation = CondensationODE(aerosol, strategy, **NUMERICS)
history = Recorder(
    ("number_density", "particle_mass_density", "gas_concentration"),
    max_records=1000,
    max_bytes=16 * 1024 * 1024,
)
run_until(simulation, 10.0, output_times=[0.0, 2.0, 5.0], recorder=history)
arrays = history.arrays()
assert arrays["time"].tolist() == [0.0, 2.0, 5.0, 10.0]
```

**Citing this run.** Wrapping this `run_until` call in `citations.collect()`
can list Particula and the Bogacki–Shampine RK23 integrator even though
the report omits the physics behind the increase in particle mass.
`CondensationODE` excludes adaptive trial rates from observed citations.
Check the [growth models](../processes/condensation.md#identify-the-methods-behind-a-growth-result)
in the setup and cite their sources separately.

The four rows have distinct purposes. The request for 0 s captures the initial
state, 2 and 5 s sample the evolving aerosol, and `run_until` always records
the final time, here 10 s. Output times must be finite, nonnegative and strictly
increasing. When continuing a run, past requests are skipped. Reuse the recorder
to keep a single row at the joining time. Start a new recorder if the layout
or species change, even when the array widths stay the same.

The solver lands on each requested time. The recorder sees only completed,
accepted steps or split cycles. Adding an output time can shorten a step and
change the numerical or stochastic trajectory. When checking an exact restart,
use the same future step and output schedule for both runs. To compare different
schedules, use an independent accuracy target or stochastic uncertainty.

Choose variables by the question you want to answer. For example,
`number_density` gives one value per box, while `gas_concentration` retains
a separate value for each gas in that box.

| Variable | Unit | Axes after time |
| --- | --- | --- |
| `number_density` | m⁻³ | box |
| `particle_mass_density` | kg m⁻³ | box, material |
| `gas_concentration` | kg m⁻³ | box, gas |
| `temperature`, `pressure` | K, Pa | box |
| `volume` | m³ | box |
| `particle_masses` | kg per particle | box, slot, material |
| `particle_population` | count per discrete bin/resolved slot, or m⁻¹ for a radius PDF | box, slot |
| `particle_charge` | elementary charges | box, slot |

The recorder always retains volume. Request `particle_population` to keep the
raw slots as well. On readback, `arrays["particle_population"] /
arrays["volume"][..., None]` gives per-slot densities at the recorded times.
Discrete and resolved rows sum to the recorded `number_density`; integrate a
PDF row on the saved `radius_grid_m` in the scientific metadata. Metadata
retains dimensions, units, gas order and molar masses, partitioning, material
densities and population interpretation. Rows and
returned arrays are detached. The byte limit bounds retained numerical data,
including times; Python overhead and serialization copies require extra memory.
A capacity failure leaves accepted physics intact and appends no partial row.

## Save analysis output

Continue the same CPU simulation from 10 to 20 s. Wrap its existing recorder
in `AnalysisWriter` to save the growing history after each observation.
For a single save on demand, use `save_analysis(history, path, ...)`.

```python
from particula.execution.analysis_io import AnalysisWriter, load_analysis

writer = AnalysisWriter(
    history,
    "growth.analysis",
    configuration={"case": "my explicitly configured growth experiment"},
    numerical_settings={"output_times_s": [10.0, 15.0, 20.0]},
    source_identity={"study": "growth-study", "input_revision": "case-1"},
)
run_until(simulation, 20.0, output_times=[10.0, 15.0], recorder=writer)
result = load_analysis("growth.analysis")
assert result.arrays["time"].tolist() == [0.0, 2.0, 5.0, 10.0, 15.0, 20.0]
```

The reopened file contains all six observations. Reusing the recorder kept the
first four and added rows at 15 and 20 s. To continue this trajectory later,
[save the solver checkpoint](#restart-accepted-cpu-or-adaptive-gpu-state).

Replace the illustrative provenance with the actual physical parameters,
process ordering, species maps, tolerances, source revision and input identities.
These dictionaries must contain finite JSON data; the writer cannot infer your
scientific assumptions. Package version and scientific array metadata are added
automatically. `compressed=False` selects uncompressed numeric payloads.

The versioned single-file ZIP/JSON/NPY format is intended for bounded histories.
It retains numeric arrays without pickle, checks hashes, duplicate members,
array headers and size budgets, and does not execute file-named code. It is not
a chunked database for unlimited particle trajectories. Analysis and restart
schemas are distinct: a history cannot masquerade as an exact checkpoint.

A save writes and flushes a temporary file before atomic replacement. If writing
fails, the previous complete file remains and the new in-memory row is retained.
After resolving the storage problem, call `writer.flush()` to retry without
advancing physics or duplicating that row. File failure does not roll physics
back. Use separate output paths for separate studies and keep the recorder under
one caller's control while recording or saving.

## Record raw particles with the sampled air volume

For resolved particles, each slot carries a count. This example requests
`particle_population` and the derived `number_density` so the sum can be
checked after saving. The recorder also retains the sampled air volume.
At the second time point, twice as much sampled air represents twice as many
particles. Using the volume at each time recovers the same 400 m⁻³ for both
observations.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import particula as par
from particula.execution.analysis_io import load_analysis, save_analysis
from particula.execution.recording import Recorder

particles = par.particles.create_resolved_particle_data(
    masses=[1e-18], density=1000.0, population=[100.0], volume=0.25,
)
state = par.Aerosol(
    particles=particles,
    gas=par.gas.GasData(name=["tracer"], molar_mass=np.array([0.1]),
                        concentration=np.array([[0.0]]), partitioning=np.array([False])),
    environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
)
history = Recorder(("particle_population", "volume", "number_density"))
history.record(0.0, state)
particles.set_slot_concentration_density([400.0], volume=0.5)
history.record(1.0, state)
with TemporaryDirectory() as directory:
    path = Path(directory) / "two-samples.pca"
    save_analysis(history, path, configuration={"measurement_m-3": 400},
                  numerical_settings={}, source_identity={"case": "two prescribed samples"})
    result = load_analysis(path)
counts = result.arrays["particle_population"]
densities = counts / result.arrays["volume"][..., None]
np.testing.assert_equal(counts[:, 0, 0], [100, 200])
np.testing.assert_equal(densities.sum(axis=-1), result.arrays["number_density"])
np.testing.assert_equal(densities[:, 0, 0], [400, 400])
```

<span id="read-a-036-particle-history"></span>

For older analysis files, see the [particle history migration example](../migration/v0.4.0/index.md#read-a-036-particle-history).

## Recover number density from a saved radius PDF

For a continuous radius distribution, each stored value represents particles
per metre of radius in the sampled air. Recover number density by dividing
each row by its own air volume and integrating across radius. The independent
example below records one box on an uneven grid so you can check the two
interval contributions by hand.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import particula as par
from particula.execution.analysis_io import load_analysis, save_analysis
from particula.execution.recording import Recorder

radius = np.array([10., 20., 40.]) * 1e-9  # m
dn_dr = np.array([2., 4., 6.]) * 1e9  # particles per m³ per m of radius
volume = np.array([0.25])  # m³
particles = par.particles.ParticleData(
    population=volume[:, None] * dn_dr,
    masses=(1000 * (4 * np.pi / 3) * radius**3)[None, :, None],
    density=np.array([1000.]), charge=np.zeros((1, 3)), volume=volume,
    radius_grid=radius, distribution_type="continuous_pdf",
)
state = par.Aerosol(
    particles=particles,
    gas=par.gas.GasData(name=["tracer"], molar_mass=np.array([0.1]),
                        concentration=np.array([[0.0]]), partitioning=np.array([False])),
    environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
)
history = Recorder(("particle_population", "number_density"))
history.record(0.0, state)
with TemporaryDirectory() as directory:
    path = Path(directory) / "radius-pdf.pca"
    save_analysis(history, path, configuration={}, numerical_settings={},
                  source_identity={"case": "uneven radius grid"})
    saved = load_analysis(path)

grid = np.asarray(saved.metadata["science"]["radius_grid_m"])
rows = saved.arrays["particle_population"] / saved.arrays["volume"][..., None]
interval_mean = (rows[..., :-1] + rows[..., 1:]) / 2
density = np.sum(interval_mean * np.diff(grid), axis=-1)
np.testing.assert_allclose(density, [[130.0]])
np.testing.assert_allclose(density, saved.arrays["number_density"])
```

The 10–20 nm interval contributes 30 particles m⁻³, and the wider 20–40 nm
interval contributes 100 particles m⁻³. Their sum reproduces the recorded
130 particles m⁻³. When adapting the readback to more boxes or times, keep
those axes and integrate only along the final radius axis.

## Apply a reproducible environmental history

If your experiment changes temperature or pressure during the run, define its
environmental history before constructing the solver. This independent example
builds an immutable table for the CPU or GPU adaptive solver’s `forcing=` argument.

```python
from particula.execution.forcing import EnvironmentForcing

forcing = EnvironmentForcing(
    times=[0.0, 5.0, 10.0],
    temperature=[298.15, 303.15, 298.15],  # K
    pressure=101325.0,                    # Pa
    mode="step",
)
```

Times start at zero and increase strictly. Temperature and pressure accept a
scalar, one value per time, or a time-by-box matrix. A single column broadcasts
across boxes. Values must be positive and finite. `mode="linear"` interpolates
between rows; `mode="step"` holds the current row. The last row is held forever.
The table is copied into immutable data and is included in supported checkpoints.

### Distinguish a temperature jump from a ramp

To check which history reached the aerosol, record temperature between
the table entries as well as at them. A heater that switches on at 5 s
leaves the gas at 298.15 K until the switch. A linear ramp has already
warmed it by 2.5 K halfway through the first interval.

| Observation time | Step temperature (K) | Linear temperature (K) |
| --- | ---: | ---: |
| 0 s | 298.15 | 298.15 |
| 2.5 s | 298.15 | 300.65 |
| 5 s | 303.15 | 303.15 |
| 7.5 s | 303.15 | 300.65 |
| 10 s | 298.15 | 298.15 |

To reproduce the step column, repeat the [CPU setup](#record-selected-variables-at-physical-times)
with a fresh aerosol. Pass `forcing=forcing` when constructing
`CondensationODE`, use `Recorder(("temperature",))` and request
`output_times=[0.0, 2.5, 5.0, 7.5]` with a final time of 10 s.
Inspect `history.arrays()["temperature"][:, 0]` for the first box.
Rebuild the table with `mode="linear"` and start again from the same
initial state to check the other column. Sampling only at 0, 5 and 10 s
would make these histories look identical.

Adaptive integration stops at every knot even when no output was requested
there. Endpoint stages finishing the previous segment use that segment's
left-hand environment; an accepted snapshot at the knot shows the new,
right-continuous environment. This prevents an RK endpoint stage from sampling
the next step's discontinuity. Built-in `condensation_flow(..., forcing=forcing)`
also makes the outer split cycle stop at knots. Refine the outer step separately
when checking splitting accuracy.

A pure callable forcing remains available for adaptive execution and evaluates
at absolute stage times. It must not consume RNG or mutate external state.
Its discontinuity boundaries and one-sided values remain the caller's
responsibility, and it has no supported exact disk identity. Prepared GPU
forcing instead uses its existing explicit environment-update interface;
`run_prepared` does not install this adaptive table automatically.

## Select an execution owner

| Owner | Advance and observe | Exact restart profile |
| --- | --- | --- |
| `CPUSimulation` | `run_until`; native CPU runnable cycles | Known native processes, CPU RNG, auxiliary fields and diagnostics |
| `CondensationODE` | `run_until`; CPU RK23, ROS2 or ROS3 accepted steps | Scaled state, controller and supported forcing table |
| `GPUCondensationODE` | `run_until`; Warp CPU or CUDA RK23/ROS3 | Same explicit device, scaled device state and controller |
| `GPUCoupledSimulation` | Fixed complete event cycles, optional resident CUDA adaptation, explicit snapshots | Canonical event/RNG state plus condensation configuration, controls, execution profile and ordering |
| `SplitSimulation` | `run_until`; complete sequential or Strang cycles | Nested built-in condensation/dilution flows and their controls |
| `PreparedSimulation` | `run_prepared`; unchanged fixed step grid | Existing qualified prepared configuration and canonical resident checkpoint |

`CPUSimulation` uses native NumPy execution without launching Warp. Adaptive
condensation supports the physical profiles in the [numerical-method guide](../processes/numerical-integration.md);
it does not add adaptive stochastic coagulation or latent-heat integration.
Prepared execution retains its existing supported stochastic and latent-heat
profiles. Custom deterministic split callbacks may run but cannot be saved as
exact restart configurations. Unknown CPU processes are rejected. Registered
GPU extensions require the caller's matching registry when resuming; an archive
never supplies executable adapters.

## Restart accepted CPU or adaptive GPU state

Return to the CPU condensation simulation you advanced to 20 s. Keep its `simulation`
and `strategy` in scope. Save a checkpoint, then reload it with the same
strategy and check the time from which the calculation will continue.

```python
from particula.execution.cpu_restart import (
    checkpoint_condensation, load_cpu_checkpoint,
    resume_condensation, save_cpu_checkpoint,
)

save_cpu_checkpoint(checkpoint_condensation(simulation), "growth.restart")
resumed = resume_condensation(load_cpu_checkpoint("growth.restart"), strategy)
assert resumed.time == simulation.time
```

Adaptive CPU checkpoints preserve `algorithm_mode`. For autonomous optimized
RK23, they also save the last accepted derivative so the next step can reuse
it without an extra rate evaluation. Native schema 5 and statistical schema 6
store this information. Earlier CPU adaptive schemas 3 and 4 resume in
`"reference"` mode to retain their original solver behavior.

`CPUSimulation` instead supplies `simulation.checkpoint()` and resumes with
`CPUSimulation.resume(load_cpu_checkpoint(path), process)`. It retains the
accepted native state, process configuration, time/cycle count, timestep,
CPU RNG, supported extension fields and additive ledgers, and latent-energy
diagnostics. State and RNG from a failed current cycle are discarded together.

For [warm-cloud moments](../data-model/index.md#warm-cloud-moments-on-the-cpu),
fixed-step CPU checkpoint schema 4 stores the layout and one vector per
field in layout order. Each vector keeps its dry-air basis. Box volume
(m³) and dry air mass (kg) remain separate. Resume checks the vector order
and requires the same ordered process configurations. A direct bulk hook
alone cannot supply a restart identity. No built-in bulk process is
available yet.

For `SplitSimulation`, use `checkpoint_split(simulation)` and
`resume_split(load_cpu_checkpoint(path), group)` from
`particula.execution.split_restart`, with the same CPU save function. The
caller-supplied group must match names, nesting, ordering, physics and controls.
The checkpoint is at a complete cycle; component controllers already restart
at each cycle, so there is no hidden half-step controller to recover.

For a GPU adaptive owner, use the distinct functions in
`particula.execution.gpu_restart`:

```python
from particula.execution.gpu_restart import (
    checkpoint_gpu_condensation, load_gpu_checkpoint,
    resume_gpu_condensation, save_gpu_checkpoint,
)

save_gpu_checkpoint(checkpoint_gpu_condensation(gpu), "gpu-growth.restart")
gpu_resumed = resume_gpu_condensation(
    load_gpu_checkpoint("gpu-growth.restart"), strategy, device="cuda:0",
)
assert gpu_resumed.time == gpu.time
```

Adaptive records retain exact scaled coordinates and tolerances, accepted time,
next proposed step, last error, work counters and forcing. Scratch stages are
recreated. GPU capture of a checkpoint explicitly downloads state; loading its
data alone does not allocate a device owner. Resuming uploads to the explicitly
selected, exactly compatible saved device, including CUDA UUID identity.
There is no cross-device continuation or hidden fallback.

Adaptive GPU checkpoint records use schema 6. This includes material-coupled
ROS3, the expanded thermodynamic profile, and exact restoration of unchanged
physical coordinates during unscaling. Coupled records use schema 4, which
retains the selected resident or transferred execution policy and the fixed
parallel reservoir-reduction order. Earlier
adaptive GPU records are rejected rather than resumed with different numerical
semantics. This version is distinct from the prepared resident checkpoint and
the outer archive format. Retain the earlier checkout to continue an older run.

CPU disk restart requires matching package and NumPy versions. GPU restart also
requires matching Warp and the existing device/configuration contract. Unsupported
schemas, changed physics, unknown records and incompatible devices reject;
there is no guessed migration of old records. Loaders decode known data records;
resume performs owner-specific configuration and state validation before use.
These strict compatibility checks do not replace retaining the exact code and
inputs of a research study, especially with a modified development checkout.

For a development build, retain the full version, including the UTC build
date. For example, a checkpoint saved with `0.6.0.dev20261221` requires that
exact build. Both `0.6.0.dev20261222` and the final `0.6.0` fail the version
check. Analysis archives and saved citation reports retain the original
version so you can inspect them from another build.

## Preview citations from a native CPU configuration

Suppose your paper compares Brownian and charged coagulation. You also ran
a shear control. Which references belong to the two runs you used? You can
preview possible methods after saving a simulation. To find out which
branches contributed, enable capture **before** you run each case.

### Run and save with the default settings

Start in an empty directory with NumPy and Particula installed. Use one
box of air at 298.15 K and 101325 Pa. Its four fixed bins contain neutral
and oppositely charged particles so the charged calculation can use more
than one collision law. The gas stays fixed. Each simulation starts from
a detached copy of the same aerosol.

```python
import numpy as np
import particula as par
from particula import dynamics
from particula.execution.analysis_io import save_analysis
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import Recorder, run_until

aerosol = par.Aerosol(
    particles=par.particles.ParticleData(
        masses=np.array([[[1e-20], [2e-20], [4e-20], [8e-20]]]),  # kg each
        population=np.array([[1e10, 2e10, 3e10, 4e10]]),  # counts per bin
        volume=np.array([0.25]),  # m³ of air
        charge=np.array([[0.0, -1.0, 1.0, 0.0]]),  # elementary charges
        distribution_type="discrete",
        density=np.array([1000.0]),  # material density in kg/m³
    ),
    gas=par.gas.GasData(
        name=["air"], molar_mass=np.array([0.029]),  # kg/mol
        concentration=np.array([[0.0]]), partitioning=np.array([False]),
    ),
    environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
)
cases = {
    "A": dynamics.BrownianCoagulationStrategy("discrete"),
    "B": dynamics.ChargedCoagulationStrategy(
        "discrete", dynamics.CoulombGopalakrishnan2012KernelStrategy()
    ),
    "C": dynamics.TurbulentShearCoagulationStrategy(
        "discrete", turbulent_dissipation=0.01, fluid_density=1.2
    ),  # m²/s³ and kg/m³
}
```

Save one 0.1 s step of the charged case with capture off. The helper saves
the bin populations and sampled volume. Keep the setup script with these
files so you can reconstruct the inputs.

```python
def run_case(case, name, **options):
    process = dynamics.Coagulation(cases[case], algorithm_mode="optimized")
    simulation = CPUSimulation(aerosol, process, time_step=0.1, **options)
    history = Recorder(("particle_population", "volume"))
    run_until(simulation, 0.1, recorder=history)
    save_analysis(
        history, f"{name}.npz",
        configuration={"case": case, "strategy": type(cases[case]).__name__},
        numerical_settings={"step_s": 0.1, "algorithm_mode": "optimized"},
        source_identity={"input": "four fixed bins", "run": name},
    )
    return simulation


simulation = run_case("B", "default")
```

Now request a configuration preview. The accepted clock and population
stay fixed. The same call works before the first step.

```python
before = simulation.snapshot().particles.population
preview = simulation.cite()
assert simulation.time == 0.1 and simulation.completed_steps == 1
np.testing.assert_array_equal(before, simulation.snapshot().particles.population)
print(preview)
preview.export("configured.zip", format="bibtex")
```

A preview derives candidate references from the retained configuration.
Each entry explains its configured paths or conditional, input-dependent
choices. An **unindexed** component lacks a reviewed mapping. An **opaque**
entry identifies a component whose internals the preview cannot inspect.
Every preview includes the Particula software reference. A top-level native
discrete Brownian process also lists conditional methods and their available
references. These methods include air viscosity, molecular mean free path,
dry-air molar mass, particle Knudsen number,
Cunningham slip correction, mechanical mobility, mean thermal speed and
the Brownian collection length, pair kernel, discrete update, gain and loss.
The [discrete charged kernel](#cite-a-discrete-charged-kernel) has its own
conditional dependencies. A native discrete shear strategy lists the
Saffman–Turner kernel as a conditional choice. The fixed-bin updates
lack verified contributor references.
The population and the methods selected during a step determine which
calculations run.
The preview leaves the clock, scientific state and saved analysis untouched.

Text and Markdown exports include the configuration and explanations.
For BibTeX or CSL JSON, give the preview a new `.zip` path. The archive
contains `references.bib` or `references.json` alongside `provenance.json`.
Extract the bibliography for your reference manager. To reopen the frozen
configuration and its explanations, extract the provenance file and call
`particula.citations.load("provenance.json")`. The complete archive appears
in one operation, and an existing destination is preserved.
You can save the same frozen report directly with `preview.save(path)`.

For **fixed-step CPU** runs, construct `CPUSimulation` with
`capture_citations=True` before stepping. After the run, call
`simulation.cite(mode="observed")` for the supported methods from accepted
cycles. Capture defaults to off. If disabled, requesting observed history
raises `RuntimeError` and you need to rerun with capture enabled.

An outer `citations.collect()` around `simulation.step(...)` or `run_until`
receives only software credit for these cycles, even with capture enabled.
The simulation keeps its own evidence so a failed cycle cannot contribute
methods. This capture option does not cover adaptive or GPU runs.
Only observed run reports can be selected with `particula.citations.combine(...)`.

### Save the evidence for each accepted run

Continue in the same session. Rerun B with capture enabled and run A and C
with the same setting. Inspect all three reports now, including the control.
Keep their JSON files alongside the numerical results.

```python
for case in cases:
    simulation = run_case(case, case, capture_citations=True)
    observed = simulation.cite(mode="observed")
    observed.save(f"{case}.citations.json")
    print(case, observed)
```

In these native discrete CPU runs the optimized and reference modes
cover the following calculations. Both modes use the discrete gain and
loss rates. The loss reduction differs by mode. Gaps identify unindexed
work, and unresolved entries include methods awaiting a verified source.

| Run | Evidence to look for | Limits |
| --- | --- | --- |
| A, Brownian | Air viscosity and mean free path, particle Knudsen number, slip, mobility, mean thermal speed, collection length and pair kernel | The fixed-bin update and kernel implementation have pending references. |
| B, Gopalakrishnan–Hogan | The same air, Knudsen and slip calculations, then friction, contact potential, enhancements, diffusive Knudsen number and dimensional conversion. These charges select both the hard-sphere fit and the attractive correction. | No Brownian kernel, mobility or mean thermal speed. Other charge patterns can select different terms. |
| C, turbulent shear | Saffman–Turner shear kernel, dynamic air viscosity with its defaults, kinematic viscosity and discrete rates | No Brownian kernel or molecular mean free path. The standalone fixed-bin shear update has a pending contributor reference. |

Combine A and C with `dynamics.CombineCoagulationStrategy([cases["A"], cases["C"]])`
to credit both kernels when the accepted update uses their sum. The rates
apply once to the sum. Zero dissipation contributes no shear, so it adds
no shear or viscosity credit. With no material slots, both laws are skipped.
Calling a known helper inside a custom child cannot establish that its
result contributed. The fixed-bin calculation holds composition fixed.
These observations do not establish conservation for arbitrary compositions, accuracy at
extreme masses or coverage of statistical reuse, other processes or GPUs.
Capture adds work, particularly in small, frequently repeated calculations.

These manually saved reports are detached. Matching filenames help you
organize them. For a verifiable link to a numerical archive, use
[local recipe companions](simulation-recipes.md#save-observed-citations-for-selected-local-runs).

### Choose runs in a fresh Python session

Close Python. From the same directory, load only A and B. No simulation,
network access or current catalog lookup is needed to replay the frozen
references. Repeating a snapshot is harmless. For two different snapshots
of one execution, choose one before combining.

```python
from particula import citations

a = citations.load("A.citations.json")
b = citations.load("B.citations.json")
report = citations.combine(a, b)
assert report == citations.combine(b, a, a)
report.save("selected.json")
print(report)
print(report.explain("GopalakrishnanHogan2012Coulomb"))
```

Check the two execution IDs. The Particula software entry appears once
in P1 with a use for each run. For B, the Coulomb paper appears in P1
and its explanation retains the individual methods, original priorities,
categories and equation locators. An implementation can also earn a
reference through its parent method. For example, A's optimized pair
kernel earns P2 Theory credit for the Brownian formulation. P3 includes
supporting definitions and parameterizations. Each work appears at its
highest applicable priority. There is no reference limit or automatic
manuscript selection. You decide what to cite.

Export the historical selection offline. Text and Markdown preserve the
reasons and gaps. Use CSL JSON or BibTeX for your reference manager and
check any conversion warnings, especially for software. Use new paths
for saved reports and exports.

```python
warnings = report.export("methods.bib", format="bibtex")
print(warnings)
report.export("methods.json", format="csl-json")
report.export("methods.md", format="markdown")
report.export("methods.txt", format="text")
```

To check for newly reviewed references, explicitly refresh against the
installed catalog. Inspect additions, removals, changes and unresolved
matches by execution. A refresh can match a previously recorded method
to a new paper. It cannot reconstruct an unobserved calculation.

```python
updated, changes = report.refresh()
print(changes)
updated.save("refreshed.json")
assert citations.load("selected.json") == report
```

### Cite a gas viscosity calculation

Use `citations.collect()` for direct calls like this viscosity calculation.
To find methods used inside a fixed-step `CPUSimulation`, read the
[simulation’s observed report](#save-the-evidence-for-each-accepted-run).
Here, inspect `run.cite()` after leaving the block to see which air parameters
contributed. At 300 K the default viscosity is about 1.846 × 10⁻⁵ Pa·s.

```python
from particula import citations, gas

with citations.collect() as run:
    viscosity = gas.get_dynamic_viscosity(300.0)

report = run.cite()
print(report.explain("Cantwell2024Propulsion"))
```

[Sutherland (1893), p. 513, Eq. (3)](https://doi.org/10.1080/14786449308620508)
supports the temperature dependence for a near-ideal gas (P2 Theory).
[Cantwell (2024), Section 1.3.4, Eq. (1.40)](https://web.stanford.edu/~cantwell/AA283_Course_Material/AA283_Course_BOOK/AA283_Aircraft_and_Rocket_Propulsion_BOOK_Brian_J_Cantwell_May_28_2024.pdf#page=25)
documents three air parameters (P3 Parameterization). The report lists the
work once and explains each use separately.

- Omitting `reference_viscosity` selects 1.716 × 10⁻⁵ Pa·s.
- Omitting `reference_temperature` selects 273.15 K.
- The calculation always uses the fixed air constant 110.4 K.

Supplying either reference argument removes its default attribution, even
if you pass the same value. Supplying both retains the law and the fixed
constant. Check that the two values describe the same reference state.
The source gives the air parameters together and does not validate custom
combinations. The origin of this exact fit and a publication for the code
remain unverified.

Only positive, finite results from nonempty native inputs qualify.
The report keeps all P1, P2 and P3 references available for author selection.

### Distinguish supplied and computed viscosity

At 300 K and a density of 1.2 kg/m³, both routes below give about
1.5383 × 10⁻⁵ m²/s. Compute the supplied value before opening either
collector so that each report describes just one route.

```python
from particula import citations, gas

mu = gas.get_dynamic_viscosity(300.0)
with citations.collect() as supplied:
    nu = gas.get_kinematic_viscosity(mu, 1.2)
with citations.collect() as computed:
    air_nu = gas.get_kinematic_viscosity_via_system_state(300.0, 1.2)

assert nu == air_nu
assert "Sutherland1893Viscosity" not in supplied.cite().data()["works"]
assert "Sutherland1893Viscosity" in computed.cite().data()["works"]
```

Both reports credit the [definition of kinematic viscosity](https://doi.org/10.1351/goldbook.K03395)
(P3). Only the second records the temperature law and its air parameters.
Supplying the reference values explicitly removes their default credit.

### Check the gas law behind a result

Collect direct gas queries separately when comparing methods. A turbulence
scale takes its inputs as given. For instance, calculating RMS velocity
also computes the Kolmogorov velocity, while the integral time helper
accepts an existing speed. The air conductivity helper uses the linear fit
in [Crosbie et al., Eq. (A9)](https://doi.org/10.5194/amt-11-5025-2018).

For pure vapor pressure, Antoine, Clausius–Clapeyron and the two Buck
surfaces have separate uses. Automatic Buck selection credits ice below
273.15 K and liquid at and above it. A temperature array can select both.
The liquid metal polynomial credits [Arblaster, Eq. (i)](https://doi.org/10.1595/147106707X213830)
for the equation form. Users supply the coefficients. Prescribed values,
tables and the logistic blend remain pending. The blend can evaluate a
component with zero weight.

For specific latent heat in J/kg, a positive linear branch and a subcritical
power law have separate references. A supplied constant and zero limits
remain pending. The Clausius–Clapeyron pressure calculation takes a molar
enthalpy in J/mol and implies no specific latent heat strategy.

These observations cover direct calculations. They do not establish which
laws contributed to condensation, parcel, turbulent DNS or device results.
A saved report can refresh references only for scopes it already observed.

### Cite a molecular mean free path

At 298.15 K and 101325 Pa, the default air calculation gives about 66.48 nm.
If you already have a viscosity in Pa·s, pass it directly. This example
computes viscosity before opening the collection, so the report credits
the length calculation and the default air molar mass.

```python
from particula import citations, gas

mu = gas.get_dynamic_viscosity(298.15)
with citations.collect() as run:
    length_m = gas.get_molecule_mean_free_path(dynamic_viscosity=mu)

print(length_m * 1e9)
print(run.cite().explain("Hadjiconstantinou2006Limits"))
```

[Hadjiconstantinou (2006), Eq. (8)](https://doi.org/10.1063/1.2393436)
defines the viscosity-based length for a dilute gas (P3 Definition).
With molar gas constant $R$ and molar mass $M$, the specific gas constant
is $R/M$. The factor $\mu/P$ has units of seconds and the square root has
units of speed.

$$
\lambda = \frac{\mu}{P}\sqrt{\frac{\pi R T}{2M}}.
$$

The air default matches the dry sea-level composition in the
[U.S. Standard Atmosphere, 1976, §1.2.4, p. 9](https://ntrs.nasa.gov/api/citations/19770009539/downloads/19770009539.pdf#page=25)
(P3 Parameterization). Its 28.9644 kg/kmol equals 0.0289644 kg/mol.
Supplying `molar_mass` removes that credit even for the same value.
Omitting `dynamic_viscosity` still computes air viscosity and can record
Sutherland’s law and its parameters. For a different gas supply both
values and check that they describe the same conditions.

Only nonempty, positive, finite native calculations qualify. The report
leaves the implementation publication pending. These gas credits exclude
condensation preflights, wall strategies, parcel motion, unaudited inline
formulas, cached values and device calculations. An
[accepted native discrete CPU shear
step](#save-the-evidence-for-each-accepted-run) and a direct
`get_turbulent_shear_kernel_st1956_via_system_state` query can credit
both viscosities. Supplying kinematic viscosity to the pair function in
`particula.dynamics.coagulation.turbulent_shear_kernel` credits only the
shear law. Use a nonempty vector of positive floating-point radii in
metres. Neither route computes a molecular mean free path.

### Cite particle Knudsen and slip calculations

For a spherical particle of diameter 120 nm in a gas with a 60 nm molecular
mean free path, the particle Knudsen number is one. Supply the radius in
meters. The collector records a finite, nonempty result from ordinary scalar
or NumPy inputs. Resolve its bibliography after leaving the scope.

```python
from particula import citations, particles

with citations.collect(label="particle transport") as calculation:
    kn = particles.get_knudsen_number(60e-9, 60e-9)
    slip = particles.get_cunningham_slip_correction(kn)
report = calculation.cite()
print(report.explain("Mailler2023AerSett"))
```

To compare gas conditions at a fixed particle size, pass the mean free
paths as a NumPy array and the radius as a float, both in meters. For
example, paths of 50 and 100 nm at a radius of 100 nm give Knudsen numbers
of 0.5 and 1.0 in the same order.

An explicitly collected direct `Coagulation.rate(aerosol)` on a native discrete
Brownian process records default air viscosity, molecular mean free path,
dry-air molar mass, Knudsen number, slip, mobility and mean thermal speed
when a completed box rate uses this transport and the returned rate is finite.
The process computes viscosity before passing it to the gas path and mobility
calculations. A zero path can yield a finite kernel but earns no length or
air mass credit.
Direct native discrete Brownian strategy `kernel` and `net_rate` queries and
`get_brownian_kernel_via_system_state` follow the same rule. Net-rate
credit follows the native loss and gain returns through subtraction,
including the [empty-bin shortcut](#cite-discrete-coagulation-rates-with-a-supplied-kernel).
Supported native NumPy scalar controls can receive the same credit.
A calculation invoked during validation has its own boundary. Custom scalar
conversions, overloaded mobility operands, replaced transport laws, and
nonfinite or failed queries contribute no new evidence. An optimized backend can modify the
transport inputs before requesting a reference fallback. Such a fallback
receives credit only when the selected backend is native.
Statistical coagulation rates, steps and coupling cycles remain outside
observed coverage.

Project software receives P1 credit. Calling the slip helper with a supplied
Knudsen number records only the slip implementation. For $Kn=0$ it returns
exactly one. For $Kn=1$ it gives about 2.390. A custom input may call
other helpers while converting to an array or multiplying. Those nested
calculations supply no evidence for the surrounding slip query. The same
rule applies to callbacks invoked by floating-point warnings or errors.
Davies recommended the fitted coefficients 1.257, 0.400 and 1.10 for $Kn=\lambda/r$, making his paper the
P2 parameterization reference. The P3 theory reference credits Cunningham's
earlier treatment of a smooth sphere in a gas. [Davies (1945), abstract](https://doi.org/10.1088/0959-5309/57/4/301)
and [Cunningham (1910), abstract](https://doi.org/10.1098/rspa.1910.0024).

Mailler et al. give the same slip fit in Eq. (22). When the calculation also
computes $Kn=2\lambda/D$, the report lists their paper once and explains
both P3 uses. Equation (19) defines Kn and Eq. (22) restates the fit. The transport-family and implementation publications remain pending.
Allen and Raabe measured solid spheres and recommended a different coefficient
set (1.142, 0.558, 0.999), so their fit receives no credit for this helper.
[Mailler et al. (2023), Section 5](https://gmd.copernicus.org/articles/16/1119/2023/#section5)
and [Allen and Raabe (1985), abstract](https://doi.org/10.1080/02786828508959055).

### Cite mechanical mobility with supplied inputs

For a sphere of diameter 200 nm, pass a radius of 100 nm. With the
illustrative slip factor and viscosity below, the steady speed per unit
force is about $4.42\times10^{10}$ s/kg.

```python
from particula import citations, particles

with citations.collect(label="mechanical mobility") as calculation:
    mobility = particles.get_aerodynamic_mobility(100e-9, 1.5, 1.8e-5)
print(calculation.cite().explain("Song2022Classifiers"))
```

At low Reynolds number the slip-corrected Stokes balance gives
$B=C/(3\pi\mu d)=C/(6\pi\mu r)$ in m/(N·s) or s/kg. The report credits
[Donnelly and Mulholland, Section 2, Eq. (2)](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir6935.pdf#page=5)
for the force balance (P3 Theory) and
[Song et al., Eq. (1) and Appendix A](https://amt.copernicus.org/articles/15/3513/2022/amt-15-3513-2022.pdf#page=2)
for the mechanical factor in electrical mobility $qB$ (P3 Definition).
For positive $C$, friction is $1/B$ in kg/s. Diffusivity $k_B T B$ has
units of m²/s.

The example records only the mobility calculation and inherits Particula
P1. Supply $C$ and $\mu$ directly to omit credit for computing them.
Calling their helpers inside the collection records their own successful
calculations. An empty, nonfinite, rejected or overloaded result supplies
no mobility credit. Wall strategies, statistical reuse and device kernels
remain outside this mobility coverage.
[Direct wall queries](../processes/wall-loss.md#distinguish-deposition-from-dilution)
can record mobility and air properties when they compute transport.

### Compare supplied inertia with system-state settling

For a 1 µm sphere, prepare the no-slip response time and slip factor before
opening the first collection. Use the same air conditions in both calls.
The inertia route uses a prescribed relative speed of 0.1 mm/s. Remove its
finite-Re correction to compare with Stokes settling at zero buoyancy.

```python
import numpy as np
from particula import citations, gas, particles

radius = 0.5e-6  # m
temperature, pressure = 298.15, 101325.0  # K, Pa
nu = gas.get_dynamic_viscosity(temperature) / 1.184  # m²/s
tau = particles.get_particle_inertia_time(radius, 1000.0, 1.184, nu)
path = gas.get_molecule_mean_free_path(temperature=temperature, pressure=pressure)
slip = particles.get_cunningham_slip_correction(path / radius)

with citations.collect(label="supplied time") as supplied:
    speed = particles.get_particle_settling_velocity_via_inertia(
        tau, radius, 1e-4, slip, 9.80665, nu
    )
with citations.collect(label="air state") as air:
    stokes = particles.get_particle_settling_velocity_via_system_state(
        radius, 1000.0, temperature, pressure
    )

correction = 1 + 0.15 * (2 * radius * 1e-4 / nu) ** 0.687
np.testing.assert_allclose(speed * correction, stokes, rtol=2e-15, atol=0)
for run in (supplied, air):
    print(run.cite().snapshots()[0].data()["observed"])
```

Both speeds are about 35 µm/s. The first report records the supplied-time
balance, diameter-based Reynolds number and Schiller–Naumann factor.
Move the `tau` calculation inside that collection to add
`particle.transport.inertia`. The second records Stokes settling and the
air viscosity, mean free path, Knudsen number and slip calculations.
[Zhou et al., Eqs. (2.1) and (6.1)–(6.2)](https://doi.org/10.1017/S0022112000003372)
distinguish the response time from the drag factor.

The standard drag solver records the Stokes estimate and, when it searches,
the force balance and drag regime at the returned speed. The slip-corrected
estimate bounds the search. The force balance itself omits slip. Trial
speeds do not select extra fits. The interpolation between Reynolds
numbers 0.2 and 1 and the dense solver implementation remain pending.
A reported search failure withholds credit for the query. A successful
status does not establish the accuracy of the chosen tolerance.

Direct system-state diffusion also records the air path and slip, then
mechanical mobility and the Einstein relation. Passing mobility directly
records only the Einstein relation. Aerodynamic length takes both slip
factors as inputs. A nonunity shape factor records the drag ratio used in
settling or aerodynamic sizing. Only the lookup credits tabulated ratios.

Some direct queries allow zero as a limit. Zero radius in the inertia
calculation, zero mobility in diffusion, zero physical length in aerodynamic
sizing and zero gyration radius in the identity model still record the
evaluated method. The aggregate fits with strictly positive inputs require
positive radii, including those still awaiting verification.

The [large-aggregate fit](https://doi.org/10.1006/jcis.2002.8634) assumes
equal aggregates at fractal dimension 1.8. The
[Smoluchowski fit](https://doi.org/10.1080/02786826.2012.701353) returns
half the predicted pair radius for identical aggregates. The pair study
tested fractal dimensions from 1.50 to 2.60 and up to 50 equal-sized
monomers per aggregate. A positive extrapolation still credits the
coefficients. Check that the fit applies to your aggregates. The remaining
collision-radius fits are pending.

For equilibrium CCN, direct snapshot and history queries distinguish a
supplied Kelvin length from one calculated at box temperature. Only material
κ selects dry-volume mixing. Zero κ uses the wettable insoluble limit.
History queries require finite nonnegative masses and counts, positive
finite volumes and densities, and positive finite temperatures when
calculating the Kelvin length. One invalid sample withholds credit for
the whole query.

The [κ-Köhler equations](https://doi.org/10.5194/acp-7-1961-2007) also
support interior water-volume conversions. Dry defaults, floors and caps
are recorded separately. Recorder setup and device execution remain
outside these direct queries.

### Cite particle friction with supplied inputs

For the same 200 nm sphere, the drag force per unit relative speed is
$f=6\pi\mu r/C$ in N·s/m or kg/s. At a relative speed of 0.02 m/s the
drag magnitude is about $4.52\times10^{-13}$ N.

```python
from particula import citations, particles

with citations.collect(label="sphere drag") as calculation:
    friction = particles.get_friction_factor(100e-9, 1.8e-5, 1.5)
print(friction * 0.02)
print(calculation.cite().explain("Zhang2012Friction"))
```

[Zhang et al., Eqs. (1) and (4a)](https://doi.org/10.1080/02786826.2012.690543)
define the low Reynolds and Mach number force on a sphere using the fluid
velocity relative to the particle (P3 Definition).
[Donnelly and Mulholland, Eq. (2)](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir6935.pdf#page=5)
give the same balance with diameter $d=2r$ (P3 Theory). The example also
credits Particula (P1). You choose which references to cite.

The helper uses the supplied viscosity and slip factor. It computes neither
input, mechanical mobility nor a charge model. At positive radius, $fB=1$
for identical inputs. The helper accepts zero radius and returns zero for
ordinary finite inputs. The reciprocal relation does not apply there.

Only successful, nonempty, finite native results qualify. The implementation
paper remains pending. The [discrete charged kernel](#cite-a-discrete-charged-kernel)
can also record this use. Van der Waals kernels, statistical reuse, inline
drag formulas and device calculations have no friction coverage here.

### Cite Coulomb contact energy and collision limits

Calculate the dimensionless contact potential $\Psi$ for two charged
spheres and compare the free molecular and continuum limits. Each call
records its own method. If you already have $\Psi$, pass it directly to
either limit and omit the contact calculation.

```python
import numpy as np
from particula import citations, particles

with citations.collect(label="charged spheres") as calculation:
    psi = particles.get_coulomb_enhancement_ratio(
        particle_radius=np.array([30e-9, 90e-9]),
        charge=np.array([-3, 5]),
        temperature=280.0,
    )
    kinetic = particles.get_coulomb_kinetic_limit(psi)
    continuum = particles.get_coulomb_continuum_limit(psi)
print(psi[0, 1], kinetic[0, 1], continuum[0, 1])
print(calculation.cite().explain("GopalakrishnanHogan2012Coulomb"))
```

The unlike pair has $\Psi \approx 7.456$ at 120 nm separation. Both
factors exceed one. Like charges give negative $\Psi$ and suppress
collisions. With a neutral partner, $\Psi=0$ and both factors equal one.
The contact helper clips $\Psi$ from below at `ratio_lower_limit`
(default −200). The limit helpers use the potential you supply.

Use `float64` arrays for radii, charges and supplied potentials when
integer arithmetic could overflow. For example, convert charges with
`np.asarray(charge, dtype=np.float64)` before calculating $\Psi$.
With `int8` charges of +12 and −12, the product can wrap and reverse
the sign of the interaction. Adding radii, adding one in the kinetic
limit or negating a potential in the continuum limit can also overflow.
Particula preserves the numerical result and withholds method credit
for the affected call, even if the result is finite.

The report groups three P3 uses of [Gopalakrishnan and Hogan](https://doi.org/10.1103/PhysRevE.85.026410)
under one work. In the accepted manuscript, Eq. (6f) defines minus the
contact energy divided by $k_B T$, Eqs. (6d,e) give the kinetic limit and
Eq. (6b) gives the continuum limit. Only the contact calculation adds
[Cular, slide 17](https://www.osti.gov/servlets/purl/1504063#page=17)
(P3 Parameterization). The air permittivity is fixed at 1.000530569 times
vacuum permittivity, the value for 296.15 K, 101325 Pa and 40% relative
humidity. The example uses 280 K for thermal energy. Particula remains
P1 and you choose the references for your manuscript.

Coverage applies to successful direct calls with native real inputs
and finite, nonempty results. Contact credit requires positive radii
and temperature and finite charges and clipping floor. Implementation
papers remain pending. Wall loss and device paths have
no automatic Coulomb credit. A simulation preview cannot establish which pairs or branches
contributed.

### Distinguish ion attachment models

Which source supports the attachment coefficient in m³/s? Compare two
direct calculations for a neutral, conductive 50 nm **radius** aerosol.
The second calculation takes a supplied ion mass and electrical mobility.

```python
from particula import citations
from particula.dynamics.ions.attachment import attachment_coefficient
from particula.dynamics.ions.mobility_attachment import (
    get_ion_attachment_coefficient_via_mobility,
)

with citations.collect() as table:
    fitted = attachment_coefficient(50e-9, 0, 1)
with citations.collect() as transport:
    estimated = get_ion_attachment_coefficient_via_mobility(
        50e-9, 5e-19, 0, 298.15, 101325, 2e-25, 1.4e-4, 1
    )
print(fitted, estimated)
print(table.cite().explain("LopezYglesias2013Flux"))
print(transport.cite().explain("Stow2017Mobility"))
```

The fitted value is about 1.74 × 10⁻¹² m³/s. The report credits
[López-Yglesias and Flagan (2013)](https://doi.org/10.1080/02786826.2013.783684)
for the flux model (P1 Process). The example uses the positive air-ion
table S2. S1 and S2 apply at 298.15 K and 101325 Pa. Check the radius
limits for each polarity and integer charge within 0.2 nm–10 µm.

The [Caltech archive](https://authors.library.caltech.edu/records/3d8n9-e1k40)
has 12-term fits through ±10 elementary charges for air ions and ±2 for
water ions. Particula ships 24-term fits through ±100. The coefficients
differ even for neutral particles. The exact source of the bundled fits
remains unverified at every charge.

For a repulsive pair below its row minimum, the default rejects the query.
Explicit lower and upper bounds give zero and 10⁻¹⁵ m³/s. Only a returned
fit earns model credit, including in a mixed array. The legacy
`lf2013_coag_full` utility can also select other flux tables. Missing entries
alone earn no credit.

The mobility estimate is about 1.20 × 10⁻¹² m³/s. With a fixed collision
cross section, [Stow et al., Eq. (1)](https://doi.org/10.1021/acs.analchem.7b01729)
supports low-field mobility scaling with √T/P. The calculation combines
air viscosity, mean free path, slip-corrected drag, Coulomb limits and a
hard-sphere fit. It omits hydration, image forces and three-body trapping.
The difference between these estimates does not measure model accuracy.
Capture requires native real scalars or NumPy arrays and the original
transport laws. When the kinetic cutoff forces every rate to zero, only
the contact, kinetic and cutoff scopes remain.

For a direct NumPy `advance_statistical_ions` call, a fitted attachment
hazard counts when removing the fitted rates changes the total used for
the [waiting time](https://doi.org/10.1021/j100540a008) or changes which
event the same draw selects. The same test applies separately to pair
production and recombination. The total matters even when the interval
ends before the first event. A rate lost to rounding adds no credit.
Failed updates discard the evidence.
[Pair production and recombination](https://doi.org/10.5194/acp-22-12443-2022)
alone earn no table credit. Preparing an ion source, excluding ion-only
particles from condensation or exporting neutral products cannot establish
attachment. Coupled simulation steps and Warp calls have no observed ion
coverage here.

### Cite a pairwise diffusive Knudsen number

How far does a pair move relative to its collision length scale?
For two equal neutral particles with radius 50 nm, mass $2 \times 10^{-18}$
kg each and friction $10^{-11}$ kg/s each, the diffusive Knudsen number
is about 0.1283 at 298.15 K.

```python
from particula import citations, particles

with citations.collect(label="neutral pair") as calculation:
    kn_d = particles.get_diffusive_knudsen_number(50e-9, 2e-18, 1e-11)
print(kn_d)
print(calculation.cite().explain("GopalakrishnanHogan2012Coulomb"))
```

The report groups three P3 uses of [Gopalakrishnan and Hogan](https://doi.org/10.1103/PhysRevE.85.026410)
under one work. The [pair definition](../../theory/dynamics/ion-particle-encounters.md#diffusive-knudsen-number)
uses two limiting laws, both evaluated here at zero potential. Supplying
friction or a potential gives no credit for computing either input.
The particle Knudsen number $\lambda/r$ is a separate gas transport
calculation. Particula stays in P1 and you choose the references.

Direct collection covers positive scalar inputs or matching floating-point
vectors for radius, mass and friction, a positive scalar temperature and
finite supplied potential. Results must be finite and nonempty, with
positive values wherever the pair formula applies. Only pairs with kinetic
factor at least $10^{-80}$ use the continuum factor and the pair formula.
If every pair falls below this cutoff, the helper returns zero for finite
numerators and records only the kinetic law.
Implementation credit for the cutoff remains pending. The
[discrete charged kernel](#cite-a-discrete-charged-kernel) also records
contributing pair calculations.

One standalone collection limit applies to repeated
`get_diffusive_knudsen_number` calls. Once all its uses have been recorded,
a custom Python `warnings.showwarning` handler that queries another method
can add that incidental query to the report. Keep such queries outside
the handler. The native charged kernel isolates its internal calculation
from these callbacks.

### Cite a mean thermal speed calculation

For a particle of mass $10^{-17}$ kg at 300 K, the mean speed relative
to the fluid is about 0.03248 m/s. Both inputs are required.

```python
from particula import citations, particles

with citations.collect(label="mean thermal speed") as calculation:
    speed = particles.get_mean_thermal_speed(1e-17, 300.0)
print(calculation.cite().explain("Moebs2016UniversityPhysics2"))
```

The equilibrium mean $\sqrt{8k_B T/(\pi m)}$ is the first moment of the
Maxwell–Boltzmann speed distribution. It lies between the most probable
speed $\sqrt{2k_B T/m}$ and the root mean square speed $\sqrt{3k_B T/m}$.
Use the mass of **one** particle or molecule in kg. For molar mass $M$ in
kg/mol, pass $m=M/N_A$. The equivalent molar formula uses $R$ in place of
$k_B$ and $M$ in place of $m$.

The report includes Particula P1 and two supporting references.
[Moebs, Ling and Sanny, Section 2.4, Eq. (2.16)](https://openstax.org/books/university-physics-volume-2/pages/2-4-distribution-of-molecular-speeds)
give the mean and both mass conventions (P3 Theory).
[Alonso and Alguacil, p. 373, Eq. (6)](https://aaqr.org/articles/aaqr-08-07-oa-0029.pdf#page=8)
apply the definition to an aerosol particle (P3 Definition). The helper
uses the supplied mass directly, without assuming a density.

Passing a speed to `get_brownian_kernel` alone earns no speed credit.
The calculation must return positive, finite values in a nonempty result.
Zero mass still leads to division by zero. Historical priority and an
implementation paper remain unverified. Statistical reuse and device kernels
remain outside observed method coverage.

### Distinguish a Brownian kernel from a population update

If you supply the diffusivity, single-particle collection length and speed,
the report can identify the pair calculation alone. For example, two equal
particles have a matching distance of $\sqrt{2}g$ and a relative speed
of $\sqrt{2}c$. The two factors enter separate terms of the
[Brownian kernel](../../theory/dynamics/brownian-coagulation.md).

Standalone pair queries earn credit for positive, finite radii,
diffusivities, speeds, efficiencies and kernel values. Supplied collection
lengths must be finite and nonnegative. These conditions affect only the
citation report.

```python
from particula import citations, dynamics

with citations.collect() as run:
    pair = dynamics.get_brownian_kernel(2e-8, 3e-9, 3e-8, 0.4, 0.5)

print(pair[0, 0])  # m³/s
print(run.cite().explain("Jacobson1994Coagulation"))
```

The P2 theory references cover flux matching in Fuchs (1955), §49, and
the unequal-particle form in [Jacobson et al. (1994), Eq. (17)](https://web.stanford.edu/group/efmh/jacobson/Articles/VII/ModCoag.pdf#page=5).
The latter uses unit efficiency. Here the supplied efficiency of 0.5
scales the ballistic flux. A system-state request also computes the jump
length and overshoot, adding P3 definition uses of the same works.
Each work appears once at its highest priority. Particula software remains
P1, and you choose which references to include in your manuscript.

A collected native discrete Brownian `step` or `Coagulation.execute` adds
the fixed-bin update after a successful positive-duration write. With
`capture_citations=True`, the CPU owner waits for the entire cycle to
succeed. A local recipe with `citations_path` also records accepted work.
Preflight and zero-duration validation contribute nothing. The observed
kernel implementation records the returned matrix, including reference
fallback. A discrete CPU composite can retain a Brownian child's kernel
and transport alongside an unindexed sibling gap. Gain and loss apply to
the sum. The standalone Brownian update does not apply to the composite.

Coverage remains partial. The fixed-bin update, numerical implementations
and process family lack verified contributor papers. Explicit capture adds
overhead, especially for small calls and composite steps. Statistical
reuse and device execution remain unqualified.

### Cite a discrete charged kernel

Which expression actually supplied the collision rate? Start with two
dimensionless inputs. For a diffusive Knudsen number of one and an
attractive contact potential of one, only the attractive correction
contributes to the result.

```python
from particula import citations, dynamics

with citations.collect(label="attractive pair") as calculation:
    h = dynamics.get_coulomb_kernel_gopalakrishnan2012(1.0, 1.0)

print(h)  # about 4.837
print(calculation.cite().explain("GopalakrishnanHogan2012Coulomb"))
```

Change the second argument to 0.5 and collect again. The result is about
4.127. The report now includes the P2 hard-sphere fit from
[Gopalakrishnan and Hogan (2011), Eq. (14)](https://doi.org/10.1080/02786826.2011.601775).
The supplied inputs earn no transport or contact credit. Both reports
retain the P1 Particula software and P1 selected model. A mixed array can
use both expressions. The report lists each work once at its highest
priority and keeps each reason. You choose the manuscript references.

**Where the choice changes.** For spheres, positive $\Psi$ means attraction.
Particula uses the near-continuum correction from
[the 2012 Coulomb paper, Eqs. (17)–(18)](https://doi.org/10.1103/PhysRevE.85.026410)
when $\Psi > 0.5$ and $\min(\mathrm{Kn}_D,3\mathrm{Kn}_D/(2\Psi)) < 2.5$.
The discussion includes equality. Particula uses the hard-sphere curve
at both boundaries and elsewhere outside the correction. Its use at high
potential near the free molecular limit is an extrapolation. The paper
gives no general fit there.

For a [dimensional kernel](../../theory/dynamics/ion-particle-encounters.md#dimensional-collision-kernel)
in m³/s, collect `dynamics.get_coulomb_kernel_gopalakrishnan2012_via_system_state`
with radii in m, masses in kg, signed elementary charge counts,
temperature in K and pressure in Pa. A native discrete
`ChargedCoagulationStrategy` with `CoulombGopalakrishnan2012KernelStrategy`
uses the same model. The report distinguishes the following cases.

- A successful `kernel` query can record air transport, slip-corrected
  friction, contact, both enhancement laws, diffusive Knudsen number and
  the P3 dimensional conversion from Eq. (8a). The hard-sphere curve
  still uses the modified Knudsen number for charged pairs.
- Optimized tiles record inline methods separately from reference
  implementations. Neutral pairs skip contact and enhancements. A purely
  repulsive block below the log cutoff can return zero from contact alone.
  The reference path instead evaluates the kinetic cutoff, selects the
  hard-sphere value at zero and applies the dimensional conversion.
  If any tile requests fallback, only the reference matrix counts.
- For a standalone charged strategy, `net_rate` and `Coagulation.rate`
  add the discrete rates actually used. A positive `step` or
  `Coagulation.execute` adds the fixed-bin update after success.
- A charged plus shear composite credits both native children in a direct
  kernel query and adds the rates on the sum in an accepted update.
  Direct composite `net_rate` and
  `Coagulation.rate` queries have no coverage in either mode.

By default, `simulation.cite()` shows conditional choices without advancing
the simulation. Set `capture_citations=True` before running and request
`simulation.cite(mode="observed")` to see accepted work. A failed cycle
leaves earlier evidence intact. Capture adds cost, especially for small
kernels. Contributor papers for the update, cutoff, implementations and
process family remain pending. Other charged models, other distributions,
statistical reuse and device paths remain outside this coverage.

### Cite discrete coagulation rates with a supplied kernel

Collect the rates separately from the kernel calculation to see which
references support the population balance. Here the kernel is a constant
in m³/s and each concentration is a number per m³ of air in one bin.

```python
import numpy as np
from particula import citations, dynamics

radius = 1e-9 * np.array([10.0, 20.0, 40.0, 70.0])
number = 1e6 * np.array([1.0, 3.0, 5.0, 3.0])
kernel = np.full((4, 4), 3e-15)
with citations.collect(label="bin rates") as calculation:
    gain = dynamics.get_coagulation_gain_rate_discrete(radius, number, kernel)
    loss = dynamics.get_coagulation_loss_rate_discrete(number, kernel)

report = calculation.cite()
print(gain - loss)
print(report.explain("Norris1999Coagulation"))
```

Two particles of radius 10 nm produce a particle of radius about 12.6 nm,
so the 10 nm node has zero gain. The first printed value, −0.036 m⁻³ s⁻¹, comes
entirely from loss. For each target bin $j$, loss is
$N_j\sum_i N_i K_{ij}$. Each self-collision removes two particles.
The optimized contraction and reference outer product have separate
implementation IDs and share the same theory.

For gain, assume additive spherical volume and a symmetric kernel. A
product of radius $r$ has parents $x$ and $y=(r^3-x^3)^{1/3}$.
Integrating over the smaller parent from the first radius $r_{\min}$
to $r/\sqrt[3]{2}$ counts each represented pair once. Gain is zero when
the upper limit is at or below $r_{\min}$. Converting the other parent's
density to product radius introduces $dy/dr=r^2/y^2$.

Particula splits each radius interval equally between its two nodes.
For this grid, it divides the bin concentrations by widths of 5, 15, 25
and 15 nm expressed in metres. Each bin then has a radius density of
2 × 10¹⁴ m⁻⁴. It fits a bicubic spline to the kernel times
both radius densities. The calculation clips negative interpolated values
to zero, uses trapezoidal quadrature and multiplies by the product bin width.
These choices approximate the continuum gain. Their publication and
the two loss implementations' publications remain unverified.

The report leaves all three priorities available for author review.

- **P1 Software** credits Particula.
- **P2 Theory** lists [Norris, §§1–2](https://arxiv.org/pdf/math/9801145#page=2)
  once for both terms. See the discrete sum on manuscript p. 2 and the
  weak form immediately before Eq. (2.1).
- **P3 Definition** uses the continuous birth term in
  [Shima et al., Appendix B, following Eq. (26)](https://arxiv.org/pdf/physics/0701103).
  This calculation uses no super-droplet sampling.

A supplied matrix gives no evidence for its kernel model. A zero kernel
still yields two computed rates. With positive radii and zero concentrations
in every bin, a direct native discrete Brownian `net_rate` or
`Coagulation.rate` query can still compute transport and loss. The native
gain shortcut returns zeros without evaluating the spline. The accepted
rate then records the kernel, transport and loss. If all masses and
populations are zero, the native shortcut supplies a zero matrix. The
rate records only loss. A partially vacant composite retains the Brownian
calculation for material slots after restoring the empty rows and columns.
Kernel-only queries earn no rate credit. Coverage remains partial for
process execution. Preflight, statistical reuse, continuous PDF helpers and
device implementations remain outside this coverage. Run and save still
default to capture off.

## Statistical CPU cycles

For a fitted aerosol, pass an ordered runnable sequence to
`particula.execution.cpu_simulation.CPUSimulation`. A cycle stages all
boxes, gas concentrations, buffers and random counters together. Each
operator sees the preceding operator's accepted output at the same cycle
start time. A failure leaves the entire cycle uncommitted. Use
`update_statistical_forcing` between calls to `step` to change temperature
(K), pressure (Pa), saturation ratios or full gas concentrations (kg/m³).
The next CPU checkpoint includes those updates.

After an accepted cycle, the saved gas can lie outside the precursor
interval for [nucleation](../processes/nucleation.md). For example,
nucleation can deplete a vapor that evaporation replenishes before the
next source evaluation. Resume with the original process order using
`CPUSimulation.resume(checkpoint, process)`. When an earlier process is
configured to change that precursor, the source checks its interval at
evaluation. A condensation map with no transfer for that gas cannot by
itself defer this check. If the concentration violates the rate law, the
step fails without changing the accepted state. Starting a new simulation
from a snapshot still checks the initial concentration.

To set the pressure to 100 kPa after an accepted cycle, call
`simulation.update_statistical_forcing(pressure=100000)`.
Omitting `concentration` keeps the saved gas and applies the same process
order checks in uninterrupted and resumed runs. Supplying `concentration`
triggers immediate validation even if you pass the saved values. A rejected
update leaves all forcing fields unchanged.

If nucleation uses a saturation interval, `CPUSimulation` rejects a cycle
that also changes gas concentrations through chemistry or reactive uptake.
The CPU cycle does not recompute saturation after chemistry. Reversing the
order leaves the next cycle with a stale ratio. This check also applies on
restart. Particle-only reactions and sources without a saturation interval
remain supported. For automatic refresh, use a
[prepared statistical cycle](../gpu/prepared.md#coupled-statistical-cycles)
with condensation on a supported device.

To carry an [ion inventory](../gpu/prepared.md#ions-with-statistical-particles)
automatically, pass `statistical_coupling=StatisticalCoupling(ions=inventory,
kinetics=StatisticalIonConfig())`. Both classes live in
`particula.execution.statistical_coupling`. Reserve the two attached-ion
material columns outside reaction, nucleation and condensation maps.
Dilution attenuates the separate pools along with the gas. Ion kinetics
run after the ordered aerosol processes. Omit `kinetics` for passive pools.
Read `simulation.ion_inventory` for detached free and neutral counts.
The CPU checkpoint stores these separately from attached material, along
with the physical box IDs, material registry, kinetics and transfer rates.
Resume with the original ordered runnable sequence.

For closed [particle exchange](../gpu/support.md#closed-statistical-exchange),
pass a `StatisticalExchange` as the `exchange` field of `StatisticalCoupling`.
This final operation transfers aerosol and any remaining ion pools together.
The clock advances once for the cycle, including a shortened final step.

For fixed-capacity Warp execution with the same ion and exchange controls,
see [coupled statistical cycles](../gpu/prepared.md#coupled-statistical-cycles).

## Observe and restart prepared GPU runs

Given a supported `process` and native `aerosol`, explicitly choose downloads:

```python
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.execution.prepared_recording import PreparedObserver, run_prepared

prepared_history = Recorder()
with process.prepare(aerosol, device="cuda:0", time_step=0.1) as prepared:
    observer = PreparedObserver(
        prepared, prepared_history, download="diagnostics",
    )
    run_prepared(
        prepared, 1.0, output_times=[0.0, 0.5], observer=observer,
    )
    save_checkpoint(prepared.checkpoint(), "prepared.restart")

with process.resume(load_checkpoint("prepared.restart"), device="cuda:0") as continued:
    observer = PreparedObserver(
        continued, prepared_history, download="diagnostics",
    )
    run_prepared(
        continued, 2.0, output_times=[1.0, 1.5], observer=observer,
    )
assert prepared_history.arrays()["time"][-1] == 2.0
```

Every output and final time must lie on the original fixed grid. Validation
rejects off-grid requests before stepping; it never changes the timestep to
reach an observation. Labels are computed from initial time plus integer step
count times timestep, with floating-point roundoff admission. Older requests are
skipped and equal-time joins do not download or append a duplicate observation.

Constructing `PreparedObserver` downloads one full snapshot to bind species and
layout metadata. `download="diagnostics"` then transfers existing per-box/species
reductions and environmental values, without full slot arrays. Requesting slot
variables requires `download="snapshot"`, which downloads the full native state
at each output. `initial_snapshot_downloads` and `observation_downloads` count
calls, not bytes. Adaptive GPU `run_until` always takes a full snapshot at each
new requested observation. Account for these transfers in workload timings.

A prepared observer may also wrap an `AnalysisWriter`. All host observation,
compression and serialization occur outside active CUDA capture. Qualified
captured replay can run between observations; no automatic capture, recapture
or CPU emulation is introduced. Restart retains canonical resident bytes,
managed RNG streams, required auxiliary fields and process continuation data;
CPU inspection carriers are not the restart authority. Registered extensions
require a matching explicitly supplied registry. See
[prepared execution](../gpu/prepared.md) and
[resident checkpoints](../gpu/resident/checkpoints.md) for their lifecycle and
configuration restrictions.

Preserve study outputs separately from published documentation bundles. The
[first CPU experiment](../../studies/tutorials/first_cpu_workflow.py)
demonstrates plotting and an exact future-state check after restart; its
publication retains compact plot data rather than full particle states.

## Record a statistical population

Use `Recorder.record(time, state)` on a snapshot. For a coupled prepared
run, bind `PreparedObserver(owner, recorder, download="diagnostics")` and
call `observer.record()` at accepted steps. Binding takes one snapshot.
Subsequent diagnostic downloads transfer only reductions and forcing.
The `particle_mass_density` array contains **dry** material in kg/m³ of air.
Both recording paths exclude the separate liquid-water inventory. Check
`metadata["science"]` for `dry_species`, `material_registry` and `box_ids`
when matching a saved analysis to a reference.

A statistical row can split, merge or receive new material. Neither download
mode supports slot histories. `SeedCohort` and `DiameterCrossings` require
individual resolved identities. A change in the number above a threshold
cannot identify which particles crossed it. Custom fields lack a statistical
projection. Keep a checkpoint for exact continuation and a snapshot for
[additional CCN settings](../processes/ccn-retrieval.md#sample-statistical-particles).
