# Run native CPU simulations from recipes

Use a simulation recipe to repeat a fixed-step calculation from two files.
The JSON specifies the process, solver and observation times. A separate
aerosol archive supplies the initial conditions. The
[two-volume tutorial](../../studies/tutorials/coagulation-populations/brownian_recipe.py)
creates both files and checks the reopened history.

Particula 0.6.0 includes `particula.recipes`. The base dependencies suffice.
For the relative paths below, follow the
[editable installation instructions](installation/pip.md#develop-particula-from-source)
and use a checkout matching your intended version. With a wheel, find the
same tutorial under the directory printed by `python -m particula_docs`.

For version 1 choose [Brownian coagulation](#run-the-example-offline) or
[isothermal water transfer](#check-closed-water-transfer). Each runs
independently offline. You can [expand a sweep](#expand-a-sweep-before-running-cases)
or [rebin a saved history](#rebin-an-existing-history).
The [personal worker](worker-compute.md) schedules both recipes on Linux.
For v1, foreground [Local Compute](local-compute.md) accepts only Brownian. It
uses `resolve_simulation(..., required_operation="coagulation.brownian")`
to reject an unsupported operation before interpreting the aerosol,
even if the supplied aerosol would also be incompatible.

The development checkout also runs [an ordered chamber recipe](#measure-wall-deposition)
with the native CPU solver, offline or through foreground Local Compute.
Use a [paired experiment](local-compute.md#compare-dry-chamber-cases)
to share the initial aerosol with a Brownian control. The catalog,
nonlocal targets, sweeps, histogram recipes and observed recipe citations
still support v1 only.

## Run the example offline

With that environment active, run the following command from the checkout
root. Matplotlib is optional.

```bash
python docs/studies/tutorials/coagulation-populations/brownian_recipe.py
```

With the midpoint widths introduced after the 0.5.0 release, expect
relative changes of about −7.01 × 10⁻⁵ in number density and
−5.03 × 10⁻⁸ in particle mass density. The saved tutorial reports
−4.98 × 10⁻⁸ with the earlier uniform parent sampling. It compares the full
0.25 and 0.50 m³ histories and removes its temporary files on exit.

To keep one run, load the tutorial in the checkout and use a fresh
directory. The two inputs are sufficient to repeat the calculation with
the same Particula and numerical library versions.

```python
from pathlib import Path
from runpy import run_path

example = run_path(
    "docs/studies/tutorials/coagulation-populations/brownian_recipe.py"
)
case = Path("brownian-case")
case.mkdir()
example["simulate"](case, 0.25)
```

In a new Python session, pass the original JSON as unparsed text or bytes.
Parsing it into a dictionary first can discard duplicate keys and round a
fractional step count to an integer. Inspect both storage and work estimates
before running. The returned analysis has already been reopened from disk.

```python
from pathlib import Path
from particula.recipes import resolve_simulation, run_simulation

case = Path("brownian-case")
source = (case / "simulation.json").read_bytes()
binding = case / "initial.aerosol"
plan = resolve_simulation(source, aerosol=binding)
print(plan.sha256, plan.state_bytes, plan.output_bytes)
print(plan.total_substeps, plan.slot_pair_steps)
result = run_simulation(source, aerosol=binding, output=case / "repeat.analysis")
assert result.metadata["source_identity"]["simulation_sha256"] == plan.sha256
assert result.arrays["time"].tolist() == list(range(11))
```

The initial arrays occupy 3,657 bytes. At each of 11 times the example
retains time, volume, two densities, 150 counts and 150 masses. These
304 float64 values per row take 26,752 bytes in total. Budget separately
for Python objects, archive copies and solver workspace, including pair
arrays that grow with the square of the bin count.

Recording fewer rows saves storage while leaving the integration work
unchanged. `total_substeps` multiplies the steps by the substeps per call.
`slot_pair_steps` multiplies that total by the squared bin count to estimate
how dense pair work scales. This example gives 100 substeps and 2,250,000
slot-pair steps. With the same 150 bins, a million steps and 10,000
substeps per call give 10 billion substeps and 225 trillion slot-pair
steps, even if you retain just two rows (4,864 bytes). Actual runtimes
depend on the state and algorithm. Check these estimates against your
available resources before calling `run_simulation`.

## Choose the supported operation

Inspect the installed v1 schema and catalog offline. The catalog describes
the input axes and units, parameter bounds, defaults and observation fields.
The Python validator always checks the scientific input. JSON Schema tools
can additionally check the structure of the recipe.

The aggregate `simulation_schema()` now uses `oneOf` for the supported
operations. If your code reads top-level `properties`, request
`simulation_schema("coagulation.brownian")` for the original Brownian
view. Select catalog entries by operation ID so additional entries
do not affect your lookup.

```python
from particula.recipes import operation_catalog, simulation_schema

schema = simulation_schema()
assert "oneOf" in schema
catalog = {item["operation"]: item for item in operation_catalog("cpu_native")}
brownian = simulation_schema("coagulation.brownian")
process = brownian["properties"]["processes"]["items"]
assert process == catalog["coagulation.brownian"]["process"]
assert "gas_concentration" in catalog["condensation.isothermal"]["fields"]
assert operation_catalog("warp_prepared") == []
```

Version 1 accepts one process per simulation. In the Brownian profile,
the fixed bins retain destination composition, so the recipe accepts
only one particle material. See the [fixed-bin limitations](../processes/coagulation.md).
The following JSON uses the default optimized algorithm, one substep and
a null seed. The operation is deterministic and has no forcing schedule.

```json
{
  "schema_version": "1",
  "kind": "simulation",
  "initial_state": "aerosol",
  "execution_mode": "cpu_native",
  "processes": [
    {
      "operation": "coagulation.brownian",
      "version": "1",
      "parameters": {"distribution_type": "discrete"},
      "algorithm_mode": "optimized",
      "sub_steps": 1
    }
  ],
  "integration": {"time_step_s": 0.1, "steps": 100, "root_seed": null},
  "observations": {
    "every_steps": 10,
    "fields": [
      "number_density", "particle_mass_density", "volume",
      "particle_population", "particle_masses"
    ]
  }
}
```

- For a v1 recipe use the string `"1"` for the simulation, operation and
  aerosol schema versions. Unknown versions fail. An analysis history or a restart
  checkpoint cannot serve as the initial state.
- Choose `optimized` or `reference` for `algorithm_mode`. Use a finite
  positive step in seconds, 1–1,000,000 steps and 1–10,000 equal substeps.
  The recorder samples step zero, each positive `every_steps` interval
  (up to 1,000,000) and the last step once. It never shortens a step.
  All three counts must be mathematically integral. For example, `1.0`
  and `10e-1` are valid, while `1.0000000000000001` is rejected.
  In float64, the total duration must remain finite and each substep
  duration must stay above zero after rounding. These checks establish
  representability alone and cannot guarantee numerical stability.
- For Brownian runs, select a nonempty, unique subset of the five fields.
  Volume is always retained. Save both slot arrays for later size
  distributions. Totals alone cannot reconstruct them. Limits are
  100,000 observations and 64 MiB of retained numeric data.
- In v1, values such as `execution_mode: warp_prepared`, a second process,
  a non-null seed, a nested strategy or an extra `time_step_units` key
  raise `ValueError` before the factory runs. The recipe contains data
  only. Paths are supplied by the caller. JSON text is limited to 65,536
  characters (bytes for binary input).

## Bind a native aerosol

Use `save_aerosol(state, path)` to serialize a native
[Aerosol](../data-model/construction.md) and `load_aerosol(path)` to inspect
a detached copy. Use the following SI conventions. The file records the
exact units, axis order, discrete representation and ordered gas names.
All arrays use little-endian float64 except the boolean mask.

| Array | Ordered axes | Quantity |
| --- | --- | --- |
| `masses` | box, slot, material | kg per particle |
| `population` | box, slot | raw count per bin |
| `charge` | box, slot | elementary charges |
| `density` | material | kg m⁻³ of material |
| `volume` | box | m³ of sampled air |
| `molar_mass`, `partitioning` | gas | kg mol⁻¹ and boolean flag |
| `concentration`, `saturation_ratio` | box, gas | kg m⁻³ of air and dimensionless ratio |
| `temperature`, `pressure` | box | K and Pa |

All numeric values must be finite. Masses, material density, air volume,
molar masses, temperature and pressure must be strictly positive. Counts,
gas concentrations and saturation ratios may be zero but cannot be negative.
Charge may be positive, negative or zero. During resolution, Particula
checks that the initial grid, temperature and pressure yield finite
Brownian transport coefficients with positive diffusivity and thermal
speed before building the pair kernel.

Use 4–1,024 positive, strictly increasing radii derived from masses and
material density. Omit `radius_grid` and histogram edges. Match all gas
lanes to 1–128 unique, nonblank names of up to 128 characters. The archive
limit is 1 MiB on disk and expanded. Use unencrypted ZIP members, either
stored or DEFLATE-compressed. Object arrays, extra members,
extensions, unit expressions and units on flags or ratios are rejected.
The supported dimensions are storage limits. Check accuracy for each new
distribution and step size.

The resolved JSON includes explicit defaults, a null forcing schedule,
physical output times and the named input digest. The input digest covers
canonical metadata and the SHA-256 hashes of each array's C-order bytes.
Changing ZIP timestamps, paths or JSON key order preserves the identity.
Changing a mass, timestep, solver mode or field order changes it. The
simulation SHA-256 covers compact UTF-8 JSON with sorted object keys and
ordered arrays. Keep the original recipe and input for replay. The
[analysis archive](recording-restart.md#save-analysis-output) stores the
resolved configuration, hashes, Particula version, backend, device and
numerical settings. It does not carry restart state.

## How accurate is this case?

The observed mass loss is dominated by grid resolution. Brownian mergers
reduce number while conserving physical mass. To estimate numerical drift
independently of recipe execution, we stepped the native Brownian runnable
directly and summed raw counts and count-weighted masses at each second,
dividing both by the sampled volume. The initial distribution has an 80 nm
mode, geometric standard deviation 1.5, 10¹⁰ m⁻³ and material density
1,000 kg m⁻³ at 298.15 K and 101325 Pa.

| Log-spaced radii from 10 nm to 10 µm | Relative mass change at 10 s |
| --- | --- |
| 150 | −5.0337 × 10⁻⁸ |
| 299 | −1.2493 × 10⁻⁸ |
| 597 | −3.1133 × 10⁻⁹ |

At 0.1 s per step, halving the log spacing reduced the error by about
a factor of four each time. We use **5.1 × 10⁻⁸** as a regression bound
for the 150-node, ten-second case. Adding 50 nodes above 10 µm at the original
spacing changed each density by less than 7 × 10⁻¹⁰ relative at matched
times. Separately, halving then quartering the step reduced successive
differences. Comparing 0.025 s against 0.1 s changed number by less than
5 × 10⁻¹¹ and mass by less than 2 × 10⁻¹² relative.

The ten-second bound does not carry over to denser, longer runs. For a
second check, keep the same mode, spread, radius limits and air conditions.
Start with 10¹² particles per m³ in 0.25 m³ and take 6,000 native Brownian
steps of 0.1 s. With 40 log-spaced radii, number fell by 28.83% and mass
fell by 0.374% over 600 s. Halving the log spacing to 79 radii reduced
the mass loss to 0.0890%. Halving it again to 157 reduced it to 0.0218%.

An earlier 40-bin trial reported about 1.3% mass error with forward widths.
Its full inputs were not recorded in this guide, so the second check is
a separate calculation. Rerun recipes that used forward spacings for
discrete gain, including any local references for remote comparisons.
See the [bin convention and grid limits](../processes/coagulation.md).

## Measure wall deposition

Simulation schema `"2"` accepts exactly two version `"1"` operations in
order. Each outer step runs `coagulation.brownian` with the v1 solver
controls, then `wall_loss.spherical` with one forward Euler step. Use
a neutral, discrete, single-material aerosol in one box. The wall parameters
use the same strings as `WallLossFactory`, including `"distribution_type":
"discrete"`, `"chamber_radius": "0.5 m"` and
`"wall_eddy_diffusivity": "0.001 1/s"`. Resolution checks that the
wall coefficient times the step duration is strictly below one in every
bin. At equality, rounding can make the calculated removal exceed the
available count. Coagulation can populate initially empty bins. If this
check fails, reduce the step and check convergence again. This check
only bounds the loss fraction, so intermediate calculations with extreme
counts can still underflow or overflow at runtime. Invalid updates stop
the run before publication. Ordered v2 runs reject both
`citations_path` and an enclosing `citations.collect()` context.

From the checkout root, use your own neutral `initial.aerosol` or create
the six-hour sample with `initial()` from
[`particula/recipes/tests/chamber_convergence_test.py`](https://github.com/uncscode/particula/blob/main/particula/recipes/tests/chamber_convergence_test.py).
The sample helper requires pytest. Run this once in a checkout without
an existing `initial.aerosol` to keep your own inputs intact.

```python
from particula.recipes import save_aerosol
from particula.recipes.tests.chamber_convergence_test import initial

save_aerosol(initial(), "initial.aerosol")
```

Bind the supplied recipe and inspect the work before running. Keep both
input files for replay. Resolved JSON contains native setter arguments
and provenance and cannot replace the original recipe.

```python
from pathlib import Path
from particula.recipes import resolve_simulation, run_simulation

source = Path("particula/recipes/fixtures/chamber.json").read_bytes()
plan = resolve_simulation(source, aerosol="initial.aerosol")
print(plan.slot_pair_steps, plan.wall_slot_steps, plan.output_bytes)
```

For 150 bins the plan has 48,600,000 Brownian pair steps, 324,000
wall bin updates and 886,616 numeric output bytes. The 4,320 total
substeps include both processes. Reducing observation frequency changes
storage only. To run the reviewed inputs and inspect the last record, use
the resolved digest and a separate output path.

```python
history = run_simulation(
    source, aerosol="initial.aerosol", output="chamber.analysis",
    expected_sha256=plan.sha256,
)
a = history.arrays
print(a["time"][-1], a["deposited_number_density"][-1, 0])
print(a["deposited_mass_density"][-1, 0, 0], a["mass_closure_residual"][-1, 0, 0])
```

Select fields as for Brownian v1. The history always includes sampled volume,
airborne number and mass densities and three additional fields starting at zero.
Keep `particle_population` to verify airborne number and both
`particle_population` and `particle_masses` to verify airborne mass.
Without counts, bin masses only bound the possible mass at the recorded
number density. Bulk totals alone cannot be independently recomputed.

Each wall update contributes the per-bin count decrease and its corresponding
mass divided by sampled air volume. Number uses time × box in m⁻³. Mass and
the signed residual (airborne plus deposited minus initial mass density)
use time × box × material in kg m⁻³. For whole-chamber totals multiply the
densities by the sphere volume (0.524 m³ here), even when the sample is 0.25 m³.

### Six-hour numerical check

The illustrative dry ammonium sulfate case uses neutral spheres of density
1,770 kg/m³, 10,000 particles/cm³, number median diameter 100 nm (radius
50 nm) and geometric standard deviation 1.5. It samples 0.25 m³ on 150
log-spaced radii from 5 nm to 5 µm at 298.15 K and 101325 Pa in inert air
at 0% RH, with no sources, dilution or water uptake. The initial mass agrees
with the analytic lognormal third moment (19.42 µg/m³). Both recipes read
the same archive and take 2,160 steps of 10 s, retaining 361 minute records
including both endpoints.

Airborne number fell **15.4%** with coagulation alone and **22.8%** with
both processes. The wall removed **8.7%** of initial number and **12.3%**
of initial mass (about 2.39 µg/m³). The number difference of 7.4% also
reflects the change in coagulation as the chamber empties.

The final mass residual was −0.0121% of initial mass in the control and
−0.0108% with deposition. Halving the log spacing (299 radii) reduced both
by a factor of four. At matched minutes, changing to 5 s steps, refining
the grid, extending both tails by ten nodes or reversing the native split
changed the airborne differences and deposited fractions by less than
0.003 percentage points. The wider grid changes both tail coverage and
the quadrature mesh. These are numerical checks for this case. Repeat them
for other populations or chambers.

Run the comparison and the independent [wall-only](../processes/wall-loss.md)
rate and decay checks from the source checkout with pytest installed.
Allow several minutes for the full convergence calculation.

```bash
python -m pytest -q -s particula/recipes/tests/chamber{,_convergence}_test.py
```

## Check closed water transfer

At 102% initial saturation, liquid mass grows while vapor mass falls.
Use the installed `condensation.isothermal` v1 fixture to check both
changes. With the [editable source installation](installation/pip.md#develop-particula-from-source)
active, run the following snippets together in a fresh directory.
Inspect the parameters before using a different aerosol.

```python
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import particula as par
from particula.recipes import run_simulation, save_aerosol

fixtures = files("particula.recipes").joinpath("fixtures")
water = fixtures.joinpath("isothermal.json").read_bytes()
print(json.loads(water)["processes"][0])
```

The recipe maps gas index 1 to particle material 0, with the full
ordered names `["air", "water"]`. Indices start at zero. Only this gas
may partition. Supply water at 0.01801528 kg/mol and liquid density
1,000 kg/m³. The [native process](../processes/condensation.md) uses
Buck water pressure at 273.15–313.15 K, ideal mass activity and a volume
surface strategy. The fixture uses 0.072 N/m, diffusivity 2.5 × 10⁻⁵ m²/s
and dimensionless accommodation 1. Use literal `N/m` and `m^2/s` in JSON.
Gas concentration drives transfer. The stored initial saturation ratio
does not impose a vapor reservoir.

Create four bins in 0.25 m³. Multiplying by volume converts each input
number density to a raw count. Keep the inert gas first.

```python
volume = 0.25
saturation = par.gas.WaterBuckStrategy().saturation_concentration(
    molar_mass=0.01801528, temperature=298.15
)
state = par.Aerosol(
    particles=par.particles.create_particle_data_from_radii(
        radii=np.array([0.5, 1., 2., 4.]) * 1e-6,
        population=volume * np.arange(1., 5.) * 1e9,
        density=1000., volume=volume, distribution_type="discrete",
    ),
    gas=par.gas.GasData(
        name=["air", "water"], molar_mass=np.array([0.029, 0.01801528]),
        partitioning=np.array([False, True]),
        concentration=np.array([[1.1, 1.02 * saturation]]),
    ),
    environment=par.gas.EnvironmentData([298.15], [101325.], [[0., 1.02]]),
)
binding = Path("water.aerosol")
save_aerosol(state, binding)
history = Path("water.analysis")
a = run_simulation(water, aerosol=binding, output=history).arrays
```

Check the change in each phase in kilograms. The five rows span 0–2 ms
in 0.5 ms intervals. Expect about 1.664 × 10⁻⁶ kg of net uptake. Recording
`gas_concentration` retains the entire gas axis in kg/m³ of air.

```python
liquid = (a["particle_population"] * a["particle_masses"][..., 0]).sum(axis=2)
vapor = a["gas_concentration"][..., 1] * a["volume"]
np.testing.assert_allclose(liquid - liquid[0], vapor[0] - vapor,
                           rtol=1e-11, atol=0)
print(liquid[-1] - liquid[0])
```

Only the simultaneous `reference` algorithm with gas updates is supported.
A reordered gas axis, a second process, a different solver or a device
override fails validation. Resolution and sweep expansion check for
finite initial partial pressures in every gas lane, including inert
gases, and finite positive transport coefficients for water in every bin.
The [vapor diffusion path](../processes/condensation.md#vapor-diffusivity-and-the-collision-limit)
uses the supplied diffusivity. Changing pressure alone leaves the
coefficient unchanged. The resolver checks for finite positive pressure
but cannot tell whether the supplied diffusivity fits that pressure and
temperature. Check both conditions when choosing the diffusivity.

The runner checks total water after each step
against its initial value within 10⁻¹² relative before publishing. There
are no pair interactions, so `slot_pair_steps` is zero.

**Stop at complete evaporation.** A pure-water droplet has no remaining
surface after its liquid mass reaches zero. If a populated bin runs
dry, version 1 permits that state only at the end of the final substep.
The runner raises `ValueError` before any further substep and leaves
the output file untouched. Recording less often cannot bypass this
check. Shorten the interval to study the approach to evaporation.
Running beyond it would require a model for removing droplets or
retaining a nonvolatile core.

For example, start the 0.25 m³ box at 98% saturation and step by 100 µs.
The smallest bin first reaches zero at step 134. The recipe can record
that final observation with the liquid loss credited to vapor and counts
unchanged. A 135-step recipe fails before step 135. The same boundary
applies with two 100 µs substeps per 200 µs step. For a state you can
continue to use with other processes, ordinary CPU `MassCondensation`
rejects substep 134 and retains the result of substep 133.

Over the first 2 ms at 98% and 102% saturation in 0.25 and 2 m³, the recorded
masses and concentrations matched direct native stepping. Total water agreed
within 2 × 10⁻¹⁵ relative. Subtracting the much larger vapor inventories
costs precision, so the separate transfer check uses 10⁻¹¹. At matched
times, halving the 100 µs step changed individual masses by at most
4.25 × 10⁻⁴ relative and vapor by at most 7.84 × 10⁻⁸. Halving again
roughly halved each difference. Repeat this check for new conditions.
Conserving water alone cannot establish timestep accuracy.

## Expand a sweep before running cases

Use `sweep_schema()` to inspect the v1 matrix format. The installed
`sweep.json` contains a complete base simulation and two explicit rows.
Each sets `time_step` with `time_step_units` equal to `s` and an integer
`steps`. Water rows can also set `diffusion_coefficient` together with
`diffusion_coefficient_units` equal to `m^2/s`. In this example the
larger diffusivity produces greater liquid uptake over the same 2 ms.

Continue with the water binding above. Check the whole matrix against
your case and numeric history budgets before starting the first run.

```python
from particula.recipes import expand_sweep

matrix = fixtures.joinpath("sweep.json").read_bytes()
plan = expand_sweep(matrix, aerosol=binding, max_cases=2, max_output_bytes=1120)
assert len(plan.cases) == 2 and plan.output_bytes == 1120
gains = []
for case in plan.cases:
    result = run_simulation(
        case.recipe_json, aerosol=binding, output=case.case_id + ".analysis",
        expected_sha256=case.simulation_sha256,
    )
    mass = result.arrays["particle_mass_density"][:, 0, 0]
    gains.append(mass[-1] - mass[0])
assert gains[0] > gains[1] > 0
```

A matrix accepts 1–256 distinct cases, up to 256 MiB total numeric
history and 65,536 characters or bytes of JSON. Smaller caller limits
apply to the entire expansion. The resolver validates all rows and their
replay text before reading the shared aerosol once. Unsupported units,
duplicate resolved cases and seed collisions reject the matrix.
Pinning the simulation digest also catches a changed aerosol at execution.

Each `case.recipe_json` is compact Unicode text ready for standalone
replay. Isolated surrogates remain escaped so the text can be saved
as UTF-8. The 65,536 limit counts characters for text and bytes for binary
input. A saved case can fit the character limit and exceed 65,536 UTF-8
bytes. Replay such files with `path.read_text(encoding="utf-8")` instead of
`path.read_bytes()`. Canonical hashing still uses escaped JSON, whose length
can exceed that of the submitted recipe.

Keep the original matrix and aerosol. Each case ID hashes the compact
JSON array `["sweep-v1", root_seed, simulation_sha256]` using SHA-256.
The matrix seed is an integer from 0 to 2³² − 1. Its assignment for a
case is the first 16 hexadecimal digits of the case ID interpreted as
an unsigned integer. Both survive reordering and reloading. Changing
the matrix seed changes assignments while the deterministic simulations
retain their scientific identities and null integration seeds. Neither
process consumes random numbers. Expansion performs no scheduling.

## Save observed citations for selected local runs

To keep a citation record for each water sweep case above, pass a second
output path when executing it. The recorder includes the accepted step and
time, project software credit, and gaps in method coverage. For this
[isothermal calculation](../processes/condensation.md#identify-the-methods-behind-a-growth-result),
look for liquid-water Buck pressure, Kelvin curvature, vapor transport
and a forward Euler proposal. The mass-fraction activity convention and
inventory limits still need sources. This run omits latent heat.

```python
for row, case in enumerate(plan.cases):
    run_simulation(
        case.recipe_json,
        aerosol=binding,
        expected_sha256=case.simulation_sha256,
        output=f"water-{row}.analysis",
        citations_path=f"water-{row}.citations.json",
    )
```

In a fresh Python session in the output directory, select the results used
in your figure. Here the figure uses only the second sweep row. Add a row
to the list to include its references and retain its individual provenance.

```python
from particula import citations

selected_rows = [1]
reports = [
    citations.load(f"water-{row}.citations.json", analysis=f"water-{row}.analysis")
    for row in selected_rows
]
assert all(report.binding == "verified" for report in reports)
selected = citations.combine(*reports)
print(selected)
```

Each companion records the recipe digest, a fresh execution UUID and the
SHA-256 of the reopened analysis bytes. Repeating an identical recipe gives
a new execution UUID. Keep both files for each run and use distinct paths
for concurrent cases. Choose names that also differ when case and Unicode
normalization are ignored. While one opt-in publisher holds a destination,
a competing publisher receives `BlockingIOError` before replacing either
of its files. It can retry after the first publisher finishes.

Use a local filesystem. On Linux, abstract Unix sockets coordinate publishers
in the same network namespace. Publishers in separate namespaces need
distinct output paths even when they share a directory. On other platforms,
publishers must share the same reservation cache at
`~/.cache/particula/citation-locks` to coordinate. Use distinct destinations
across hosts as well. Concurrent publication and recovery after publisher exit
were tested on Linux. Windows and NFS remain unvalidated.

An interrupted companion write raises an error and
can leave the new analysis available by itself. A bound load rejects a
companion left over from the previous execution. Without the analysis,
`citations.load(path)` still reads the frozen bibliography offline and
reports `binding == "unverified"`.

For companions marked as local recipes, a bound load also recomputes the
recipe digest from the saved configuration. Older companions have no producer
marker. For these records, the loader recomputes the recipe digest only when
the companion's recipe ID is a SHA-256 digest, its backend is `native CPU`,
the analysis records the `cpu_native` solver and the source contains a valid
SHA-256 digest for the input aerosol. A third-party record with all these
declarations is indistinguishable from a legacy native record and must
satisfy the native digest check. Other legacy pairs, including companions
with textual recipe IDs such as `external-recipe-001`, use generic
verification. The loader compares the recorded recipe and execution IDs and
checks the archive digest when available.

Omitting `citations_path` writes just the ordinary analysis. For a native
CPU simulation, [`simulation.cite()`](recording-restart.md#preview-citations-from-a-native-cpu-configuration)
provides the separate configuration preview before or after execution.

## Rebin an existing history

Use `size.histogram` v1 to compare bin choices at a fixed physical time.
The input is an immutable [analysis v2 archive](recording-restart.md#save-analysis-output)
from either simulation above. Record `particle_population`,
`particle_masses` and `volume`. The archive supplies the material density.
Use `analysis_catalog()` and `analysis_schema()` for offline discovery.

For the water history, use the SHA-256 of the complete archive bytes to
replace the template's zero placeholder. For an archive from another
source, obtain the expected digest from its trusted output record. Pin
row 4 (2 ms) and compare two grids without advancing physics.

```python
import hashlib
from particula.recipes import run_analysis

request = json.loads(fixtures.joinpath("histogram.json").read_bytes())
request["parent_sha256"] = hashlib.sha256(history.read_bytes()).hexdigest()
coarse = run_analysis(json.dumps(request), parent=history)
request["radius_edges"] = [0, 0.75e-6, 1.5e-6, 3e-6, 5e-6]
fine = run_analysis(json.dumps(request), parent=history)
assert coarse.number_density_m3 == (3e9, 7e9)
assert fine.number_density_m3 == (1e9, 2e9, 3e9, 4e9)
assert sum(fine.number_density_m3) == sum(coarse.number_density_m3) == 1e10
```

Both grids cover the same population. Each bin sums raw count divided
by air volume, giving m⁻³ of air per interval. Sum the bins directly.
When restricting the range, compare only with counts inside that range.

Supply 2–4,097 strictly increasing, nonnegative radius edges in metres.
Spherical radius follows from per-particle mass divided by material
density. An exact interior edge goes into the bin on its right. The
last bin includes the final edge. The request takes at most 65,536
characters or bytes. The parent limit is 128 MiB on disk and expanded.

Every bin in the selected row must have positive mass and radius.
The initial grid and every Brownian grid must yield finite positive
radii, even if a tiny positive mass would round to zero volume.
Negative or nonfinite masses invalidate the entire history.
Observation times and gas molar masses must be numeric, even when a
boolean would compare equal to zero or one.

For closed water transfer, the reader requires each bin's particle
count to stay fixed, including bins that start empty. If a populated
bin reaches zero mass in the final row, you can still analyze earlier
wet rows. A populated bin with zero mass in any earlier observation
invalidates the whole history, even if it stays dry. The reader cannot
detect depletion that occurred entirely between observations in older
sparse histories. Brownian coagulation can change bin counts, so its
histogram uses the population at the selected time.

A different parent digest, missing row, incompatible units or axes,
inconsistent totals, totals-only history, PDF, legacy or restart archive
fails validation. The schema accepts no callbacks or process parameters.
To change the physics, run a new simulation and pin its new archive.
