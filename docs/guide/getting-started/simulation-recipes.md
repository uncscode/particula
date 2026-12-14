# Run a Brownian simulation from a recipe

Use a simulation recipe to repeat a fixed-step calculation from two files.
The JSON specifies the process, solver and observation times. A separate
aerosol archive supplies the initial conditions. The
[two-volume tutorial](../../studies/tutorials/coagulation-populations/brownian_recipe.py)
creates both files and checks the reopened history with the base package.

For a fresh process with a durable submission ID and verified copies, use
[Local Compute](local-compute.md).

## Run the example offline

In a checkout with Particula installed, run the following command from
the repository root. You can also download the tutorial and run its Python
file directly. Matplotlib is optional.

```bash
python docs/studies/tutorials/coagulation-populations/brownian_recipe.py
```

Expect relative changes of about −7.17 × 10⁻⁵ in number density and
−3.24 × 10⁻⁶ in particle mass density. The tutorial compares the full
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

Inspect the installed schema and catalog offline. The catalog describes
the input axes and units, parameter bounds, defaults and observation fields.
The Python validator always checks the scientific input. JSON Schema tools
can additionally check the structure of the recipe.

```python
from particula.recipes import operation_catalog, simulation_schema

schema = simulation_schema()
operation, = operation_catalog("cpu_native")
assert operation["operation"] == "coagulation.brownian"
assert operation_catalog("warp_prepared") == []
```

Version 1 accepts one discrete Brownian process in one native NumPy CPU
box. The fixed bins retain destination composition, so this profile accepts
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

- Use the string `"1"` for the simulation, operation and aerosol schema
  versions. Unknown versions fail. An analysis history or a restart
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
- Select a nonempty, duplicate-free subset of the five fields above.
  Volume is always retained. Save both slot arrays for later size
  distributions. Totals alone cannot reconstruct them. Limits are
  100,000 observations and 64 MiB of retained numeric data.
- Values such as `execution_mode: warp_prepared`, a second process,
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
| 150 | −3.2412 × 10⁻⁶ |
| 299 | −1.6248 × 10⁻⁶ |
| 597 | −8.1182 × 10⁻⁷ |

At 0.1 s per step, halving the log spacing reduced the error by about
half twice. Twice the 299-node drift predicts about 3.25 × 10⁻⁶ on
the original grid. Rounding up gives a **3.3 × 10⁻⁶** regression bound
for this ten-second case. Adding 50 nodes above 10 µm at the original
spacing changed each density by less than 7 × 10⁻¹⁰ relative at matched
times. Separately, halving then quartering the step reduced successive
differences. Comparing 0.025 s against 0.1 s changed number by less than
5 × 10⁻¹¹ and mass by less than 2 × 10⁻¹² relative.

These checks apply only to this distribution and interval. A separate
40-bin trial at 10¹² m⁻³ over 600 s failed its 10⁻⁶ mass criterion with
about 1.3% error. Its cause remains unresolved.
