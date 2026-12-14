# Add Examples

Provide a runnable demonstration with a clear physical purpose, units and
observable outcomes. Keep small tutorials quick; preserve the published
workload of scientific simulations and record their longer runtime explicitly.

## Native construction and process ownership

Use the [documentation environment](../../documentation.md#check-the-change)
to refresh and capture example outputs. Also run the downloaded script in
a clean research environment with its declared requirements. From the
checkout root, `python -m pip install -e ".[standard]"` covers ordinary
CPU studies. Add `gpu` for Warp examples and `thermo` for property lookup.
Construct native `Aerosol` from `ParticleData`, `GasData`
and `EnvironmentData`; use process-owned physics and explicit species maps.
Start with [native state access and replacement](../../../guide/data-model/ownership.md)
and [scientific process contracts](../../../guide/processes/index.md).

Preserve ordered gas names, unmapped inert gases and particle-material
versus full-gas widths.

Use approved package exports. Required direct-GPU configuration and sidecars
may come from documented concrete modules; keep those ownership boundaries
explicit. Callers own transfers, synchronization and device selection. Optional
CUDA skips do not establish capture, performance or cross-device equivalence.

### Choose the quantity on the vertical axis

State the represented air volume and distribution type before plotting a
particle spectrum. For discrete bins and resolved slots, `particles.population`
holds represented counts. Use `particles.slot_concentration_density` for a
concentration in each bin or slot and `particles.number_density` for the
total in each box. Both reads already account for volume.

For example, a bin containing 60 particles in 2 L contributes
60 / 0.002 = 30,000 m⁻³. Double both the count and the volume in a test.
The plotted concentration should stay fixed. This check catches a missed
volume conversion as well as a second division by volume.

For a continuous radius distribution, the raw values are dN/dr in m⁻¹.
The per-slot density is then in m⁻⁴. Integrate it over radius in metres
to recover m⁻³ and compare with `particles.number_density`. See the
[distribution and volume rules](../../../guide/data-model/construction.md#distribution-and-volume-rules).

## Python source and saved results

Create percent-cell Python in the owning collection under `docs/studies/`. Use
`# %% [markdown]` cells for prose and equations and `# %%` for executable code.
Python is the maintained source; do not create a paired notebook.

Register the page in `website/examples.json`, including its entry point,
CPU/CUDA requirement, timeout, and every helper or data input. Historical result
viewers must declare their recorded input data rather than rerun benchmarks.

```bash
ruff check docs/studies/examples/subject/example.py --fix
ruff format docs/studies/examples/subject/example.py
.venv/bin/python scripts/docs_examples.py refresh EXAMPLE_KEY
npm --prefix website run build
```

Refresh executes the complete workload and saves figures, tables, text,
executed source and provenance under `website/results/`. Inspect those outputs
and commit the Python source and successful result bundle together. Failed runs
preserve prior results and block acceptance. Do not reduce scientific parameters
or substitute CPU execution for a required CUDA run.

Add the run key to the canonical study record in `website/topics.json`.
Identify its subjects and its specific guide, Theory, evidence or API links.
Verify the generated category listing, topic links, downloads and backlinks.
Documentation builds render saved bundles without executing simulations.
CI validates all bundles and executes changed ordinary CPU examples without
rewriting published results. CUDA and long-running changes require an explicit
local refresh; hosted CPU skips do not establish successful GPU execution.

## Validation and evidence

Put example assertions in `examples_tests/*_test.py`. Check independent
scientific outcomes, per-species inventory where valid, units, held-state
identity and rejection behavior. Keep deterministic tolerances separate from
stochastic aggregate bounds. Describe open reservoirs, sink processes and
retained numerical defects honestly; execution alone is not scientific
qualification. Never relax tolerances to hide a migration discrepancy.

Run the explicit example and infrastructure suites as well as package tests;
default pytest collection covers only `particula`. Follow the repository's
coverage and lint gates. For a migration, record every source, result bundle,
public snippet and historical exception with literal dated execution evidence.
Historical API sketches must be labeled before a nonexecutable text fence.
Do not introduce historical facade APIs into supported examples.

Before creating a file, follow the [documentation placement rules](../../documentation.md):
extend an existing example when the learning objective is the same, otherwise
choose its owning topic and index. Keep Python stems in snake_case.

## Replot saved observations

Plotting-only changes use `scripts/docs_examples.py replot EXAMPLE_KEY`, not a
new simulation. Separate numerical calculation from rendering and declare the
renderer/data contract in the registry as described in `website/AUTHORING.md`.
Keep compact numerical plot summaries under the 10 MiB per-example JSON cap.
Missing histories need a one-time data-saving refresh. Changed scientific inputs
still require full execution. Each example has one stable
`website/results/EXAMPLE_KEY/` folder; Git tracks history. Preserve simulation
provenance and record re-rendering separately.
