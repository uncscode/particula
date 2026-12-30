# Collect references for a result

Use Particula 0.6.0 or later in the study environment. Check the installed
guide with `python -m particula_docs`. See
`guide/getting-started/recording-restart.md` for supported calculations.
Keep each run's inputs, software version and numerical output alongside
its citation report. Write to new paths in the user's project.

## Inspect one calculation

For example, the dynamic viscosity of air at 300 K is about
1.846 × 10⁻⁵ Pa·s. Collect the call, then resolve its references after
leaving the scope.

```python
from particula import citations, gas

with citations.collect(label="Air at 300 K") as run:
    viscosity = gas.get_dynamic_viscosity(300.0)

report = run.cite()
print(viscosity, report)
print(report.explain("Cantwell2024Propulsion"))
report.save("air-300K.json")
```

The explanation distinguishes Sutherland's law from the air parameters
documented by Cantwell. Check the unresolved entries too. The exact fit
origin and the contributor publication for this implementation remain
unverified. An open collection scope has incomplete method coverage.

## Select runs for a paper

For a supported native CPU simulation, `simulation.cite()` previews possible
methods, including conditional choices. For observed evidence, construct
the simulation with `capture_citations=True` before stepping and call
`simulation.cite(mode="observed")` after the run. Capture defaults to off.
A preview cannot recover an earlier run. Check the guide for the specific
solver and execution path before assuming support.

Reload the frozen citation report in a fresh session. Save the numerical
result separately. Keep the Markdown with the bibliography so the reasons
for use and gaps remain visible.

```python
from particula import citations

saved = citations.load("air-300K.json")
saved.export("methods.md", format="markdown")
warnings = saved.export("methods.bib", format="bibtex")
print(warnings)
```

For several observed runs, load the reports behind the figure or table
and use `citations.combine(a, b)`. Exclude unused controls. Save the combined
report before exporting it. For CSL JSON use `format="csl-json"` and a new
`.json` destination. For a configuration preview, BibTeX and CSL JSON
exports instead require a `.zip` path to carry the provenance file.

Review P1, P2 and P3 entries, equation locators, conversion warnings and
gaps with the author. A citation budget is the author's choice. Verify
original sources before claiming support. To compare a newer catalog,
use `updated, changes = saved.refresh()` and save the revision separately.
Refreshing can match recorded evidence but cannot reconstruct missing calls.
