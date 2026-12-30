Keep an ordinary Python script as the only maintained executable source.
Use `# %%` for code sections and `# %% [markdown]` for explanatory comments.
The source remains downloadable and executable with Python.

## Numbered Theory sections

Download the Markdown from the [live showcase](https://particula.science/contribute/templates/theory-section/)
or copy `docs/contribute/templates/theory-section.md` into `docs/theory/<topic>/`.
Use the [scientific style and notation registry](https://particula.science/contribute/theory-style/).
Follow the [writing guide](https://particula.science/contribute/Feature_Workflow/Details/Add_Theory/)
and compare your page with [§3.1](https://particula.science/theory/properties/size-distributions/).

Keep the permanent key in the Markdown heading and in every `theory-*`
anchor. For example, the Köhler article uses key `6.1`. The website and
books display `II.1.1` from the January column of `website/handbook/sections.csv`.
The same prefix applies to subsections, equations and figures. Link to
the permanent target, for example `[Section 6.1](../clouds/kohler-activation.md)`
from a sibling subject directory. Keep external locators inside source
entries or citation titles. Use descriptive labels in diagrams and code
comments so they survive a change in reading order.

Keep `theorySection: true` in the YAML header. Preparation preserves this flag
for Starlight. In `website/src/components/`, `TheorySection.astro` handles
derivation links, printing and citation previews. `TheoryShowcase.astro`
adds download and navigation controls only to the contributor example.
In `website/src/styles/`, `theory.css` controls the opening figure and math.
The site stylesheet `custom.css` dims article images once on dark screens.
Use Markdown images and keep captions separate. If a chart compares events
within an hour, include the full times in its text alternative, for example
`![The station reading at 12:10 precedes the upwind change at 12:20](chart.svg)`.

The build validates each numbered article and the template. Each display
letter needs a `theorySymbols` entry naming its meaning and defining paragraph.
The simple symbol check treats d, e and Δ as operators or constants. Review
these, compound notation and inline symbols manually. Keep local meanings
explicit. Reviewers check the science and all private material before staging.

When changing a credited reference or caption, update the article route,
reference anchor, license label and source URL in
`website/handbook/sources.csv`. Keep the label with the
specific copy it covers. Update caption matches and change descriptions in
`website/handbook/credits.py` as needed. After building the site, run
`python -m pip install -r website/handbook/requirements.txt` from the
repository root, then run `python website/handbook/check_credits.py` to
check the rendered articles without printing the books.

After building, set `CHROMIUM_EXECUTABLE` to the path of Chrome or Chromium
and run `npm --prefix website run test:theory`. This uses the installed
Playwright Core and the routes in `website/.cache/verification.json`.
The local command checks every numbered section at both widths. It also checks
print contrast in both themes on a guide, two worked tutorials, an API page
and a Theory section. When changing print colors, inspect A4 PDFs with
background graphics on and off to check the page margins. Documentation
CI always builds and verifies the full site. A push to upstream `main`
can reuse the Chrome result from a verified merge group at the same head
and base commits.

Changes to the Handbook or Theory run Chrome on **every numbered section**.
This includes chapters, their figures and references, the notation registry,
edition metadata, download links, Handbook tests and release tooling. Shared
styles, templates, navigation and topic catalogs also require every page.
One such change in a larger diff triggers the full run. Unknown paths,
version bumps, uncertain comparisons, nightly runs, published releases
and manual runs also use the full browser suite.

For independent changes, routine pull requests, merge groups and pushes
without reuse check six fixed pages, every affected article and two more
pages drawn from the rest. Chrome also checks the Handbook download links
on the Theory landing page at both widths. A changed study page, registered
script or published result selects the articles that link to it. Links in
the shared menu do not count. A study figure embedded in a chapter is book
content, so changing that figure triggers the full run.

The shorter run covers library and test changes, selected CI and helper
tooling, and standalone study scripts, Markdown, CSV and JSON under
`studies/<study>/`. Python citation records (`methods.json` and
`works.csl.json` in the package catalog), JSON records under
`scripts/citation_coverage/records/` and Markdown reports directly in
`scripts/citation_coverage/` can also use it. Direct book inputs take
precedence over these rules.

The Git tree determines the two rotating pages, so retrying
the same content repeats the selection. Chrome logs both picks.
To reproduce the shorter selection locally, set `THEORY_BASE_SHA` to the full
base commit SHA. The comparison ends at the checked-out commit and excludes
uncommitted edits. Keep the representative routes in
`website/scripts/theory-routes.mjs` current when moving an article.

## Register a study

Choose one primary home below `docs/studies/`: `examples/`, `tutorials/`,
`literature/`, `explorations/`, `validation/`, or `benchmarks/`. The main resource in
`website/topics.json` owns its stable study ID, topics, script keys and
companion sources. A report can own several runs or have no code. For an
exploratory study, register its square graphical abstract with
`tocFigure` and its generator with `tocSource` to include it in the collection
carousel. Register each runnable Python source once in `website/examples.json`, preserving its
execution key when moving or renaming a source. Use precise relationships
for supporting guides, equations, API symbols and evidence. Verify the reverse
link at the target. Theory pages retain derivations and link at the equation;
the result page links back to that equation.

Keep a report, its script and a frozen specification together as one sidebar
choice. A collection with seven choices merits review for subject or task
groups. Make each group landing meaningful in the installed Markdown bundle.
In the literature gallery, use a level-two heading for a subject and optional
level-three headings for subgroups. Place each card grid under its heading.
The sidebar and installed Markdown follow this hierarchy.
Run `python scripts/docs_studies.py sync` to regenerate the marked lists in the
installed Markdown. Verify them with `python scripts/docs_studies.py check`.
Study reports list each companion calculation with its code and downloads in
the generated **Study resources** section after the report. Keep reproduction
instructions in the report’s closing sections. Check the generated catalog
and the source and ZIP downloads on the built site.

### Compact data for literature studies

Use Polars for new study tables and pass NumPy arrays to numerical routines.
Make ordering, units and time windows explicit. Test scripts and downloadable
replots in an environment with `particula[data]` and no pandas. Record any
other scientific requirements beside the reproduction commands.

Keep source URLs, extraction steps and checksums with the study. When several
small tables are needed for replay, the REACh and Π Chamber studies use a ZIP
under `website/public/study-data/<study>/`. Their scripts read named members
directly with `ZipFile.open()`. A separate figure ZIP holds the plotted values
and selected settings so readers can redraw the figures without running a fit.
Write intermediate sweeps to `.artifacts/` and link to the published image
wherever the same figure appears. If a registered example reads an archive,
include it in the example inputs and the source distribution.

## Refresh results deliberately

From the repository root, in the development Python environment:

```bash
python scripts/docs_examples.py refresh distributions
python scripts/docs_examples.py refresh condensation
python scripts/docs_examples.py refresh gpu-coagulation
```

The CUDA example requires CUDA and never falls back to CPU. A refresh runs in
a fresh kernel with temporary working storage and captures figures, text and
explicitly declared compact numerical plot data. Outputs live directly in
`website/results/EXAMPLE_KEY/`: `manifest.json`, `source.py`, figures, and
optional `data.json`. There are no timestamped run folders or pointer files.
Figure filenames use their order within the code section, independent of log
message counts. Git preserves earlier versions. Failed execution or rendering
keeps the previous successful bundle. Review and commit the bundle together
with source changes.

For a plotting-only change, reuse numerical data instead of rerunning physics:

```bash
python scripts/docs_examples.py replot gpu-environment-sweep
python scripts/docs_examples.py migrate-results  # one-time legacy layout migration
```

Replottable examples separate `simulate()` from `plot_results(report)`.
The registry declares `data_expression`, `replot_invoke`, `render_functions`
and `plot_inputs`. Only pure rendering functions/helpers belong in these
exclusions: they must not change scientific parameters, processes or diagnostics.
Replot checks saved-file hashes, the simulation fingerprint and the scientific
Python sources. Changes under `particula/plotting/` affect figure rendering.
The full package hash still identifies the original execution. Changes to
simulation code or inputs require a full refresh. Replot executes the
renderer on CPU, without requiring CUDA or advancing a simulation. It preserves
the original execution timestamp, device, revision and versions, and records
rendering time/revision separately. `executed_source.py` preserves the original
source when the renderer changes. Missing numerical data requires one data-saving
refresh; images and printed endpoint tables cannot recover missing histories.

The execution banner displays the original script's elapsed wall time from
`elapsed_seconds`, never `render_elapsed_seconds`. This measures the complete
original execution, including setup and any plotting within that script; it is
not an isolated physics-kernel benchmark. Replotting preserves this duration.

Save compact plotted summaries: observation times, counts, histogram bins,
quantiles and the settings needed to interpret them. Do not save full particle
states, checkpoints, trajectories or unused diagnostics. The serialized numeric
JSON has a **10 MiB hard limit per example**, enforced while writing. This limits
saved plot data, not simulation RAM or figure size. Oversized data fails clearly
and preserves the previous successful bundle; it is never silently truncated.

A historical study can pin its original revision, the full Python package
hash and the SHA-256 of its published `data.json` in the registry under
`historical_run`. To redraw it, point the same verification checks at a checkout of the executed revision:

```bash
python scripts/docs_examples.py replot gpu-prepared-cyclic-chamber --science-checkout ../particula-original
```

The current checkout supplies the renderer. The historical checkout supplies
the scientific source and inputs for verification. The page identifies the
historical simulation and links its executed source, arrays and original
device. A full refresh with `--science-checkout` runs the current study script
and its declared inputs against the pinned library. The four prepared GPU spectrum examples with historical pins
load their current CPU reporting functions alongside that engine. A full replay records the spectrum module digest in
`input_sha256` and the archived dynamics revision in `revision`. Replots check
that study and the digest of its freshly recorded data. The registry's data
digest identifies the original archive, whose timing fields may differ. To
publish a result from the current model, run a full refresh without the flag.

For the stochastic and lifecycle tutorials, the example files were first
committed after the scientific checkout. In a dedicated checkout of the pinned
`revision`, restore the published study files from its pinned `study_revision`
before verifying the saved observations. Both pins appear in the registry.

```bash
git restore --source=535d02b7b06ba782aa2bd5d1c60890e06adbb654 -- website/examples.json docs/examples/gpu/prepared/gpu_prepared_stochastic.py docs/examples/gpu/prepared/gpu_prepared_lifecycle.py scripts/docs_gpu_figures.py scripts/gpu_studies
```

Those two original runs saved images alone. The new native CUDA executions
save the returned trajectory report and its initial radius histogram. The
lifecycle panel uses the mean initial histogram across boxes. The saved
executed source and input hashes identify the scientific calculation.


The biomass aerosol tutorial generates four plots during a full CUDA run.
Use the current checkout to run its condensation control and three collision
models from the same 10,000-particle starting population.

```bash
python scripts/docs_examples.py refresh examples-simulations-biomass-burning-cloud-interactions
```

The tutorial records split intervals, maximum collision passes and total
mergers for each collision model. Its saved output includes the conservation
checks, device and library revision.

## Validate changes

```bash
python scripts/docs_examples.py check --changed --base upstream/main
```

Changed CPU examples execute for validation without replacing publication
results. After a plotting-only replot, validation reuses saved data and does
not repeat the simulation. Declared CUDA or long-running examples report an
explicit execution skip. Syntax, saved-file integrity, and freshness are checked
for every example.
For pull requests, `--base` identifies the revision used to compare each
registry entry, its executable source and its declared inputs. Adding one entry
selects that example. A manual documentation workflow or a change to the shared
example runner pushed to `main` validates the full CPU collection.

The example registry declares its source, execution policy, device, timeout,
optional invocation, and input/helper files. Executable changes and declared
input bytes invalidate rendered results; plotting-only changes can be replotted
from compatible saved data. Ordinary prose changes do not invalidate results. Changes
inside Particula still need the existing scientific tests and a deliberate
result refresh when appropriate. The recorded library revision remains visible.

## Build without running simulations

From the repository root, follow the [local setup](https://github.com/uncscode/particula/blob/main/website/README.md#run-locally)
to install the Python and Node dependencies, then build and serve the site.

```bash
npm --prefix website run build
npm --prefix website run preview -- --port 4321
```

Open the printed address and keep the terminal open
during review. Press Ctrl+C to stop the preview.

Pages are generated from current prose/code and saved result bundles. Code is
expandable; figures remain visible. Older results are labeled and grouped
separately from the updated code. Missing results show an awaiting-results note.
Generated Markdown, API dumps, and the built website are disposable outputs.

Starlight is the sole documentation build. Retired MkDocs assets and original
notebooks remain in Git history at `4f669de11`, recorded as `archive_revision`
in `website/migration-inventory.json`. They are no longer stored in the checkout.
Internal execution uses temporary notebook objects to capture
rich outputs, without introducing a second maintained source file.

Keep the scientific library unchanged during a refresh. Publication records its
source hash before execution and rejects a different hash afterward, preserving
the previous bundle. The reported Particula version comes from that checkout;
when installed distribution metadata differs, it is retained separately as
`particula-distribution` rather than used to label the executed source.

For styled scientific figures, follow the
[figure style guide](https://particula.science/guide/getting-started/figure-styles/) and
[gallery](https://particula.science/studies/tutorials/figure_styles/). Use one PNG per
figure for both website themes. Set `"full_canvas": true` in the example
registry for Particula preset figures. This preserves their physical canvas
and fingerprints the shared style and layout code. Call `plotting.fit(fig)`
after all labels and colorbars are in place.

Figures are exported at 300 DPI. Captured diagnostics retain repository-relative
filenames and line numbers; local account and checkout paths are redacted before
saving publication bundles. Terminal progress bars render in closed disclosures.

## CUDA studies and downloadable helpers

Published GPU examples use `policy: "cuda"` and require a real CUDA device.
Their deliberate refresh can run longer than the routine ten-minute benchmark
guide; the registry declares each timeout. CI checks source and saved-result
integrity without executing these studies. A timeout or missing GPU must never
produce a replacement CPU result.

Declare every imported local helper and data file in `inputs`. These bytes
participate in freshness checks and are included in the downloadable ZIP with
`example.py`, preserving their relative import paths (or `input_destinations`).
The plain Python download remains available; use the ZIP when helpers or data
are needed. Test extracted bundles independently before publication. For a
separately installed optional model, declare its source and parameter files
in `science_inputs`. These paths participate in the scientific fingerprint
and saved hash inventory while the model ships in its own distribution.

For a pinned GPU study that uses the later spectrum and plotting helpers,
set `download_launcher` to `scripts/historical_study.py` and list the
spectrum module in `science_inputs`. In the ZIP, `example.py` loads those
helpers beside the installed historical engine and runs the original
`study.py`. The ZIP README records the required engine revision.

## Maintain the LLM documentation index

`website/public/llms.txt` is a small curated index published at
`https://particula.science/llms.txt`. Keep roughly 10–15 direct links
to maintained guides, executable Python examples and Particula Helper resources.
Prefer `https://raw.githubusercontent.com/uncscode/particula/main/` file URLs.
Keep both generated API links. Readers can [browse individual modules](https://particula.science/API/particula/)
or download the [full-text Markdown reference](https://particula.science/API/particula/llms.txt)
in one large file. Do not link archives or generated local files. Raw documents
retain repository-relative links.

The index explicitly describes development `main`. If the site later publishes
versioned release documentation, update the index and its verifier together to
use matching tags or commits. Keep version guidance visible to readers.
The normal build checks the published index and its targets offline against the
checkout and built site. After deployment, verify the public index and links
separately; a local build does not prove that GitHub Pages has updated.

## Topic explorer and narrative review

Use the [documentation guide](https://particula.science/contribute/documentation/) for topic
placement and the shared scientific narrative framework. The topic registry is
`website/topics.json`; local SVGs live in `website/public/topic-icons/`.
For an illustrated study, set its resource entry’s `tocFigure` to the file path
relative to `docs/images/`. Put that image, with descriptive alt text, in its
own paragraph and follow it immediately with the study’s opening paragraph.
For a Python study, use the same order in its opening Markdown cell. The page
template places the TOC in the right 40% of the reading column. The paragraph
starts on the left and continues across the full width beneath the figure. Narrow
reading columns stack the paragraph above the centered figure.
The Studies and matching topic carousels reuse that
resource’s title and destination. The home carousel selects study IDs in
`docs/index.md`.

Preparation validates coverage and generates topic MDX adapters. Do not edit
`website/src/content/docs/` directly. The offline entry remains maintained in
`docs/guide/topics/index.md`.

Review the opening question, code, figures, and conclusion together. Prose-only
pilot revisions retain the original scientific outputs when executable cell
fingerprints match. Topic icons are conceptual illustrations, never observations.

## Website identity and search descriptions

The [brand guide](https://github.com/uncscode/particula/blob/main/brand/brand-guide.md)
contains reusable logos, color tokens, and guidance for page titles, search
descriptions, and shared-link artwork.
