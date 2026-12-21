# Maintaining the documentation

Choose the reader's task before choosing a filename. Public documentation has
five content sections, with a separate persistent Explore topics menu folder;
extend an existing topic before adding another page.

| Section | Audience and purpose | Owner |
| --- | --- | --- |
| Guide | Users installing, constructing state, choosing a process, or migrating | `docs/guide/` |
| Studies | Readers running calculations, learning workflows, or evaluating literature, validation and benchmark evidence | `docs/studies/` |
| Theory | Readers looking for equations, assumptions, units, and literature | `docs/theory/` |
| API | Call signatures and implementation reference | Generated from package docstrings |
| Contribute | Developers setting up the project, proposing changes and maintaining the package | `docs/contribute/` |

For a numbered Theory page, start with the [live showcase and Markdown
template](templates/theory-section.md). The [Theory writing guide](Feature_Workflow/Details/Add_Theory.md)
explains how to adapt the example and check the result. Use the
[scientific style guide](theory-style.md) for notation, figures and evidence.

## Topic organization and scientific narratives

The [topic explorer](../guide/topics/index.md) connects the existing sections
around scientific questions. Its top-level menu folder contains the explorer
and four main topic categories, independently of Guide. Existing topic URLs
remain stable. Its canonical `website/topics.json` classifies
all authored pages and registered examples; operational pages have explicit
supporting-page reasons. A mapped page is not automatically an editorially
reviewed page.

Use the shared [topic graph rules](../../plugins/particula-helper/references/documentation-topics.md)
for branch sizes, relationships, naming, alternate terms, illustrations, and
page ownership. Use the [scientific narrative framework](../../plugins/particula-helper/references/scientific-narratives.md)
for purpose, explained calculations, interpretation, closure, and research
extensions. These references also guide the packaged authoring and review skills.

Add a page's disposition when adding the page. Validate with
`python scripts/docs_topics.py`; the normal website build also checks the graph.
Topic pages are generated from the registry. Keep the offline topic entry useful
without duplicating the interactive map or editing generated pages.

## Before adding a page

1. Identify its owning topic and distinct learning objective. Search that topic
   for an existing explanation; extend it when the purpose is the same.
2. Keep the canonical contract in one place. Link to it from examples, migration
   comparisons, and validation records. Keep short local warnings where misuse
   could change a scientific interpretation.
3. Use topic folders and descriptive lowercase filenames. Python sources
   use snake_case stems so the source remains importable.
4. Register a study on its main resource in `website/topics.json`; the site
   generates its category and topic listings. For other sections, update
   `website/navigation.json`. Link the page from its offline landing. Keep Explore topics as a separate top-level folder
   for the explorer and main topic categories.
5. Add purpose, prerequisites, units, device requirements, and version context.
   Keep CPU tutorials separate from optional Warp and native-CUDA-only examples.

Keep implementation plans and task closeouts in the local, Git-ignored
`plans/` directory. A study owns its scientific evidence, reference, revision, device and limits.
Keep validation records with the study they qualify. Place benchmark protocols beside their performance results. File cross-cutting workflow and release qualifications under [Validation studies](../studies/validation/index.md).

## Move, merge, or retire

Update links, percent-cell Markdown, source imports/loaders, tests, CI selectors,
release allowlists, and assistant instructions together. Verify declared dependencies and their destinations in the downloaded ZIP. Follow [Add Examples](Feature_Workflow/Details/Add_Example.md)
for full-workload execution and retained outputs.

Record meaningful old routes and split-section anchors in
`docs/.assets/relocations.json`. Redirects are generated after the search index,
so old routes do not become duplicate navigation/search entries. Test targets in
the full rendered site. Retired-only routes do not need home-page redirects.

Before retiring a source, extract unique current guidance and evidence. Record
its reason, replacement, and the last Git revision containing it;
use Git history rather than keeping duplicate archives in the checkout.
The v0.3.0 originals remain in Git history at `4f669de11`.
Retired entries in `docs/.assets/relocations.json` record that historical
revision. Do not publish archived sources or include them in example discovery.
An old scientific result can remain useful; do not confuse age with obsolescence
or plan completion with measured qualification.

## Publish a figure from a Python example

The website build reads saved results. If a plot still shows the old
labels after a rebuild, find the script in `website/examples.json` and use
its registry key in place of `EXAMPLE_KEY` below. Work from the checkout
root in the [documentation environment](../../website/README.md#run-locally)
with a current `upstream/main`. For entries with `historical_run`, follow the
[pinned checkout instructions](../../website/AUTHORING.md#refresh-results-deliberately)
before attempting a replot or refresh.

| What changed? | How to update the page |
| --- | --- |
| Only the explanatory Markdown cells | Keep the saved outputs. Run `python scripts/docs_examples.py check --changed --base upstream/main` to verify that the executable cells still match. |
| Only the renderer, with a registered `replot_invoke` and compatible saved data | Run `python scripts/docs_examples.py replot EXAMPLE_KEY`. Check that the original simulation device and date remain in the manifest. |
| The science changed, or the new plot cannot be drawn from saved data with a registered renderer | Run `python scripts/docs_examples.py refresh EXAMPLE_KEY` on the required device. Inspect the new results before committing them with the source. |

For a [paper-sized panel](../guide/getting-started/figure-styles.md#check-the-exported-size),
call `plotting.fit(fig)` after adding the last label or colorbar and set
`"full_canvas": true` in the registry entry. The
[figure gallery](../studies/tutorials/figure_styles.py) uses the key
`figure-styles`. Compare the PNGs in `website/results/figure-styles/` with the
built article. Check that the outside legend is visible and that each plot
follows the code that produced it. See [Add Examples](Feature_Workflow/Details/Add_Example.md)
for the source and result files to include in a change.

## Check the change

From the repository root, follow the [website setup instructions](../../website/README.md#run-locally)
to install the documentation dependencies. In the development Python environment, run
these checks against the sources and the built pages.

```bash
python scripts/check_docs_structure.py
npm --prefix website run build
python scripts/check_docs_structure.py --site-dir website/dist
```

To review the built pages in a browser, start the local preview.

```bash
npm --prefix website run preview -- --port 4321
```

Open the address Astro prints. To run a second preview,
choose another available port. Keep the terminal open during review and press
Ctrl+C there to stop that preview. Rebuild after editing the sources.

The structural check covers navigation targets, authored-page reachability,
local links, moved-path references, and registered Python sources. The rendered check also
validates redirect destinations/fragments, generated API entry, and retirement
from search. Review desktop/mobile navigation and saved example plots for
layout problems a structural check cannot identify.

Run `pytest examples_tests -q -Werror` when examples or public snippets change,
and `pytest scripts/tests -q -Werror` when infrastructure changes. Changing
release-example paths also requires `python scripts/run_release_tests.py --suite examples`.
Retain scientific assertions and tolerances. Keep missing CUDA measurements and
pending release approvals explicit.

## Installed documentation bundles

`docs/` remains the only maintained source. Ordinary PEP 517 wheel builds use
`_particula_build.py` to stage the selected documentation under `particula/docs/`
in a temporary source tree, then delegate packaging to Flit. Builds do not
create a second maintained copy in the checkout. Editable installs resolve the
locator to this source tree instead of copying docs.

The bundle includes `index.md`, guides, theory, contributor guidance, scientific studies
with runnable Python, and supporting data/images with their original relative paths and
bytes. Generated API pages, hidden directories, caches, build output, temporary
files, website output and `.trash/` are excluded. The generated manifest records
the package version and each source file's size and SHA-256 hash. Locate it with
`python -m particula_docs --json`; `particula-docs` prints only the directory.
Relative links within the selected trees are preserved. Repository tooling and
rendered-site links are not made into standalone offline pages.

From the repository root, activate the development environment with `build` and
the declared Flit build dependency installed. Build the wheel and source archive
in a fresh directory so the checker selects the pair from this run, even when
earlier builds are still on disk.

```bash
mkdir -p .artifacts
bundle_dir=$(mktemp -d .artifacts/docs-bundle.XXXXXX)
python -m build --no-isolation --outdir "$bundle_dir"
python scripts/check_doc_bundle.py \
  --wheel "$bundle_dir"/*.whl \
  --sdist "$bundle_dir"/*.tar.gz \
  --report "$bundle_dir/report.json"
pytest scripts/tests/doc_bundle_test.py -q -Werror
```

The checker verifies source
hashes and wheel RECORD entries, rebuilds from the source archive with no Git or
network access, and installs both wheels in separate clean environments. It
checks searchable guides, examples, assets, relative links and the import-free
locator. The report records version, documentation size, artifact sizes and
hashes. PyPI publication requires these checks on the exact upload artifacts.
The regression suite additionally exercises ordinary `pip wheel`, editable
installs, excluded-content sentinels and rejection of corrupted bundles.

The source archive contains the build adapter, locator and selected docs;
rebuilding offline needs only Python and the declared Flit build dependency
already installed. The verification tools additionally require `build` (and
`pytest`/PyYAML for the regression suite), included in the development extra.
The local conda recipe stages these same documentation sources and build files.
