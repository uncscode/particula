# Conda release validation

The `conda-feedstock` workflow checks the base CPU distribution on Linux with
Python 3.12. Warp remains optional at runtime. The scientific source tests,
wheel install profiles and separate GPU qualification keep their existing
coverage. The [validation guide](../plugins/particula-helper/references/repository-validation.md)
describes the dedicated Compute interface job and local integration tests.

| Change | Contract | Installed Conda check |
| --- | --- | --- |
| Package tests or fixtures, example tests, infrastructure tests, manual test block, documentation | Advisory external comparison and mandatory local checks | None unless a build input also changed |
| Literal version, build metadata, release recipe, workflow, runner, smoke cases, profile data or registered study inputs | Same | Build and run CPU smoke without Warp |
| Other initializer edits or unrelated files | None | None |
| Manual dispatch | Strict external comparison | Build and run both full installed suites with Warp available for testing |

The gate checks out four files and keeps the commit history for a merge-base
comparison. Git fetches older initializer contents on demand. The gate sees
both sides of a rename and evaluates the entire PR on each update.
Study archives under `website/public/study-data/` trigger builds even
before registration. Keep new inputs in the Flit sdist allowlist and the
study registry. The local contract checks the Python minimum, Flit pin,
runtime dependencies and launchers against `pyproject.toml`. It also checks
the pip install command and both recipes' inputs and ordered test commands.

The targets are 1–2 minutes for contract checks and under 10 minutes end to
end for a routine build. The 10-minute routine timeout allows for setup and
solver variation. Manual dispatch retains 75 minutes. In the previous
[PR #1939 build](https://github.com/uncscode/particula/actions/runs/49585005076/job/152688391811)
package pytest took 3,811.85 seconds of 3,913.8 reported by conda-build.
The [PR #1944 build](https://github.com/uncscode/particula/actions/runs/49698963139/job/153092328714)
spent 2,230.48 of 2,321.6 seconds there. Examples took 0.97 and 0.66 seconds,
respectively. These totals exclude runner and tool setup.

The [first focused PR build](https://github.com/uncscode/particula/actions/runs/49707675078/job/153123453297)
reported 55.9 seconds in conda-build, including 10.1 seconds in the build
script and 4.0 seconds in the test script. Setup took 20 seconds and the
whole job took 87 seconds. All five installed cases passed in 0.28 seconds.
The original change gate still spent 133 seconds fetching history. The
[sparse checkout](https://github.com/uncscode/particula/actions/runs/49710819429/job/153130654258)
cut the fetch to 1.5 seconds. On that revision the contract result arrived
after 58 seconds and the installed build finished after 3 minutes 2 seconds,
including runner waits from the start of change detection.

## Run the installed checks

Install conda-build in an isolated environment. From the repository root,
choose the routine build or the longer manual regression run.

```bash
python scripts/conda_feedstock.py
python scripts/conda_feedstock.py --full
```

Both commands stage the checkout without Git and build the actual noarch
package against conda-forge. Each suite starts a fresh isolated interpreter
outside the source tree, checks distribution provenance and version, and
runs `pip check`. The smoke suite verifies the measurement schema, four flow
profiles, bundled documentation and all four console launchers. It runs the
installed isothermal condensation and evaporation recipe at two box volumes.
The tests account for liquid and vapor water separately, compare direct
stepping and require exact agreement after a disk restart halfway through
the 20-step calculation. All five cases must run and pass.

Before a release, verify the Warp-free smoke and run the full installed
regressions on the same candidate.
Version PRs run only the focused Conda suite automatically. For manual CI,
select **Actions → conda-feedstock → Run workflow** and choose
a branch and `feedstock_ref` (external `main` or a candidate such as
`refs/pull/54/head`). The build replaces only the staged recipe's test block
with [full-test.yaml](full-test.yaml). An edit confined to that file runs
contract checks on a PR. Dispatch the workflow to execute its commands.
The manual suite runs the installed package tests
and the three allowlisted CPU example modules in separate workspaces.
The full package selection retains Warp CPU tests and the existing slow,
performance and benchmark policy. CUDA-only skips provide no GPU evidence.
Strict comparison runs independently against the routine release mirror.

For wheel-only validation, the corresponding commands create disposable
environments. They cannot establish a Conda solve or external build.

```bash
python scripts/run_release_tests.py --suite smoke
python scripts/run_release_tests.py
python scripts/run_release_tests.py --suite examples
```

For just the coupled Warp CPU restart checks, use
`python scripts/run_release_tests.py --suite coupled-cpu`.

See the Actions summary for setup, staging, build and test durations,
counts and slow cases. The `conda-feedstock-python312` artifact retains the
package and build log from `.artifacts/conda-feedstock/` when available.

## First compatible conda-forge release

Use [feedstock-cpu.patch](feedstock-cpu.patch) only on a bot branch for an
archive containing the smoke runner and restart test. The existing 0.5.0
archive predates them. Preserve the candidate URL, checksum and maintainers.
The patch declares the four noarch entry points, removes mandatory Warp,
aligns `typing_extensions` and adopts the focused CPU test contract.
If the feedstock has changed, compare the build, requirements and test
sections with [the mirror](recipe/meta.yaml) before applying the update.

From the candidate feedstock checkout with `PARTICULA_SRC` pointing at the
corresponding Particula source, verify the patch and strict comparison.

```bash
git apply --check "$PARTICULA_SRC/conda/feedstock-cpu.patch"
git apply "$PARTICULA_SRC/conda/feedstock-cpu.patch"
python "$PARTICULA_SRC/scripts/check_feedstock_contract.py" \
  --mirror "$PARTICULA_SRC/conda/recipe/meta.yaml" \
  --external-recipe recipe/meta.yaml
```

The release and external PR require separate approval. Verify strict parity
and the external build on the candidate before declaring the release ready.

## External feedstock drift gate

The independent `feedstock-contract` job fetches
`conda-forge/particula-feedstock` and compares its literal `build.script`,
`build.entry_points`, `requirements.host`, `requirements.run`,
`test.requires`, `test.source_files`, and ordered `test.commands` against our
locally tested recipe. Automatic PR runs compare against external `main` in **advisory drift
mode**; manual dispatch selects a candidate PR ref and enforces **strict
parity**. It reads recipe data only and executes no code,
Jinja, build scripts, or test commands from that checkout. It saves both recipe
files, their SHA-256 hashes, the external commit, and a JSON comparison report.
Build numbers are ignored. The install command retains simple variable
references such as `{{ PYTHON }}` for comparison. Entry points must be literal.
Missing data and unsupported
templates, selectors, or schemas in the checked mappings fail in both modes.
Advisory mode warns about differences between supported contracts. The JSON
report keeps
`passed=false` for drift; `mode` identifies the policy and `check_passed`
records whether that policy passed. A green advisory job is not parity evidence.
Input/requirement list ordering is ignored; command ordering is significant.
Python minimum-version expressions and dependency constraints are compared
literally. The external build verifies the dependency solve.

In [feedstock PR #60](https://github.com/conda-forge/particula-feedstock/pull/60),
`pip check` stopped the 0.3.5 build because the external runtime requirements
omitted PyYAML. A missing runtime requirement now appears in the comparison
report even when the test inputs and commands match.

**Source PR readiness** requires source tests and the jobs selected above.
The automatic **feedstock-contract** check may pass with reported drift because
the new archive and external recipe cannot land before the source release.
This avoids making the source PR depend on its own unreleased archive. Do not
use `continue-on-error` to mask comparison or checkout failures.

**External release readiness** additionally requires a passing **strict**
contract check and a successful external feedstock build. The two jobs remain
independent. Use manual dispatch against the candidate `feedstock_ref`, then
rerun against `main` after the external recipe merges. Configuring the
automatic jobs as required source-PR checks does not replace this strict
post-handoff release validation.

This catches the PR #54 regression: the external recipe copied only
`particula/` and ran broad pytest, while our mirror supplied the required
fixtures and used the isolated CPU release runner. The previous PR check
validated only that mirror and could not observe the mismatch. The frozen
failed-recipe fixture under `scripts/tests/fixtures/` now verifies that both
the missing inputs and the wrong command fail strict validation and remain
visible in advisory PR reports.

For a local data-only comparison (requires PyYAML):

```bash
python scripts/check_feedstock_contract.py \
  --external-recipe /path/to/particula-feedstock/recipe/meta.yaml
# Pre-release comparison only: warn on supported contract differences.
python scripts/check_feedstock_contract.py \
  --external-recipe /path/to/particula-feedstock/recipe/meta.yaml --allow-drift
pytest scripts/tests -q
```

The external conda-forge rerun remains required: this bounded contract check
does not execute the external build or prove full recipe/environment parity.

## Historical handoffs and measurements

The following sections describe older archives. For new releases follow
[the current handoff](#first-compatible-conda-forge-release).

## Conda-forge handoff for 0.3.3

Conda-forge is skipping 0.3.2. In [feedstock PR #58](https://github.com/conda-forge/particula-feedstock/pull/58),
the package built, but the external recipe copied only `particula/`. Three
Warp CPU parameterizations then failed while importing the study case from
`scripts/gpu_studies/cases.py`.

After the v0.3.3 tag is published, apply `conda/feedstock-v0.3.3.patch` from
this repository to the bot’s **0.3.3** feedstock branch. The patch preserves
the bot’s release archive URL and SHA-256. It aligns the Flit build requirement
and runs the installed package, CPU examples and coupled Warp CPU checks.
The coupled suite stages the study fixture and tests stochastic event rejection
and disk restart. CUDA graph capture is covered separately on a CUDA device.

From the feedstock checkout, with `PARTICULA_SRC` pointing to this repository:

```bash
git apply --check "$PARTICULA_SRC/conda/feedstock-v0.3.3.patch"
git apply "$PARTICULA_SRC/conda/feedstock-v0.3.3.patch"
git -C "$PARTICULA_SRC" show v0.3.3:conda/recipe/meta.yaml > /tmp/particula-0.3.3-meta.yaml
python "$PARTICULA_SRC/scripts/check_feedstock_contract.py" --mirror /tmp/particula-0.3.3-meta.yaml --external-recipe recipe/meta.yaml
```

Confirm the external Linux build passes against the published 0.3.3 archive
before merging the feedstock PR.

## 0.2.x release selection

The 0.2.x release runner used the following marker selection:

```text
not slow and not performance and not benchmark
and not warp and not cuda and not gpu_parity
```

The entire `particula/gpu` test subtree is temporarily excluded before
collection, including unmarked benchmark helpers. The
two GPU-only execution modules `diagnostics_test.py` and
`gpu_resources_test.py` are also excluded before their eager Warp imports.
Other execution tests and CPU integration tests remain eligible. GPU example
modules now live in `examples_tests/` and are not staged by either release suite.
Resident GPU benchmark helper suites are also Warp-marked, including their
hardware-free cases.
CPU condensation, coagulation, nucleation, gas, particle, execution, and
integration domains must each contribute selected tests.

These exclusions were specific to the older release. Earlier releases
required Warp at runtime. Today only the manual full regression recipe
requires Warp for tests. The pip package offers it through `gpu`.

The package release workspace contains test modules and fixtures under
`particula`, including integration tests, root and package `conftest.py` files,
and `pyproject.toml`. It contains **zero documentation inputs** and no
`examples_tests/` or `scripts/tests/` suite.

`CPU_EXAMPLE_TESTS` in `scripts/run_release_tests.py` is the authoritative
release example-test allowlist; `CPU_EXAMPLES` declares the matching scripts.
The examples workspace contains only these three pairs plus root
`conftest.py` and `pyproject.toml`:

| Test under `examples_tests/` | Script under `docs/studies/` |
| --- | --- |
| `dilution_example_test.py` | `examples/particle-processes/sources-and-dilution/cpu_dilution.py` |
| `nucleation_example_test.py` | `examples/particle-processes/sources-and-dilution/cpu_nucleation.py` |
| `condensation_latent_heat_example_test.py` | `examples/particle-processes/condensation/condensation_latent_heat.py` |

Each declared example test module must contribute selected tests.
`conda/full-test.yaml` now lists the inputs for both suites. The runner
stages them separately and omits the full documentation tree.

Documentation wording/link, notebook publication-state, and planning-reference
assertions were intentionally removed at the maintainer's request, superseding
the original issue's proposal to retain them in source CI. Documentation
rendering remains in the Astro/Starlight source-checkout workflow. Executable
CPU example checks retain numerical/runtime and public API-boundary coverage;
they require only the explicitly listed Python examples, not publication prose,
notebooks, or planning records.

## Historical feedstock handoff for 0.2.x

The 0.2.15 release mirror used the two-suite contract derived from the
earlier conda-forge/particula-feedstock handoff.
The staging helper includes the documentation build adapter, lightweight locator,
and maintained documentation sources used by ordinary wheels. Flit 3.12 or newer
is required. The installed package therefore includes version-matched local docs;
`python -m particula_docs --json` reports their path, version and size. This does
not broaden the CPU-only test allowlist below.

Its source is the explicitly staged current checkout instead of a tagged
archive. Keep local and external contracts synchronized for the chosen release;
the current mirror does not establish that the external recipe has changed.
The drift job fetches the external recipe for data-only comparison; the build
job executes the local reviewed mirror only.

### Immediate external fix for the unpatched v0.2.14 archive

The existing v0.2.14 archive uses the earlier layout and runner. Preserve its
release URL/checksum and maintainer metadata, and use the **seven-input,
one-command** contract from that tag rather than this checkout's new paths:

```yaml
test:
  requires:
    - python {{ python_min }}
    - pytest
    - pip
  source_files:
    - particula
    - pyproject.toml
    - conftest.py
    - scripts/run_release_tests.py
    - docs/examples/processes/dilution/cpu_dilution.py
    - docs/examples/processes/nucleation/cpu_nucleation.py
    - docs/examples/processes/condensation/condensation_latent_heat.py
  commands:
    - python scripts/run_release_tests.py --installed
```

Do not add `examples_tests/` paths or `--suite examples` to an unpatched
v0.2.14 recipe: that archive does not provide the new layout and suite option.
The immediate fix must be checked against the tagged contract, not treated as
a match for this checkout's two-suite mirror.

`conda/feedstock-pr54.patch` supplies this exact test-only change against PR
#54 revision `0a37f3ac68e52671fc9a352f3d2828918a010785`. In the feedstock
checkout on the PR branch, apply it with:

```bash
git apply --check /path/to/particula/conda/feedstock-pr54.patch
git apply /path/to/particula/conda/feedstock-pr54.patch
```

The patch preserves the release URL, checksum, dependencies, and maintainer
metadata. It is a prepared handoff; publishing it and rerunning the external
build remain required.

### Historical two-suite contract

The 0.2.15 handoff required a matching source archive with the runner and
relocated example tests. For the current manual equivalent, use the inputs
and commands together from `conda/full-test.yaml`.

```yaml
test:
  # Both suites require the source_files and requires from conda/full-test.yaml.
  commands:
    - python scripts/run_release_tests.py --installed
    - python scripts/run_release_tests.py --installed --suite examples
```

Each suite includes `pip check` and the import/version smoke test. Changing
this branch alone does not update an existing tag's archive or the external
feedstock. Retain maintainer metadata and use the correct source URL/checksum
for the chosen archive. Rebuild the external feedstock after applying the
handoff; neither an external recipe update nor a passing external build is
claimed here.

## Historical evidence for 0.2.x

Conda build output and packages are retained under `.artifacts/conda-feedstock/`
and uploaded as `conda-feedstock-python312` even on failure. The log includes
the package version, installed import location, pytest results, and JSON counts
for collected, deselected, passed, skipped, failed, and errored cases. Paths
excluded before collection do not contribute to deselected counts; skipped
counts include module-level collection skips as well as skipped test cases.
The standalone runner retains `.artifacts/release-tests.log` for the package
suite and `.artifacts/release-examples.log` for the examples suite.

### Two-suite cleanup — 2026-10-04

On baseline `58da90e07f970d5ad28a3dc92f7bae1b92b52dde` plus the uncommitted
cleanup, both isolated Python 3.12.12 wheel suites passed for version 0.2.14:

- `python scripts/run_release_tests.py`: **3,544 collected, 768 deselected,
  2,761 passed, 18 skipped**, no failures/errors. Three skips were during
  collection. The test workspace contained no documentation tree.
- `python scripts/run_release_tests.py --suite examples`: **20 passed**, no
  skips/deselections/failures/errors, with only the declared CPU inputs staged.
- Both reported installed `site-packages` provenance and passed `pip check`.
  Dependencies were NumPy 2.5.3, SciPy 1.18.1, and Warp 1.17.0; pytest was 9.1.1.
- Full source examples: **150 passed, 1 skipped**. Infrastructure tests:
  **103 passed**. Both ran with `-Werror`.
- The prepared PR #54 patch applied cleanly to the frozen recipe and matched
  the tagged contract while preserving release metadata.
- The real conda command remains unavailable locally (`conda` is not
  installed). External publication/build/rerun and workflow dispatch remain
  pending. These successful checks are wheel/source evidence only.

### Prepared 0.2.15 release

After opening [upstream PR #1617](https://github.com/uncscode/particula/pull/1617),
both isolated wheel commands were rerun with the package bumped to **0.2.15**.
The package suite again passed **2,761 tests**, with 18 skipped and 768
deselected; all **20 CPU example tests** passed. Installed version/provenance
and `pip check` passed in both disposable environments. The suite logs now
hold these 0.2.15 results. Conda CI and external feedstock evidence remain
separate pending gates; no release tag was created by this validation.

The older results below predate the suite split.

### Local verification — 2026-10-03

- Isolated Python 3.12.12 wheel: **3,614 collected, 811 deselected,
  2,788 passed, 18 skipped, zero failures/errors**. Three skips occurred during
  collection; the remaining 15 were selected cases. `pip check` passed and
  the import/version smoke reported installed `particula 0.2.13` from the
  disposable environment's `site-packages`.
- This wheel run used NumPy 2.5.3, SciPy 1.18.1, pytest 9.1.1, and Warp 1.17.0.
  These are pip-resolved versions, not conda dependency-solve evidence.
- The untargeted repository coverage runner passed **6,786 tests**, with
  **20 skips and 93% coverage**, before the final marker-only refinements and
  splitting mixed import checks. The final affected-module/runner regression
  run passed **265 tests with one skip**. Ruff checking passed.
- A real conda build was attempted but unavailable because `conda` is not
  installed locally. The new GitHub Actions build and external feedstock rerun
  remain required; no conda CI success is claimed by the wheel result.

### PR review follow-up — 0.2.14

The package version is now `0.2.14`, enabling the PR's conda build gate.
After restoring CPU example API-boundary checks and updating the published
test commands, the isolated wheel run passed **2,791 tests**, with **18 skipped,
811 deselected, and 3,617 collected**. Installed-version smoke and `pip check`
passed. Ruff checking and strict MkDocs validation also passed. This remains
wheel evidence; the triggered conda workflow supplies separate build evidence.
