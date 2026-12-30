# Particula validation

Commands run from the selected checkout using its interpreter and configuration.
Use `.venv/bin/python -m pytest` or `.venv/bin/ruff` when those are the selected
tools. Consult current `pyproject.toml` and `.github/workflows/` for drift.

## Choose the suite

| Changed behavior | Checks |
| --- | --- |
| Numerical function or CPU process | Adjacent `tests/*_test.py`; independent physical oracle and edge cases |
| Direct Warp kernel/transfer | Kernel/property/conversion tests, Warp CPU baseline and optional CUDA |
| Resident lifecycle | Affected execution tests, identities, failure state, checkpoint/RNG continuity |
| Published example or README snippet | Matching `examples_tests/` modules; full workload for scientific changes, saved-data replot for plotting-only changes |
| Release/docs/plugin tooling | Affected `scripts/tests/` plus the relevant build/check command |
| Concrete wall loss | Both `particula/dynamics/tests/wall_loss_strategies_test.py` and the adjacent wall-loss suite |

Tests use the `*_test.py` suffix in colocated `tests/` folders. The default
`testpaths = particula` omits `examples_tests/` and `scripts/tests/`.
`particula/dynamics/wall_loss/tests/` is excluded from recursive collection;
invoke it explicitly when changing that implementation. Do not rely on an old
fixed test count to establish coverage.

Local equivalents of the source CI selections:

```bash
pytest -Werror -m "not slow and not performance" --ignore=particula/remote/tests
pytest particula/dynamics/wall_loss/tests/*_test.py -Werror -m "not slow and not performance"
pytest examples_tests -Werror -m "not slow and not performance"
pytest scripts/tests -Werror --ignore=scripts/tests/remote_skill_test.py -k "not (slow and (catalog_uptake_test or test_all_peroxy_boxes))"
pytest particula/remote/tests scripts/tests/remote_skill_test.py -Werror -m "not slow and not performance and not remote_integration"
ruff check particula/ examples_tests/ scripts/ --no-fix
ruff format particula/ examples_tests/ scripts/ --check
mypy particula/ --ignore-missing-imports
```

CI runs four source jobs on each supported Python version. Three run the
package, execution, and example and script tests serially. The fourth installs
the base package and checks the offline Compute interface using two
pytest-xdist workers. The required `testing` checks aggregate the results and
combine Python 3.14 coverage without rerunning pytest.

Routine scripts check both complete inventories and simulate 11 representative
oxygen uptake reactions. The peroxy smoke test simulates six reactions covering
R4, R6a and R6d in both catalogs at both volumes with prescribed and freely
evolving O₂. The separate peroxy branch checks still run on every PR.
Extended oxygen product and SIMBA checks remain in routine CI. Release
validation runs all 1,452 uptake reactions and 2,278 peroxy boxes. Reproduce
the full sweeps locally with these commands.

```bash
python -m pytest scripts/tests/catalog_uptake_test.py -Werror -m slow
python -m pytest scripts/tests/catalog_peroxy_test.py::test_all_peroxy_boxes -Werror -m slow
```

Compute checks planning, approval, queueing, cancellation, provider errors,
and transfer integrity with local fixtures. One real CPU recipe goes through
the worker from submission to verified fetch. The sweep check queues only
the pilot and rejects premature extension. Script fixtures check recovery
after interrupted worker publication, lost Colab access, and a missing
parent result. Synthetic GPU identities provide no CUDA evidence.

Repeated studies and the full recovery and timing matrices run outside
automated PR and publication checks. Run them locally on Linux when changing
Compute, archive handling or recipe execution.

```bash
# End-to-end studies, provider recovery and repeated calculations
pytest particula/remote/tests scripts/tests/remote_skill_test.py -Werror -m remote_integration
# Real process deadlines, cancellation, orphan resolution, contention and the 100-case sweep
pytest particula/remote/tests -Werror -m slow
# All groups in one pass
pytest particula/remote/tests scripts/tests/remote_skill_test.py -Werror
```

The 100-case sweep belongs to both groups. Manual installed package validation
still includes non-slow Compute integrations in the package test tree.
The guide replays under `scripts/tests` require a source checkout.

For development, fix/format only intended files, inspect the diff, and rerun
checks. `pyproject.toml` enables Ruff fixes by default, so use `--no-fix` during
a read-only review. The former wrapper-specific prohibition on `-Werror` does
not apply to direct pytest. Prefer the CI warning policy; fix unexpected
warnings, use `pytest.warns` for intentional warnings, and keep necessary
third-party filters narrow. Never broadly suppress warnings to pass.

Focused checks normally use `--no-cov`. Full-package coverage is:

```bash
pytest --cov=particula --cov-report=term-missing --cov-fail-under=80
```

A filtered test run cannot establish full-package coverage. For a required
changed-module gate, derive targets from the executable diff and keep per-target
rows plus the aggregate gate. Pass repeated `--cov=package.module` options;
a comma-joined list is not a list of separate pytest-cov targets. Keep the
normal 80% gate unless the owning contract requires a stronger threshold.
Prose and historical plans are not executable coverage targets.

## Scientific assertions

Use independent analytical/NumPy expectations rather than the production helper
under test. Compare each meaningful output separately; a large gas reservoir
must not hide particle-mass drift. Include relevant shapes, scalars/arrays,
zero/empty/inactive cases, invalid values, no-ops, aliasing and rejection before
mutation. Assert identities and untouched fields where the API promises them.
Do not add production instrumentation solely to expose test internals.

Keep three criteria separate:

1. Deterministic parity: explicit `assert_allclose` relative/absolute tolerances,
   with `np.float64` fixtures for precision baselines.
2. Conservation: independently check concentration/volume-normalized inventories
   using the existing tight process-specific tolerance.
3. Stochastic behavior: aggregate distributions or sigma bounds over repeated
   samples; do not demand exact cross-device per-seed trajectories or relax
   conservation because sampling is stochastic.

Warp CPU is required when Warp is installed. CUDA is optional locally and skips
cleanly if unavailable; record it as unavailable evidence. Use fixture/test-local
Warp guards when a module also contains CPU-only tests. Markers describe intent
but do not select a device. `--benchmark` is the only collection-affecting
custom option; benchmark-marked tests are opt-in. `slow` and `performance`
identify other expensive workloads. Do not include timings in ordinary checks.

GPU closeouts use the command matrix in the owning validation record. Native
capture/profiling needs qualified CUDA and cannot fall back to Warp CPU. Record
revision, devices, literal commands, passes/skips/failures and missing evidence.
Benchmark ratios and a successful import do not establish physical parity.

## Documentation and plugin checks

```bash
python scripts/check_docs_structure.py
python scripts/docs_examples.py check
npm --prefix website test
npm --prefix website run build
python scripts/build_particula_plugins.py --check
pytest scripts/tests/plugin_distribution_test.py -q -Werror
```

Run the relevant subset; documentation builds render saved outputs without
executing simulations. Follow `website/AUTHORING.md` for full-workload refresh
and visual inspection when scientific code changes. Plotting-only changes use
`docs_examples.py replot` from verified saved numerical data, with the original
execution provenance preserved.

## Release checks

For method attribution, run `python -m scripts.citation_inventory --check`
and the affected runtime, catalog and export tests. Replay an observed
report in a fresh process and inspect unresolved sources and export warnings.

For a Helper version increase, follow `plugins/particula-helper/README.md`
in the selected checkout. Update all host manifests and OpenCode metadata,
sync the payload, verify the generated release notes and checksums, and
exercise extracted archives. After publication verify the dedicated
`particula-helper-vVERSION` release separately from the library assets.

For documentation packaging changes, run `pytest scripts/tests/doc_bundle_test.py
-q -Werror`. Build artifacts with `python -m build`, then run
`scripts/check_doc_bundle.py --wheel PATH --sdist PATH --report PATH` using the
selected interpreter. The check compares all bundled source hashes and versions,
rebuilds without Git/network, and installs both wheels in isolated environments.
Record the report's version and byte sizes; it gates PyPI publication.

```bash
python scripts/run_release_tests.py --suite smoke
python scripts/run_release_tests.py
python scripts/run_release_tests.py --suite examples
python scripts/conda_feedstock.py
python scripts/conda_feedstock.py --full
```

The wheel and Conda runners isolate imports and run `pip check`. Smoke uses
the base CPU environment without Warp. Require installed data, all console
scripts, four water conservation cases and exact disk restart parity with
zero skips. Wheel evidence alone cannot verify a Conda package.

Conda requires conda-build. Relevant PRs run dependency, recipe and runner
regressions. Version, packaging, recipe and smoke changes also build and test
the installed package. Manual dispatch (`--full` locally for the build) runs
the installed package and CPU examples separately with Warp as a test
dependency. Preserve source CI and separate CUDA qualification. Inspect stage
timings, slow tests and counts in the job summary and build log.

Follow `conda/README.md` for the first compatible archive and external
handoff. Source PR drift is advisory. External release readiness requires
strict parity and a successful external feedstock build.
