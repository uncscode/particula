# Working on the Particula repository

Use this reference for library contributions, not for running a user's aerosol
study. Paths below resolve inside the user's selected Particula checkout.
Bundled plugin files are guidance, not an implicit checkout or output folder.

## Authority and environment

Read that checkout's `AGENTS.md`, `pyproject.toml`, and relevant CI configuration.
Current user instructions and checkout-specific instructions take precedence
over this portable guidance. Inspect the actual owning implementation when a
guide and code disagree; report the discrepancy rather than silently changing
physics to fit a stale description. Historical records are evidence for their
recorded revision, not current requirements.

Use the selected interpreter and prefer an existing project `.venv`.
For a profile-capable checkout, install contributor tooling with
`python -m pip install -e '.[dev]'`. For the full source test suites, use
`python -m pip install -e '.[dev,full,gpu,thermo]'` on a supported platform.
Use the separate website requirements for pinned example refreshes.
Check the selected checkout's extras before using these commands on an
older branch. Preserve existing research environments, the active branch
and unrelated changes.
Use CodeGraph first for code navigation when the checkout provides it; otherwise
use ordinary source search. No retired agent workflow tools are required.

The current source tree requires Python 3.12+. `particula/__init__.py` owns
`__version__`; Flit reads it dynamically. Plugin versions are independent.
A local version change or passing local tests does not publish a release.
Merging a library version increase to upstream `main` runs release validation,
creates the matching `vVERSION` tag and GitHub release, and invokes the existing
PyPI publisher. Plugin version increases use their separate release workflow.
Check the current workflows and contributor release guidance before preparing
a version change; a passing build alone is not proof of publication.

For library development, read the selected checkout's maintained `docs/` tree.
For questions about an installed release, locate its matching bundle with that
interpreter's `python -m particula_docs --json`, then search the returned path;
see [source discovery](sources.md) for commands and older-release fallback.
An editable installation resolves directly to repository docs. Never edit the
generated installed bundle or use it in place of the checkout's build inputs.

## Package boundaries

- `particles/`: native particle data, distributions, slots, properties.
- `gas/`: gas/environment data, vapor pressure and thermodynamic strategies.
- `dynamics/`: physical process strategies, builders and runnables.
- `activity/`, `equilibria/`: activity and phase partitioning.
- `execution/`: execution metadata and concrete resident lifecycle.
- `gpu/`: Warp mirrors, explicit transfers and direct kernels.
- `util/`: constants, units and input validation.

Reuse the established strategy/builder/factory/runnable pattern when the
owning process uses it; do not introduce a layer just to match a pattern.
Separate physical formulas, state ownership and orchestration. Inspect
`__init__.py` exports before adding public imports. Concrete-only records and
helpers are intentional boundaries, including most resident lifecycle APIs.

When a native NumPy CPU or GPU process offers multiple algorithm
implementations, use the consistent keyword `algorithm_mode` across public
runnables, standalone CPU helpers, and concrete GPU configurations:

- `"optimized"` (default): algebraically equivalent fast implementation of the
  same physical model and sampling law (within fp64 rounding tolerance), with
  explicit fallback to the reference formulation outside any qualified normal
  range.
- `"reference"`: textbook, literal implementation retained for scientific
  readability, auditing, exact pre-optimization replay and A/B verification.
- Future approximate or regime-restricted implementations (e.g. concentration-,
  size-, or charge-regime closures, or reduced-precision kernels) must use
  explicitly named opt-in values with preflight domain-of-validity checks
  rather than silently changing `"optimized"`. Record non-default
  `algorithm_mode` values in prepared plans and checkpoints so checkpoints
  cannot silently resume under a different numerical path.

Before changing physical state or execution, read
[scientific boundaries](scientific-boundaries.md). The checkout's maintained
`docs/guide/data-model/`, `docs/guide/processes/`, and `docs/guide/gpu/` contain
the detailed contracts; `docs/contribute/architecture/` explains design choices.

## Scientific Python style

Use four spaces, double quotes, 80-character lines and absolute package imports.
Order imports standard library, third party, then local; let Ruff format them.
Use `snake_case`, `PascalCase`, and `UPPER_CASE` for functions/variables, classes,
and constants. Prefer meaningful physical names over ambiguous abbreviations.
Use modern Python annotations and `NDArray[np.float64]` where dtype matters;
use `TYPE_CHECKING` to avoid unnecessary runtime dependencies and import cycles.
For Warp runtime types, follow the owning module's established annotations and
validation; avoid using `isinstance(value, wp.array)` as a generic type check.

Use `particula.util.constants` rather than duplicating physical constants.
Validate public numerical domains with existing helpers when suitable. Handle
finite values, shapes, units and scalar/array behavior deliberately. Vectorize
large array operations where the algorithm allows it; sequential staggered
Gauss-Seidel updates must retain their inventory coupling.

Explain equations and assumptions with primary citations. Comments should
explain physical meaning, units or why an operation is necessary. Keep public
Google-style docstrings synchronized with actual behavior; use
[docstring guidance](docstrings.md) for function/class edits.

## Scope and delivery

Implement the smallest coherent change. Do not weaken numerical assertions,
add hidden fallback, or broaden an API to make a test/example pass. Validate
using [repository validation](repository-validation.md), scaling checks to the
change. Update supported usage and example outputs when behavior changes.

For requested commits use a concise Conventional Commit title:
`<type>(<optional scope>): <imperative summary>`. Common types are `feat`, `fix`,
`test`, `docs`, `refactor`, `perf`, and `chore`. Commit only intended files and
inspect hook edits. Do not add workflow IDs or mandatory generated trailers.
For requested PRs, use the repository template and describe the concrete
problem, resulting behavior, validation and remaining limitations. A review or
planning request alone does not authorize posting comments, opening issues,
pushing, merging or publishing.
