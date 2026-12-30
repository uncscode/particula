# AGENTS.md — Particula development

Particula is a Python aerosol particle simulator. This checkout targets
**0.6.0** and requires **Python 3.12+**. Upstream is
https://github.com/uncscode/particula; a local `origin` may be a fork.
`particula/__init__.py` owns the version read dynamically by Flit.
A local version bump does not publish a release. Merging a library version
increase to upstream `main` starts validation, tagging, GitHub release creation
and the existing PyPI publisher in `.github/workflows/pypi.yml`.

Particula Helper has an independent version and GitHub tag. Follow the
[package instructions](plugins/particula-helper/README.md#maintaining-this-package)
to sync the OpenCode payload and verify the archives. A Helper version
increase on upstream `main` publishes its own tested packages. Check both
publications separately when releasing them together.

## Task guidance

Repository guidance is maintained as skills in
[Particula Helper](plugins/particula-helper/README.md), packaged for Codex,
Claude, OpenCode, Antigravity and Muse Code. Read the relevant skill before
starting work. Load only the skills needed for the task. These links work
directly from a checkout without installing the plugin. Installed skills
operate on the user's selected checkout.

| Task | Skill |
| --- | --- |
| Plan a library feature, maintenance change or research task | [particula-plan](plugins/particula-helper/skills/particula-plan/SKILL.md) |
| Implement/refactor library or GPU code | [particula-develop](plugins/particula-helper/skills/particula-develop/SKILL.md) |
| Write/run tests, lint or release validation | [particula-test](plugins/particula-helper/skills/particula-test/SKILL.md) |
| Edit docstrings, guides, theory or topic navigation | [particula-docs](plugins/particula-helper/skills/particula-docs/SKILL.md) |
| Design a table-of-contents figure for a study | [particula-toc](plugins/particula-helper/skills/particula-toc/SKILL.md) |
| Create/edit published examples with visuals and topic links | [particula-examples](plugins/particula-helper/skills/particula-examples/SKILL.md) |
| Capture method citations and export selected runs | [particula-run](plugins/particula-helper/skills/particula-run/SKILL.md) and [method references](plugins/particula-helper/references/method-citations.md) |
| Review changes or prepare requested commits/PRs | [particula-review](plugins/particula-helper/skills/particula-review/SKILL.md) |

For using Particula in a scientific study, the plugin separately provides
[setup](plugins/particula-helper/skills/particula-setup/SKILL.md),
[science guidance](plugins/particula-helper/skills/particula-guide/SKILL.md),
[simulation design](plugins/particula-helper/skills/particula-build/SKILL.md),
[chamber fitting and microphysics](plugins/particula-helper/skills/particula-chamber-analysis/SKILL.md),
[reaction-network discovery with CUDA and AD](plugins/particula-helper/skills/particula-reaction-discovery/SKILL.md),
[gas chemistry](plugins/particula-helper/skills/particula-gas-chemistry/SKILL.md),
[aerosol chemistry](plugins/particula-helper/skills/particula-aerosol-chemistry/SKILL.md),
[particle optics](plugins/particula-helper/skills/particula-optics/SKILL.md),
[solar radiative transfer](plugins/particula-helper/skills/particula-solar-radiation/SKILL.md),
[experimental power and process discrimination](plugins/particula-helper/skills/particula-experimental-power/SKILL.md),
[instrument measurements](plugins/particula-helper/skills/particula-measurements/SKILL.md),
[execution](plugins/particula-helper/skills/particula-run/SKILL.md),
[study analysis and literature reports](plugins/particula-helper/skills/particula-studies-literature/SKILL.md),
[debugging](plugins/particula-helper/skills/particula-debug/SKILL.md),
[public GitHub Issues for actionable problems](plugins/particula-helper/skills/particula-report/SKILL.md),
and [public GitHub Discussions for questions and feedback](plugins/particula-helper/skills/particula-discuss/SKILL.md).
`particula-build` designs studies; `particula-develop` changes the library.

## Authority and working rules

- Follow the user's scope and this checkout's instructions. Current
  `pyproject.toml`, CI and owning implementation establish executable behavior;
  use the maintained guides to understand intended contracts. If they disagree,
  investigate and report the conflict instead of treating archived text as law.
- Use the selected environment, normally the existing `.venv/bin/python`,
  `.venv/bin/pytest`, and `.venv/bin/ruff`. Preserve unrelated working changes.
- Keep scientific units, assumptions, conservation and failure boundaries
  explicit. Never weaken a numerical test or substitute CPU for required CUDA
  to obtain a passing result.
- Use direct development commands from the
  [validation reference](plugins/particula-helper/references/repository-validation.md).
  The retired ADW/OpenCode development system is not required. Its removed
  archive remains in Git history at `4f669de11`; do not restore it as a
  dependency or load it as active agent instructions.
- Outside the bounded Recent news block, edit the root `readme.md` only when
  the user explicitly requests README changes. General feature, documentation,
  packaging, or release tasks do not authorize other README additions.
- Agents may update text between `RECENT_NEWS_START` and `RECENT_NEWS_END`
  for major implemented, user-facing changes, such as AI assistants or a new
  data model. Keep this block at most **20 lines**, counting its heading, blank
  lines, and wrapped bullet lines (excluding the marker comments). Use short
  bullets with GitHub Pages links; describe development versus released status
  accurately. Overwrite, replace, or remove older bullets to stay concise.
  Do not accumulate a changelog or add routine fixes, test results, internal
  implementation notes, or planned work. Keep the markers and line cap intact.
- Keep the rest of the README focused on the project overview, installation,
  and links to guides. Put detailed usage, implementation, release, and
  troubleshooting guidance in the owning `docs/` page or skill reference.
- Keep shared conventions and detailed contracts in the linked skills/references
  and owning documentation rather than copying them back into this file.

### CodeGraph

In an indexed repository (`.codegraph/` exists), use CodeGraph before text
search or file reads to locate or understand code. Load the `codegraph` skill
at `~/.codex/skills/codegraph/SKILL.md` for setup and navigation. Prefer
`codegraph_explore` with this repository's path and a concrete file or symbol;
`codegraph explore` is the CLI fallback. Reuse existing indexes. Initialize an
unindexed repository when needed and keep `.codegraph/` ignored by Git.
Use ordinary search for documentation, configuration, or unavailable coverage.

## Maintained references

- [Repository conventions](plugins/particula-helper/references/repository-conventions.md):
  layout, Python style, public/concrete API boundaries and commit/PR conventions.
- [Scientific boundaries](plugins/particula-helper/references/scientific-boundaries.md):
  population measures, native ownership, process semantics, GPU state and evidence.
- [Validation](plugins/particula-helper/references/repository-validation.md):
  suite selection, numerical oracles, warning policy, coverage and release gates.
- [Docstrings](plugins/particula-helper/references/docstrings.md): units, shapes,
  equations and accurate Google-style API descriptions.
- [Data model](docs/guide/data-model/index.md),
  [processes](docs/guide/processes/index.md),
  [GPU support](docs/guide/gpu/support.md), and
  [migration](docs/guide/migration/v0.3.0/index.md): detailed supported contracts.
- [Documentation authoring](website/AUTHORING.md) and
  [documentation placement](docs/contribute/documentation.md): Python sources,
  saved results and Astro/Starlight builds; no paired notebook maintenance.
- [Topic organization](plugins/particula-helper/references/documentation-topics.md):
  topic graph ownership and the persistent Explore topics navigation folder.
- Follow the [stable release procedure](docs/contribute/CONTRIBUTING.md#6-release-automation)
  and [Conda release checks](conda/README.md). Keep
  [validation evidence](docs/studies/validation/workflows-and-releases/native-api-v0.3.0.md),
  release approval and external feedstock results separate.

**Last updated:** 2026-12-30
