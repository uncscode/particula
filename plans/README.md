# Particula development plans

| Plan | Remaining work |
| --- | --- |
| [Measurement data and instruments](measurement-data-and-instruments.md) | Deliveries 4–6 cover campaign alignment, calibration and replayable processing. [Measurement processing PR](https://github.com/uncscode/particula/pull/1761) |
| [CFD coupling architecture](cfd-coupling.md) | Steps 3–5 cover live exchange, a DP-SCREAM/BOMEX test and global EAMxx. Reconcile cell-volume assumptions with the [0.4.0 population contract](../docs/guide/migration/v0.4.0/index.md) before implementing the adapter. |
| [Atmospheric chemistry comparisons](atmospheric-chemistry-comparisons.md) | Reproduce the York methane/CO box against AtChem, then compare sulfur oxidation, organic aerosol aging and α-pinene mechanism reductions. |

## Reference material

- The [data-source catalog](datasources.md) links papers to chamber runs, field measurements and model outputs.
- The [AIOMFAC release procedure](aiomfac-pypi-release.md) covers checksum verification and recovery from a partial publication.
- Measurement design references include the [donor index](measurement-import/beta-index.md), [streaming design](measurement-import/streaming.md) and [instrument processes](measurement-import/instrument-processes.md). The [measurement import study](../docs/studies/validation/workflows-and-releases/measurement-import.md) records the 108-million-row qualification.
- The measurement plan includes example profiles for the CPC in [JSON](measurement-import/cpc-3010.json) and [YAML](measurement-import/cpc-3010.yaml), the [SMPS profile](measurement-import/smps-aim.json) and a [draft schema](measurement-import/profile.schema.json). The loader uses the [packaged profiles and schema](../particula/data/profiles/).

## Continuous literature discovery, outside the stages

Twice daily, a discovery run ranks candidate comparisons. An hour later,
a study run resumes interrupted work or selects the highest-ranked eligible
comparison. Each run takes on at most one new study. Selection rotates across
aerosol processes and favors questions that benefit from multiple GPU simulations. Each
study has a fresh worktree and branch. Drafts live in the main checkout's
`.artifacts/literature/` for researcher review. Approved comparisons become
documented examples in individual PRs. Diagnosed Particula gaps go through
issue review. A useful outcome clarifies a published result, tests its reach,
or identifies a follow-up that matters to aerosol researchers.

## Worktree, branch, and PR workflow

Apply this workflow whenever executing any plan in this folder:

Before implementation, record a bounded completion target: the selected case,
included work packages, deliverables, acceptance metrics, supported backends,
and deferred extensions. Resolve the open decisions needed for that target.
Continuous verification and optional future physics do not make a plan's first
delivery unfinishable. A smaller milestone must be labeled explicitly and must
not claim completion of omitted acceptance criteria.

1. **Create an isolated worktree and branch.** Before implementation, inspect
   existing worktrees, branches, remotes, and open PRs. Fetch and verify the
   intended upstream base; `origin` may be a fork. Create a dedicated Git
   worktree and a new `codex/<plan-slug>` branch for that plan. Record the
   worktree path, branch, and base revision in the execution report. Preserve
   unrelated changes in the starting checkout. If prerequisites are still on
   another branch, identify that dependency and the intended PR base explicitly.
2. **Develop inside that worktree.** Read its current repository guidance and
   carry out the plan's work packages, scientific acceptance criteria, and
   relevant documentation changes on its dedicated branch. Use that checkout's
   environment; do not accidentally import or test another worktree's code.
3. **Validate and review.** Run the checks required by the changed behavior,
   inspect the complete diff, and fix findings. Record commands, results,
   scientific evidence, and remaining limitations. A missing required check
   remains an incomplete requirement rather than a passing result.
4. **Commit and open a PR when complete.** Commit the intended changes, push
   the plan branch to the appropriate writable remote, and create a PR against
   the verified target repository/base. Follow its PR template and describe the
   outcome, validation, and limitations. Include the PR URL in the completion
   report. PR creation is part of executing the plan; merging is a separate step.
5. **Resume without duplicating work.** An interrupted execution resumes its
   existing worktree and branch. Update an existing PR for the same work rather
   than opening a duplicate. Keep unfinished work available for continuation.
   After merge, record the merged revision and carry durable evidence forward.
   Remove a worktree only after confirming its work is preserved and it has no
   uncommitted changes or study outputs that still need retaining.

Each staged plan owns its own worktree and branch. The literature scheduler
uses this same workflow separately for **each new selected study iteration**;
it must not accumulate different studies on one long-lived scheduler branch.

## Shared working agreements

- Use the same selected reference cases across corrections, solver development,
  workflow examples, CPU/GPU comparisons, and inference where appropriate.
- Separate implementation verification, numerical convergence, physical
  validation, stochastic uncertainty, and performance evidence.
- Retain explicit units, species maps, population measures, volume accounting,
  supported backends, and source/sink budgets.
- Preserve established state ownership and failure boundaries. New public APIs,
  checkpoint formats, and numerical policies need an explicit compatibility
  decision; proposed names in a plan are not approved interfaces.
- Keep scientific evidence and executable calculations with their owning
  [studies](../docs/studies/index.md). Keep qualification procedures and release
  gates in the corresponding [study records](../docs/studies/validation/index.md). Plans
  describe pending outcomes rather than accumulating execution logs.
- Follow the [validation reference](../plugins/particula-helper/references/repository-validation.md).
  Missing CUDA or experimental evidence remains missing; do not substitute
  CPU parity or conserved mass for the required evidence.
