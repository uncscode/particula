# Researcher issue report

Choose the matching [Issue template](https://github.com/uncscode/particula/issues/new/choose).
For a question about approaches, use particula-discuss. Follow the
[public feedback checklist](public-feedback.md) before searching or posting.
Keep the title separate from the Markdown body. For a comment, include only
new information relevant to the existing thread.

## Other issue

Use this short format for a typo, broken link or other clear correction.

```markdown
Title: [Location] — [specific problem]

**Where** — [Public URL or source path, section and version if known]
**Current** — [Short quote or observed problem and impact]
**Correction** — [Suggested change and basis]
```

### Sanitized example

This fictional example describes a documentation correction, with no
claim about an actual Particula page or simulation.

```markdown
Title: Correct the diameter conversion in the sample size table

**Where** — `docs/sample.md`, “Size conversions”, row 2.
**Current** — The table equates 100 nm with 1 µm, a tenfold difference.
**Correction** — Change 1 µm to 0.1 µm because 1 µm equals 1000 nm.
```

## Feature request

For a concrete enhancement, use a title naming the desired capability and
copy the [feature request](https://github.com/uncscode/particula/blob/main/.github/ISSUE_TEMPLATE/feature_request.md)
fields below. Use Planner Rough Scope Request only for explicit planning work.

```markdown
**Is your feature request related to a problem? Please describe.**
[Problem and impact]

**Describe the solution you'd like**
[Desired behavior]

**Describe alternatives you've considered**
[Alternatives and trade-offs]

**Additional context**
[Relevant shareable details]
```

## Bug or scientific concern

Name the calculation or API and observed symptom in the title. Copy the
headings below and replace the prompts. Retain all eight headings even if
the cause is unknown or reproduction is incomplete. Mark unknown details
and distinguish checks run from suggested checks. Never include complete
environment-variable dumps.

```markdown
## Summary and impact

Describe the intended calculation, discrepancy and effect on the research.

## Reproduction status

State: reproduced, intermittent, or not yet reproduced. Say who reproduced it
and under which conditions; do not imply the agent ran a user-reported result.

## Environment

Record Particula and Python versions, installation source or commit, operating
system and relevant dependency versions. Include CPU/GPU backend, device, dtype
and driver/runtime details when relevant. Mark unavailable details as unknown.

## Minimal reproduction

Provide small runnable code, shareable or synthetic inputs, and the execution
command. Include relevant units, array shapes, process order, time steps and
random seeds. If reduction is incomplete, state the missing input or step.

## Expected behavior and basis

Explain the expected outcome and its basis: version-matched documentation,
equation, reference, independent calculation or explicit scientific assumption.
Distinguish an expectation from an established implementation contract.

## Observed behavior

Include actual output, the relevant traceback or a quantified discrepancy.
Label researcher-supplied evidence separately from agent-executed results.

## Investigation

List inspected source paths/symbols and version/commit links, relevant tests,
checks actually performed and their results. Link related issues or fixes and
state their applicability to the installed version. If duplicate search or
execution was unavailable, say not checked or not run.

## Scope and uncertainty

State known affected/unaffected cases, any suspected cause explicitly labeled
as a hypothesis, workarounds and remaining questions. Do not generalize beyond
the tested cases. Identify the next useful diagnostic step when unresolved.
```

### Sanitized example of an unresolved discrepancy

The numbers below are invented to illustrate how to report a concern
without claiming a library error or a successful reproduction.

```markdown
Title: Combined vapor and particle mass drops in a closed condensation case

## Summary and impact
I need to distinguish condensation from losses in a synthetic box model.

## Reproduction status
Researcher observation only. The agent has not reproduced it.

## Environment
Particula 0.5.0, Python 3.12, Linux, CPU, float64. Install source and
dependency versions unknown.

## Minimal reproduction
Condensation only, fixed volume, one 1 s step. Initial vapor and particle
mass concentrations are 10 and 2 µg/m³. The exact initialization code and
size distribution are missing, so this is not runnable yet.

## Expected behavior and basis
With no sources or sinks, mass transfer should conserve the combined
12 µg/m³, assuming both phases use the same air volume.

## Observed behavior
The researcher reports 9 and 2.8 µg/m³ after one step, a total of
11.8 µg/m³ (about 1.7% lower).

## Investigation
Only the sums were checked. Source and duplicate search not checked offline.
No simulation or refinement test was run.

## Scope and uncertainty
One reported case. A normalization mismatch is a hypothesis. Next, verify
how the particle total was calculated and recover the initialization code.
```
