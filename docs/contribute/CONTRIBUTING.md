## Contributing to **Particula**

Thanks for thinking about contributing! Our goal is to make your first pull request (PR) smooth—whether you are brand‑new to open‑source or a seasoned developer.

---

### 1. Choose the Right Path

| You are… | Start here |
|----------|-----------|
| **Experienced with Git + Python** | Jump straight to [Github workflow](#3-github-flow) below. |
| **New to GitHub or virtual‑envs** | Follow [setup for new contributors](#2-setup-for-new-contributors) and the [Contributor Setup guide](setup.md). |
| **Planning to contribute major code or new features** | Follow [Feature Workflow](Feature_Workflow/index.md) and [Code Specifications](Code_Specifications/index.md) before you begin. |

---

### 2. Setup for New Contributors

[Contributor Setup](setup.md) walks through installing Git and uv, forking
the project, cloning your fork and testing an editable install. If you
already have the clone, choose one environment below from its root.

| Tool | Prepare the environment |
| --- | --- |
| uv | Follow [the editable uv steps](setup.md#set-up-a-development-environment-venv), then activate `.venv`. |
| pip | Use Python 3.12 or newer to [create and activate a virtual environment](../guide/getting-started/installation/pip.md#create-and-activate-the-environment). |
| Conda | Run `conda create -n particula-dev python=3.12 pip`, then `conda activate particula-dev`. |

For pip or Conda, install the checkout in the active environment and
verify that its dependencies agree.

```bash
python -m pip install -e ".[dev,full,gpu,thermo]"
python -m pip check
```

For any of the three routes, check the active interpreter, run the import
tests and locate the documentation.

```bash
python -c "import sys; print(sys.executable)"
python -m pytest particula/tests/import_test.py -q
python -I -m particula_docs
```

Look for the environment you chose in the interpreter path and your
checkout's `docs` folder in the last line. If either points elsewhere,
check which environment is active before editing.

### 3. GitHub Flow

For a large change, discuss the scientific goal and design in
[GitHub Discussions](https://github.com/uncscode/particula/discussions)
before implementation. For a small correction, start with a branch.

#### Expanded GitHub Flow

Run `git status` and `git remote -v` in your clone. Start with a clean
working tree. Check that `origin` points to your fork. If `upstream`
is missing, add the project remote once.

```bash
git remote add upstream https://github.com/uncscode/particula.git
```

Fetch the project's current branches and start a new one. Replace
`my-feature` throughout with a short name for your change.

```bash
git fetch upstream
git switch --no-track -c my-feature upstream/main
git status -sb
```

The first line should name `my-feature`. To resume existing work, use
`git switch my-feature` and see [how to update the branch](Code_Specifications/Details/Linear_Git_Repository.md).

Follow the [feature workflow](Feature_Workflow/index.md) for your change,
then run the [relevant checks](#5-common-commands). Stage only files you
intend to share. For example, after editing the setup guide, review the
staged patch before committing.

```bash
git add docs/contribute/setup.md
git diff --cached
```

If the patch contains only the intended change, commit it and push to
your fork. Adapt the message to describe what you changed.

```bash
git commit -m "docs: explain how to verify the editable install"
git push -u origin my-feature
```

Open a pull request from your fork's `my-feature` to
`uncscode/particula` on `main`. Compare **Files changed** with your local
`git diff upstream/main...HEAD`. Describe the problem, the result and
the checks you ran. Push review fixes to the same branch to update the PR.

#### Reading the CI checks

The [Main CI ruleset](https://github.com/uncscode/particula/rules/2301095)
requires five GitHub Actions checks on pull requests to `main` and in the
merge queue. Documentation-only changes run the same checks. If a PR passes
but its queue entry fails, open the detailed jobs on the **merge group**
to see what failed when GitHub combined the change with the latest `main`.

| Check | Jobs that must succeed | Original required checks covered |
| --- | --- | --- |
| `ci-tests` | All 12 `source-tests` shards and combined Python 3.14 coverage reporting | `testing (3.12)`, `testing (3.13)`, `testing (3.14)` |
| `ci-lint` | Both legs of `lint` | `lint (ruff)`, `lint (mypy)` |
| `ci-packaging` | `release-plan` including archive build and audit, `qualify-candidates` and Linux `cpu-wheel` installs | `pyping` |
| `ci-docs` | Full site `build` and `study-tables` | None |
| `ci-plugins` | Plugin packaging and installation in `validate` | None |

Each summary uses [GitHub’s dependent job guidance](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks)
to check results even when a prerequisite fails. A cancellation or skip
also blocks success. For example, a failed release plan can skip both the
archive build and candidate qualification. The packaging check still fails.

`ci-tests` checks the result of the entire Python 3.12–3.14 matrix before
combining the four Python 3.14 coverage files. It also runs on pushes and
releases that run the source tests. The other summaries run only for PRs
and merge groups. Timing reports, path-filtered workflows, external CLI
discovery, deployment and release-only jobs remain separate.

On PRs and merge groups, the package, execution and remote jobs use sparse
checkouts. Their shared directory list in `source-tests` includes test
fixtures, the editable documentation tree used by the tests and the Python
files that determine the Warp cache key. When adding a fixture outside
those directories, update `SOURCE_PATHS` and compare the collected pytest
IDs with a full checkout using the same suite arguments. The examples and
scripts job, wheel builds, release builds and full site checks retain all
files. Nightly checks also keep their full inputs.

During checkout, the PR workflows tell Git to abort an HTTP transfer that
stays below 1 KiB/s for 90 seconds. The three-minute queue verification
job uses 30 seconds. The checkout action retries failed fetches. Partial
clones can download files later while populating the working directory,
so those jobs retry the whole checkout once. A second failure stops the job.

On the first upstream `main` push, each workflow checks the exact commit
and previous `main` SHA against a successful merge group. If all five
checks and their required test jobs passed, the push skips the source
matrix, coverage aggregation, lint, study tables, publishing infrastructure
tests, example checks and Chrome. The production site still builds and
passes verification before deployment. Release planning and smoke tests
on newly built plugin archives also run.

Missing or ambiguous results, forced pushes, changes to version files or
`scripts/docs_examples.py`, and workflow reruns keep full testing. Use
**Re-run all jobs** on the push workflow to repeat its tests.

The development wheel dry run, agent skill discovery, stale bot and full
documentation checks are scheduled for 11 PM Mountain time
(`America/Denver`) every night.

Pull requests and the merge queue check wheel installations on Ubuntu with
Python 3.12, 3.13 and 3.14. To check a platform-specific installation change,
open **Actions → Cross-platform wheel checks → Run workflow**. Select the
branch and choose **macOS**, **Windows** or **both**. Each selected runner
builds and tests a wheel on Python 3.12. These manual checks do not publish
packages or block merges.

If a required check is missing on an older PR, update the branch from
`main`. Re-running an old workflow uses its original commit.

**Changing required checks.** Run replacements alongside the current
checks on a docs PR, a code PR and a merge group. Confirm that failures
and skipped prerequisites block the corresponding summaries. Verify that
each open PR reports the replacements before requiring them from **GitHub
Actions**. Preserve the review rules and bypass policy.

**Rollback.** Restore and verify the original checks in the table before
removing a replacement. Keep `ci-docs` and `ci-plugins` required unless
equivalent checks cover those jobs. The original six checks alone leave
documentation and plugin failures unguarded.

#### Trial merge queue priority

Fork PRs into `uncscode/particula` run the read-only `priority` job in
observation mode because GitHub can withhold repository variables from
forks. They always retain 12 slots. The probe runs on `pull_request` with
only Actions read permission and checks out no PR code. Its summary shows
the proposed and selected limits, reason and request time.

For same-repository PRs, leave the Actions variable `CI_QUEUE_PRIORITY`
unset to skip the probe or set it to `observe` to collect observations.
Only `trial` with a verified active queue limits those PRs to six
simultaneous source jobs. All 12 shards still run. Idle, unknown, denied,
failed or missing decisions keep 12 slots. Merge groups skip the probe.

The probe reads one page of up to 100 merge-group runs created in the last
two hours. It looks for queued or running Python, documentation or lint
workflows on the main queue and counts each SHA once. Requested, pending
and waiting runs do not trigger the cap. Older runs can be
missed. Incomplete pages keep normal parallelism. This snapshot is separate
from verification for reuse on main. GitHub applies
[`max-parallel`](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations)
per matrix. Two capped PRs can use 12 slots between them. No capacity is
reserved, other jobs run independently and existing matrices keep their
initial limit. Superseded PR runs still cancel.

##### Measure a trial

Collect comparable baseline, observation and trial periods separately.
Use completed windows with the same package-test configuration. Pad the
fetch on both sides to capture overlapping runs and delayed work. Extend
the padding if runs cross those edges. Use explicit UTC offsets or `Z`. With
GitHub CLI read access and `jq`, save the
[Actions runs](https://docs.github.com/en/rest/actions/workflow-runs)
and their jobs locally. Choose a fresh directory and a short enough window
to stay below the API search limit of 1,000 runs per workflow. Keep raw
responses and reports out of commits.

```bash
set -eo pipefail
out=.artifacts/ci-baseline
since=2026-12-29T16:30:00Z
until=2026-12-29T17:44:00Z
window=2026-12-29T14:30:00Z..2026-12-29T19:44:00Z
api=repos/uncscode/particula/actions
mkdir -p "$out"
for name in pypi documentation lint; do
  gh api --paginate -X GET "$api/workflows/$name.yml/runs" -f created="$window" -f per_page=100 |
    jq -s --arg name "$name" '{($name): [.[].workflow_runs[] | select(.event == "pull_request" or .event == "merge_group")]}'
done | jq -s add > "$out/runs.json"
jq -r '.[][] | select(.run_attempt == 1 and .conclusion == "success") | .id' "$out/runs.json" |
while read -r id; do
  gh api --paginate "$api/runs/$id/attempts/1/jobs?per_page=100" | jq -s '[.[].jobs[]]' > "$out/$id.json"
done
python -m scripts.ci_queue_replay "$out" --since "$since" --until "$until" > "$out/report.json"
jq '.counts, .summary' "$out/report.json"
```

Review `counts` first. Each event and commit starting from `since` up to
but excluding `until` counts once. Reruns take precedence. Multiple distinct
unsuccessful outcomes count as mixed. Only complete successful first
attempts enter timing summaries. Every job, even a skipped one, must identify
the correct run and attempt 1. An advisory probe failure preserves passing
checks. The report records the probe outcome and, when available, its wait
for a runner and the delay from first workflow creation to probe completion.

Elapsed seconds run from the earliest workflow creation to the last of
the five gates, including late matrix creation. Record any earlier queue
wait separately when available. Compare sample sizes, medians and
nearest-rank p90s. Inspect idle PRs separately and split out long Theory
Chrome steps (at least three minutes). Missing Chrome timings stay unknown.

The `traffic` estimates span first creation through last workflow update,
including failed, cancelled, rerun and padded peers. Reruns can span idle
gaps. Inspect `incomplete_traffic` for uncertain overlaps, including open
intervals estimated through the latest snapshot timestamp. A busy group
overlaps PR traffic. Traces distinguish prior PRs, arrivals and other
merge groups. Only complete job traces contribute modeled runner usage.

Replay uncapped periods at 12, 6, 4 and 3 slots. Overall PR percentiles
include PRs at their original concurrency unless the probe recorded an
active queue. Check `snapshots` for active, idle, unknown and unrecorded
counts. Unknown and failed probes keep 12 slots. For historical runs
without snapshot markers, replay estimates activity at probe start or
first workflow creation. Those estimates are not live observations.

Jobs retain start order and durations and start no earlier than observed.
Only the coverage gate shifts with the last shard. For each group,
`occupancy` counts seconds with fewer or more PR source jobs running
during merge-job start delays, including spillover from earlier groups.
The source subset covers waits for merge source jobs. Simultaneous waits
count once per group. These are possible changes in contention. The model
adds no new runner waits, probe overhead or scheduling costs and cannot
predict merge time saved.

Keep the cap off if waits mostly precede new PRs or documentation execution
dominates. For a first review, compare at least 20 overlapping groups per
period. Look for a 10% or larger reduction in median busy group elapsed time
with at most a 10% increase in PR p90 and no lost checks or coverage.
Reassess if the workload changes or evidence is inconclusive. Remove the
variable to stop the same-repository trial for new runs. Fork observation
is enabled in the workflow itself. Revert the fork condition in
`pypi.yml` to stop it if it delays PRs.

#### Updating Python dependencies in CI

Pull requests, merge groups and pushes to `main` use
`.github/ci-constraints.txt` for source tests, coverage, linting and the
study table checks. Pass `-c .github/ci-constraints.txt` to `pip install`
in a fresh environment to reproduce those versions. Each job installs
only the packages it needs. The website build and plugin tests have
their own pins. Isolated wheel checks still exercise package metadata.

**Latest Python dependencies** runs daily at 06:37 UTC. It resolves the
latest compatible packages on Linux with Python 3.12 and tests that same
candidate on Python 3.12–3.14. It also runs mypy separately on 3.12.
For a read-only test on any branch, use **Actions → Latest Python
dependencies → Run workflow**.

Only the scheduled run on upstream `main` can propose a change. It edits
only `.github/ci-constraints.txt` and leaves existing update PRs alone.

- Matching pins, a changed base, cancellation or a failed resolution
  produce no PR. Check the run log if the resolver fails.
- If package tests, examples or mypy fail, the workflow opens a draft
  with the proposed pins and a link to the run. Investigate on that
  branch. Handle any compatibility fix through normal review and merge.
- A passing candidate opens a regular PR. After approval and CI,
  **Queue reviewed CI dependency updates** checks the original commit,
  all five required checks, the combined status and review threads.
  It submits only the unchanged update to the rebase queue. Further
  commits, including fixes, require manual queueing. If PR checks fail,
  keep the same PR for investigation. An hourly Actions run rechecks
  eligibility if the last review thread closes after approval and CI.
  If a PR leaves the queue without merging, investigate before manually
  requeuing it. The workflow respects earlier removals.

By default the workflows use the repository token. GitHub may require
a writer to approve CI on an Actions-created PR. To start PR checks
unattended, install a dedicated GitHub App on this repository with
read/write access to Contents and Pull requests and read access to
Actions, Checks and Commit statuses. Set the Actions variable
`CI_PINS_APP_CLIENT_ID` and secret `CI_PINS_APP_PRIVATE_KEY`. Leave
branch rules in place. The app never approves its own PRs.

When a new version fails, reproduce the failure, fix compatibility and
verify the latest run on your branch. Update the CI pins in a reviewed
change. For example, on Linux, use uv to update NumPy while retaining
other pins where possible.

```bash
uv pip compile pyproject.toml .github/ci.in --python 3.12 \
  --extra dev --extra data --extra terrain --extra gpu --extra thermo \
  --extra hrrr --extra ebas --extra earthcare --extra mcp --no-header --no-annotate \
  --upgrade-package numpy --output-file .github/ci-constraints.txt
git diff -- .github/ci-constraints.txt
```

Use `--upgrade` in place of `--upgrade-package numpy` for a full refresh.
Check the diff and all supported Python versions before merging. Add
test-only tools missing from the selected extras to `.github/ci.in`.
Change the public dependency bounds in `pyproject.toml` when the supported
range changes, for example when Particula starts using a newer API.

### 4. Coding Standards & Review Expectations

| Topic | Rule |
|-------|------|
| **Style** | Detailed rules: [Code Specifications](Code_Specifications/index.md). |
| **Docstrings** | Follow the [function](Code_Specifications/Details/Function_docstring_format.md) and [class](Code_Specifications/Details/Class_docstring_format.md) guides. Use `Args:` for parameters and describe units, shapes and side effects. |
| **Typing** | Put type annotations in the signature. |
| **Tests** | Cover accuracy and an edge case for each new public function or class. Add a regression test for a fix. See [Add Unit Tests](Feature_Workflow/Details/Add_Unit_Test.md). |
| **Commit messages** | Imperative mood, ≤ 72 chars summary + context body if needed. |
| **Large changes** | Open a **discussion** first and discuss design before implementation. |

#### Collect calls in an explicit citation scope

Open an independent scope with `with citations.collect(label="case A") as run:`
after `from particula import citations`. After normal exit, `run.cite()`
returns a frozen report. Save it with `report.save(path)`. In another
session select saved results with
`citations.combine(citations.load(path_a), citations.load(path_b))`.
An empty scope selects no executions or works. An accepted native CPU cycle
records project software in an enclosing scope. Open scopes record successful
enrolled calls even if user code later ignores the returned value.

For a configuration preview, call `simulation.cite()` on a native CPU
owner before stepping or after saving its numerical results. See the
[recording guide](../guide/getting-started/recording-restart.md#preview-citations-from-a-native-cpu-configuration)
for an example. A module enrollment can add its declared child fields,
scope IDs and conditional dependencies in `execution/_cpu_preview.py`.
Use the same reviewed scope ID in the catalog and execution hook. The
catalog owns family membership, works, priorities and reasons. Preview
metadata describes what can be selected without running the implementation.

For execution evidence specific to one native CPU owner, pass
`capture_citations=True` to `CPUSimulation`. Call `simulation.cite(mode="observed")` to
freeze the latest accepted step and time. Before the first accepted cycle,
the report is empty. An equal time bound or failed cycle preserves the last
report. Reports list project software and identify gaps in scientific method
coverage. Without enrolled child rules, one coverage gap covers the whole composite,
including nested and custom child dispatch. The internal discrete-composite fixture records
child results only when native net rate uses the same kernel matrix and the
returned values of the reviewed discrete gain and loss functions. Matrix
remapping, charged internal dispatch, and replacement of private solver
helpers remain outside that fixture’s qualification. Future scientific
enrollment must qualify the consuming solver and the child’s own hooks.
Custom dispatch, statistical coupling and cache reuse remain unqualified.

Pass `capture_citations=True` again to `CPUSimulation.resume` for a new
execution identity covering steps accepted since restart. Save a frozen
report explicitly to keep the earlier history. CPU checkpoints contain
scientific continuation state only. Creating citation branches with Python
copy, deepcopy, or pickle is unsupported because these operations can retain
the execution identity. Use checkpoint and resume to branch an owner.

For reviewed extensions, the internal hooks in
`particula.citations._collection` support these boundaries:

- Decorate synchronous property, rate or kernel queries with
  `@successful(scope_id)` only if every normal return supplies a result.
- Stage steps and candidates with `with attempt() as accept:`. Call
  `mark(scope_id)` for a contributing branch, then `accept()` after
  selection. Normal exit commits accepted marks to the enclosing attempt.
  Exceptions, cancellation and exiting without acceptance discard them.
- Wrap validation and unaudited dispatch in `with suppress():`.
  The caller must identify those boundaries. The collector cannot detect
  an arbitrary function discarding another function's return value.
- Use `inherit(source_report)` within the accepted attempt when a reused
  input contributes. Its observations retain their source execution and
  the consuming execution lists every execution in the supplied report.
  This includes transitive provenance. If B inherits A and C inherits B’s
  report, C lists both A and B. Each link pins the source execution to
  its exact frozen snapshot. A later step of the same execution cannot
  replace that snapshot.
- Each worker opens its own collector. Return reports and select them
  explicitly with `combine`. Child tasks, threads and processes cannot
  write their parent's observations.
- Exit each collection, attempt and suppression scope on its opening
  task and thread, in its original Python Context, in reverse entry order.
  Keep the entire `with` statement inside the same `Context.run` call
  when using an explicit context copy. Finish a scope before a generator
  yields control to its caller. A scope spanning a yield can capture the
  caller's work. Evidence collected across a yield is unsupported. When a
  generator releases an abandoned scope, the opener discards its staged
  observations. An out-of-order exit in the opening context raises
  `RuntimeError` and discards the abandoned scope. If the body catches this error and
  continues, its final exit rolls back subsequent marks and source links
  and reports the discard. An exception leaving the body propagates.
  A manual exit from another owner or context raises before changing the
  active boundary. The opening owner can still finish it normally.

Reports with explicit source links use format v2. Reports without links
retain format v1, and the reader accepts both versions. Artifact verification
with `citations.load(path, analysis=...)` currently requires a single
snapshot. Explicit call scopes produce no analysis binding. Load linked reports without an analysis argument for offline use.

#### Edit the citation catalog

The internal catalog separates bibliographic facts from the reasons to cite
a work. The project software credit comes from the repository's `citation`
file. Contributors are responsible for the bibliographic facts and applicability
of each paper they enter. Internal run records freeze the observed scopes,
ancestor rules, evidence and work metadata. An explicit refresh uses the new
catalog and the original observations and software version. Unknown versions
leave restricted rules unresolved. Execution tracking is a separate feature.

The fixed synthetic report in `particula/citations/tests/fixtures/report-v1.json`
is the compatibility fixture for report format v1. Changes incompatible with
frozen v1 reports require a new format version and a retained v1 reader.
Keep the fixture intact when updating how new reports are derived.

When a contributor corrects an alias to point to a different paper, refresh
preserves the earlier attribution as a removal and shows the corrected use as
an addition. A shared former alias or a case-only key change alone cannot
establish that two papers are the same. An unambiguous reviewed rename can
still pair the earlier and later uses in the same scope and category when the
current catalog recognizes the old canonical key. Restoring a reviewed
historical alias as the canonical key also pairs the uses when the
bibliographic metadata agrees. A historical alias can be reused for a
different paper. A shared primary DOI or ISBN also supports pairing,
as does a current reviewed alias for the original primary DOI. When the
original record lists the shared DOI as an alternate, the remaining
bibliographic metadata must agree, even if that DOI is now primary.

1. Search all of `particula/citations/catalog/` for the work and its identifiers.
   Reuse its key across topics. For a new work, edit a topic's `*.csl.json`
   array. Topic folders can nest. Moving a file must preserve its IDs.
2. Edit the topic's `methods.json` with `"schema_version": 1`, a `scopes` array
   and a `rules` array. Either array can be empty. Keep scope IDs stable across
   code renames. IDs are case-sensitive and start with an ASCII letter, followed
   by letters, digits, periods, underscores or hyphens.
3. Check the source itself. Explain the claim in `evidence` and give a
   precise `locator` such as an equation or page. Review parent membership,
   applicability and priority with the scientific change. Validation checks
   consistency but cannot verify attribution.

**Works.** The closed CSL JSON profile in
`particula/citations/schemas/works-v1.schema.json` requires `id`, `type`,
`title` and an ordered `author` array. Choose `article-journal`, `book`,
`software`, `dataset` or `document`. Use `family` with optional `given`,
`non-dropping-particle` and `suffix` for a person, or `literal` alone for a
group. Omit unconfirmed fields. Use `"issued": {"date-parts": [[2024, 2]]}`
for a known month, dropping the month or adding the day as appropriate.
Keep page ranges, volumes, editions and versions as strings.

Use a bare DOI and preserve its spelling. For works, aliases and resolver
URLs, only ASCII letters A–Z ignore case. All other characters must match
exactly, without Unicode normalization. See the
[DOI Handbook §4.3.4](https://www.doi.org/doi-handbook/DOIHandbook_2025.pdf#page=38).

Use HTTP or HTTPS URLs with an ASCII DNS host, an optional port and no
credentials or raw backslashes. Write internationalized domains using their
ASCII labels (such as `xn--bcher-kva.example`). Host percent escapes must
also decode to ASCII. Unicode is welcome in titles, DOI suffixes and paths.
A DOI resolver path must match the DOI after one UTF-8
percent-decoding pass. Avoid standalone `.` and `..` path segments, including
encoded dots. If a DOI contains `/../`, encode one slash as in `/..%2F`.
See the [DOI encoding guidance](https://www.doi.org/the-identifier/resources/factsheets/doi-resolution-documentation/#encoding).

Enter an ISBN without separators. The checks recognize equivalent ISBN-10
and ISBN-13 forms. Different editions need distinct records and
identifiers. For a verified alternate key or DOI, add an entry to the optional
`aliases` array in `methods.json` with exactly one of `id` or `DOI`, the
canonical `work` key and supporting `evidence`. Aliases point directly to the
same work. Choose work keys and aliases that also remain unique when
compared without letter case, so bibliography tools can distinguish them.
Never infer equivalence from names and years.

**Export a selected report.** Print an internal run report to see each work
once at its highest selected priority. Use `report.explain(key)` for the
complete work and each recorded use. Export the accompanying report alongside
manager files so the reasons, priorities, run boundaries and coverage gaps
remain available. Authors choose which references to cite and verify their
bibliographic accuracy. The synthetic text and Markdown examples live in
`scripts/tests/fixtures/citation-reports/`.

```python
report.export("methods.md", format="markdown")
losses = report.export("methods.bib", format="bibtex")
report.export("methods.json", format="csl-json")
for loss in losses:
    print(loss)
```

| Frozen fields | CSL JSON | Classic BibTeX |
| --- | --- | --- |
| Stable key and work type | Preserved | Key preserved. Journal articles and books use their native type. Software, datasets and documents become generic `@misc`. |
| Ordered authors | Structured names | Personal names retain family, given, suffix and particle text. Readers can reinterpret particles. Collective names are brace-protected. |
| Title, container-title | Preserved | Case-protected title and journal field |
| Issued | Full recorded precision | Year only |
| Volume, issue, page | Strings | Volume, number, pages. Numeric ranges use double hyphens. |
| Publisher, publisher-place, edition | Preserved | Publisher, address, edition |
| DOI, ISBN, URL, note | Preserved | Named fields. Display depends on the bibliography style. |
| Source and version | Preserved. `source` identifies the metadata source or repository. For Particula software it holds the repository-code URL, while `URL` identifies the project landing page. | Omitted with per-work diagnostics. The writer exports the separate `URL` field as supplied. |
| Priorities, evidence, applicability | In accompanying report | In accompanying report |

All four export formats require a new destination. An existing file, including
a saved run, raises `FileExistsError`.

The internal writer rejects consecutive literal hyphens, literal braces, vertical bars and angle brackets in
display text because classic styles and readers can change these glyphs.
Numeric page ranges accept a hyphen, double hyphen or en dash. Styles that
abbreviate given names, including classic `abbrv`, can print a stray period
for an empty given name. The plain style may insert a leading space. The
writer flags this for compound families, names encoded as one TeX group, space-separated particles such as `van` or `von der`, and suffixes
when the given name is absent. Pandoc can read a joined hyphenated particle
as part of the family name. CSL JSON preserves the separate fields. TeX styles apply typographic conventions
to punctuation and spacing. Check the typeset bibliography against the source.
It supports the remaining printable ASCII characters and letters with grave, acute,
circumflex, tilde, diaeresis, ring, caron or cedilla accents decomposable onto ASCII.
DOIs and URLs use literal printable ASCII without braces or backslashes.
Unsupported characters, CSL markup and ambiguous personal-name separators
raise an error before the destination is opened. Use CSL JSON for those
records or an external CSL processor for a named journal style. Reports use
the reviewed identifier spelling from the first matching execution in sorted
execution-ID order.

For contributor import, run
`python -m scripts.import_citation_draft references.bib references.draft.json`
from the checkout with Pandoc installed. The importer accepts UTF-8
`@article`, `@book` and `@misc` entries with braced bodies, stable keys,
unique case-insensitive field names, nested braced literals and decimal
integers. Paired backslashes leave the following grouping brace structural.
An odd backslash count before a brace denotes an unsupported literal brace.
Percent comments may occur between entries. In text fields such as `title`
and `note`, escape a literal percent as `\%`. Leave `%` unescaped in `url`
and `doi` fields because Pandoc reads these identifiers literally. Expand macros,
including bare month names such as `jan`, replace quoted strings with braced literals and resolve concatenations
before importing. Use a new draft path outside the
catalog. Compare the draft with the original entry field by field. Pandoc
may convert unprotected English titles to sentence case, lowercasing proper
nouns. Protect names such as `{Svalbard}` with braces in the BibTeX title or
restore their capitalization in the draft. Pandoc also
can normalize names and punctuation, omit unsupported fields or TeX commands,
and lose the type of a generic entry. The importer rejects fields outside
the closed CSL profile, such as `editor` or a `title-short` that Pandoc
generates for a subtitle. In that case, enter the work manually in the
catalog’s CSL JSON using the supported fields and the verified full title.
Confirm provisional document types before adding them. Review the catalog for equivalent works before
copying a draft entry into its topic.

**Scopes and uses.** See `particula/citations/schemas/methods-v1.schema.json`.
Each scope has an `id`, a `kind` and a `parents` array. The single `project`
has no parents. A `section` or `family` belongs to the project, a `method`
belongs to a section or family, and an `implementation` belongs to a method.
List multiple parents only when every use warrants each relationship.
If a scope lacks a verified work, give it a `pending` reason and no direct
rules. Keep the scope ID when replacing that reason with a reviewed rule.

Each rule pairs a `scope` with a `work`. Choose a `category` of Software,
Process, Implementation, Theory, Definition, Parameterization, Validation or
Dataset. Assign `priority` per use, from P1 (central) through P2 to P3
(supporting). A contributor paper can add an Implementation rule alongside
an existing Theory rule. Restrict a rule to known Particula releases with
optional `since` (inclusive) and `until` (exclusive) in `major.minor.patch`
form. Ranges for the same scope, work and category must be disjoint.
Use stable versions for both bounds. A development build such as
`0.6.0.dev20261221` precedes `0.6.0`, so it still matches a rule with
`until: "0.6.0"` and falls before a rule with `since: "0.6.0"`.

**Add a reference to an indexed method.** Add the verified work to the
topic's `works.csl.json` or reuse its existing ID. Append the use to
`methods.json` with its own priority, category, locator and evidence.
These are the only files needed for another paper on a mapped method.
Run the shared offline checks below. No test edits, numerical hooks or
benchmarks are needed for a paper alone. Test new selection behavior with
a small calculation and a nearby control. Check the methods used and absent
in production cases. Use a fixed fixture for exact bibliography comparisons.

For complete synthetic examples, see `scripts/tests/fixtures/citations/`.
Edit UTF-8 JSON directly, without comments, duplicate fields, floating-point
numbers or trailing commas. From a checkout with the `dev` and `data` extras,
run the offline checks for packaged records, both schemas and the examples.

```bash
python -m pytest -q -Werror --no-cov particula/citations scripts/tests/citation_catalog_test.py
```

#### Inventory and review one module

From the checkout root, list candidate definitions, docstring reference hints,
import statements and call expressions for a single Python file. For the
worked example, use the dimensionless model in the test fixtures.

```bash
python -m scripts.citation_inventory scripts/tests/fixtures/citation-coverage/model.py
python -m scripts.citation_inventory --check
python -m pytest -q -Werror --no-cov scripts/tests/citation_inventory_test.py
```

The first command parses the file without executing it. The second validates
the records under `scripts/citation_coverage/records/` and prints each review
beside its candidates. The repository scripts CI shard runs this check and
the exercise/control tests. The production records
`particle-knudsen.json` and `particle-slip.json` in that directory distinguish
computing the particle Knudsen number from consuming it in the Davies fit.
The `gas-viscosity.json` review separates Sutherland's law, the two optional
reference values and the fixed air constant. The `gas-mean-free-path.json`
review distinguishes the length convention from the default dry-air molar
mass. It tracks whether viscosity was computed or supplied.
The [kinematic viscosity comparison](../guide/getting-started/recording-restart.md#distinguish-supplied-and-computed-viscosity)
exercises both routes in `gas-kinematic-viscosity.json`. The other
`gas-*.json` records cover conductivity, turbulence scales and the selected
vapor pressure and latent heat laws. Gas and environment containers,
builders, factories and re-exports configure inputs. They supply no law
evidence on their own. The ideal gas pressure and concentration conversions,
derived saturation ratios, composite pressure consumers and device
implementations remain outside this inventory of direct methods.
The `particle-mobility.json` review covers mechanical mobility with supplied
slip factor and viscosity. Neither input automatically selects its own model.
The [settling comparison](../guide/getting-started/recording-restart.md#compare-supplied-inertia-with-system-state-settling)
exercises the particle settling, inertia and Reynolds number records.
Direct system-state diffusion reuses the air, slip and mobility methods.
The aerodynamic size, collision radius, κ volume, forward and inverse
activation, and CCN records cover the remaining direct queries in this
review. Six collision-radius fits await source checks.

Other modules under `particles/properties/` have separate boundaries.
Lognormal distributions, size conversions and number spectra have their own
distribution records. Activity, mixing-state entropy, organic density,
bipolar charging, mass and mole fraction conversions, partial pressure,
vapor transition, standalone Kelvin functions, Debye quadrature and
bin sorting are outside this particle transport review.
The Stokes number still needs a turbulence review. Its two supplied time
scales alone do not establish a response-time or Kolmogorov calculation.
Imports and re-exports provide no method evidence.

The `particle-friction.json` review covers the
[direct spherical drag calculation](../guide/getting-started/recording-restart.md#cite-particle-friction-with-supplied-inputs).
Its reciprocal relation to mobility does not establish use of both helpers.
The `particle-coulomb.json` review separates the
[contact potential and two collision limits](../guide/getting-started/recording-restart.md#cite-coulomb-contact-energy-and-collision-limits).
Only the contact calculation selects the fixed air permittivity source.
The `particle-diffusive-knudsen.json` review covers the
[pair calculation](../guide/getting-started/recording-restart.md#cite-a-pairwise-diffusive-knudsen-number)
and distinguishes the kinetic cutoff from an evaluated ratio of both limits.
The `particle-mean-thermal-speed.json` review distinguishes calculating the
equilibrium mean from passing a speed to a Brownian kernel.
The `discrete-coagulation-rates.json` review separates the birth and removal
equations from the spline quadrature and both loss reductions. A supplied
matrix provides no evidence for a kernel model. See the
[discrete rate example](../guide/getting-started/recording-restart.md#cite-discrete-coagulation-rates-with-a-supplied-kernel).
Running or saving a simulation does not invoke either command. The
default `simulation.cite()` remains a configuration preview. To collect
execution evidence, enable capture before running and explicitly request
`simulation.cite(mode="observed")`.

**Write a review.** Start with `scripts/citation_coverage/records/demo.json`
and its schema at `scripts/citation_coverage/record-v1.schema.json`. Set `module` and
`catalog` to checkout-relative paths and `topic` to a `methods.json` path
relative to that catalog. Copy the candidate import spellings and review
every qualified definition, including private helpers, nested definitions,
class methods and the module body. Repeated definitions carry a suffix such
as `[2]` in source order. Record each branch, its disposition and a reason
that specifies the calculation, units, assumptions and applicable paths.
For `mapped` and `pending`, supply the topic's stable method or implementation
ID. Use `pending` for a registered method awaiting a verified work,
`unresolved` when a candidate's identity or claim still needs investigation,
`outside-scope` for a boundary you explicitly exclude, and
`no-independent-claim` for bookkeeping or equivalent delegation.

Classify each call spelling under its lexical owner. Record `reviewed` with
the target and basis, or `unindexed` with the remaining uncertainty.
The example lists `_magnitude → math.fabs` as an unindexed external
implementation. The checked JSON lists these calls separately under
`unindexed_dependencies`. A docstring reference, import, or call in the inventory
earns no credit. Explicit calls in decorators and default values, such as
`@wrap(option)` and `value=make_default()`, appear with their definitions.
Review bare decorator targets such as `@wrap` manually. Operators, opaque
callbacks, dynamically loaded plugins, inlined equations and cache reuse
also need manual inspection. Trace callers and fallback paths, and describe additional gaps in
the branch reason. A green inventory check establishes agreement on listed
symbols, call spellings and reachable catalog scopes. Scientific review and
tests establish what contributed to an accepted result.

**Work through the synthetic contribution.** The files in
`scripts/tests/fixtures/citation-coverage/catalog/demo/` are the complete
direct edits. The finished `works.csl.json` contains the software, theory and
contributor records. In `methods.json`, the definition of doubling stays attached to
`demo.double` as P2 Theory, with Equation 1 as its locator. The contributor
adds a separate implementation work to the CSL array and the following rule
to the rules array. In this fixture Algorithm 2 is supporting credit.

```json
{"scope": "demo.double", "work": "DemoContributor", "category": "Implementation", "priority": "P3", "locator": "Algorithm 2", "evidence": "Implements the doubled branch only"}
```

The fixture's `evaluate` marks the selected branch after computing the result.
Run its two cases in separate explicit collectors. For input −3 the doubled
case returns 6 and observes only `demo.double`. The control returns 3 and
observes only `demo.identity`. Expect P1 DemoSoftware in both, plus P2
DemoTheory and P3 DemoContributor only in the doubled case. The identity
scope keeps its disputed origin pending. Check each case’s observed scope,
reviewed branch and disposition, work set, and locators against the
hand-written expectations in `scripts/tests/citation_inventory_test.py`.
Moving the contributor rule to the project also credits the control and fails
that comparison.

**Refresh after publication.** Initially the family `demo.scaling` has a
pending reason. The test saves the doubled report, edits a temporary copy of
the topic and appends this CSL record.

```json
{"id": "DemoFamily", "type": "article-journal", "title": "Synthetic scaling family", "author": [{"literal": "Demo Family Group"}]}
```

Once the family scope and applicable versions have been reviewed, remove
that scope's `pending` field and add its rule.

```json
{"scope": "demo.scaling", "work": "DemoFamily", "category": "Process", "priority": "P2", "locator": "Section 3", "evidence": "Covers the scaling family in the reviewed release", "since": "0.5.0", "until": "0.6.0"}
```

The executable walkthrough uses the internal contributor resolver
`_runs.refresh(citations.load(saved), catalog)`. Its change report adds
DemoFamily to the original 0.5.0 doubled observation. The contributor and
theory papers retain their own priorities. The unchanged-value control and a
0.6.0 doubled observation receive no family credit. Reloading the original
file still gives its original bibliography. Keep fabricated works in test
fixtures throughout this exercise.

**Investigate a gap.** Start at the equation, coefficient table or algorithm
in the implementation. Follow its references to the primary work, verify the
author order, edition and persistent identifier, then compare the exact page,
equation or section against the branch and units. Check corrections and an
independent account when origins or coefficients disagree. Document search
terms, candidates inspected, rejected alternatives and the precise remaining
question. If a method has no verified work, keep its stable ID and a
`pending` reason in the topic. If another rule already supports a different
claim for that method, keep the verified rule and describe the disputed claim
as a separate unresolved decision in its coverage review. Add a paper after a
reviewer can verify the locator, scope and applicable versions.

---

### 5. Common Commands

Start with the smallest test that demonstrates the change. Run commands
from the checkout root with your development environment active.

| Purpose | Command or instructions |
| --- | --- |
| Import smoke test | `python -m pytest particula/tests/import_test.py -q -Werror` |
| Package tests excluding slow and performance cases | `python -m pytest -Werror -m "not slow and not performance"` |
| Example and tooling tests | [Select the appropriate directory](Feature_Workflow/Details/Add_Unit_Test.md#run-locally) |
| Full package coverage | `python -m pytest --cov=particula --cov-report=term-missing --cov-fail-under=80` |
| Read-only lint and formatting checks | [Ruff commands](Code_Specifications/index.md#code-style-guidelines) |
| Static type checking | `mypy particula/ --ignore-missing-imports` |
| Website build and links | [Check the change](documentation.md#check-the-change) |

With `-Werror`, unexpected warnings fail the run. Inspect the first failing
test or CI log and reproduce it locally. Warp CPU tests need the `gpu`
extra. A skipped CUDA test leaves device behavior unverified. See the
[GPU support guide](../guide/gpu/support.md) for device requirements.

### 6. Release automation

The literal `__version__` in `particula/__init__.py` owns the Python library
version. To prepare a stable release, increase its `MAJOR.MINOR.PATCH` value in
a reviewed PR and update the checkout version in `AGENTS.md`. Merge after the
applicable source, packaging and Conda checks pass. Local edits and PR builds
do not publish anything.

On a push to `uncscode/particula:main`, the **Python CI and releases** workflow compares the previous
and current commit's versions without importing the package. Unchanged versions
do not release; decreases or an unavailable previous version fail explicitly.
Forks and other branches cannot publish. This automation supports stable
three-part versions; prereleases require a separately designed release policy.

For a version increase, the workflow:

1. Runs the Python 3.12–3.14 test matrix, extra slow scientific examples on
   Python 3.12, packaging checks and plugin validation. The `release-plan`
   job builds the wheel and source archive, verifies bundled documentation,
   rebuilds offline and uploads the audited files. The `qualify-candidates`
   jobs check isolated installations from those exact files.
2. Waits for all four checks on the same commit. The publisher downloads the
   verified Python and plugin artifacts from that run and checks their hashes.
   Both artifacts are retained for 30 days. A plugin version bump can publish
   its own release from the same plugin artifact. Manual dispatch runs plugin
   validation without publishing.
3. Creates an annotated `vVERSION` tag at the tested commit and explicitly pushes
   that tag. An existing tag must resolve to the same commit; it is never moved.
4. Publishes a GitHub release with generated notes, Python packages,
   `PYTHON-SHA256SUMS`, the documentation verification report, and the plugin
   archives and their checksums. Existing drafts are not promoted automatically;
   existing assets are verified and never overwritten.
5. Runs the existing PyPI publishing action with `PYPI_API_TOKEN` using the same
   tested Python packages. Identical files may be skipped on a retry, but a
   different existing file with the same name fails the release.

Manually publishing a matching stable library release remains supported.
Plugin tags such as `particula-helper-v0.3.4` are excluded. The workflow invokes
the PyPI action directly because releases created with `GITHUB_TOKEN` do not
trigger another release workflow; see [GitHub's event-trigger rules](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow).
No additional personal access token is needed. Repository rules must allow the
workflow to create the library tags, and the existing PyPI secret must be valid.

If publication fails after creating the tag or GitHub release, use **Re-run failed
jobs** on that run to reuse its already verified artifacts. Inspect the GitHub
and PyPI state before retrying; do not delete/move tags or overwrite packages to
make a run pass. Re-running the entire build can produce different archive bytes,
which the collision checks deliberately reject. If retained artifacts have
expired, investigate and prepare a new version rather than replacing a published
version. Check both the GitHub release assets and the PyPI job before announcing
success. A GitHub release alone does not prove that PyPI upload succeeded.

Conda validation and external feedstock publication remain separate; see
[Conda release checks](../../conda/README.md). These workflows do not merge PRs
or update the external feedstock automatically.

#### Operate the nightly development wheel dry run

**Development wheel dry run** is scheduled for 11 PM Mountain time.
Maintainers can also choose **Run workflow** on upstream `main`. Both
routes use the same gates. The workflow has read-only repository access
and creates no tags, releases or PyPI uploads. To pause it, disable this
workflow in Actions.

1. Use a new run on `uncscode/particula` at the current `main` SHA. All
   push workflows for that SHA must succeed, including lint, documentation
   and Python CI. If a push recorded verified merge queue checks, the
   preview independently checks the queue runs, including all source
   shards and the combined `ci-tests` result, and records both sets of run IDs.
   Skipped jobs alone do not qualify.
   Missing, pending or ambiguous evidence stops the run. Wait for CI and
   dispatch again on current `main`. The workflow checks upstream and CI
   again before retention.
2. The first eligible run builds. Later runs walk consecutive workflow
   numbers backwards to the last verified build, checking original
   attempts even after a rerun. A newer first attempt can be waiting in
   the queue. A cancelled replacement or a skipped manual dispatch off
   main can also appear ahead of the current run. In those two cases
   the job records must show that no work ran. Other newer attempts stop
   selection. Only a successful run and job with successful build,
   verification and upload steps count. A successful
   **Report no change** is a skip. A missing run, incomplete success,
   early artifact loss or broken ancestry stops selection. Inspect the
   original attempts and evidence before repairing any history gap by
   reviewed change. Never reset the history to force a build.
3. Compare the verified ancestor directly to the current tree. Package
   files, packaging and validation tools, the workflow, bundled examples,
   their registry and shipped study inputs qualify, including Markdown
   declared as a study input. Ordinary guide and project README edits,
   site styling and unrelated infrastructure wait for the next eligible
   change. Match package paths from the repository root and respect
   source archive exclusions. Unchanged builds skip even after expiration.
   Check for a version collision before applying the editorial skip.
   Use the actual UTC day. If another commit owns the version or an
   attempt started building and failed or was cancelled, wait for the
   next UTC day and recheck the current head. Never backdate a build.
   A cancelled queue entry with no job or one skipped job with no steps
   leaves the day available. After an earlier gate fails, start a new run
   that day only if the original job explicitly skipped the no-change
   report, build, final CI check and upload. If those records are
   incomplete or inconsistent, wait until the next UTC day.

A single Linux runner uses the commit timestamp for `SOURCE_DATE_EPOCH`
and checks out the selected tooling once. It checks the SHA and clean
state before building and before each Python 3.12–3.14 verification.
Keeping the original pair on one runner avoids intermediate uploads.
Each interpreter receives the same wheel and manifest, plus the digest
captured separately from the build command. Recomputing the expected
digest from a replacement manifest would defeat this check. The only
upload is the wheel, `manifest.json` and `verification.json` after all
three pass. Check the artifact name's manifest SHA-256, the
manifest's wheel hash and the three matching installed results. Confirm
the **whole original run** succeeded. A cancellation or runner failure
after upload can leave an artifact visible on an unsuccessful run.
Disregard it. These CPU checks provide no CUDA qualification.

The workflow requests **30 days** of retention. A listed artifact's
`expires_at` must fall within the upload step shifted forward by 30 days,
allowing one second of timestamp rounding at either end. GitHub's
`expired` flag can lag that time. Early expiration blocks selection.
An empty artifact listing counts as normal expiration only after 30 full
days from upload completion, with no rounding allowance. Expiration
never resets the last verified build.

Keep the exact wheel, manifest and independent digest locally
for as long as restart or remote work might need them. SSH and Slurm
reconciliation and transfers, and Slurm cancellation, can outlast retention.
Keep the old environment until that work settles. Inspect outstanding
attempts before planning a replacement with a fresh ID.

A failed runner loses its temporary files. GitHub **Re-run jobs** is
refused because it cannot resume verification with those bytes. Retry
verification locally only with the saved original pair and independent
digest, using the verify-only command below. Keep `verification.json`
outside the pair. If the bytes are lost, report the missing evidence.
A later eligible build is a new candidate.

#### Recover preview history

A long pause or many skipped nights can leave the last successful job
or its step records unavailable. Do not assume a fixed history lifetime.
Before pausing, and periodically during long stretches of skips, save
the following evidence in durable, access-controlled storage. Archive
the files while they remain available.

- Record the repository, workflow ID and path, run number and ID, event,
  branch, full head SHA, UTC creation time and original attempt number
  (`1`). Save the original run, job and step conclusions, job ID, upload
  start and finish times, and successful push CI run IDs.
- Save the artifact ID, name, archive SHA-256, expiry, original archive
  and separate build-command digest. Verify the archive, manifest and
  wheel hashes and byte counts. Check the recorded `stable_version`,
  `utc_day`, `commit` and `version` against the selected Git revision
  and original UTC day. Confirm the three installed results agree on
  both hashes and identity and that every checkout was clean.
- Preserve consecutive run numbers from that success through the last
  settled attempt, including original outcomes for skips, failures and
  cancellations. Save the same run and job metadata for each. Record
  the highest covered run number and ID as the recovery boundary.

If selection reports a gap, first check access and retry the read for
the indicated run. Inspect the original attempt in Actions. Compare the
saved records with all available upstream records. If history is truly
lost, restore it only through a reviewed change to
`scripts/development_nightly.py` and its tests. There is no reset input.

1. Pin the verified build's four fields, original run identity, artifact
   hashes and recovery boundary in the change. Keep the archived evidence
   available to reviewers. Fetch `main` from `uncscode/particula` and
   run `git merge-base --is-ancestor "$sha" FETCH_HEAD` with the saved
   SHA. Require a zero exit status.
2. Have the selector walk current history back to the boundary plus one,
   checking continuity and all newer outcomes first. Use the saved build
   only at that exact boundary, checking any overlap against the archive.
   Preserve any interrupted build's UTC day and honor a newer verified
   success. Reject conflicting or uncovered records.
3. Test continuity across the boundary, missing or altered evidence,
   ancestry, same-day collisions, unchanged skips and changed inputs.
   Keep the normal planner and current upstream SHA and CI gates. If
   reviewers cannot establish the latest verified success and every
   intervening outcome, leave the workflow paused.

#### Plan a development version offline

From the repository root, import `plan` and `DevelopmentBuild` from
`scripts.development_release`. Supply the literal stable version at the
verified upstream `main` commit, its full lowercase Git SHA and the UTC day
chosen for the build. For example, a first run with `stable_version="0.5.7"`,
`utc_day="2026-12-21"`, `commit=sha` and `successful=[]` returns
`action="build"` and `build.version="0.6.0.dev20261221"`. The target is always
the next minor with patch zero. After `0.6.0` ships, the target becomes
`0.7.0`. The day must be a real `YYYY-MM-DD` date with a year from 1000
through 9999 so all eight digits survive version normalization.

Pass `successful` as a list or tuple of verified successes, oldest first.
After a build succeeds and passes verification, save
`dataclasses.asdict(result.build)` with the evidence. Restore each record
with `DevelopmentBuild(**record)`. All four fields are required, including
the actual development `version`, which the planner checks against the
recorded `stable_version` and `utc_day`. Use an empty history only for a
confirmed first run. Stop if evidence is missing or incomplete.

- `build` proposes a new identity. A plan alone is never a success record.
- Only the latest verified commit can skip. An identical request returns
  `skip_retry`. A later day for that commit returns `skip_unchanged`.
  Both return the latest success without adding a record.
- A different commit claiming the same version raises `ValueError`, even
  after a stable patch increase. Resolve the conflict before retrying.
  A request for a superseded commit fails even on a new day. For example,
  after successful builds of A and then B, requesting A again is a regression.
  Duplicate versions or commits in history, inconsistent identities and
  backwards moves in either stable version or UTC day also fail.

The caller verifies the current upstream revision, UTC date and history
completeness and serializes attempts. For a commit absent from the records,
the caller must check its ancestry against the latest success. The offline
planner performs no lookups, builds or uploads.
Keep the stable version literal and release triggers unchanged.

#### Audit a possible PyPI development release offline

**Publication is disabled.** The design in
`.github/development-publish.yml.disabled` sits outside the workflows
directory. All jobs have false guards and failing placeholders. No job
can mint an identity token or upload anything. No input or repository
variable enables it. A successful preview, offline decision or review
listing gives no permission to publish or yank a release.

Use a reviewed main checkout with full local Git history, Python 3.12+
and `packaging`. Pin the run ID and source SHA independently from the
scheduled upstream event. Manual previews remain useful for testing and
are excluded here. Preserve these inputs together in a trusted directory.

- Save GitHub's workflow response as `workflow.json`, a one-run list
  for the pinned run as `runs.json`, attempt 1 as `attempt.json` and
  that attempt's jobs with steps as `jobs.json`.
- Save all upstream main push runs at that SHA in `push.json` and each
  required workflow's jobs in `push-RUN_ID-jobs.json`. When a push reused
  merge queue results, save the `merge_group` runs for the same SHA as
  `queue.json` and their jobs as `queue-RUN_ID-jobs.json`. Keep GitHub's
  list envelopes with complete counts. Include every page.
- Keep the run's artifact list in `artifacts.json` and the original
  download in `preview.zip`. Keep the API records separate from the
  download. Obtain them independently from GitHub. A self-consistent
  packet from an unknown source proves nothing about its origin.

Push CI can finish while the preview waits or sets up. Require the
push runs and required jobs to have finished by the start of **Select a
tested main commit**. Completions during selection are ambiguous. Keep
the run creation date for versioning and reject selection on another
UTC day. The producer can accept successful push reruns but records
only run IDs. This audit requires first attempts for both push runs and
jobs because reruns can mix job attempts.

Archive the reviewed auditor commit, its dependencies and the full
producer commit with the packet. Keep their Git history and record the
exact revision pair alongside the journal. For later retention checks use a
trusted copy of that reviewed auditor with the matching preview workflow
and source history. If the workflow has changed, recover that compatible
checkout or obtain a reviewed migration before proceeding. Never run
tooling from the downloaded artifact.

Run these commands with the relevant saved evidence for each step.
`inspect` prints the identity for comparison with the journal. The
other modes read a JSON snapshot. The last two also compare a separately
retrieved public file byte for byte with the preserved wheel.

```bash
python -m scripts.development_publish inspect "$packet" "$run_id" "$sha"
python -m scripts.development_publish preflight "$packet" "$run_id" "$sha" --snapshot before.json
python -m scripts.development_publish reconcile "$packet" "$run_id" "$sha" --snapshot after.json --download "$public_wheel"
python -m scripts.development_publish review "$packet" "$run_id" "$sha" --snapshot current.json --download "$public_wheel"
```

Every error stops processing. The commands only read local evidence.
They neither authenticate snapshots nor contact GitHub or PyPI. Use
`scripts/tests/development_publish_test.py` for synthetic input examples.

**Before an attempt.** Supply `as_of` in UTC (for example,
`2028-01-25T10:00:00Z`) and these objects from fresh, trusted records.

- `index` has `project` equal to `particula`, the exact `version`, HTTP
  `status` and `response` from the
  [PyPI version endpoint](https://docs.pypi.org/api/json/#get-a-release).
  Use JSON null for a confirmed 404. A timeout or incomplete response
  leaves the outcome unknown. A matching 200 returns `already_present`
  and stops uploads. Reconcile before crediting this pipeline. A mismatch,
  extra file or yanked release blocks the version.
- `journal` has `identity` matching the complete inspection result and
  `state` equal to `never_attempted` only when an authoritative, durable
  record excludes every previous attempt for that version and filename.
  A 404 alone is insufficient. Never reset uncertain history.
- `capacity` requires exactly six integer fields in bytes. Obtain the
  project's positive `file_limit` and `project_limit`, separate nonnegative
  `active` and `yanked` usage, nonnegative `pending` bytes for all other
  uploads and an explicitly approved positive `stable_reserve`. Missing
  or extra fields stop the check. Resolve stale or ambiguous records at
  the source. The measured wheel must be nonempty and fit the file limit.
  The wheel plus all four budget items must fit the project.
  Unknown or insufficient capacity stops development uploads. Check
  [PyPI storage limits](https://docs.pypi.org/project-management/storage-limits/)
  with the project owner. No limits or reserve have been selected here.

Only a first attempt within the recorded artifact lifetime can produce
`dry_run_only`. A future integration needs a serialized reservation covering
concurrent project uploads and a fresh check after any approval delay.
Record the exact identity and `publisher_run_id` with state `started`
before handing off the bytes. Preserve that journal entry and original
packet beyond Actions retention.

**After recording `started`.** Hold the version until reconciliation,
even if validation fails after writing the journal or the upload times
out. Never rerun `publish` or use **Re-run failed jobs** for recovery.
[Partial reruns](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs)
can reuse earlier validation outputs. The publisher must check its own
attempt number.

If reconciliation is missing, skipped, cancelled or inconclusive, repeat
the read-only checks independently outside the workflow. Recheck the
version endpoint and download the sole wheel if present. Escalate an
absent release to the project owner. Supply the original started journal entry,
updated `as_of` and `index`, and a trusted `publisher` record. That record
must bind the same `identity` and `publisher_run_id` to `attempt` 1,
`repository` `uncscode/particula`, `workflow`
`.github/workflows/development-publish.yml`, `ref` `refs/heads/main` and
`environment` `pypi-development`. Set `verified` to true only after
independent [attestation verification](https://docs.pypi.org/attestations/consuming-attestations/)
and matching the protected deployment and publisher logs. The offline
comparison assumes those checks already ran.

Record the reconciled UTC upload time and evidence separately, preserving
the original `started` journal entry. If visibility lags,
repeat read-only checks. Escalate absent, partial, conflicting or
unverifiable outcomes to the project owner. Never infer success from
the action exit status, retry blindly, replace files, rebuild the same
version or delete anything. Any separately approved recovery needs the
original verified bytes and a fresh capacity check.

**Retention review.** For `current.json`, reuse the original `started`
journal entry and verified `publisher` record. Refresh `as_of` and `index`,
recheck provenance and supply a fresh public wheel download for byte
comparison. Keep the earlier reconciliation evidence separately.
`review_only` lists a canonical pipeline development release at or after
90 elapsed UTC days from the last file upload. This pipeline has exactly
one file. Additional files exclude the entire release. Already yanked,
unrelated and unverifiable releases are excluded. Reconfirm eligibility,
reason and separate authorization before any administrative action.
[PyPI yanking](https://docs.pypi.org/project-management/yanking/)
can preserve exact pins and frees zero storage.

**Decisions before activation.** Review effective quotas, reserve,
journal ownership, recovery procedure and deployment reviewers.
A separate reviewed change and explicit authorization would be needed
for the first publication, recurring uploads and any live retention action.

1. Protect a dedicated [GitHub environment](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments)
   named `pypi-development` with only the `main` branch, no tags, required
   independent review, no self-review and no administrator bypass.
   The [PyPI trust registration](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   for existing project `particula` must match owner `uncscode`, repository
   `particula`, filename `development-publish.yml` and that environment.
   This trust can publish to the project across versions. Enforce the
   development version policy independently.
2. Use the completed preview event only. Follow GitHub's
   [secure use guidance](https://docs.github.com/en/actions/reference/security/secure-use).
   Pin actions by reviewed full commit SHA. Validate with trusted main
   tooling and read-only permissions on a separate runner. Pass only
   the verified wheel as a new immutable same-run artifact with its ID,
   basename, size and SHA-256 transmitted independently.
3. Only the protected publisher would receive
   [job-level `id-token: write`](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
   Check the single regular file against those outputs in a fresh directory.
   No checkout, build, install, artifact execution, source archive,
   stable credentials, tag or Conda action belongs there. Reconcile on
   a separate read-only runner and cover cancellation outside the workflow.

#### Build and test one development wheel

Use a trusted checkout with Git, Python 3.12–3.14, pip, `build` and
`flit_core>=3.12,<4`. The manifest records the imported `build` version.
The offline backend and the source archive audit must load the same Flit
version from the same file. The manifest's `toolchain.pip` records the build
interpreter's pip under `python -I`. The documentation checker can use
`ensurepip` inside its temporary environments if that pip lacks `--python`.
In each disposable environment running `verify`,
install `pip==26.3` with that interpreter. Its pip resolves the installation
profiles and appears as `profile_pip` in the result. The separate smoke
environment uses the pip bundled with Python. With Python 3.13, pip 25.3
raised a resolver assertion on the standard profile's nested extras.

Start only after the checks above return `build`.
The packaging commands derive the version again from the selected commit
and day. They do not check upstream status, CI or previous builds. They
execute the selected revision's backend and test scripts, so only use a
verified commit available in the local Git repository.

Run this one-shot Bash script from the repository root with the planned
SHA and UTC day. Set `PREVIEW_TMPDIR` to an existing absolute path on disk
outside the checkout with space for the export, unpacked archive and
temporary environments. The script directs all temporary files there.
Both preview commands ignore pip configuration files, install destinations
and dependency selection overrides inherited from the shell. They keep
explicit index, proxy, certificate and trusted-host settings supplied
through environment variables. Settings in `pip.conf` are ignored. Use
`PIP_NO_INDEX` and `PIP_FIND_LINKS` for local wheel collections. Nested
installers run without user-site packages or inherited Python import paths.
Prepare the pinned interpreter separately before running the script.

By default the `EXIT` trap removes the candidate even if verification
fails. To keep a copy for retries, first run
`export PREVIEW_SAVE="$PREVIEW_TMPDIR/saved-preview"` in the calling
shell. Choose a new path outside the checkout. The script saves the
candidate and the original digest separately before it starts verification.

```bash
(
set -euo pipefail
sha=${VERIFIED_SHA:?Set VERIFIED_SHA to the planned full commit SHA}
day=2026-12-22                     # replace with the planned UTC day
scratch=$(mktemp -d "${PREVIEW_TMPDIR:?Set PREVIEW_TMPDIR}/preview.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
args=(--commit "$sha" --utc-day "$day" --candidate "$scratch/candidate")
digest=$(python -m scripts.development_package build "${args[@]}")
printf 'Manifest SHA-256 %s\n' "$digest"
cat "$scratch/candidate/manifest.json"
if [[ -n ${PREVIEW_SAVE:-} ]]; then
  mkdir -m 700 -- "$PREVIEW_SAVE"
  cp -R -- "$scratch/candidate" "$PREVIEW_SAVE/candidate"
  printf '%s\n' "$digest" > "$PREVIEW_SAVE/manifest.sha256"
fi
python -m scripts.development_package verify "${args[@]}" \
  --manifest-sha256 "$digest"
)
```

The build changes the version only in a Git export. It checks the source
archive and wheel against the export, verifies the documentation bundle
and rebuilds offline. The source archive is temporary. The new candidate
directory contains exactly one wheel and a JSON manifest with the planned
`build` fields, tool versions, filenames, byte counts, SHA-256 digests and
documentation checks. The command prints the manifest SHA-256.

For a retry or another interpreter, run only the following block with
the original SHA and UTC day. Keep the digest in trusted storage and
transfer it independently of the candidate. Never recompute it from the
received files. Rebuilding can change timestamps and produce different
bytes for the same version.

```bash
(
set -euo pipefail
scratch=$(mktemp -d "${PREVIEW_TMPDIR:?Set PREVIEW_TMPDIR}/verify.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
day=2026-12-22                     # use the original UTC day
digest=$(cat "${PREVIEW_SAVE:?Set PREVIEW_SAVE}/manifest.sha256")
python -m scripts.development_package verify \
  --commit "${VERIFIED_SHA:?Set VERIFIED_SHA}" --utc-day "$day" \
  --candidate "$PREVIEW_SAVE/candidate" --manifest-sha256 "$digest"
)
```

After all consumers finish, remove only the saved preview and its digest.

```bash
rm -- "${PREVIEW_SAVE:?Set PREVIEW_SAVE}/candidate"/particula-*.whl \
  "$PREVIEW_SAVE/candidate/manifest.json" "$PREVIEW_SAVE/manifest.sha256"
rmdir -- "$PREVIEW_SAVE/candidate" "$PREVIEW_SAVE"
unset PREVIEW_SAVE
```

Verification can download dependencies. It installs the audited wheel
outside the checkout, checks pip requirements, configured and observed
citations, all launchers, four water conservation cases and exact disk
restart. The default installation profiles exercise GPU dependencies on
CPU, core and standard. They provide no CUDA qualification. Require a zero
exit status and the final JSON result for each interpreter before recording
success. Investigate failures before retrying and discard any candidate
that fails integrity checks. Neither command publishes a distribution or
modifies stable builds.

### 7. Need Help?

* **Questions:** open a “Discussion” or tag a maintainer in your PR.  
* **Stuck on Git?** Try `git status`, `git restore`, or ask for pairing in the chat.  
* **Broken tests on CI?** Click “Details” next to the failing job; logs usually point to the exact line.

We appreciate every contribution—code, docs, tests, or ideas. Welcome to the **Particula** community! 🎉
