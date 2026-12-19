---
name: particula-report
description: "Draft a public GitHub Issue or comment for a Particula correction, documentation problem, debugging report, suspected scientific error or other actionable issue. File only after explicit approval."
---

# Report an actionable Particula issue

**Issues, Discussions, comments and attachments are public** in
`uncscode/particula`. Use synthetic or shareable examples. Remove secrets,
identifying data, private paths and unpublished or restricted research
material before searching or sharing. Follow `../../references/public-feedback.md`
for search, review and submission. Never upload a file to prepare a preview.

Use [Issues](https://github.com/uncscode/particula/issues) when maintainers
can investigate or correct something specific. For an open modeling question
or feedback on an approach, use [particula-discuss](../particula-discuss/SKILL.md).
For local troubleshooting alone use particula-debug. Reporting requires
neither a proven bug nor a fix.

## Prepare the smallest useful report

Read `../../references/issue-report.md` for templates and examples. Search
open and closed Issues, Discussions and relevant PRs by symptom, symbol or
page. Read likely matches. For a duplicate, link the thread and offer a
comment only for new evidence. If a fix exists, explain which versions it
covers and let the researcher decide whether further reporting helps.

- **Simple correction** — use Other issue. Cite the page, section or line,
  current wording, suggested correction and basis. Stop there. Skip environment
  diagnostics and reproductions that do not bear on the correction.
- **Concrete feature request** — use the repository's Feature request fields.
- **Bug, debugging report or scientific concern** — keep the Bug or scientific
  concern headings. Give a symptom-based title. Do not apply a bug label or
  present an unconfirmed concern as a defect.

## Investigate a discrepancy only as far as triage needs

Read `../../references/scientific-practice.md` and `../../references/sources.md`.

1. Establish the intended calculation, observed discrepancy, expected behavior
   and impact. Record the selected interpreter, Particula version, installation
   source or commit and relevant dependencies and device. When execution is
   available, use `../../scripts/doctor.py` locally and extract only relevant
   sanitized details.
2. Compare version-matched docs with installed source, relevant callers and
   nearby tests when available. Use CodeGraph in indexed checkouts or ordinary
   search otherwise. Cite paths and symbols, preferably with commit links.
   A full checkout is optional. Distinguish upstream fixes from installed code.
3. Reduce to a small runnable example where feasible. Check relevant units,
   population measures, assumptions, conservation, convergence, seeds and
   backend support. Preserve the study and environment. Do not silently
   upgrade, switch backends, change research data or patch the library.
4. Separate researcher observations, agent runs, hypotheses and confirmed
   findings. Report commands and outcomes. Mark missing details unknown,
   unavailable searches or source checks not checked, and unrun tests not run.
   If unresolved, identify the next useful diagnostic step.

## Review before posting

Show the exact sanitized title, full Markdown, destination and Issue template
or existing thread URL, and all attachments (or none). For draft-only requests,
stop with copyable Markdown. Otherwise wait for explicit approval of this
exact post, even if asked to file it. Any change requires fresh approval.

After approval, use an authenticated GitHub Issues tool or choose one
matching `gh` command for text only. Use the approved issue number for a comment.

```sh
gh issue create -R uncscode/particula --title "$title" --body-file "$body_file"
```

For a comment on an existing issue, use this command instead.

```sh
gh issue comment "$number" -R uncscode/particula --body-file "$body_file"
```

Verify and return the Issue or comment URL. Check for an existing submission
before retrying an uncertain write. Without write access, give the copyable
draft and [new Issue chooser](https://github.com/uncscode/particula/issues/new/choose)
or existing thread link.
