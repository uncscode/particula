---
name: particula-discuss
description: "Draft a public GitHub Discussion or reply to ask the Particula community general questions, compare modeling choices or implementation approaches, or seek other researchers' experience and feedback. Post only after explicit approval."
---

# Ask the Particula community

**Issues, Discussions, comments and attachments are public** in
`uncscode/particula`. Use synthetic or shareable examples. Remove secrets,
identifying data, private paths and unpublished or restricted research
material before searching or sharing. Follow `../../references/public-feedback.md`
for search, review and submission. Never upload a file to prepare a preview.

Use [Discussions](https://github.com/uncscode/particula/discussions) when
seeking advice, experience or debate. For a specific correction, failing
calculation, suspected scientific error or actionable change, use
[particula-report](../particula-report/SKILL.md). For an explanation in
private, use particula-guide.

## Find the right conversation

Search open and closed Discussions and Issues using public keywords. Read
relevant replies, including accepted answers. Link an existing answer or
propose a focused comment on the matching thread. Avoid duplicates. If the
search is unavailable, mark it not checked.

For a new Discussion, confirm the current category in the
[category chooser](https://github.com/uncscode/particula/discussions/new/choose)
or use this read-only query with authenticated GitHub CLI.

```sh
gh api graphql -f query='query { repository(owner:"uncscode",name:"particula"){ discussionCategories(first:100){nodes{name}} } }' --jq '.data.repository.discussionCategories.nodes[].name'
```

- **Q&A** fits a specific question with a useful answer. Use **General** for
  open comparisons of modeling choices or implementation experience.
- **Feedback** fits experience with existing features. Use **Ideas** for
  early suggestions and **Development Proposals** for design or goal reviews.
- **Show and tell** fits a demonstration and **Particula Publication** fits
  publication ideas and links. Reserve **Announcements** for maintainers
  and **Polls** for an actual vote through the poll form.

If uncertain, propose the closest fit in the draft. Never guess a category
at submission time.

## Copyable template

Separate the title from the body. Include only context that affects the
answer. Label assumptions, proposed work and actual observations distinctly.

```markdown
Title: [What decision or question should the community consider?]

**Question** — [What do you want to know?]
**Context and assumptions** — [Goal, setup, units, constraints, relevant version]
**Alternatives or attempts** — [Options, trade-offs or what you tried and observed]
**Feedback sought** — [Specific experience, criteria, example or reference]
```

## Example for General

This synthetic example asks for experience before any simulations have run.

```markdown
Title: How do you choose bin spacing for a growing aerosol mode?

**Question** — When would you use finer bins near the initial mode?
**Context and assumptions** — I want to track the peak dry diameter during
condensation in a closed box. The synthetic mode starts at 80 nm. I assume
no coagulation or wall losses.
**Alternatives or attempts** — I am considering 60 equal log-width bins
from 10 to 1000 nm or concentrating bins around 80 nm. I haven't run either.
**Feedback sought** — What refinement check has helped you distinguish
physical broadening from numerical spreading as the peak moves?
```

## Review before posting

Show the exact sanitized title, full Markdown, destination and category
or existing thread URL, and all attachments (or none). For draft-only requests,
stop with copyable Markdown. Otherwise wait for explicit approval of this
exact post, even if asked to file it. Any change requires fresh approval.

After approval, check `gh discussion --help` for preview command support.
With authenticated GitHub CLI, choose one text-only action. Use the approved
category name for creation or the existing Discussion URL for a comment.

```sh
gh discussion create -R uncscode/particula --category "$category" --title "$title" --body-file "$body_file"
```

For a comment on an existing discussion, use this command instead.

```sh
gh discussion comment "$thread_url" -R uncscode/particula --body-file "$body_file"
```

Verify and return the Discussion or comment URL. Check for an existing
submission before retrying an uncertain write. If unsupported or unauthorized,
give the copyable draft and [new Discussion chooser](https://github.com/uncscode/particula/discussions/new/choose)
or existing thread link for manual posting. Never substitute an Issue.
