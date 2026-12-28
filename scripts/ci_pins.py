"""Propose and enqueue reviewed CI pins in GitHub Actions."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = "uncscode/particula"
PINS = ".github/ci-constraints.txt"
PREFIX = "automation/ci-pins-"
REQUIRED = {"ci-tests", "ci-lint", "ci-packaging", "ci-docs", "ci-plugins"}


def api(path, **data):
    """Use the runner token without putting credentials on the command line."""
    command = ["gh", "api"]
    if path == "graphql":
        command.append(path)
    else:
        command.append(f"repos/{REPO}/{path}")
    if data:
        command.extend(["--input", "-"])
    result = subprocess.run(  # noqa: S603 - fixed GitHub CLI on the runner
        command,
        input=json.dumps(data) if data else None,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def versions(text):
    """Accept only exact plain package pins, never pip options or URLs."""
    pins = {}
    for line in text.splitlines():
        match = re.fullmatch(
            r"([a-z0-9]+(?:-[a-z0-9]+)*)==([0-9][a-z0-9.+!]*)", line
        )
        if not match or match[1] in pins or match[1] == "particula":
            raise ValueError(
                "Expected a unique external package and exact version"
            )
        pins[match[1]] = match[2]
    if not pins or "numpy" not in pins:
        raise ValueError("Missing scientific dependency pins")
    return pins


def proposal_body(before, after, results, run):
    """Give reviewers the exact test run and a bounded recovery procedure."""
    passed = results == ("success", "success")
    summary = (
        "The proposed versions passed the daily package, example and mypy jobs."
        if passed
        else "Investigate the daily failures before adopting these versions."
    )
    rating = (
        "🟢 After approval and PR checks | 🟢 High"
        if passed
        else "🔴 Deep review | 🔴 Low"
    )
    changes = [
        f"- `{name}` {before.get(name, 'added')} → {after.get(name, 'removed')}"
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]
    return f"""{summary}
Only the CI constraints change. Package requirements stay unchanged.

### Agent assessment

| Human review | Agent confidence | Recoverability |
| --- | --- | --- |
| {rating} | 🟢 High |

[Daily run](https://github.com/{REPO}/actions/runs/{run}) recorded
tests **{results[0]}** and mypy **{results[1]}**. Check the PR and queue
results separately. Revert the constraints commit to restore the prior CI
versions and rerun affected jobs.

### Highlights

{len(changes)} CI dependency changes in `{PINS}`.

<details>
<summary>Version changes</summary>

{chr(10).join(changes)}

</details>
"""


def open_update():
    """Find an existing CI update on this repository, including drafts."""
    page = 1
    while True:
        pulls = api(f"pulls?state=open&base=main&per_page=100&page={page}")
        for pr in pulls:
            head = pr["head"]
            if (
                head["ref"].startswith(PREFIX)
                and (head["repo"] or {}).get("full_name") == REPO
            ):
                return pr
        if len(pulls) < 100:
            return None
        page += 1


def propose():
    """Create a fresh branch without updating or replacing any existing PR."""
    candidate = os.environ["PINS"]
    before = versions(Path(PINS).read_text(encoding="utf-8"))
    after = versions(candidate)
    if before == after:
        return "No version changes"
    existing = open_update()
    if existing:
        return f"Leaving existing update untouched: {existing['html_url']}"

    main = api("git/ref/heads/main")["object"]["sha"]
    if main != os.environ["GITHUB_SHA"]:
        return "main changed during validation. Retry on the next run."
    results = (os.environ["TESTS"], os.environ["MYPY"])
    draft = results != ("success", "success")
    run = os.environ["GITHUB_RUN_ID"]
    tree = api(
        "git/trees",
        base_tree=api(f"git/commits/{main}")["tree"]["sha"],
        tree=[dict(path=PINS, mode="100644", type="blob", content=candidate)],
    )
    head = api(
        "git/commits",
        message="ci: refresh the tested Python dependency versions",
        parents=[main],
        tree=tree["sha"],
    )["sha"]
    kind = "fix" if draft else "update"
    branch = f"{PREFIX}{kind}-{run}-{head}"
    api("git/refs", ref=f"refs/heads/{branch}", sha=head)
    pr = api(
        "pulls",
        base="main",
        head=branch,
        title=(
            "Investigate failures with the latest Python dependencies"
            if draft
            else "Refresh pinned Python dependencies for CI"
        ),
        body=proposal_body(before, after, results, run),
        draft=draft,
    )
    return pr["html_url"]


QUERY = """
query($branch: String!) {
  repository(owner: "uncscode", name: "particula") {
    pullRequests(headRefName: $branch, baseRefName: "main",
                 states: OPEN, first: 2) {
      nodes {
        id number author { __typename login }
        isCrossRepository isDraft headRefOid
        reviewDecision mergeable isInMergeQueue isMergeQueueEnabled
        removals: timelineItems(
          last: 1, itemTypes: [REMOVED_FROM_MERGE_QUEUE_EVENT]
        ) { totalCount }
        reviewThreads(first: 100) {
          pageInfo { hasNextPage } nodes { isResolved }
        }
        latestReviews(first: 100) { nodes { state commit { oid } } }
        commits(last: 1) {
          totalCount
          nodes { commit {
            parents(first: 2) { nodes { oid } }
            statusCheckRollup {
              state
              contexts(first: 100) {
                nodes { ... on CheckRun {
                  name status conclusion checkSuite { app { databaseId } }
                } }
              }
            }
          } }
        }
      }
    }
  }
}
"""


def ready(pr, head, bot):
    """Check the exact approved head, successful Actions gates and blockers."""
    threads = pr["reviewThreads"]
    if (
        pr["headRefOid"] != head
        or pr["isCrossRepository"]
        or pr["isDraft"]
        or pr["isInMergeQueue"]
        or pr["removals"]["totalCount"]
        or not pr["isMergeQueueEnabled"]
        or pr["author"] != {"__typename": "Bot", "login": bot}
        or pr["reviewDecision"] != "APPROVED"
        or pr["mergeable"] != "MERGEABLE"
        or pr["commits"]["totalCount"] != 1
        or threads["pageInfo"]["hasNextPage"]
        or any(not t["isResolved"] for t in threads["nodes"])
        or not any(
            review["state"] == "APPROVED"
            and (review["commit"] or {}).get("oid") == head
            for review in pr["latestReviews"]["nodes"]
        )
    ):
        return False
    checks = pr["commits"]["nodes"][0]["commit"]["statusCheckRollup"]
    if not checks or checks["state"] != "SUCCESS":
        return False
    gates = [
        c
        for c in checks["contexts"]["nodes"]
        if c.get("name") in REQUIRED
        and (c["checkSuite"]["app"] or {}).get("databaseId") == 15368
    ]
    return {c["name"] for c in gates} == REQUIRED and all(
        c["status"] == "COMPLETED" and c["conclusion"] == "SUCCESS"
        for c in gates
    )


def queue():
    """Submit an unchanged, passing bot update to the normal rebase queue."""
    if os.environ.get("GITHUB_EVENT_NAME") == "schedule":
        existing = open_update()
        if not existing:
            return "No open CI update"
        branch = existing["head"]["ref"]
    else:
        branch = os.environ["BRANCH"]
    match = re.fullmatch(PREFIX + r"update-([0-9]+)-([0-9a-f]{40})", branch)
    if not match:
        return "Only untouched updates can be queued automatically"
    run_id, head = match.groups()
    result = api("graphql", query=QUERY, variables={"branch": branch})
    prs = result["data"]["repository"]["pullRequests"]["nodes"]
    if len(prs) != 1 or not ready(prs[0], head, os.environ["BOT"]):
        return "Waiting for an unchanged, approved PR and successful checks"
    pr = prs[0]
    run = api(f"actions/runs/{run_id}")
    commit = pr["commits"]["nodes"][0]["commit"]
    if (
        run["path"] != ".github/workflows/latest-dependencies.yml"
        or run["event"] != "schedule"
        or run["head_branch"] != "main"
        or run["conclusion"] != "success"
        or commit["parents"]["nodes"] != [{"oid": run["head_sha"]}]
    ):
        return "The commit does not match a successful scheduled run"
    files = api(f"pulls/{pr['number']}/files")
    if (
        len(files) != 1
        or files[0]["filename"] != PINS
        or files[0]["status"] != "modified"
    ):
        return "The change extends beyond CI pins"
    api(
        "graphql",
        query="""mutation($input: EnqueuePullRequestInput!) {
          enqueuePullRequest(input: $input) { mergeQueueEntry { id } }
        }""",
        variables={
            "input": {"pullRequestId": pr["id"], "expectedHeadOid": head}
        },
    )
    return f"Queued #{pr['number']} at {head}"


if __name__ == "__main__":
    operation = {"propose": propose, "queue": queue}[sys.argv[1]]
    print(operation())
