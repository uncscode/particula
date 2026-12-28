"""Verify successful merge-group CI before reusing tests on main."""

import json
import os
import re
import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from scripts import release

PYTHONS = ("3.12", "3.13", "3.14")
REQUIRED = {
    "lint.yml": {"lint (ruff)", "lint (mypy)"},
    "documentation.yml": {"study-tables", "build"},
    "pypi.yml": {
        "release-plan",
        "validate",
        *(f"testing ({v})" for v in PYTHONS),
        *(
            f"source-tests ({v}, {suite})"
            for v in PYTHONS
            for suite in (
                "package",
                "execution",
                "examples-and-scripts",
                "remote",
            )
        ),
    },
}
GATES = {
    "lint.yml": {"ci-lint"},
    "documentation.yml": {"ci-docs"},
    "pypi.yml": {"ci-tests", "ci-packaging", "ci-plugins"},
}
PUSH_ONLY = {
    "lint.yml": set(),
    "documentation.yml": {"build"},
    "pypi.yml": {"release-plan", "validate"},
}
MARKER = "Record verified merge queue checks"
# Version changes and changes to the example checker have extra push gates.
FULL_PUSH = (
    *release.VERSION_PATHS.values(),
    "plugins/particula-helper/plugin.json",
    "chemistry_catalog/VERSION",
    "scripts/docs_examples.py",
)


def _success(record: dict) -> bool:
    return record["status"] == "completed" and record["conclusion"] == "success"


def push_requirements(workflow: str, jobs: list[dict]) -> tuple[set[str], bool]:
    """A successful marker requires independent replay of the queue evidence."""
    for job in jobs:
        if _success(job) and any(
            step["name"] == MARKER and _success(step)
            for step in job.get("steps") or []
        ):
            return PUSH_ONLY[workflow] | {job["name"]}, True
    return REQUIRED[workflow], False


def _rows(response: dict, key: str) -> list[dict]:
    rows = response[key]
    count = response["total_count"]
    if (
        not isinstance(rows, list)
        or type(count) is not int
        or len(rows) != count
    ):
        raise ValueError(f"Incomplete {key}")
    return rows


def _verify_jobs(
    workflow: str, run: dict, response: dict, cutoff: datetime | None
) -> None:
    """Check the matrix jobs themselves as well as the five required gates."""
    created = datetime.fromisoformat(run["created_at"])
    updated = datetime.fromisoformat(run["updated_at"])
    if created > updated or (cutoff is not None and updated > cutoff):
        raise ValueError("Inconsistent merge queue timing")
    passed = set()
    for job in _rows(response, "jobs"):
        if job["name"] not in REQUIRED[workflow] | GATES[workflow]:
            continue
        if (
            not _success(job)
            or job["name"] in passed
            or job["head_sha"] != run["head_sha"]
            or job["head_branch"] != run["head_branch"]
            or type(job["run_id"]) is not int
            or job["run_id"] != run["id"]
            or type(job["run_attempt"]) is not int
            or job["run_attempt"] != 1
            or not created
            <= datetime.fromisoformat(job["started_at"])
            <= datetime.fromisoformat(job["completed_at"])
            <= updated
        ):
            raise ValueError(f"Unverified queue job in {workflow}")
        passed.add(job["name"])
    if passed != REQUIRED[workflow] | GATES[workflow]:
        raise ValueError(f"Incomplete queue jobs for {workflow}")


def verified_queue(
    commit: str,
    response: dict,
    load_jobs: Callable[[int], dict],
    *,
    before: str | None = None,
    repo_id: int | None = None,
    cutoff: datetime | None = None,
) -> dict[str, int]:
    """Require one complete, successful main merge group at this exact SHA."""
    evidence = {}
    branch = None
    for run in _rows(response, "workflow_runs"):
        workflow = run["path"].split("/")[-1]
        if workflow not in REQUIRED:
            continue
        key = f"merge_group/{workflow}"
        run_id = run["id"]
        ref = run["head_branch"]
        match = re.fullmatch(
            r"gh-readonly-queue/main/pr-\d+-([0-9a-f]{40})", ref
        )
        if (
            not match
            or (before is not None and match[1] != before)
            or (branch is not None and ref != branch)
            or run["path"] != f".github/workflows/{workflow}"
            or run["event"] != "merge_group"
            or run["head_sha"] != commit
            or run["head_commit"]["id"] != commit
            or type(run["run_attempt"]) is not int
            or run["run_attempt"] != 1
            or type(run_id) is not int
            or run_id <= 0
            or run_id in evidence.values()
            or key in evidence
            or not _success(run)
        ):
            raise ValueError(f"Unverified merge group for {workflow}")
        for field in ("repository", "head_repository"):
            repo = run[field]
            if repo["full_name"] != release.REPOSITORY or (
                repo_id is not None and repo["id"] != repo_id
            ):
                raise ValueError("Wrong merge queue repository")
        branch = ref
        _verify_jobs(workflow, run, load_jobs(run_id), cutoff)
        evidence[key] = run_id
    if len(evidence) != len(REQUIRED):
        raise ValueError("Incomplete merge queue workflows")
    return evidence


def live_evidence(
    commit: str, api: Callable[[str], dict], before: str | None = None
) -> dict[str, int]:
    """Request only merge-group runs, never PR or previous push successes."""
    return verified_queue(
        commit,
        api(f"actions/runs?event=merge_group&head_sha={commit}&per_page=100"),
        lambda run_id: api(f"actions/runs/{run_id}/jobs?per_page=100"),
        before=before,
    )


def _api(path: str) -> dict:
    return json.loads(
        release.command("gh", "api", f"repos/{release.REPOSITORY}/{path}")
    )


def eligible() -> dict[str, int]:
    """Keep full testing on reruns, unusual pushes and release changes."""
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    commit = os.environ["GITHUB_SHA"]
    before = event["before"]
    if (
        os.environ["GITHUB_EVENT_NAME"] != "push"
        or os.environ["GITHUB_REPOSITORY"] != release.REPOSITORY
        or os.environ["GITHUB_REF"] != "refs/heads/main"
        or os.environ["GITHUB_RUN_ATTEMPT"] != "1"
        or event["forced"] is not False
        or event["after"] != commit
        or not re.fullmatch("[0-9a-f]{40}", commit)
        or not re.fullmatch("[0-9a-f]{40}", before)
        or before == "0" * 40
    ):
        return {}
    release.command("git", "merge-base", "--is-ancestor", before, commit)
    if release.command(
        "git",
        "diff",
        "--name-only",
        "--no-renames",
        before,
        commit,
        "--",
        *FULL_PUSH,
    ):
        return {}
    return live_evidence(commit, _api, before)


def main() -> None:
    """Missing history or GitHub data must cost time, never test coverage."""
    try:
        evidence = eligible()
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(
            f"Queue proof unavailable ({type(exc).__name__}). Running full CI."
        )
        return
    if evidence:
        print(f"Verified merge queue runs: {evidence}")
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            print("reuse=true", file=output)


if __name__ == "__main__":
    main()
