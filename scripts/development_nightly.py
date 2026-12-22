"""Select a tested upstream commit for the read-only development dry run."""

import json
import os
import re
import subprocess
import tomllib
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from pathlib import Path

from scripts import release
from scripts.development_release import DevelopmentBuild, DevelopmentPlan, plan

WORKFLOW = "development-preview.yml"
PYTHONS = ("3.12", "3.13", "3.14")
# Pushes do not run the PR-only ci-* jobs. Require their push equivalents.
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
BUILD = "Build and verify one wheel"
CONFIRM = "Recheck upstream and CI before retention"
UPLOAD = "Retain verified wheel"
SKIP = "Report no change"
PREVIEW_STEPS = (SKIP, BUILD, CONFIRM, UPLOAD)
RETENTION = timedelta(days=30)
TIMESTAMP_ROUNDING = timedelta(seconds=1)


def _api(path: str) -> dict:
    """Use only GET requests and the runner's step-scoped read token."""
    return json.loads(
        release.command("gh", "api", f"repos/{release.REPOSITORY}/{path}")
    )


def _git(*args: str) -> str:
    return release.command("git", "--no-replace-objects", *args)


def checkout(commit: str) -> dict:
    """Reject a different checkout and tracked or injected tool changes."""
    actual = _git("rev-parse", "HEAD")
    if actual != commit or _git("status", "--porcelain", "-uall"):
        raise ValueError("Expected a clean checkout of the selected commit")
    if _git("ls-files", "--others", "--", "scripts"):
        raise ValueError("Unexpected ignored files in the tooling directory")
    return {"commit": actual, "clean": True}


def _upstream(run: dict, workflow: str) -> bool:
    return (
        run["repository"]["full_name"] == release.REPOSITORY
        and run["head_repository"]["full_name"] == release.REPOSITORY
        and run["path"] == f".github/workflows/{workflow}"
    )


def _main(run: dict, workflow: str) -> bool:
    return run["head_branch"] == "main" and _upstream(run, workflow)


def _successful(run: dict) -> bool:
    return run["status"] == "completed" and run["conclusion"] == "success"


def _jobs(path: str) -> list[dict]:
    result = _api(f"{path}/jobs?per_page=100")
    if (
        not isinstance(result["jobs"], list)
        or type(result["total_count"]) is not int
        or len(result["jobs"]) != result["total_count"]
    ):
        raise ValueError("Incomplete job list")
    return result["jobs"]


def checked_head(commit: str) -> dict[str, int]:
    """Require successful main push workflows and the expected source jobs."""
    result = _api(
        f"actions/runs?event=push&branch=main&head_sha={commit}&per_page=100"
    )
    runs = result["workflow_runs"]
    if len(runs) != result["total_count"]:
        raise ValueError("Incomplete CI run list")
    evidence = {}
    for run in runs:
        workflow = run["path"].split("/")[-1]
        if (
            run["event"] != "push"
            or not _main(run, workflow)
            or run["head_sha"] != commit
            or not _successful(run)
            or workflow in evidence
        ):
            raise ValueError(
                f"Missing or ambiguous successful push: {workflow}"
            )
        evidence[workflow] = run["id"]
        if workflow in REQUIRED:
            passed = {
                job["name"]
                for job in _jobs(f"actions/runs/{run['id']}")
                if _successful(job) and job["head_sha"] == commit
            }
            if not REQUIRED[workflow] <= passed:
                raise ValueError(f"Missing required jobs for {workflow}")
    if missing := REQUIRED.keys() - evidence.keys():
        raise ValueError(f"Missing main push CI: {sorted(missing)}")
    if _api("git/ref/heads/main")["object"]["sha"] != commit:
        raise ValueError("Upstream main moved")
    return evidence


def _stable(commit: str) -> str:
    return release.read_version(
        _git("show", f"{commit}:{release.VERSION_PATH}")
    )


def _study_inputs(commit: str) -> set[str]:
    """Study ZIPs can embed scripts and data outside the docs tree."""
    registry = json.loads(_git("show", f"{commit}:website/examples.json"))
    paths = set()
    for study in registry.values():
        if study.get("inputs"):
            paths.update(study["inputs"])
            if launcher := study.get("download_launcher"):
                paths.add(launcher)
                paths.update(study["science_inputs"])
    return paths


def _matches(parts: list[str], pattern: list[str]) -> bool:
    """Match a root-relative Flit glob, including children of matched dirs.

    Match names lexically so deleted inputs count. Python 3.12 Path.match
    uses suffixes for relative patterns and lacks recursive ** matching.
    """
    if not pattern:
        return True
    if pattern[0] == "**":
        return _matches(parts, pattern[1:]) or (
            bool(parts)
            and not parts[0].startswith(".")
            and _matches(parts[1:], pattern)
        )
    return (
        bool(parts)
        and (not parts[0].startswith(".") or pattern[0].startswith("."))
        and fnmatchcase(parts[0], pattern[0])
        and _matches(parts[1:], pattern[1:])
    )


def _inputs_changed(base: str, commit: str) -> bool:
    """Include both sides of renames, backend inputs and bundled study data."""
    names = _git("diff", "--no-renames", "--name-only", "-z", base, commit)
    project = tomllib.loads(_git("show", f"{commit}:pyproject.toml"))
    sdist = project["tool"]["flit"]["sdist"]
    includes = [item.rstrip("/").split("/") for item in sdist["include"]]
    excludes = [item.rstrip("/").split("/") for item in sdist["exclude"]]
    # Prose and site presentation can wait for the next package change.
    fixed = {
        "pyproject.toml",
        "license",
        "_particula_build.py",
        "particula_docs.py",
        "website/examples.json",
        "plugins/particula-helper/scripts/doctor.py",
        "packages/particula-aiomfac/tools/public_probe.py",
        *_study_inputs(commit),
        f".github/workflows/{WORKFLOW}",
        *(
            f"scripts/{tool}.py"
            for tool in (
                "study_downloads",
                "check_doc_bundle",
                "check_install_profiles",
                "check_cpu_install",
                "run_release_tests",
                "check_development_install",
                "development_package",
                "development_release",
                "release",
                "development_nightly",
                "development_matrix",
            )
        ),
    }
    for path in names.split("\0"):
        if path in fixed:
            return True
        parts = path.split("/")
        if any(_matches(parts, pattern) for pattern in excludes):
            continue
        if path.startswith("particula/"):
            return True
        if path.endswith((".md", ".rst")):
            continue
        if path.startswith(("scripts/", "conda/", "examples_tests/")):
            continue
        if any(_matches(parts, pattern) for pattern in includes):
            return True
    return False


def _day(run: dict) -> str:
    return (
        datetime.fromisoformat(run["created_at"])
        .astimezone(UTC)
        .date()
        .isoformat()
    )


def _untouched(run: dict) -> bool:
    """Exclude newer attempts only when they cannot have built a wheel."""
    if not _upstream(run, WORKFLOW) or run["run_attempt"] != 1:
        return False
    main = run["head_branch"] == "main"
    if not run["head_branch"] or (
        run["event"] != "workflow_dispatch"
        and not (main and run["event"] == "schedule")
    ):
        return False
    # Workflow concurrency applies before the job's main-only guard.
    if run["status"] in ("queued", "pending", "requested", "waiting"):
        return run["conclusion"] is None
    # A newer dispatch can replace the single pending run on either ref.
    if run["status"] != "completed" or not (
        run["conclusion"] == "cancelled"
        or (not main and run["conclusion"] == "skipped")
    ):
        return False
    jobs = _jobs(f"actions/runs/{run['id']}/attempts/1")
    return _original_job(run, jobs) is None


def _original_job(run: dict, jobs: list[dict]) -> dict | None:
    """Distinguish an untouched queue entry from a job with lost steps."""
    if not jobs:
        return None
    if len(jobs) != 1:
        raise _history_error(
            run["run_number"], "expected one original preview job"
        )
    (job,) = jobs
    if (
        job.get("name") != "preview"
        or job.get("run_id") != run["id"]
        or job.get("run_attempt") != 1
        or job.get("head_sha") != run["head_sha"]
        or job.get("status") != "completed"
    ):
        raise _history_error(run["run_number"], "inconsistent original job")
    if job.get("conclusion") == "skipped" and job.get("steps") == []:
        return None
    return job


def _history_error(number: int, detail: str) -> ValueError:
    return ValueError(
        f"Preview history blocked at run #{number} ({detail}). "
        "Check the original attempt and follow Recover preview history "
        "in docs/contribute/CONTRIBUTING.md. Do not reset the history."
    )


def _runs(number: int) -> Iterator[dict]:
    """Walk consecutive numbers, yielding only the current run and older."""
    if number < 1:
        raise ValueError("Invalid run number")
    page = 1
    expected = None
    while expected != 0:
        runs = _api(
            f"actions/workflows/{WORKFLOW}/runs?per_page=100&page={page}"
        )["workflow_runs"]
        if not runs:
            raise _history_error(expected or number, "missing workflow run")
        for run in sorted(runs, key=lambda r: r["run_number"], reverse=True):
            if expected is None:
                expected = max(number, run["run_number"])
            if run["run_number"] != expected:
                raise _history_error(
                    expected, f"out of order, found #{run['run_number']}"
                )
            expected -= 1
            if run["run_number"] > number:
                if not _untouched(run):
                    raise ValueError("Unexpected newer preview attempt")
                continue
            yield run
        page += 1


def _previous_runs(commit: str, day: str) -> Iterator[dict]:
    """Use the original conclusion even after a GitHub rerun."""
    runs = _runs(int(os.environ["GITHUB_RUN_NUMBER"]))
    current = next(runs)
    if (
        not _main(current, WORKFLOW)
        or current["id"] != int(os.environ["GITHUB_RUN_ID"])
        or current["head_sha"] != commit
        or current["event"] != os.environ["GITHUB_EVENT_NAME"]
        or current["run_attempt"] != 1
        or _day(current) != day
    ):
        raise ValueError("Current run identity or UTC day changed")
    for run in runs:
        if run["head_branch"] != "main":
            continue
        if run["run_attempt"] != 1:
            first = _api(f"actions/runs/{run['id']}/attempts/1")
            if first["id"] != run["id"] or first["head_sha"] != run["head_sha"]:
                raise ValueError("Wrong original attempt")
            run = first
        if (
            not _main(run, WORKFLOW)
            or run["event"] not in ("schedule", "workflow_dispatch")
            or run["status"] != "completed"
            or run["conclusion"]
            not in (
                "success",
                "failure",
                "cancelled",
                "timed_out",
                "startup_failure",
            )
            or run["run_attempt"] != 1
            or _day(run) > day
        ):
            raise ValueError("Unresolved preview attempt")
        day = _day(run)
        yield run


def _preview_steps(number: int, job: dict) -> dict[str, dict]:
    """Require each decision step exactly once in a completed job."""
    records = job.get("steps")
    if not isinstance(records, list):
        raise _history_error(number, "missing preview steps")
    steps = {}
    for step in records:
        name = step.get("name")
        if name not in PREVIEW_STEPS:
            continue
        if name in steps or step.get("status") != "completed":
            raise _history_error(number, "duplicate or unfinished preview step")
        steps[name] = step
    if len(steps) != len(PREVIEW_STEPS):
        raise _history_error(number, "missing preview steps")
    return steps


def _verified_upload(run: dict, today: str) -> dict | None:
    """A finalized upload alone is never a successful preview."""
    if not _successful(run) and _day(run) < today:
        return None
    number = run["run_number"]
    try:
        jobs = _jobs(f"actions/runs/{run['id']}/attempts/1")
    except (subprocess.CalledProcessError, KeyError, ValueError) as error:
        raise _history_error(number, "cannot read original jobs") from error
    job = _original_job(run, jobs)
    if job is None:
        if run["conclusion"] == "cancelled":
            return None
        raise _history_error(number, "missing original preview job")
    if job.get("conclusion") != run["conclusion"]:
        raise _history_error(number, "inconsistent original job result")

    steps = _preview_steps(number, job)
    outcome = tuple(steps[key].get("conclusion") for key in PREVIEW_STEPS)
    if not _successful(run):
        # A failed gate can be retried today only with explicit skips.
        if outcome == ("skipped",) * len(PREVIEW_STEPS):
            return None
        raise ValueError("Interrupted candidate. Wait for another UTC day")
    if outcome == ("skipped", "success", "success", "success"):
        return steps[UPLOAD]
    if outcome == ("success", "skipped", "skipped", "skipped"):
        return None
    raise _history_error(number, "inconsistent preview step results")


def _check_artifact(
    run: dict, build: DevelopmentBuild, now: datetime | None, upload: dict
) -> None:
    """Use the reported expiry or wait the full retention since upload."""
    created = datetime.fromisoformat(run["created_at"])
    if not upload.get("started_at") or not upload.get("completed_at"):
        raise _history_error(run["run_number"], "missing upload timestamps")
    started = datetime.fromisoformat(upload["started_at"])
    finished = datetime.fromisoformat(upload["completed_at"])
    data = _api(f"actions/runs/{run['id']}/artifacts")
    # Sample after the request, which can cross the expiration instant.
    now = now or datetime.now(UTC)
    if not created <= started <= finished <= now:
        raise ValueError("Invalid preview upload timing")
    if type(data["total_count"]) is not int:
        raise ValueError("Invalid artifact count")
    if data["total_count"] == 0 and data["artifacts"] == []:
        if now < finished + RETENTION:
            raise ValueError("Preview artifact missing before retention ended")
        print("Retention elapsed. A verification retry needs saved bytes.")
        return
    if data["total_count"] != 1 or len(data["artifacts"]) != 1:
        raise ValueError("Expected one retained preview artifact")
    (artifact,) = data["artifacts"]
    # Only the listed timestamps get a second of rounding at either end.
    # The remote flag can lag expiry. An early positive is still a loss.
    expires = datetime.fromisoformat(artifact["expires_at"])
    earliest = started + RETENTION - TIMESTAMP_ROUNDING
    latest = finished + RETENTION + TIMESTAMP_ROUNDING
    if (
        not earliest <= expires <= latest
        or not isinstance(artifact["expired"], bool)
        or (artifact["expired"] and now < expires)
        or artifact["workflow_run"]["head_sha"] != build.commit
        or artifact["workflow_run"]["id"] != run["id"]
        or not re.fullmatch(
            rf"preview-{re.escape(build.version)}-[a-f0-9]{{64}}",
            artifact["name"],
        )
        or not re.fullmatch(r"sha256:[a-f0-9]{64}", artifact["digest"])
    ):
        raise ValueError("Lost or invalid preview artifact")
    if now >= expires:
        print("Retention elapsed. A verification retry needs saved bytes.")


def select(now: datetime | None = None) -> DevelopmentPlan:
    """Use the latest verified ancestor as the planner's history checkpoint."""
    env = os.environ
    if (
        env["GITHUB_REPOSITORY"] != release.REPOSITORY
        or env["GITHUB_REF"] != "refs/heads/main"
        or env["GITHUB_EVENT_NAME"] not in ("schedule", "workflow_dispatch")
        or env["GITHUB_RUN_ATTEMPT"] != "1"
    ):
        raise ValueError("Expected a new upstream main dry run")
    commit = env["GITHUB_SHA"]
    checkout(commit)
    day = (now or datetime.now(UTC)).astimezone(UTC).date().isoformat()
    history = []
    for run in _previous_runs(commit, day):
        if upload := _verified_upload(run, day):
            base = run["head_sha"]
            if (
                not re.fullmatch("[0-9a-f]{40}", base)
                or _git("merge-base", base, commit) != base
            ):
                raise ValueError("Latest verified build is not an ancestor")
            previous = plan(
                stable_version=_stable(base),
                utc_day=_day(run),
                commit=base,
                successful=[],
            ).build
            _check_artifact(run, previous, now, upload)
            history.append(previous)
            break
    decision = plan(
        stable_version=_stable(commit),
        utc_day=day,
        commit=commit,
        successful=history,
    )
    if (
        decision.action == "build"
        and history
        and not _inputs_changed(history[-1].commit, commit)
    ):
        return DevelopmentPlan("skip_unchanged", history[-1])
    return decision


def main() -> None:
    """Gate both candidate creation and final retention on live CI."""
    commit = os.environ["GITHUB_SHA"]
    checkout(commit)
    evidence = checked_head(commit)
    work = Path(os.environ["RUNNER_TEMP"])
    selection = work / "selection.json"
    if os.environ.get("CONFIRM_PREVIEW"):
        if evidence != json.loads(selection.read_text())["ci"]:
            raise ValueError("CI changed during verification")
        return
    decision = select()
    print(decision)
    if decision.action == "build":
        selection.write_text(
            json.dumps(
                {
                    "ci": evidence,
                    "day": decision.build.utc_day,
                    "commit": commit,
                }
            )
        )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"action={decision.action}", file=output)


if __name__ == "__main__":
    main()
