"""Offline Actions fixtures for development wheel selection and retention."""

import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from itertools import product

import pytest
import yaml
from scripts import development_nightly as nightly
from scripts import release

NOW = datetime(2026, 12, 22, 8, 37, tzinfo=UTC)
SHA = "a" * 40
OLD = "b" * 40
ROOT = release.ROOT


def _run(number, commit=SHA, **fields):
    return {
        "id": 100 + number,
        "run_number": number,
        "run_attempt": 1,
        "path": f".github/workflows/{nightly.WORKFLOW}",
        "event": "schedule",
        "repository": {"full_name": "uncscode/particula"},
        "head_repository": {"full_name": "uncscode/particula"},
        "head_branch": "main",
        "head_sha": commit,
        "created_at": NOW.isoformat(),
        "status": "completed",
        "conclusion": "success",
        **fields,
    }


def _jobs(jobs):
    return {"jobs": jobs, "total_count": len(jobs)}


def _job(run, build="success", upload="success", skip="skipped"):
    return {
        "name": "preview",
        "status": "completed",
        "conclusion": run["conclusion"],
        "head_sha": run["head_sha"],
        "run_id": run["id"],
        "run_attempt": 1,
        "steps": [
            {"name": nightly.BUILD, "status": "completed", "conclusion": build},
            {
                "name": nightly.UPLOAD,
                "status": "completed",
                "conclusion": upload,
                "started_at": run["created_at"],
                "completed_at": run["created_at"],
            },
            {"name": nightly.SKIP, "status": "completed", "conclusion": skip},
            {
                "name": nightly.CONFIRM,
                "status": "completed",
                "conclusion": "success" if build == "success" else "skipped",
            },
        ],
    }


@pytest.fixture
def api(monkeypatch):
    """Reject any undeclared API request, including unfiltered CI queries."""
    data: dict[str, dict] = {}
    monkeypatch.setattr(nightly, "_api", data.__getitem__)
    for name, value in {
        "GITHUB_SHA": SHA,
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_REPOSITORY": release.REPOSITORY,
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_EVENT_NAME": "schedule",
        "GITHUB_RUN_ID": "101",
        "GITHUB_RUN_NUMBER": "1",
    }.items():
        monkeypatch.setenv(name, value)
    return data


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing",
        "failed",
        "wrong-job",
        "skipped",
        "pending",
        "stale",
        "wrong-ref",
        "manual",
        "fork",
        "incomplete",
        "duplicate",
    ],
)
def test_exact_push_ci(api, fault):
    """Only complete successful upstream push checks can authorize retention."""
    runs = []
    for index, (workflow, required) in enumerate(nightly.REQUIRED.items()):
        run = _run(index, event="push", path=f".github/workflows/{workflow}")
        runs.append(run)
        jobs = [
            dict(
                name=name,
                status="completed",
                conclusion="success",
                head_sha=SHA,
            )
            for name in sorted(required)
        ]
        api[f"actions/runs/{run['id']}/jobs?per_page=100"] = _jobs(jobs)
    if fault == "missing":
        runs.pop()
    if fault == "duplicate":
        runs.append(run)
    run.update(
        {
            "failed": {"conclusion": "failure"},
            "pending": {"status": "in_progress"},
            "wrong-ref": {"head_branch": "topic"},
            "manual": {"event": "workflow_dispatch"},
            "fork": {"head_repository": {"full_name": "fork/particula"}},
        }.get(fault, {})
    )
    if fault == "skipped":
        jobs[0]["conclusion"] = "skipped"
    if fault == "wrong-job":
        jobs[0]["head_sha"] = OLD
    api[f"actions/runs?event=push&branch=main&head_sha={SHA}&per_page=100"] = {
        "total_count": len(runs) + (fault == "incomplete"),
        "workflow_runs": runs,
    }
    api["git/ref/heads/main"] = {
        "object": {"sha": OLD if fault == "stale" else SHA}
    }
    if fault:
        with pytest.raises(ValueError):
            nightly.checked_head(SHA)
    else:
        assert nightly.checked_head(SHA) == {
            "lint.yml": 100,
            "documentation.yml": 101,
            "pypi.yml": 102,
        }


@pytest.fixture
def history(api, monkeypatch):
    """Create original attempts with job records independent of artifact life."""
    monkeypatch.setattr(nightly, "checkout", lambda sha: None)
    monkeypatch.setattr(nightly, "_stable", lambda sha: "0.5.0")
    monkeypatch.setattr(nightly, "_git", lambda *args: OLD)
    monkeypatch.setattr(nightly, "_inputs_changed", lambda *args: True)

    def install(*previous):
        number = len(previous) + 1
        current = _run(number, status="in_progress", conclusion=None)
        monkeypatch.setenv("GITHUB_RUN_NUMBER", str(number))
        monkeypatch.setenv("GITHUB_RUN_ID", str(current["id"]))
        api[
            f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page=1"
        ] = {
            "workflow_runs": [*previous, current],
        }
        for run in previous:
            prefix = f"actions/runs/{run['id']}"
            api[f"{prefix}/attempts/1/jobs?per_page=100"] = _jobs([_job(run)])
            api[f"{prefix}/artifacts"] = {
                "total_count": 1,
                "artifacts": [
                    {
                        "name": "preview-0.6.0.dev"
                        + run["created_at"][:10].replace("-", "")
                        + "-"
                        + "1" * 64,
                        "expired": False,
                        "expires_at": (
                            datetime.fromisoformat(run["created_at"])
                            + timedelta(days=30)
                        ).isoformat(),
                        "digest": "sha256:" + "2" * 64,
                        "workflow_run": run,
                    }
                ],
            }
        return current

    return install


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("GITHUB_REPOSITORY", "fork/particula"),
        ("GITHUB_REF", "refs/tags/main"),
        ("GITHUB_REF", "refs/heads/feature"),
        ("GITHUB_EVENT_NAME", "pull_request"),
        ("GITHUB_RUN_ATTEMPT", "2"),
    ],
)
def test_guard(history, monkeypatch, key, value):
    """Refuse forks, wrong refs, wrong events and GitHub reruns."""
    history()
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="upstream main"):
        nightly.select(NOW)


def test_first_and_manual(history, monkeypatch):
    """Require current run evidence even for a first manual dispatch."""
    current = history()
    assert nightly.select(NOW).action == "build"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    current["event"] = "workflow_dispatch"
    assert nightly.select(NOW).action == "build"
    current["created_at"] = "2026-12-21T23:59:59Z"
    with pytest.raises(ValueError, match="UTC day"):
        nightly.select(NOW)


def test_last_success_after_skip_and_failure(history, api, monkeypatch):
    """Ignore skips, failed jobs and cancelled runs even with an upload."""
    old = "2026-12-21T08:37:00Z"
    history(
        _run(1, OLD, created_at=old),
        _run(2, created_at=old, conclusion="failure"),
        _run(3, created_at=old, conclusion="cancelled"),
        _run(4),
    )
    api["actions/runs/104/attempts/1/jobs?per_page=100"] = _jobs(
        [_job(_run(4), "skipped", "skipped", "success")]
    )
    assert nightly.select(NOW).action == "build"
    monkeypatch.setattr(nightly, "_inputs_changed", lambda *args: False)
    assert nightly.select(NOW).build.commit == OLD
    monkeypatch.setattr(nightly, "_git", lambda *args: SHA)
    with pytest.raises(ValueError, match="ancestor"):
        nightly.select(NOW)


@pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out"])
def test_interrupted_attempt(history, api, conclusion):
    """Reserve the day even when cancellation follows a successful upload."""
    previous = _run(1, conclusion=conclusion)
    history(previous)
    with pytest.raises(ValueError, match="Interrupted"):
        nightly.select(NOW)
    job = _job(previous, "failure", "skipped")
    api["actions/runs/101/attempts/1/jobs?per_page=100"] = _jobs([job])
    steps = job["steps"]
    for missing in (0, 1, len(steps)):
        job["steps"] = steps[missing:]
        with pytest.raises(ValueError):
            nightly.select(NOW)
    # An earlier gate failed and GitHub explicitly skipped all later work.
    job["steps"] = _job(previous, "skipped", "skipped")["steps"]
    job["steps"].insert(
        0,
        {
            "name": "Select a tested main commit",
            "status": "completed",
            "conclusion": conclusion,
        },
    )
    assert nightly.select(NOW).action == "build"


@pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out"])
def test_unstarted_attempt(history, api, conclusion):
    """Only cancellations can have no job or a provably skipped job."""
    previous = _run(1, conclusion=conclusion)
    history(previous)
    skipped = dict(_job(previous), conclusion="skipped", steps=[])
    path = "actions/runs/101/attempts/1/jobs?per_page=100"
    for jobs in ([], [skipped]):
        api[path] = _jobs(jobs)
        if conclusion == "cancelled":
            assert nightly.select(NOW).action == "build"
        else:
            with pytest.raises(ValueError):
                nightly.select(NOW)
    for field, value in (("run_id", 1), ("head_sha", OLD), ("steps", None)):
        api[path] = _jobs([{**skipped, field: value}])
        with pytest.raises(ValueError):
            nightly.select(NOW)
    previous["created_at"] = "2026-12-21T23:59:59Z"
    del api[path]
    assert nightly.select(NOW).action == "build"


@pytest.mark.parametrize(
    "change",
    [
        {"run_attempt": 2},
        {"run_id": 42},
        {"head_sha": OLD},
        {"status": "in_progress"},
        {"name": "other"},
        {"conclusion": "success"},
        {"conclusion": "skipped"},
        {"steps": None},
    ],
)
def test_failed_job_identity(history, api, change):
    """A skip must belong to the completed original job for this run."""
    previous = _run(1, conclusion="failure")
    history(previous)
    job = _job(previous, "skipped", "skipped")
    path = "actions/runs/101/attempts/1/jobs?per_page=100"
    api[path] = _jobs([{**job, **change}])
    with pytest.raises(ValueError):
        nightly.select(NOW)


def test_ambiguous_prebuild_failure(history, api):
    """Require one complete job with no contradictory post-build signals."""
    previous = _run(1, conclusion="cancelled")
    history(previous)
    job = _job(previous, "skipped", "skipped")
    path = "actions/runs/101/attempts/1/jobs?per_page=100"
    api[path] = _jobs([job, job])
    with pytest.raises(ValueError):
        nightly.select(NOW)
    steps = job["steps"]
    for index, step in enumerate(steps):
        others = steps[:index] + steps[index + 1 :]
        for evidence in (
            others,
            [*steps, step],
            [*others, dict(step, status="in_progress")],
            [*others, dict(step, conclusion=None)],
            [*others, dict(step, conclusion="success")],
        ):
            api[path] = _jobs([dict(job, steps=evidence)])
            with pytest.raises(ValueError):
                nightly.select(NOW)


def test_rerun_cannot_hide_original_success(history, api):
    """Do not trust the most recent rerun's replacement conclusion."""
    history(_run(1, OLD, run_attempt=2, conclusion="failure"))
    original = _run(1, OLD)
    api["actions/runs/101/attempts/1"] = original
    api["actions/runs/101/attempts/1/jobs?per_page=100"] = _jobs(
        [_job(original)]
    )
    with pytest.raises(ValueError, match="another commit"):
        nightly.select(NOW)


def test_editorial_change_cannot_bypass_collision(history, monkeypatch):
    """An already claimed version is checked before the input filter."""
    history(_run(1, OLD))
    monkeypatch.setattr(nightly, "_inputs_changed", lambda *args: False)
    with pytest.raises(ValueError, match="another commit"):
        nightly.select(NOW)


def test_replay_and_expiration(history, api, monkeypatch):
    """Expired files neither reset the checkpoint nor permit rebuilding."""
    monkeypatch.setattr(nightly, "_git", lambda *args: SHA)
    history(_run(1))
    assert nightly.select(NOW).action == "skip_retry"
    history(_run(1, created_at="2026-10-10T12:00:00Z"))
    api["actions/runs/101/artifacts"] = {"total_count": 0, "artifacts": []}
    assert nightly.select(NOW).action == "skip_unchanged"


@pytest.fixture
def retention(history, api, monkeypatch):
    """A 43-minute run whose upload took two seconds."""
    monkeypatch.setattr(nightly, "_git", lambda *args: SHA)
    current = history(_run(1))
    current["created_at"] = "2027-01-21T08:37:00Z"
    job = api["actions/runs/101/attempts/1/jobs?per_page=100"]["jobs"][0]
    upload = job["steps"][1]
    upload.update(
        started_at="2026-12-22T09:19:58Z", completed_at="2026-12-22T09:20:00Z"
    )
    data = api["actions/runs/101/artifacts"]
    data["artifacts"][0]["expires_at"] = "2027-01-21T09:19:58Z"
    return data, upload


def test_missing_artifact_waits_for_upload_boundary(retention):
    """A missing file on day 30 is early loss until upload completion + 30d."""
    data, _ = retention
    data.update(total_count=0, artifacts=[])
    boundary = datetime(2027, 1, 21, 9, 20, tzinfo=UTC)
    for early in (
        boundary - timedelta(minutes=30),
        boundary - timedelta(seconds=1),
        boundary - timedelta(microseconds=1),
    ):
        with pytest.raises(ValueError):
            nightly.select(early)
    assert nightly.select(boundary).action == "skip_unchanged"
    data["total_count"] = 1
    with pytest.raises(ValueError):
        nightly.select(boundary)


@pytest.mark.parametrize("offset", [-1, 0, 3])
def test_listed_artifact_rounding_and_late_flag(retention, offset):
    """Bound both ends of a two-second upload to one second of rounding."""
    data, upload = retention
    artifact = data["artifacts"][0]
    upload_start = datetime.fromisoformat(upload["started_at"])
    expiry = upload_start + timedelta(days=30, seconds=offset)
    artifact["expires_at"] = expiry.isoformat()
    assert (
        nightly.select(expiry - timedelta(seconds=1)).action == "skip_unchanged"
    )
    later = expiry + timedelta(minutes=1)
    assert nightly.select(later).action == "skip_unchanged"
    artifact["workflow_run"] = {"head_sha": OLD, "id": 101}
    with pytest.raises(ValueError):
        nightly.select(later)


@pytest.mark.parametrize("offset", [-2, 4])
def test_listed_artifact_outside_rounding_window(retention, offset):
    """Reject expiry outside the upload window even for a valid digest."""
    data, upload = retention
    start = datetime.fromisoformat(upload["started_at"])
    artifact = data["artifacts"][0]
    expiry = start + timedelta(days=30, seconds=offset)
    artifact["expires_at"] = expiry.isoformat()
    with pytest.raises(ValueError):
        nightly.select(expiry - timedelta(seconds=1))


def test_expiry_crossed_during_lookup(retention, api, monkeypatch):
    """A request begun before expiration can return a valid expired record."""
    data, _ = retention
    artifact = data["artifacts"][0]
    artifact["expired"] = True
    expiry = datetime.fromisoformat(artifact["expires_at"])
    instant = expiry - timedelta(seconds=1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)

    def request(path):
        nonlocal instant
        if path.endswith("/artifacts"):
            instant = expiry
        return api[path]

    monkeypatch.setattr(nightly, "datetime", Clock)
    monkeypatch.setattr(nightly, "_api", request)
    assert nightly.select().action == "skip_unchanged"


def test_reported_expiry_inside_upload_window(retention):
    """Prefer the exact expiry while GitHub still lists the artifact."""
    data, _ = retention
    artifact = data["artifacts"][0]
    expiry = datetime.fromisoformat(artifact["expires_at"])
    before = expiry - timedelta(seconds=1)
    assert nightly.select(before).action == "skip_unchanged"
    artifact["expired"] = True
    with pytest.raises(ValueError):
        nightly.select(before)
    assert nightly.select(expiry).action == "skip_unchanged"
    artifact["digest"] = "bad"
    with pytest.raises(ValueError):
        nightly.select(expiry)


@pytest.mark.parametrize(
    "field,value",
    [
        ("expires_at", "2027-01-21T08:37:00Z"),
        ("expires_at", "2027-01-23T09:20:00Z"),
        ("expired", 1),
        ("expired", "true"),
        ("expired", None),
        ("completed_at", "2026-12-22T08:37:00Z"),
        ("started_at", "2026-12-21T08:37:00Z"),
    ],
)
def test_contradictory_expiry_evidence(retention, field, value):
    """Never use stale, reversed or inconsistent metadata as expiry proof."""
    data, upload = retention
    artifact = data["artifacts"][0]
    artifact["expired"] = True
    target = upload if field in upload else artifact
    target[field] = value
    with pytest.raises(ValueError):
        nightly.select(datetime(2027, 1, 21, 9, 21, tzinfo=UTC))


@pytest.mark.parametrize(
    "fault",
    [
        "gap",
        "incomplete",
        "fork",
        "pending",
        "missing",
        "expired",
        "artifact",
        "partial",
        "wrong-attempt",
        "job",
        "empty",
        "date",
        "current",
    ],
)
def test_invalid_history_fails_closed(history, api, fault):
    """Reject gaps or invalid evidence instead of treating them as first use."""
    previous = _run(1, OLD, created_at="2026-12-21T08:37:00Z")
    current = history(previous)
    artifact = api["actions/runs/101/artifacts"]
    jobs = api["actions/runs/101/attempts/1/jobs?per_page=100"]
    previous.update(
        {
            "gap": {"run_number": 0},
            "fork": {"repository": {"full_name": "fork/particula"}},
            "pending": {"status": "queued"},
            "date": {"created_at": "2026-12-23T00:00:00Z"},
        }.get(fault, {})
    )
    if fault == "incomplete":
        jobs["total_count"] += 1
    if fault == "missing":
        artifact["artifacts"].clear()
    if fault == "expired":
        artifact["artifacts"][0]["expired"] = True
    if fault == "artifact":
        artifact["artifacts"][0]["name"] = "unrelated"
    if fault == "partial":
        jobs["jobs"][0]["steps"][1]["conclusion"] = "failure"
    if fault == "wrong-attempt":
        jobs["jobs"][0]["run_attempt"] = 2
    if fault == "job":
        jobs["jobs"][0]["conclusion"] = "cancelled"
    if fault == "empty":
        api[f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page=1"][
            "workflow_runs"
        ] = []
    if fault == "current":
        current["head_sha"] = OLD
    with pytest.raises(ValueError):
        nightly.select(NOW)


@pytest.mark.parametrize(
    "status", ["queued", "pending", "requested", "waiting"]
)
def test_newer_waiting_run(history, api, monkeypatch, status):
    """A later dispatch waiting on concurrency cannot displace our history."""
    monkeypatch.setattr(nightly, "_git", lambda *args: SHA)
    history(_run(1))
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page=1"
    api[path]["workflow_runs"].insert(
        0, _run(3, status=status, conclusion=None)
    )
    assert nightly.select(NOW).action == "skip_retry"


@pytest.mark.parametrize(
    "status", ["pending", "queued", "waiting", "requested"]
)
def test_pending_manual_dispatch_off_main(history, api, status):
    """A pending or displaced topic dispatch never selects its own commit."""
    history()
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page=1"
    other = _run(
        2,
        OLD,
        head_branch="topic",
        event="workflow_dispatch",
        status=status,
        conclusion=None,
    )
    api[path]["workflow_runs"].insert(0, other)
    assert nightly.select(NOW).build.commit == SHA
    other["conclusion"] = "cancelled"
    with pytest.raises(ValueError):
        nightly.select(NOW)
    other["status"] = "completed"
    jobs = "actions/runs/102/attempts/1/jobs?per_page=100"
    api[jobs] = _jobs([])
    assert nightly.select(NOW).build.commit == SHA
    api[jobs] = _jobs([_job(other)])
    with pytest.raises(ValueError):
        nightly.select(NOW)


def test_guarded_dispatch_ahead_of_main(history, api):
    """Require a skipped manual dispatch with no executed job."""
    history()
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page=1"
    other = _run(
        2,
        OLD,
        head_branch="topic",
        event="workflow_dispatch",
        conclusion="skipped",
    )
    api[path]["workflow_runs"].insert(0, other)
    jobs = "actions/runs/102/attempts/1/jobs?per_page=100"
    api[jobs] = _jobs([])
    assert nightly.select(NOW).action == "build"
    job = dict(_job(other), conclusion="skipped", steps=[])
    api[jobs] = _jobs([job])
    assert nightly.select(NOW).action == "build"
    for change in (
        {"run_attempt": 2},
        {"event": "schedule"},
        {"head_branch": "main"},
        {"conclusion": "success"},
        {"path": ".github/workflows/other.yml"},
        {"repository": {"full_name": "fork/particula"}},
        {"head_repository": {"full_name": "fork/particula"}},
    ):
        api[path]["workflow_runs"][0] = {**other, **change}
        with pytest.raises(ValueError):
            nightly.select(NOW)
    api[path]["workflow_runs"][0] = other
    for change in (
        {"steps": _job(other)["steps"]},
        {"run_attempt": 2},
        {"run_id": 1},
        {"head_sha": SHA},
    ):
        api[jobs] = _jobs([{**job, **change}])
        with pytest.raises(ValueError):
            nightly.select(NOW)


@pytest.mark.parametrize(
    "loss", ["rows", "gap", "jobs", "steps", "upload", "timing", "duplicate"]
)
def test_history_loss_after_skips_is_not_first_use(history, api, loss):
    """Give an operator a recovery route without bypassing a lost checkpoint."""
    history(_run(1, OLD, created_at="2025-01-01T08:37:00Z"), _run(2), _run(3))
    for number in (2, 3):
        api[f"actions/runs/{100 + number}/attempts/1/jobs?per_page=100"] = (
            _jobs([_job(_run(number), "skipped", "skipped", "success")])
        )
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page="
    runs = api[path + "1"]["workflow_runs"]
    jobs = api["actions/runs/101/attempts/1/jobs?per_page=100"]
    if loss == "rows":
        runs.pop(0)
        api[path + "2"] = {"workflow_runs": []}
    elif loss == "gap":
        runs.pop(1)
    elif loss == "jobs":
        jobs.update(_jobs([]))
    elif loss == "steps":
        del jobs["jobs"][0]["steps"]
    elif loss == "timing":
        del jobs["jobs"][0]["steps"][1]["completed_at"]
    elif loss == "duplicate":
        steps = jobs["jobs"][0]["steps"]
        steps.append(steps[0])
    else:
        jobs["jobs"][0]["steps"].pop(1)
    with pytest.raises(
        ValueError, match=r"history.*run #([12]).*Recover preview history"
    ):
        nightly.select(NOW)


def test_unavailable_original_jobs(history, api, monkeypatch):
    """Losing access to old jobs gives a recovery hint, never a new build."""
    history(_run(1, OLD, created_at="2025-01-01T08:37:00Z"))

    def request(path):
        if "/attempts/1/jobs" in path:
            raise subprocess.CalledProcessError(1, ["gh", "api", path])
        return api[path]

    monkeypatch.setattr(nightly, "_api", request)
    with pytest.raises(ValueError, match="run #1 .*Recover preview history"):
        nightly.select(NOW)


def test_replaced_pending_attempt(history, api):
    """Run four replaces pending run three while run two checks run one."""
    history(_run(1, OLD, created_at="2026-12-21T08:37:00Z"))
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page="
    replaced = _run(3, conclusion="cancelled")
    api[path + "2"] = api[path + "1"]
    api[path + "1"] = {
        "workflow_runs": [
            _run(4, status="pending", conclusion=None),
            replaced,
        ]
    }
    jobs = "actions/runs/103/attempts/1/jobs?per_page=100"
    api[jobs] = _jobs([])
    assert nightly.select(NOW).action == "build"
    api[jobs]["total_count"] = 1
    with pytest.raises(ValueError, match="Incomplete job"):
        nightly.select(NOW)
    api[jobs] = _jobs([_job(replaced)])
    with pytest.raises(ValueError):
        nightly.select(NOW)
    api[jobs] = _jobs([])
    replaced["run_attempt"] = 2
    with pytest.raises(ValueError):
        nightly.select(NOW)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "completed", "conclusion": "success"},
        {"status": "in_progress"},
        {"status": "unknown"},
        {"conclusion": "failure"},
        {"run_attempt": 2},
        {"event": "pull_request"},
        {"path": ".github/workflows/another.yml"},
        {"run_number": 4},
    ],
)
def test_unexplained_newer_run(history, api, change):
    """Newer successes, reruns and gaps cannot hide a version collision."""
    history(_run(1, OLD, created_at="2026-12-21T08:37:00Z"))
    assert nightly.select(NOW).action == "build"
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page=1"
    later = _run(3, OLD, status="queued", conclusion=None)
    later.update(change)
    api[path]["workflow_runs"].insert(0, later)
    with pytest.raises(ValueError):
        nightly.select(NOW)


@pytest.mark.parametrize("remaining", [1, 2])
def test_waiting_run_preserves_continuity(api, remaining):
    """Missing current or prior evidence still fails at a page boundary."""
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page="
    api[path + "1"] = {
        "workflow_runs": [_run(3, status="queued", conclusion=None)]
    }
    api[path + "2"] = {"workflow_runs": [_run(remaining)]}
    api[path + "3"] = {"workflow_runs": []}
    with pytest.raises(ValueError, match="history"):
        list(nightly._runs(2))


@pytest.mark.parametrize("current", [2, 101, 102])
def test_pagination(api, current):
    """Find the current attempt on either page and preserve the full tail."""
    path = f"actions/workflows/{nightly.WORKFLOW}/runs?per_page=100&page="
    api[path + "1"] = {
        "workflow_runs": [
            _run(i, status="queued", conclusion=None)
            if i > current
            else _run(i)
            for i in range(102, 2, -1)
        ]
    }
    api[path + "2"] = {"workflow_runs": [_run(2), _run(1)]}
    assert [r["run_number"] for r in nightly._runs(current)] == list(
        range(current, 0, -1)
    )


@pytest.mark.parametrize(
    "path",
    [
        "website/conftest.py",
        "packages/particula-aiomfac/tests/conftest.py",
        "other/website/public/study-data/helmos-activation/input.zip",
        "website/public/study-data/helmos-activation/nested/input.zip",
        "docs/guide/.hidden/data.json",
        "docs/guide/.metadata",
        "docs/guide/nested/build/output.json",
        "docs/guide/API/data.json",
        "docs/guide/example.log",
        "studies/hyytiala-ice-burst/tmp/data.pyc",
        "particula/gas/__pycache__/generated.pyc",
    ],
)
def test_unshipped_paths(monkeypatch, path):
    """Exclude generated inputs and suffix matches outside the selected tree."""
    _diff_fixture(monkeypatch, path)
    assert not nightly._inputs_changed(OLD, SHA)


@pytest.mark.parametrize(
    "path",
    [
        "particula/gas/state.py",
        "particula/default.mplstyle",
        "_particula_build.py",
        "particula_docs.py",
        "pyproject.toml",
        "conftest.py",
        "website/public/study-data/helmos-activation/figure-data.zip",
        "scripts/study_downloads.py",
        "scripts/pi_chamber_lidar/chamber.cu",
        "scripts/straw_combustion/README.md",
        "plugins/particula-helper/scripts/doctor.py",
        "website/examples.json",
        "website/public/study-data/angle-glycine/raman-signals.zip",
        "studies/experimental_design/chemistry_scaling.json",
        "chemistry_catalog/pmcamx-soap.jsonl",
        "docs/studies/example.py",
    ],
)
def test_shipped_inputs(monkeypatch, path):
    """Include shipped data outside the package and docs source trees."""
    _diff_fixture(monkeypatch, path)
    assert nightly._inputs_changed(OLD, SHA)


def _diff_fixture(monkeypatch, path):
    def diff(*args):
        if args[0] == "show":
            return (ROOT / args[1].split(":")[1]).read_text()
        assert "--no-renames" in args
        return path + "\0"

    monkeypatch.setattr(nightly, "_git", diff)


def test_checkout_and_editorial(tmp_path, monkeypatch):
    """Exercise actual Git checks for a wrong SHA, edits and ignored tools."""
    git = shutil.which("git")
    assert git
    monkeypatch.setattr(release, "ROOT", tmp_path)
    (tmp_path / "scripts").mkdir()
    tool = tmp_path / "scripts/check_development_install.py"
    tool.write_text("# original")
    (tmp_path / ".gitignore").write_text("*.pyc\n")
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    (tmp_path / "website").mkdir()
    (tmp_path / "website/examples.json").write_text(
        '{"study":{"inputs":["scripts/input.rst"]}}'
    )

    def commit():
        nightly._git("add", ".")
        nightly._git(
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-m",
            "fixture",
        )
        return nightly._git("rev-parse", "HEAD")

    nightly._git("init")
    base = commit()
    (tmp_path / "docs/guide").mkdir(parents=True)
    (tmp_path / "docs/guide/index.md").write_text("Editorial")
    (tmp_path / "readme.md").write_text("News")
    head = commit()
    assert not nightly._inputs_changed(base, head)
    (tmp_path / "scripts/input.rst").write_text("Bundled study instructions")
    bundled = commit()
    assert nightly._inputs_changed(head, bundled)
    assert nightly.checkout(bundled) == {"commit": bundled, "clean": True}
    with pytest.raises(ValueError, match="clean"):
        nightly.checkout(base)
    tool.write_text("# changed")
    with pytest.raises(ValueError, match="clean"):
        nightly.checkout(bundled)
    changed = commit()
    assert nightly._inputs_changed(base, changed)
    tool.with_suffix(".pyc").touch()
    with pytest.raises(ValueError, match="ignored"):
        nightly.checkout(changed)


def test_required_push_jobs_match_workflows():
    """Compare required push labels against real job IDs and matrix axes."""
    required = {
        "lint.yml": ("lint",),
        "documentation.yml": ("study-tables", "build"),
        "pypi.yml": ("release-plan", "validate", "source-tests", "ci-tests"),
    }
    assert required.keys() == nightly.REQUIRED.keys()
    for filename, job_ids in required.items():
        workflow = yaml.safe_load(
            (ROOT / ".github/workflows" / filename).read_text()
        )
        assert "main" in workflow[True]["push"]["branches"]
        labels = set()
        for job_id in job_ids:
            job = workflow["jobs"][job_id]
            assert "name" not in job
            axes = job.get("strategy", {}).get("matrix", {})
            for values in product(*axes.values()):
                suffix = f" ({', '.join(values)})" if values else ""
                labels.add(job_id + suffix)
        assert labels == nightly.REQUIRED[filename]


def test_trailing_slash_exclusion(monkeypatch):
    """An excluded directory drops its descendants but not sibling names."""
    project = '[tool.flit.sdist]\ninclude=["docs/"]\nexclude=["docs/output/"]'

    def git(command, *args):
        if command == "show":
            return project
        return changed

    monkeypatch.setattr(nightly, "_git", git)
    monkeypatch.setattr(nightly, "_study_inputs", lambda _: set())
    changed = "docs/output/archive.zip"
    assert not nightly._inputs_changed(OLD, SHA)
    changed = "docs/output-data/archive.zip"
    assert nightly._inputs_changed(OLD, SHA)


def test_workflow_contract():
    """Allow only one success-gated upload with read-only credentials."""
    text = (ROOT / ".github/workflows" / nightly.WORKFLOW).read_text()
    workflow = yaml.safe_load(text)
    assert workflow[True] == {
        "schedule": [{"cron": "0 23 * * *", "timezone": "America/Denver"}],
        "workflow_dispatch": None,
    }
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    assert workflow["concurrency"] == {
        "group": "development-preview-main",
        "cancel-in-progress": False,
    }
    (job_id,) = workflow["jobs"]
    job = workflow["jobs"][job_id]
    assert job.get("name", job_id) == "preview"
    assert "github.repository == 'uncscode/particula'" in job["if"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    steps = job["steps"]
    assert steps[0]["with"] == {
        "ref": "${{ github.sha }}",
        "fetch-depth": 0,
        "persist-credentials": False,
    }
    assert [step["uses"] for step in steps if "uses" in step] == [
        "actions/checkout@v7",
        *(["actions/setup-python@v7"] * 3),
        "actions/upload-artifact@v7",
    ]
    assert [
        s["with"]["python-version"]
        for s in steps
        if "setup-python" in s.get("uses", "")
    ] == list(nightly.PYTHONS)
    assert (
        tuple(
            s["name"] for s in steps if s.get("name") in nightly.PREVIEW_STEPS
        )
        == nightly.PREVIEW_STEPS
    )
    assert steps[-1]["if"] == (
        "success() && steps.matrix.outcome == 'success' && "
        "steps.confirm.outcome == 'success'"
    )
    assert steps[-1]["with"] == {
        "name": "${{ steps.matrix.outputs.artifact }}",
        "path": "${{ runner.temp }}/candidate/",
        "retention-days": 30,
        "if-no-files-found": "error",
        "compression-level": 0,
    }
    assert "CONFIRM_PREVIEW" in steps[-2]["env"]
    assert text.count("-m scripts.development_matrix") == 1
    assert '["build-system"]["requires"]' in text and "pip==26.3" in text
    assert all(
        term not in text
        for term in (
            "secrets.",
            "write",
            "publish",
            "continue-on-error",
            "gh release",
            "twine",
            "git push",
            "git tag",
            "id-token",
        )
    )
    for step in steps:
        if "GH_TOKEN" in step.get("env", {}):
            assert "scripts.development_nightly" in step["run"]


def test_final_ci_gate(tmp_path, monkeypatch, history):
    """Refuse a different CI run at retention, even on the same commit."""
    history()
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.delenv("CONFIRM_PREVIEW", raising=False)
    monkeypatch.setattr(
        nightly,
        "select",
        lambda: nightly.plan(
            stable_version="0.5.0",
            utc_day="2026-12-22",
            commit=SHA,
            successful=[],
        ),
    )
    ci = {"lint.yml": 8, "documentation.yml": 9, "pypi.yml": 10}
    monkeypatch.setattr(nightly, "checked_head", lambda _: ci)
    nightly.main()
    assert output.read_text() == "action=build\n"
    monkeypatch.setenv("CONFIRM_PREVIEW", "1")
    nightly.main()
    ci["pypi.yml"] = 11
    with pytest.raises(ValueError, match="CI changed"):
        nightly.main()
