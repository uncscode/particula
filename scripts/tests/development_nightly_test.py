"""Offline Actions fixtures for development wheel selection and retention."""

import shutil
from datetime import UTC, datetime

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
        "status": "completed",
        "conclusion": "success",
        "head_sha": run["head_sha"],
        "run_id": run["id"],
        "run_attempt": 1,
        "steps": [
            {"name": nightly.BUILD, "conclusion": build},
            {"name": nightly.UPLOAD, "conclusion": upload},
            {"name": nightly.SKIP, "conclusion": skip},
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
                        "expires_at": "2027-01-19T12:00:00Z",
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
    api["actions/runs/101/attempts/1/jobs?per_page=100"] = _jobs(
        [_job(previous, "skipped", "skipped", "skipped")]
    )
    assert nightly.select(NOW).action == "build"


def test_rerun_cannot_hide_original_success(history, api):
    """Do not trust the most recent rerun's replacement conclusion."""
    history(_run(1, OLD, run_attempt=2, conclusion="failure"))
    api["actions/runs/101/attempts/1"] = _run(1, OLD)
    with pytest.raises(ValueError, match="another commit"):
        nightly.select(NOW)


def test_replay_and_expiration(history, api, monkeypatch):
    """Expired files neither reset the checkpoint nor permit rebuilding."""
    monkeypatch.setattr(nightly, "_git", lambda *args: SHA)
    history(_run(1))
    assert nightly.select(NOW).action == "skip_retry"
    history(_run(1, created_at="2026-10-10T12:00:00Z"))
    del api["actions/runs/101/artifacts"]
    assert nightly.select(NOW).action == "skip_unchanged"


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
        "particula/gas/state.py",
        "particula/default.mplstyle",
        "_particula_build.py",
        "particula_docs.py",
        "pyproject.toml",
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

    def diff(*args):
        if args[0] == "show":
            return (ROOT / args[1].split(":")[1]).read_text()
        assert "--no-renames" in args
        return path + "\0"

    monkeypatch.setattr(nightly, "_git", diff)
    assert nightly._inputs_changed(OLD, SHA)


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


def test_workflow_contract():
    """Allow only one success-gated upload with read-only credentials."""
    text = (ROOT / ".github/workflows" / nightly.WORKFLOW).read_text()
    workflow = yaml.safe_load(text)
    assert workflow[True] == {
        "schedule": [{"cron": "37 8 * * *"}],
        "workflow_dispatch": None,
    }
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    assert workflow["concurrency"] == {
        "group": "development-preview-main",
        "cancel-in-progress": False,
    }
    (job,) = workflow["jobs"].values()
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
    assert [
        s["name"]
        for s in steps
        if s.get("name") in {nightly.SKIP, nightly.BUILD, nightly.UPLOAD}
    ] == [nightly.SKIP, nightly.BUILD, nightly.UPLOAD]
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
        lambda _: nightly.plan(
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
