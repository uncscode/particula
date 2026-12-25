"""Cross-check a synthetic GitHub preview, including rehashed bad evidence."""

import hashlib
import io
import json
from zipfile import ZipFile

import pytest
from scripts import development_evidence as evidence
from scripts.development_nightly import REQUIRED

SHA = "b" * 40
VERSION = "0.7.0.dev20280125"
FILENAME = f"particula-{VERSION}-py3-none-any.whl"
BUILD = {
    "commit": SHA,
    "version": VERSION,
    "stable_version": "0.6.3",
    "utc_day": "2028-01-25",
}
START = "2028-01-25T09:00:00Z"
SELECT = "2028-01-25T09:04:00Z"
FINISH = "2028-01-25T09:15:00Z"
SUCCESS = {"status": "completed", "conclusion": "success"}


def _zip(files):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return data.getvalue()


def _wheel(metadata=f"Name: particula\nVersion: {VERSION}\n"):
    prefix = f"particula-{VERSION}.dist-info/"
    return _zip(
        {
            prefix + "METADATA": metadata,
            prefix + "WHEEL": "Tag: py3-none-any\nRoot-Is-Purelib: true\n",
            "particula/__init__.py": "raise RuntimeError('never run this')",
        }
    )


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _packet(wheel, ci, manifest_changes, result_changes):
    digest = _sha(wheel)
    manifest = json.dumps(
        {
            "build": BUILD,
            "version": VERSION,
            "wheel": FILENAME,
            "wheel_size_bytes": len(wheel),
            "wheel_sha256": digest,
            "sdist": f"particula-{VERSION}.tar.gz",
            "sdist_size_bytes": 123,
            "sdist_sha256": "1" * 64,
            "file_count": 3,
            "documentation_size_bytes": 81,
            "study_download_zips": 1,
            "offline_sdist_rebuild": "passed",
            "isolated_installations": "passed",
            "wheel_content_match": "passed",
            "toolchain": {
                "build": "1.5",
                "pip": "26.3",
                "python": "3.12.1",
                "flit_core": "3.12",
            },
            **manifest_changes,
        }
    ).encode()
    pin = _sha(manifest)
    clean = {"commit": SHA, "clean": True}
    report = {
        "run_id": "42",
        "ci": ci,
        "checkout": clean,
        "source_date_epoch": 1832400000,
        "manifest_sha256": pin,
        "verification": [
            {
                "build": BUILD,
                "python": f"3.{minor}.1",
                "profile_pip": "26.3",
                "smoke": "passed",
                "profiles": "passed",
                "citations": "passed",
                "checkout": clean.copy(),
                "manifest_sha256": pin,
                "wheel_sha256": digest,
            }
            for minor in (12, 13, 14)
        ],
    }
    result_changes(report)
    return pin, {
        "manifest.json": manifest,
        FILENAME: wheel,
        "verification.json": json.dumps(report),
    }


@pytest.fixture
def preview(tmp_path, monkeypatch):
    """Replace local Git reads only. Use the real planner and archive parser."""

    def git(*args):
        return {
            ("merge-base", "--is-ancestor", SHA, "HEAD"): "",
            ("show", f"{SHA}:particula/__init__.py"): '__version__ = "0.6.3"',
            (
                "show",
                f"{SHA}:pyproject.toml",
            ): '[build-system]\nrequires=["flit_core >=3.12,<4"]',
            (
                "show",
                f"{SHA}:.github/workflows/development-preview.yml",
            ): "reviewed",
            (
                "show",
                "HEAD:.github/workflows/development-preview.yml",
            ): "reviewed",
            ("show", "-s", "--format=%ct", SHA): "1832400000",
        }[args]

    monkeypatch.setattr(evidence, "_git", git)
    repo = {"id": 1, "full_name": "uncscode/particula"}
    common = {
        **SUCCESS,
        "head_sha": SHA,
        "run_attempt": 1,
        "head_branch": "main",
    }
    run = {
        **common,
        "repository": repo,
        "head_repository": repo,
        "head_commit": {"id": SHA},
        "updated_at": START,
        "created_at": START,
        "event": "push",
    }
    ci = {"lint.yml": 11, "pypi.yml": 12, "documentation.yml": 13}
    for path, number in ci.items():
        jobs = [
            {
                **common,
                "name": name,
                "run_id": number,
                "started_at": START,
                "completed_at": START,
            }
            for name in sorted(REQUIRED[path])
        ]
        _save(
            tmp_path,
            f"push-{number}-jobs",
            {"total_count": len(jobs), "jobs": jobs},
        )
    _save(
        tmp_path,
        "push",
        {
            "total_count": 3,
            "workflow_runs": [
                {**run, "path": ".github/workflows/" + path, "id": number}
                for path, number in ci.items()
            ],
        },
    )
    flow = ".github/workflows/development-preview.yml"
    _save(tmp_path, "workflow", {"id": 5, "path": flow, "state": "active"})
    attempt = {
        **run,
        "event": "schedule",
        "id": 42,
        "run_number": 2,
        "workflow_id": 5,
        "path": flow,
        "updated_at": FINISH,
    }
    _save(tmp_path, "attempt", attempt)
    _save(tmp_path, "runs", {"total_count": 1, "workflow_runs": [attempt]})
    steps = [
        {**SUCCESS, "name": name, "started_at": FINISH, "completed_at": FINISH}
        for name in (
            "Run actions/checkout@v7",
            "Run actions/setup-python@v7",
            "Select a tested main commit",
            "Report no change",
            "Run actions/setup-python@v7",
            "Run actions/setup-python@v7",
            "Prepare the selected backend and profile runners",
            "Build and verify one wheel",
            "Recheck upstream and CI before retention",
            "Retain verified wheel",
        )
    ]
    steps[0].update(started_at=START, completed_at=SELECT)
    steps[1].update(started_at=SELECT, completed_at=SELECT)
    steps[2].update(started_at=SELECT, completed_at="2028-01-25T09:04:05Z")
    steps[3]["conclusion"] = "skipped"
    _save(
        tmp_path,
        "jobs",
        {
            "total_count": 1,
            "jobs": [
                {
                    **common,
                    "name": "preview",
                    "run_id": 42,
                    "steps": steps,
                    "started_at": START,
                    "completed_at": FINISH,
                }
            ],
        },
    )

    def write(wheel=None, change=lambda r: None, extra=None, **manifest):
        pin, files = _packet(wheel or _wheel(), ci, manifest, change)
        archive = _zip({**files, **(extra or {})})
        (tmp_path / "preview.zip").write_bytes(archive)
        artifact = {
            "id": 27,
            "expired": False,
            "created_at": FINISH,
            "expires_at": "2028-02-24T09:15:00Z",
            "workflow_run": {
                "id": 42,
                "head_sha": SHA,
                "head_branch": "main",
                "repository_id": 1,
                "head_repository_id": 1,
            },
            "size_in_bytes": len(archive),
            "digest": "sha256:" + _sha(archive),
            "name": f"preview-{VERSION}-{pin}",
        }
        _save(
            tmp_path, "artifacts", {"total_count": 1, "artifacts": [artifact]}
        )

    write()
    return write


def _save(root, name, data):
    (root / f"{name}.json").write_text(json.dumps(data))


def test_original(preview, tmp_path):
    """Return just the inspected wheel and its measured identity."""
    result = evidence.verify_preview(tmp_path, 42, SHA)
    with ZipFile(tmp_path / "preview.zip") as archive:
        assert result.wheel == archive.read(FILENAME)
    assert result.identity["sha256"] == _sha(result.wheel)
    assert result.filename == FILENAME
    assert result.identity["build"] == BUILD
    for run, source in [(43, SHA), (42, "a" * 40)]:
        with pytest.raises(ValueError):
            evidence.verify_preview(tmp_path, run, source)


@pytest.mark.parametrize("completed", ["2028-01-25T09:02:00Z", SELECT])
def test_push_finishes_during_setup(preview, tmp_path, completed):
    """Both CI records may finish after creation through selection start."""
    push = json.loads((tmp_path / "push.json").read_bytes())
    jobs = json.loads((tmp_path / "push-11-jobs.json").read_bytes())
    push["workflow_runs"][0]["updated_at"] = completed
    jobs["jobs"][0]["completed_at"] = completed
    _save(tmp_path, "push", push)
    _save(tmp_path, "push-11-jobs", jobs)
    assert evidence.verify_preview(tmp_path, 42, SHA).build.version == VERSION


@pytest.mark.parametrize("field", ["started_at", "completed_at"])
def test_missing_selection_time(preview, tmp_path, field):
    """Never fall back to run creation or upload when timing is lost."""
    jobs = json.loads((tmp_path / "jobs.json").read_bytes())
    del jobs["jobs"][0]["steps"][2][field]
    _save(tmp_path, "jobs", jobs)
    with pytest.raises(KeyError, match=field):
        evidence.verify_preview(tmp_path, 42, SHA)


def test_queue_crosses_midnight(preview, tmp_path):
    """Selection on a later UTC day cannot supply a new build date."""
    run = json.loads((tmp_path / "attempt.json").read_bytes())
    run["created_at"] = "2028-01-24T23:59:59Z"
    _save(tmp_path, "attempt", run)
    _save(tmp_path, "runs", {"total_count": 1, "workflow_runs": [run]})
    with pytest.raises(ValueError, match="UTC day"):
        evidence.verify_preview(tmp_path, 42, SHA)


@pytest.mark.parametrize(
    "name,path,value",
    [
        ("runs", "workflow_runs.0.run_attempt", 2),
        ("attempt", "head_repository.full_name", "fork/particula"),
        ("attempt", "head_branch", "feature"),
        ("attempt", "run_attempt", True),
        ("attempt", "event", "workflow_dispatch"),
        ("attempt", "workflow_id", 7),
        ("attempt", "conclusion", "cancelled"),
        ("workflow", "path", "pypi.yml"),
        ("jobs", "jobs.0.steps.3.conclusion", "success"),
        ("jobs", "jobs.0.steps.7.conclusion", "skipped"),
        ("jobs", "jobs.0.steps.8.conclusion", "failure"),
        ("jobs", "jobs.0.steps.9.status", "queued"),
        ("jobs", "jobs.0.steps", []),
        ("jobs", "jobs.0.started_at", "2028-01-25T08:59:59Z"),
        ("jobs", "jobs.0.steps.2.started_at", START),
        ("jobs", "jobs.0.steps.2.completed_at", START),
        ("jobs", "jobs.0.steps.2.completed_at", "2028-01-25T09:16:00Z"),
        ("jobs", "jobs.0.steps.2.started_at", "2028-01-25T09:04:00"),
        ("jobs", "jobs.0.steps.1.name", "unexpected"),
        ("jobs", "jobs.0.run_id", 41),
        ("jobs", "jobs.0.head_sha", "a" * 40),
        ("jobs", "jobs.0.run_attempt", 2),
        ("push", "workflow_runs.0.event", "pull_request"),
        ("push", "workflow_runs.1.run_attempt", 2),
        ("push", "workflow_runs.2.head_sha", "c" * 40),
        ("push", "workflow_runs.0.updated_at", "2028-01-25T09:04:01Z"),
        ("push", "workflow_runs.0.created_at", SELECT),
        ("push-11-jobs", "jobs.0.started_at", SELECT),
        ("push-11-jobs", "jobs.0.completed_at", "2028-01-25T09:04:01Z"),
        ("push-11-jobs", "jobs.0.run_attempt", 2),
        ("push-11-jobs", "jobs.0.conclusion", "skipped"),
        ("push-12-jobs", "total_count", 3),
        ("push-13-jobs", "jobs.0.run_id", 12),
        ("artifacts", "artifacts.0.workflow_run.id", 43),
        ("artifacts", "artifacts.0.expired", True),
        ("artifacts", "artifacts.0.size_in_bytes", 42),
        ("artifacts", "artifacts.0.digest", "sha256:" + "2" * 64),
        ("artifacts", "artifacts.0.name", f"preview-{VERSION}-" + "2" * 64),
        ("artifacts", "artifacts.0.expires_at", FINISH),
    ],
)
def test_source_controls(preview, tmp_path, name, path, value):
    """Fail on a single bad upstream field without changing the ZIP."""
    data = json.loads((tmp_path / f"{name}.json").read_bytes())
    target = data
    *parents, key = path.split(".")
    for part in parents:
        target = target[int(part)] if part.isdigit() else target[part]
    target[key] = value
    _save(tmp_path, name, data)
    with pytest.raises(ValueError):
        evidence.verify_preview(tmp_path, 42, SHA)


@pytest.mark.parametrize(
    "options",
    [
        {"extra": {"source.tar.gz": b"x"}},
        {"extra": {"extra.whl": b"x"}},
        {"extra": {"../file": b"x"}},
        {"extra": {"verification.json": b'{"ci":{},"ci":{}}'}},
        {"wheel_size_bytes": 1},
        {"wheel_sha256": "0" * 64},
        {"build": {**BUILD, "utc_day": "2028-01-26"}},
        {"isolated_installations": "skipped"},
        {"wheel_content_match": False},
        {"offline_sdist_rebuild": "failed"},
        {
            "toolchain": {
                "python": "3.12.1",
                "pip": "26.3",
                "build": "1",
                "flit_core": "4",
            }
        },
        {"wheel": _wheel("Name: particula\nVersion: 0.6.3\n")},
        {"wheel": _wheel(f"Name: other\nVersion: {VERSION}\n")},
        {"change": lambda r: r.update(source_date_epoch=1)},
        {"change": lambda r: r.update(run_id="11")},
        {"change": lambda r: r["ci"].update({"lint.yml": 14})},
        {"change": lambda r: r["checkout"].update(clean=1)},
        {"change": lambda r: r["verification"].pop()},
        {"change": lambda r: r["verification"].append(r["verification"][0])},
        {"change": lambda r: r["verification"][1].update(python="3.14.1")},
        {
            "change": lambda r: r["verification"][2].update(
                build={**BUILD, "commit": "a" * 40}
            )
        },
        {
            "change": lambda r: r["verification"][0]["checkout"].update(
                clean=False
            )
        },
        *(
            {
                "change": lambda r, k=key: r["verification"][0].update(
                    {k: "wrong"}
                )
            }
            for key in (
                "smoke",
                "profiles",
                "citations",
                "manifest_sha256",
                "wheel_sha256",
                "profile_pip",
            )
        ),
    ],
)
def test_rehashed_evidence(preview, tmp_path, options):
    """Even a matching container digest cannot repair inconsistent contents."""
    preview(**options)
    with pytest.raises(ValueError):
        evidence.verify_preview(tmp_path, 42, SHA)
