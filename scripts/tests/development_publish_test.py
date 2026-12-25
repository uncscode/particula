"""Offline policy fixtures. No quantities here configure a publisher."""

import json
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
import yaml
from scripts import development_publish as publish
from scripts.development_evidence import Candidate
from scripts.development_release import DevelopmentBuild
from scripts.release import ROOT

VERSION = "0.7.0.dev20280125"
UPLOAD = datetime(2028, 1, 26, 1, 2, 3, 123456, tzinfo=UTC)
WHEEL = b"one previously verified distribution"
PREVIEW = Candidate(
    DevelopmentBuild("0.6.3", "2028-01-25", "b" * 40, VERSION),
    42,
    27,
    "c" * 64,
    UPLOAD - timedelta(hours=6),
    UPLOAD + timedelta(days=29),
    WHEEL,
)


def _before():
    return {
        "as_of": UPLOAD.isoformat(),
        "index": {
            "project": "particula",
            "version": VERSION,
            "status": 404,
            "response": None,
        },
        "journal": {"state": "never_attempted", "identity": PREVIEW.identity},
        "capacity": {
            "active": 19,
            "yanked": 10,
            "pending": 7,
            "stable_reserve": 23,
            "file_limit": len(WHEEL),
            "project_limit": len(WHEEL) + 59,
        },
    }


def _after():
    return {
        "as_of": (UPLOAD + timedelta(days=90)).isoformat(),
        "index": {
            "project": "particula",
            "version": VERSION,
            "status": 200,
            "response": {
                "info": {
                    "name": "particula",
                    "version": VERSION,
                    "yanked": False,
                },
                "urls": [
                    {
                        "filename": PREVIEW.filename,
                        "size": len(WHEEL),
                        "packagetype": "bdist_wheel",
                        "yanked": False,
                        "digests": {"sha256": PREVIEW.identity["sha256"]},
                        "upload_time_iso_8601": UPLOAD.isoformat(),
                    }
                ],
            },
        },
        "journal": {
            "state": "started",
            "publisher_run_id": 900,
            "identity": PREVIEW.identity,
        },
        "publisher": {
            "repository": "uncscode/particula",
            "ref": "refs/heads/main",
            "workflow": ".github/workflows/development-publish.yml",
            "environment": "pypi-development",
            "attempt": 1,
            "publisher_run_id": 900,
            "verified": True,
            "identity": PREVIEW.identity,
        },
    }


def test_exact_capacity_and_duplicate():
    """Both exact limits fit. Existing bytes always stop processing."""
    assert publish.preflight(PREVIEW, _before()) == "dry_run_only"
    assert publish.preflight(PREVIEW, _after()) == "already_present"
    assert publish.reconcile(PREVIEW, _after(), WHEEL) == UPLOAD
    with pytest.raises(ValueError, match="Public bytes"):
        publish.reconcile(PREVIEW, _after(), WHEEL[:-1] + b"!")


@pytest.mark.parametrize("extra", [{"stale": True}, {"extra_pending": 1}])
def test_ambiguous_capacity(extra):
    """Unexpected fields invalidate even an otherwise exact fit."""
    snapshot = _before()
    snapshot["capacity"].update(extra)
    with pytest.raises(ValueError, match="capacity fields"):
        publish.preflight(PREVIEW, snapshot)


@pytest.mark.parametrize("present", [False, True])
def test_empty_wheel(present):
    """Fail even when the journal or index matches the empty bytes."""
    empty = replace(PREVIEW, wheel=b"")
    snapshot = _after() if present else _before()
    snapshot["journal"]["identity"] = empty.identity
    if present:
        file = snapshot["index"]["response"]["urls"][0]
        file.update(size=0, digests={"sha256": empty.sha256})
    with pytest.raises(ValueError, match="positive"):
        publish.preflight(empty, snapshot)


@pytest.mark.parametrize("field", list(_before()["capacity"]))
@pytest.mark.parametrize(
    "invalid", [None, -1, True, 1.5, "0", "missing", "one_byte_over"]
)
def test_capacity_blocks(field, invalid):
    """Independently move each term over budget or remove its evidence."""
    snapshot = _before()
    budget = snapshot["capacity"]
    if invalid == "one_byte_over":
        budget[field] += -1 if field.endswith("limit") else 1
    elif invalid == "missing":
        del budget[field]
    else:
        budget[field] = invalid
    with pytest.raises((ValueError, KeyError)):
        publish.preflight(PREVIEW, snapshot)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["capacity"].update(stable_reserve=0),
        lambda s: s["index"].update(project="different"),
        lambda s: s["index"].update(version="0.7.0"),
        lambda s: s["index"].update(status=503),
        lambda s: s["index"].update(status=None),
        lambda s: s["index"].update(response={}),
        lambda s: s["journal"].update(publisher_run_id=900),
        lambda s: s["journal"]["identity"].update(sha256="d" * 64),
        lambda s: s.update(as_of=PREVIEW.expires.isoformat()),
        lambda s: s.update(as_of="2028-01-25T10:00:00"),
        *[
            lambda s, state=state: s["journal"].update(state=state)
            for state in (
                "started",
                "unknown",
                "timeout",
                "partial",
                "published",
                None,
            )
        ],
    ],
)
def test_uncertain_absence(change):
    """A 404 must never reset a prior attempt."""
    snapshot = _before()
    change(snapshot)
    with pytest.raises(ValueError):
        publish.preflight(PREVIEW, snapshot)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["info"].update(name="different"),
        lambda r: r["info"].update(version="0.7.0"),
        lambda r: r["info"].update(yanked=True),
        lambda r: r["urls"].clear(),
        lambda r: r["urls"].append(
            {**r["urls"][0], "upload_time_iso_8601": _after()["as_of"]}
        ),
        lambda r: r["urls"][0].update(filename="other.whl"),
        lambda r: r["urls"][0].update(packagetype="sdist"),
        lambda r: r["urls"][0].update(size=1),
        lambda r: r["urls"][0].update(yanked=True),
        lambda r: r["urls"][0].update(yanked=0),
        lambda r: r["urls"][0].update(upload_time_iso_8601="2028-01-26"),
        lambda r: r["urls"][0].update(
            upload_time_iso_8601="2029-01-26T00:00:00Z"
        ),
        lambda r: r["urls"][0]["digests"].update(sha256="0" * 64),
    ],
)
def test_inconsistent_public_release(change):
    """Quarantine the entire release on an unexpected or incomplete file."""
    snapshot = _after()
    change(snapshot["index"]["response"])
    with pytest.raises(ValueError):
        publish.preflight(PREVIEW, snapshot)
    with pytest.raises(ValueError):
        publish.reconcile(PREVIEW, snapshot, WHEEL)
    with pytest.raises(ValueError):
        publish.retention_due(PREVIEW, snapshot, WHEEL)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["journal"].update(state="never_attempted"),
        lambda s: s["journal"]["identity"].update(preview_run_id=13),
        lambda s: s.pop("publisher"),
        lambda s: s["publisher"]["identity"]["build"].update(commit="a" * 40),
        lambda s: s["index"].update(status=404, response=None),
        *[
            lambda s, key=key: s["publisher"].update({key: None})
            for key in _after()["publisher"]
        ],
    ],
)
def test_provenance_required(change):
    """Matching public hashes cannot prove who published them."""
    snapshot = _after()
    change(snapshot)
    with pytest.raises((KeyError, ValueError)):
        publish.retention_due(PREVIEW, snapshot, WHEEL)


@pytest.mark.parametrize(
    "version",
    [
        "0.7.0",
        "0.7.0rc1",
        "0.7.0.dev20280230",
        "0.7.1.dev20280125",
        "0.7.0.dev1",
        "0.7.0.dev20280125+local",
    ],
)
def test_canonical_only(version):
    """Exclude unrelated releases before considering age."""
    with pytest.raises(ValueError, match="Noncanonical"):
        replace(PREVIEW, build=replace(PREVIEW.build, version=version))


@pytest.mark.parametrize("offset,expected", [(-1, False), (0, True), (1, True)])
def test_exact_retention_boundary(offset, expected):
    """Measure elapsed time from the last file across leap day, in UTC."""
    snapshot = _after()
    now = datetime(2028, 4, 25, 1, 2, 3, 123456, tzinfo=UTC)
    snapshot["as_of"] = (now + timedelta(microseconds=offset)).isoformat()
    assert publish.retention_due(PREVIEW, snapshot, WHEEL) is expected


@pytest.mark.parametrize(
    "mode,output",
    [
        ("inspect", json.dumps(PREVIEW.identity, sort_keys=True)),
        ("preflight", "dry_run_only"),
        ("reconcile", UPLOAD.isoformat()),
        ("review", "review_only " + VERSION),
    ],
)
def test_offline_commands(mode, output, tmp_path, monkeypatch, capsys):
    """Exercise argument parsing and local evidence inputs."""
    args = ["publish", mode, str(tmp_path), "42", "b" * 40]
    state = tmp_path / "state.json"
    if mode != "inspect":
        state.write_text(
            json.dumps(_before() if mode == "preflight" else _after())
        )
        args.extend(["--snapshot", str(state)])
    if mode in ("reconcile", "review"):
        file = tmp_path / PREVIEW.filename
        file.write_bytes(WHEEL)
        args.extend(["--download", str(file)])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(publish, "verify_preview", lambda *_: PREVIEW)
    publish.main()
    assert capsys.readouterr().out.strip() == output


def test_template_inert():
    """No dispatch, effective token, executable upload or alternate job."""
    template = ROOT / ".github/development-publish.yml.disabled"
    assert not list(
        (ROOT / ".github/workflows").glob("development-publish.y*ml")
    )
    workflow = yaml.safe_load(template.read_text())
    assert workflow[True] == {
        "workflow_run": {
            "workflows": ["Development wheel dry run"],
            "types": ["completed"],
            "branches": ["main"],
        }
    }
    assert workflow["permissions"] == {}
    assert "secrets" not in json.dumps(workflow).lower()
    jobs = workflow["jobs"]
    assert set(jobs) == {"validate", "publish", "reconcile"}
    assert jobs["reconcile"]["needs"] == ["validate", "publish"]
    assert jobs["reconcile"]["if"].split(" && ") == [
        "false",
        "always()",
        "github.repository == 'uncscode/particula'",
        "needs.validate.result == 'success'",
        "needs.publish.result != 'skipped'",
    ]
    for name, job in jobs.items():
        assert job["if"].startswith("false &&")
        assert job["steps"] == [{"run": "exit 1"}]
        if name == "publish":
            assert job["needs"] == "validate"
            # A partial rerun can reuse a previous validation success.
            assert job["if"].split(" && ") == [
                "false",
                "github.run_attempt == 1",
                "needs.validate.result == 'success'",
            ]
            assert job["permissions"] == {}
            assert job["environment"] == "pypi-development"
        else:
            assert "environment" not in job
            assert job["permissions"] == {"contents": "read", "actions": "read"}
