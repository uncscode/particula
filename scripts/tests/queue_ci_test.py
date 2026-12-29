"""Exercise the main-push fast path and both consumers of its CI evidence."""

import json
from datetime import datetime

import pytest
from scripts import development_evidence as audit
from scripts import development_nightly as nightly
from scripts import queue_ci as queue

SHA = "a" * 40
BASE = "b" * 40
BRANCH = f"gh-readonly-queue/main/pr-42-{BASE}"
START = "2026-12-01T04:00:00Z"
END = "2026-12-01T04:10:00Z"
SUCCESS = {"status": "completed", "conclusion": "success"}


def _envelope(key, rows):
    return {key: rows, "total_count": len(rows)}


def _records(event):
    runs, jobs = [], {}
    for index, workflow in enumerate(queue.REQUIRED, 1):
        group = event == "merge_group"
        run_id = index if group else index + 10
        repo = {"full_name": "uncscode/particula", "id": 88}
        common = {
            **SUCCESS,
            "run_attempt": 1,
            "head_sha": SHA,
            "head_branch": BRANCH if group else "main",
        }
        runs.append(
            {
                **common,
                "id": run_id,
                "event": event,
                "path": f".github/workflows/{workflow}",
                "created_at": START,
                "updated_at": END,
                "repository": repo,
                "head_repository": repo,
                "head_commit": {"id": SHA},
            }
        )
        names = (
            queue.REQUIRED[workflow] | queue.GATES[workflow]
            if group
            else queue.PUSH_ONLY[workflow] | {"queue / check"}
        )
        jobs[run_id] = _envelope(
            "jobs",
            [
                {
                    **common,
                    "name": name,
                    "run_id": run_id,
                    "started_at": START,
                    "completed_at": END,
                    "steps": [{"name": queue.MARKER, **SUCCESS}]
                    if name == "queue / check"
                    else [],
                }
                for name in sorted(names)
            ],
        )
    return _envelope("workflow_runs", runs), jobs


@pytest.fixture
def push(monkeypatch, tmp_path):
    """Use the same GitHub responses for workflow selection and offline replay."""
    data = {"git/ref/heads/main": {"object": {"sha": SHA}}}
    for event, prefix in (("merge_group", "queue"), ("push", "push")):
        runs, jobs = _records(event)
        branch = "&branch=main" if event == "push" else ""
        data[
            f"actions/runs?event={event}{branch}&head_sha={SHA}&per_page=100"
        ] = runs
        (tmp_path / f"{prefix}.json").write_text(json.dumps(runs))
        for run_id, response in jobs.items():
            data[f"actions/runs/{run_id}/jobs?per_page=100"] = response
            (tmp_path / f"{prefix}-{run_id}-jobs.json").write_text(
                json.dumps(response)
            )
    for mod in (nightly, queue):
        monkeypatch.setattr(mod, "_api", data.__getitem__)
    event_path = tmp_path / "event.json"
    event_path.write_text(
        json.dumps({"before": BASE, "after": SHA, "forced": False})
    )
    output = tmp_path / "output"
    output.touch()
    for key, value in {
        "EVENT_NAME": "push",
        "REF": "refs/heads/main",
        "RUN_ATTEMPT": "1",
        "REPOSITORY": "uncscode/particula",
        "SHA": SHA,
        "EVENT_PATH": str(event_path),
        "OUTPUT": str(output),
    }.items():
        monkeypatch.setenv("GITHUB_" + key, value)
    monkeypatch.setattr(queue.release, "command", lambda *_: "")
    return data


def test_queue_reuse_and_replay(push, tmp_path):
    """A skipped matrix needs independently verifiable evidence in both audits."""
    queue.main()
    assert (tmp_path / "output").read_text() == "reuse=true\n"
    expected = {name: i + 10 for i, name in enumerate(queue.REQUIRED, 1)}
    expected.update(
        {f"merge_group/{name}": i for i, name in enumerate(queue.REQUIRED, 1)}
    )
    assert nightly.checked_head(SHA) == expected
    assert audit._ci(tmp_path, SHA, 88, datetime.fromisoformat(END)) == expected
    (tmp_path / "queue-1-jobs.json").unlink()
    with pytest.raises(FileNotFoundError):
        audit._ci(tmp_path, SHA, 88, datetime.fromisoformat(END))
    push["actions/runs/11/jobs?per_page=100"]["jobs"][0]["steps"][0][
        "conclusion"
    ] = "skipped"
    with pytest.raises(ValueError, match="Missing required jobs"):
        nightly.checked_head(SHA)


@pytest.mark.parametrize("missing", ["ci-tests", "source-tests (3.13, remote)"])
def test_queue_needs_coverage_and_each_shard(push, tmp_path, missing):
    """Neither the combined result nor the individual jobs suffice alone."""
    jobs = push["actions/runs/3/jobs?per_page=100"]
    jobs["jobs"] = [job for job in jobs["jobs"] if job["name"] != missing]
    jobs["total_count"] = len(jobs["jobs"])
    (tmp_path / "queue-3-jobs.json").write_text(json.dumps(jobs))
    queue.main()
    assert not (tmp_path / "output").read_text()
    with pytest.raises(ValueError, match="Incomplete queue jobs"):
        nightly.checked_head(SHA)
    with pytest.raises(ValueError, match="Incomplete queue jobs"):
        audit._ci(tmp_path, SHA, 88, datetime.fromisoformat(END))


@pytest.mark.parametrize(
    "key, value",
    [
        ("RUN_ATTEMPT", "2"),
        ("EVENT_NAME", "pull_request"),
        ("EVENT_NAME", "merge_group"),
        ("REPOSITORY", "contributor/particula"),
        ("REF", "refs/heads/topic"),
        ("SHA", BASE),
    ],
)
def test_wrong_context(push, monkeypatch, key, value):
    """A PR, fork, rerun or unexpected checkout must still run tests."""
    monkeypatch.setenv("GITHUB_" + key, value)
    assert not queue.eligible()


@pytest.mark.parametrize(
    "change",
    [
        {"forced": True},
        {"before": "c" * 40},
        {"before": "0" * 40},
        {"after": BASE},
    ],
)
def test_unverified_push(push, tmp_path, change):
    """An identical head with a different base cannot reuse changed-file checks."""
    (tmp_path / "event.json").write_text(
        json.dumps({"before": BASE, "after": SHA, "forced": False, **change})
    )
    queue.main()
    assert not (tmp_path / "output").read_text()


@pytest.mark.parametrize("path", [*queue.FULL_PUSH, None])
def test_special_files_or_api_outage(push, tmp_path, monkeypatch, path):
    """Extra push-only checks or missing API responses keep the full suite."""
    if path is None:
        push.clear()
    else:
        monkeypatch.setattr(
            queue.release, "command", lambda *args: path if path in args else ""
        )
    queue.main()
    assert not (tmp_path / "output").read_text()


@pytest.mark.parametrize(
    "target, change",
    [
        ("run", {"event": "pull_request"}),
        ("run", {"head_branch": "main"}),
        ("run", {"head_sha": BASE}),
        ("run", {"head_repository": {"full_name": "fork/particula"}}),
        ("run", {"status": "in_progress"}),
        ("run", {"run_attempt": 2}),
        ("run", {"conclusion": "failure"}),
        ("run", {"path": ".github/workflows/pypi.yml"}),
        ("run", {"updated_at": "2026-12-02T00:00:00Z"}),
        ("job", {"conclusion": "skipped"}),
        ("job", {"head_sha": BASE}),
        ("job", {"run_id": 2}),
        ("job", {"head_branch": "main"}),
        ("job", {"run_attempt": 2}),
        ("job", {"name": "irrelevant"}),
        ("response", {"total_count": 99}),
        ("jobs", {"total_count": 99}),
    ],
)
def test_incomplete_or_ambiguous_queue(target, change):
    """A successful top-level conclusion alone can never replace the gates."""
    response, jobs = _records("merge_group")
    targets = {
        "run": response["workflow_runs"][0],
        "job": jobs[1]["jobs"][0],
        "response": response,
        "jobs": jobs[1],
    }
    targets[target].update(change)
    with pytest.raises(ValueError):
        queue.verified_queue(
            SHA,
            response,
            jobs.__getitem__,
            before=BASE,
            repo_id=88,
            cutoff=datetime.fromisoformat(END),
        )
