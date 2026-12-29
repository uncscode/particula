"""Check replay accounting with synthetic Actions jobs and known overlaps."""

import json
from collections import defaultdict
from datetime import UTC, datetime
from itertools import count

import pytest
from scripts import ci_queue_replay as replay


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def _snapshot(directory):
    runs = defaultdict(list)
    ids = count(1)
    # One PR already active, one starting during the group, one idle.
    for sha, event, start, wait in (
        ("prior", "pull_request", 0, 0),
        ("queue", "merge_group", 5, 12),
        ("during", "pull_request", 10, 2),
        ("idle", "pull_request", 90, 0),
    ):
        for workflow, gates in replay.GATES.items():
            run_id = next(ids)
            runs[workflow].append(
                dict(
                    id=run_id,
                    event=event,
                    head_sha=sha,
                    path=f".github/workflows/{workflow}",
                    run_attempt=1,
                    conclusion="success",
                    created_at=_stamp(start),
                )
            )

            def job(name, created, begin, end, run_id=run_id):
                return dict(
                    run_id=run_id,
                    run_attempt=1,
                    name=name,
                    created_at=_stamp(created),
                    started_at=_stamp(begin),
                    completed_at=_stamp(end),
                    conclusion="success",
                )

            end = start + wait + 10
            jobs = [
                job(n, end, end, end + (2 if n == "ci-tests" else 1))
                for n in gates
            ]
            if workflow == "pypi.yml":
                jobs.extend(
                    job(n, start, start + wait, end) for n in replay.SOURCES
                )
                if sha == "during":
                    jobs.append(job("priority", start, start + 1, start + 2))
            (directory / f"{run_id}.json").write_text(json.dumps(jobs))
    return runs


def test_overlap_and_replay(tmp_path):
    """Only new arrivals can yield slots. Count concurrent waits once."""
    runs = _snapshot(tmp_path)
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    data = replay.report(tmp_path)
    traces = {r["sha"]: r for r in data["traces"]}
    queue = traces["queue"]
    assert (queue["already_active"], queue["arrivals"]) == (1, 1)
    assert queue["opportunity"][12] == {"any": 0, "source": 0}
    assert queue["opportunity"][6] == {"any": 5, "source": 5}
    assert queue["last"] == "ci-tests"
    assert queue["source"] == 120 and queue["runner"] == 126
    assert traces["prior"]["overlap"] == "prior"
    assert traces["idle"]["overlap"] == "idle"
    assert traces["during"]["replay"] == {12: 14, 6: 24, 4: 34, 3: 44}
    assert data["summary"]["pull_request/during"]["probe_wait"]["median"] == 1
    assert data["summary"]["pull_request/all"]["elapsed"] == {
        "n": 3,
        "median": 12,
        "p90": 14,
    }


def test_exclusions(tmp_path):
    """Never present incomplete or repeated checks as a faster baseline."""
    runs = _snapshot(tmp_path)
    runs["lint.yml"][0]["conclusion"] = "cancelled"
    runs["lint.yml"][1]["run_attempt"] = 2
    runs["lint.yml"][2]["conclusion"] = "failure"
    (tmp_path / f"{runs['lint.yml'][3]['id']}.json").write_text("[]")
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    data = replay.report(tmp_path)
    assert not data["traces"]
    assert data["counts"] == {
        "pull_request/cancelled": 1,
        "merge_group/rerun": 1,
        "pull_request/failure": 1,
        "pull_request/missing gate or source": 1,
    }


@pytest.mark.parametrize("skipped", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("run_id", None),
        ("run_id", 999),
        ("run_attempt", None),
        ("run_attempt", 2),
        ("run_attempt", True),
    ],
)
def test_job_identity(tmp_path, skipped, field, value):
    """Reject a mixed trace even if the mismatched job would be skipped."""
    runs = _snapshot(tmp_path)
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    path = tmp_path / f"{runs['lint.yml'][0]['id']}.json"
    rows = json.loads(path.read_text())
    if skipped:
        rows.append(dict(rows[0], name="queue", conclusion="skipped"))
    if value is None:
        del rows[-1][field]
    else:
        rows[-1][field] = value
    path.write_text(json.dumps(rows))
    data = replay.report(tmp_path)
    assert data["counts"]["pull_request/unverified job attempt"] == 1
    assert {row["sha"] for row in data["traces"]} == {"idle", "during", "queue"}
