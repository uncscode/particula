"""Check replay accounting with synthetic Actions jobs and known overlaps."""

import json
from collections import defaultdict
from datetime import UTC, datetime
from itertools import count

import pytest
from scripts import ci_queue_replay as replay


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def _snapshot(directory, extra=()):
    runs = defaultdict(list)
    ids = count(1)
    # One PR already active, one starting during the group, one idle.
    for sha, event, start, wait in (
        ("prior", "pull_request", 0, 0),
        ("queue", "merge_group", 5, 12),
        ("during", "pull_request", 10, 2),
        ("idle", "pull_request", 90, 0),
        *extra,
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
                    updated_at=_stamp(start + wait + 12),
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
    assert set(queue["occupancy"][12].values()) == {0}
    assert queue["occupancy"][6] == {
        "lower": 5,
        "higher": 0,
        "source_lower": 5,
        "source_higher": 0,
    }
    assert (
        data["summary"]["merge_group/busy"]["occupancy"][6]["seconds"]
        == queue["occupancy"][6]
    )
    assert queue["last"] == "ci-tests"
    assert queue["source"] == 120 and queue["runner"] == 126
    assert traces["prior"]["overlap"] == "prior"
    assert traces["idle"]["overlap"] == "idle"
    for sha in ("prior", "idle"):
        assert set(traces[sha]["replay"].values()) == {12}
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


def _report(directory, runs, **window):
    (directory / "runs.json").write_text(json.dumps(runs))
    return replay.report(directory, **window)


def _edit_job(directory, run, name, **fields):
    path = directory / f"{run['id']}.json"
    rows = json.loads(path.read_text())
    next(j for j in rows if j["name"] == name).update(fields)
    path.write_text(json.dumps(rows))


@pytest.mark.parametrize("outcome", ["failure", "timed_out"])
def test_advisory_failure(tmp_path, outcome):
    """Count a failed advisory alongside the strict passing checks."""
    runs = _snapshot(tmp_path)
    run = runs["pypi.yml"][2]
    _edit_job(tmp_path, run, "priority", conclusion=outcome, steps=None)
    _edit_job(tmp_path, run, "ci-tests", steps=None)
    report = _report(tmp_path, runs, since=10, until=11)
    (row,) = report["traces"]
    assert row["probe"] == dict(outcome=outcome, start=11, wait=1, delay=2)
    assert not row["eligible"] and set(row["replay"].values()) == {14}
    summary = report["summary"]["pull_request/all"]
    assert summary["probe_outcomes"] == {outcome: 1}
    assert summary["probe_delay"]["median"] == 2
    _edit_job(tmp_path, run, "priority", started_at=None)
    (partial,) = _report(tmp_path, runs, since=10, until=11)["traces"]
    assert partial["probe"] == dict(outcome=outcome, delay=2)
    _edit_job(tmp_path, run, "ci-tests", conclusion=outcome)
    assert not _report(tmp_path, runs, since=10, until=11)["traces"]


@pytest.mark.parametrize("snapshot", ["active", "idle", "unknown"])
def test_recorded_probe_overrides_estimate(tmp_path, snapshot):
    """Use actual observations, including unknown responses, for replay."""
    runs = _snapshot(tmp_path)
    run = runs["pypi.yml"][2]
    markers = [
        {
            "name": f"Queue snapshot {state}",
            "conclusion": "success" if state == snapshot else "skipped",
        }
        for state in ("active", "idle", "unknown")
    ]
    _edit_job(tmp_path, run, "priority", steps=markers)
    report = _report(tmp_path, runs, since=10, until=11)
    (row,) = report["traces"]
    assert row["eligible"] == (snapshot == "active")
    assert report["summary"]["pull_request/all"]["snapshots"] == {snapshot: 1}


def test_null_chrome_times(tmp_path):
    """Missing step data leaves a successful run in the unknown stratum."""
    runs = _snapshot(tmp_path)
    path = tmp_path / f"{runs['documentation.yml'][2]['id']}.json"
    rows = json.loads(path.read_text())
    rows.append(
        dict(
            rows[0],
            name="build",
            steps=[
                dict(
                    name="Check Theory sections in Chrome",
                    started_at=None,
                    completed_at=None,
                )
            ],
        )
    )
    path.write_text(json.dumps(rows))
    data = _report(tmp_path, runs)
    assert data["summary"]["pull_request/during/unknown"]["elapsed"]["n"] == 1


@pytest.mark.parametrize("outcome", ["cancelled", "failure", "rerun", None])
def test_padded_traffic(tmp_path, outcome):
    """Earlier groups affect decisions even when they cannot be measured."""
    runs = _snapshot(tmp_path)
    group = runs["lint.yml"][1]
    if outcome == "rerun":
        group["run_attempt"] = 2
    else:
        group["conclusion"] = outcome
    data = _report(tmp_path, runs, since=10, until=90)
    assert data["counts"] == {"pull_request/measured": 1}
    (pr,) = data["traces"]
    assert pr["overlap"] == "during" and pr["eligible"]
    assert pr["incomplete_traffic"] == (outcome in ("rerun", None))


def test_peer_traffic_and_mixed_results(tmp_path):
    """Count each commit once. Distinguish other groups and later arrivals."""
    runs = _snapshot(tmp_path, [("other", "merge_group", 8, 0)])
    runs["lint.yml"][0]["conclusion"] = "failure"
    runs["pypi.yml"][0]["conclusion"] = "cancelled"
    runs["lint.yml"][2]["conclusion"] = "cancelled"
    data = _report(tmp_path, runs, until=10)
    assert data["counts"] == {
        "pull_request/mixed": 1,
        "merge_group/measured": 2,
    }
    for row in data["traces"]:
        assert row["other_groups"] == 1
        assert row["already_active"] == row["arrivals"] == 1
        assert row["overlap"] == "busy"


def test_probe_time_and_half_open_boundaries(tmp_path):
    """Only the decision at the probe start can restrict the matrix."""
    runs = _snapshot(tmp_path)
    for end, expected in [(11, False), (12, True)]:
        for workflow in runs.values():
            workflow[1].update(updated_at=_stamp(end), conclusion="failure")
        (pr,) = _report(tmp_path, runs, since=10, until=11)["traces"]
        assert pr["eligible"] is expected
    for workflow in runs.values():
        workflow[1].update(created_at=_stamp(11))
    (pr,) = _report(tmp_path, runs, since=10, until=11)["traces"]
    assert pr["eligible"]


def test_spillover_from_padded_pr(tmp_path):
    """Delayed work can increase occupancy after the original PR ended."""
    runs = _snapshot(tmp_path, [("later", "merge_group", 29, 10)])
    data = _report(tmp_path, runs, since=29, until=30)
    (group,) = data["traces"]
    assert group["overlap"] == "idle"
    assert group["occupancy"][6]["higher"] == 3
    assert group["occupancy"][6]["source_higher"] == 3
    assert group["occupancy"][6]["lower"] == 0
    assert (
        data["summary"]["merge_group/all"]["occupancy"][6]["groups"]["higher"]
        == 1
    )


def test_policy_percentiles(tmp_path):
    """Only one of eleven PRs is eligible. Nearest-rank p90 excludes it."""
    runs = _snapshot(
        tmp_path,
        [(str(i), "pull_request", 100 + 20 * i, i + 1) for i in range(8)],
    )
    metrics = _report(tmp_path, runs)["summary"]["pull_request/all"]
    assert metrics["elapsed"] == {"n": 11, "median": 15, "p90": 19}
    assert metrics["replay_elapsed"][6] == {"n": 11, "median": 16, "p90": 20}


def test_window_timezone(tmp_path):
    """Make reports reproducible across local timezone configurations."""
    assert replay._time("1970-01-01T01:00:00+01:00") == 0
    with pytest.raises(ValueError, match="UTC offset"):
        replay._time("2026-12-29T16:30:00")
    with pytest.raises(ValueError, match="empty reporting window"):
        replay.report(tmp_path, since=10, until=10)
