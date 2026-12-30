"""Measure five-gate turnaround and replay PR source jobs from Actions JSON."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from heapq import heapreplace
from math import ceil
from pathlib import Path
from statistics import median

from scripts.queue_ci import GATES, REQUIRED

LIMITS = (12, 6, 4, 3)
SOURCES = {n for n in REQUIRED["pypi.yml"] if n.startswith("source-tests (")}
CHECKS = set.union(*GATES.values())


def _time(timestamp):
    value = datetime.fromisoformat(timestamp)
    if value.tzinfo is None:
        raise ValueError("timestamps must include Z or a UTC offset")
    return int(value.timestamp())


def _first_attempt_jobs(directory, run_id):
    """Verify every row before filtering out skipped jobs."""
    if type(run_id) is not int or run_id <= 0:
        raise ValueError("invalid run ID")
    rows = json.loads((directory / f"{run_id}.json").read_text())
    if not isinstance(rows, list) or any(
        not isinstance(job, dict)
        or type(job.get("run_id")) is not int
        or job["run_id"] != run_id
        or type(job.get("run_attempt")) is not int
        or job["run_attempt"] != 1
        for job in rows
    ):
        raise ValueError("unverified job attempt")
    return rows


def _timing(job):
    created = _time(job["created_at"])
    begin, end = _time(job["started_at"]), _time(job["completed_at"])
    if not created <= begin <= end:
        raise ValueError("invalid job times")
    return dict(start=begin, end=end, wait=begin - created, runtime=end - begin)


def _probe(job, start):
    """Keep advisory failures even if the runner supplied partial timestamps."""
    result = {"outcome": job["conclusion"]}
    if job["conclusion"] == "skipped":
        return result
    markers = [
        step["name"].removeprefix("Queue snapshot ")
        for step in job.get("steps") or ()
        if step["name"].startswith("Queue snapshot ")
        and step["conclusion"] == "success"
    ]
    if markers:
        result["snapshot"] = markers[0] if len(markers) == 1 else "unknown"
    if job.get("started_at"):
        result["start"] = _time(job["started_at"])
        if job.get("created_at"):
            result["wait"] = result["start"] - _time(job["created_at"])
    if job.get("completed_at"):
        result["delay"] = _time(job["completed_at"]) - start
    return result


def _chrome(job):
    for step in job.get("steps") or ():
        if (
            step["name"] == "Check Theory sections in Chrome"
            and step.get("started_at")
            and step.get("completed_at")
        ):
            return _time(step["completed_at"]) - _time(step["started_at"])
    return None


def _measure(directory, runs, start):
    """Accept one complete set of successful first-attempt jobs per commit."""
    jobs = {}
    chrome = None
    probe = {"outcome": "absent"}
    for run in runs:
        for job in _first_attempt_jobs(directory, run.get("id")):
            name = job["name"]
            if name == "priority":
                probe = _probe(job, start)
                if not {"start", "wait", "delay"} <= probe.keys():
                    continue
            elif job["conclusion"] == "skipped":
                continue
            elif job["conclusion"] != "success":
                raise ValueError("incomplete jobs")
            if name in jobs:
                raise ValueError("duplicate job")
            jobs[name] = _timing(job)
            if name == "build":
                chrome = _chrome(job)
    if not CHECKS | SOURCES <= jobs.keys():
        raise ValueError("missing gate or source")
    last = max(sorted(CHECKS), key=lambda name: jobs[name]["end"])
    end = jobs[last]["end"]
    return dict(
        start=start,
        end=end,
        elapsed=end - start,
        last=last,
        chrome=chrome,
        probe=probe,
        runner=sum(job["runtime"] for job in jobs.values()),
        source=sum(jobs[n]["runtime"] for n in SOURCES),
        jobs=jobs,
    )


def _replay(pr, limit):
    """Keep observed start order, release times and durations fixed."""
    slots = [0] * limit
    spans = []
    jobs = pr["jobs"]
    order = sorted(SOURCES, key=lambda name: (jobs[name]["start"], name))
    for name in order:
        job = jobs[name]
        begin = max(slots[0], job["start"])
        end = begin + job["runtime"]
        heapreplace(slots, end)
        spans.append((begin, end))
    delay = max(slots) - max(jobs[n]["end"] for n in SOURCES)
    elapsed = max(pr["end"], jobs["ci-tests"]["end"] + delay) - pr["start"]
    return spans, elapsed


def _occupancy(group, changes):
    """Count wall seconds once per group even during overlapping waits."""
    events = list(changes)
    for name, job in group["jobs"].items():
        if name == "Slowest 20 tests":
            continue
        for kind in ("any", "source") if name in SOURCES else ("any",):
            events.append((job["start"] - job["wait"], kind, 1))
            events.append((job["start"], kind, -1))
    state = Counter()
    seconds = {
        k: 0 for k in ("lower", "higher", "source_lower", "source_higher")
    }
    previous = group["start"]
    for time, kind, delta in sorted(events):
        if state["any"] and state["slots"]:
            direction = "lower" if state["slots"] < 0 else "higher"
            seconds[direction] += time - previous
            if state["source"]:
                seconds["source_" + direction] += time - previous
        state[kind] += delta
        previous = time
    return seconds


def _stats(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return dict(
        n=len(values),
        median=median(values),
        p90=values[ceil(0.9 * len(values)) - 1],
    )


def _occupancy_summary(sample, cap):
    seconds = Counter()
    groups = Counter()
    for row in sample:
        delta = row["occupancy"][cap]
        seconds.update(delta)
        groups.update({k: int(v > 0) for k, v in delta.items()})
    return {"seconds": seconds, "groups": groups}


def _summarize(rows):
    subsets = defaultdict(list)
    for row in rows:
        chrome = row["chrome"]
        duration = (
            "unknown"
            if chrome is None
            else "long"
            if chrome >= 180
            else "short"
        )
        for category in ("all", row["overlap"], f"{row['overlap']}/{duration}"):
            subsets[f"{row['event']}/{category}"].append(row)
    summary = {}
    for key, sample in subsets.items():
        metrics = {
            "elapsed": _stats(r["elapsed"] for r in sample),
            "last": Counter(r["last"] for r in sample),
            "incomplete_traffic": sum(r["incomplete_traffic"] for r in sample),
        }
        if sample[0]["event"] == "pull_request":
            metrics["probe_outcomes"] = Counter(
                r["probe"]["outcome"] for r in sample
            )
            metrics["snapshots"] = Counter(
                r["probe"].get("snapshot", "unrecorded") for r in sample
            )
            for name in ("wait", "delay"):
                metrics[f"probe_{name}"] = _stats(
                    r["probe"][name] for r in sample if name in r["probe"]
                )
            metrics["replay_elapsed"] = {
                cap: _stats(r["replay"][cap] for r in sample) for cap in LIMITS
            }
        else:
            metrics["with_other_groups"] = sum(
                bool(r["other_groups"]) for r in sample
            )
            metrics["occupancy"] = {
                cap: _occupancy_summary(sample, cap) for cap in LIMITS
            }
        summary[key] = metrics
    return summary


def _exclusion(runs):
    """Choose a single reason even when the three workflows disagree."""
    if any(
        type(r.get("run_attempt")) is not int or r["run_attempt"] != 1
        for r in runs
    ):
        return "rerun"
    outcomes = {r["conclusion"] or "unfinished" for r in runs} - {"success"}
    if outcomes:
        return next(iter(outcomes)) if len(outcomes) == 1 else "mixed"
    if len(runs) != len(GATES) or {r["path"] for r in runs} != {
        f".github/workflows/{name}" for name in GATES
    }:
        return "ambiguous workflows"
    return None


def _traffic_end(runs, horizon, row):
    """Use the last observed timestamp for open runs, marking uncertainty."""
    if any(not r["conclusion"] for r in runs):
        return horizon + 1, True
    if any(not r.get("updated_at") for r in runs):
        return (row["end"] if row else horizon + 1), True
    return max(_time(r["updated_at"]) for r in runs), False


def _load(directory):
    """Retain estimated background intervals even without usable job traces."""
    grouped = defaultdict(list)
    horizon = 0
    for runs in json.loads((directory / "runs.json").read_text()).values():
        for run in runs:
            if run["event"] in ("pull_request", "merge_group"):
                grouped[run["event"], run["head_sha"]].append(run)
                horizon = max(
                    horizon, _time(run.get("updated_at") or run["created_at"])
                )
    traffic, measured = [], []
    for (event, sha), runs in grouped.items():
        start = min(_time(r["created_at"]) for r in runs)
        reason = _exclusion(runs)
        row = None
        if not reason:
            try:
                row = _measure(directory, runs, start)
                measured.append(dict(event=event, sha=sha, **row))
            except FileNotFoundError:
                reason = "missing trace"
            except (KeyError, TypeError):
                reason = "incomplete jobs"
            except ValueError as exc:
                reason = str(exc)
        end, uncertain = _traffic_end(runs, horizon, row)
        traffic.append(
            dict(
                event=event,
                sha=sha,
                start=start,
                end=end,
                outcome=reason or "measured",
                incomplete=uncertain
                or reason in ("rerun", "ambiguous workflows")
                or len(runs) != len(GATES),
            )
        )
    return traffic, measured


def _model_pr(pr, peers, changes):
    """Only a decision during a group can change this PR's schedule."""
    probe = pr["probe"]
    decision = probe.get("start", pr["start"])
    during = any(g["start"] <= decision < g["end"] for g in peers)
    pr["overlap"] = "during" if during else "prior" if peers else "idle"
    if "snapshot" in probe:
        pr["eligible"] = (
            probe["outcome"] == "success" and probe["snapshot"] == "active"
        )
    else:
        # Historical baselines predate the explicit snapshot markers.
        pr["eligible"] = during and (
            probe["outcome"] in ("absent", "skipped")
            or (probe["outcome"] == "success" and "start" in probe)
        )
    pr["replay"] = dict.fromkeys(LIMITS, pr["elapsed"])
    if not pr["eligible"]:
        return
    observed, _ = _replay(pr, 12)
    for cap in LIMITS[1:]:
        spans, pr["replay"][cap] = _replay(pr, cap)
        for intervals, sign in ((observed, -1), (spans, 1)):
            for begin, end in intervals:
                changes[cap].extend(
                    ((begin, "slots", sign), (end, "slots", -sign))
                )


def report(directory, since=0, until=float("inf")):
    """Include padded traffic and spillover. Score starts in [since, until)."""
    if since >= until:
        raise ValueError("empty reporting window")
    traffic, measured = _load(directory)
    counts = Counter(
        f"{t['event']}/{t['outcome']}"
        for t in traffic
        if since <= t["start"] < until
    )
    rows = [r for r in measured if since <= r["start"] < until]
    changes = defaultdict(list)
    for row in measured:
        peers = [
            t
            for t in traffic
            if t["start"] < row["end"]
            and row["start"] < t["end"]
            and (t["event"], t["sha"]) != (row["event"], row["sha"])
        ]
        groups = [t for t in peers if t["event"] == "merge_group"]
        if row["event"] == "pull_request":
            row["incomplete_traffic"] = any(t["incomplete"] for t in groups)
            _model_pr(row, groups, changes)
        else:
            prs = [t for t in peers if t["event"] == "pull_request"]
            prior = sum(p["start"] < row["start"] for p in prs)
            row.update(
                incomplete_traffic=any(t["incomplete"] for t in peers),
                already_active=prior,
                arrivals=len(prs) - prior,
                unmeasured_prs=sum(p["outcome"] != "measured" for p in prs),
                other_groups=len(groups),
                overlap="busy" if prs else "other_group" if groups else "idle",
            )
    for group in rows:
        if group["event"] == "merge_group":
            group["occupancy"] = {
                cap: _occupancy(group, changes[cap]) for cap in LIMITS
            }
    return dict(
        counts=counts, summary=_summarize(rows), traces=rows, traffic=traffic
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--since", type=_time, default=0)
    parser.add_argument("--until", type=_time, default=float("inf"))
    print(json.dumps(report(**vars(parser.parse_args())), indent=2))
