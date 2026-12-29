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
    return int(datetime.fromisoformat(timestamp).timestamp())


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


def _measure(directory, runs):
    """Accept one complete set of successful first-attempt jobs per commit."""
    if len(runs) != len(GATES) or {r["path"] for r in runs} != {
        f".github/workflows/{name}" for name in GATES
    }:
        raise ValueError("ambiguous workflows")
    start = min(_time(r["created_at"]) for r in runs)
    jobs = {}
    chrome = None
    for run in runs:
        for job in _first_attempt_jobs(directory, run.get("id")):
            if job["conclusion"] == "skipped":
                continue
            name = job["name"]
            if name in jobs or job["conclusion"] != "success":
                raise ValueError("incomplete jobs")
            begin, end = _time(job["started_at"]), _time(job["completed_at"])
            created = _time(job["created_at"])
            if not created <= begin <= end:
                raise ValueError("invalid job times")
            jobs[name] = {
                "start": begin,
                "end": end,
                "wait": begin - created,
                "runtime": end - begin,
            }
            for step in job.get("steps", []):
                if step["name"] == "Check Theory sections in Chrome":
                    chrome = _time(step["completed_at"]) - _time(
                        step["started_at"]
                    )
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


def _opportunity(group, arrivals, limit):
    """Count seconds of lower PR occupancy during a merge job start delay."""
    changes = defaultdict(Counter)
    for name, job in group["jobs"].items():
        if name == "Slowest 20 tests":
            continue
        if name in SOURCES:
            changes[job["start"] - job["wait"]]["source"] += 1
            changes[job["start"]]["source"] -= 1
        changes[job["start"] - job["wait"]]["waiting"] += 1
        changes[job["start"]]["waiting"] -= 1
    for pr in arrivals:
        for cap, sign in ((12, 1), (limit, -1)):
            for begin, end in _replay(pr, cap)[0]:
                changes[begin]["free"] += sign
                changes[end]["free"] -= sign
    state = Counter()
    seconds = source_seconds = 0
    previous = group["start"]
    for time, change in sorted(changes.items()):
        if state["waiting"] > 0 and state["free"] > 0:
            seconds += time - previous
            if state["source"] > 0:
                source_seconds += time - previous
        state.update(change)
        previous = time
    return {"any": seconds, "source": source_seconds}


def _stats(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return dict(
        n=len(values),
        median=median(values),
        p90=values[ceil(0.9 * len(values)) - 1],
    )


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
        }
        if sample[0]["event"] == "pull_request":
            metrics["probe_wait"] = _stats(
                r["jobs"]["priority"]["wait"]
                for r in sample
                if "priority" in r["jobs"]
            )
            metrics["replay_elapsed"] = {
                cap: _stats(r["replay"][cap] for r in sample) for cap in LIMITS
            }
        else:
            for kind in ("any", "source"):
                metrics[f"groups_with_{kind}_opportunity"] = {
                    cap: sum(r["opportunity"][cap][kind] > 0 for r in sample)
                    for cap in LIMITS
                }
        summary[key] = metrics
    return summary


def _load(directory, since, until):
    """Group runs by event and SHA and count exclusions."""
    grouped = defaultdict(list)
    for runs in json.loads((directory / "runs.json").read_text()).values():
        for run in runs:
            if run["event"] in ("pull_request", "merge_group"):
                grouped[run["event"], run["head_sha"]].append(run)
    rows = []
    counts = Counter()
    for (event, sha), runs in grouped.items():
        if not since <= min(_time(r["created_at"]) for r in runs) < until:
            continue
        if any(
            type(r.get("run_attempt")) is not int or r["run_attempt"] != 1
            for r in runs
        ):
            counts[f"{event}/rerun"] += 1
            continue
        outcomes = {r["conclusion"] or "unfinished" for r in runs}
        if outcomes != {"success"}:
            counts.update(f"{event}/{o}" for o in outcomes - {"success"})
            continue
        try:
            row = _measure(directory, runs)
        except FileNotFoundError:
            counts[f"{event}/missing trace"] += 1
            continue
        except ValueError as exc:
            counts[f"{event}/{exc}"] += 1
            continue
        rows.append(dict(event=event, sha=sha, **row))
        counts[f"{event}/measured"] += 1

    return counts, rows


def report(directory, since=0, until=float("inf")):
    """Include only measured peers in overlaps within the selected window."""
    counts, rows = _load(directory, since, until)
    prs = [r for r in rows if r["event"] == "pull_request"]
    groups = [r for r in rows if r["event"] == "merge_group"]
    for group in groups:
        prior = [p for p in prs if p["start"] < group["start"] < p["end"]]
        arrivals = [
            p for p in prs if group["start"] <= p["start"] < group["end"]
        ]
        group.update(
            already_active=len(prior),
            arrivals=len(arrivals),
            overlap="busy" if prior or arrivals else "idle",
            opportunity={
                cap: _opportunity(group, arrivals, cap) for cap in LIMITS
            },
        )
    for pr in prs:
        during = any(g["start"] <= pr["start"] < g["end"] for g in groups)
        prior = any(pr["start"] < g["start"] < pr["end"] for g in groups)
        pr.update(
            overlap="during" if during else "prior" if prior else "idle",
            replay={cap: _replay(pr, cap)[1] for cap in LIMITS},
        )
    return dict(counts=counts, summary=_summarize(rows), traces=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--since", type=_time, default=0)
    parser.add_argument("--until", type=_time, default=float("inf"))
    print(json.dumps(report(**vars(parser.parse_args())), indent=2))
