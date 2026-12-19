"""Rebuild the measured dry tables offline from the two original journals."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import dry_score
import numpy as np
from dry_score import g2

DIRECT = "2dde5be28bdede4807dcab7551da0ae1bdd8ec2e219dea2ce8c07fa0956c45e3"
CUDA = "30c06621d47d1e17d45cf6c1b7c2deb07c90c12548717ba1f52fd12baa20517f"
SCORE = "1959edce0f942d27ac01dbdafc5562d5adceb235734be8d78f43ad8ee3f7895f"
METRICS = "9786d652a837ed2121166df4ca7b3d8ed0be81000a134bd2253d1c8fdb390315"
OBSERVED = "2db72e580f795c3aa0850f7205316ea650af3f99c9186b3adc585b4e55d70266"
CLOCKS = (20, 40)


def _verify(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")


def _journal(path, digest):
    data = path.read_bytes()
    _verify(data, digest, path)
    return [json.loads(line) for line in data.splitlines()]


def _observations(direct, cuda):
    """Recover clock order from the original wrapper and CUDA statuses."""
    for row in direct:
        if row["events"] != 8192 - row["x"][1][0]:
            raise ValueError(f"direct debit at {row['id']}")
        yield json.dumps(
            dict(arm=g2.REF, id=row["id"], times=CLOCKS, x=row["x"])
        )
    for row in cuda:
        for clock, x, check in zip(
            CLOCKS, row["x"], row["checks"], strict=True
        ):
            s = check["status"]
            if (
                s["box_id"] != row["id"]
                or [s["weight"], s["passes"]] != row["arm"]
                or s["time"] != clock
                or s["completed"] * 40 != clock * s["passes"]
                or s["algorithm_mode"] != "optimized"
                or not x[0] == s["members"] == 8192 - s["total_loss"]
            ):
                raise ValueError(f"CUDA status at {row['id']}, {clock} s")
        yield json.dumps(
            dict(arm=row["arm"], id=row["id"], times=CLOCKS, x=row["x"])
        )


def _diagnostics(cuda):
    groups = defaultdict(list)
    for row in cuda:
        for check in row["checks"]:
            groups[(*row["arm"], check["status"]["time"])].append(check)
    for (weight, passes, clock), group in groups.items():
        statuses = [check["status"] for check in group]
        events = [s["total_events"] for s in statuses]
        active = [check["active"] for check in group]
        yield dict(
            weight=weight,
            passes=passes,
            seconds=clock,
            accepted_pairs=sum(events),
            min_events=min(events),
            min_loss=min(s["total_loss"] for s in statuses),
            active_min=min(active),
            active_max=max(active),
            ess_min=min(c["ess"] for c in group),
            max_weight=max(c["largest"] for c in group),
            drift_max=max(c["drift"] for c in group),
            pool_fraction_max=max(
                s["rng_words_consumed"] / s["rng_pool_size"] for s in statuses
            ),
            batch_bytes=max(s["allocated_bytes"] for s in statuses),
        )


def _metrics(analysis, samples):
    for arm, paths in samples.items():
        key = str(arm)
        reference = arm == g2.REF
        # The score stores contrast widths. Retain the underlying mean SE
        # separately so a reader can check the delta calculation offline.
        se = g2.fields(paths).std(axis=0, ddof=1) / np.sqrt(len(paths))
        widths = (
            analysis["reference_width"]
            if reference
            else analysis["halfwidth"][key]
        )
        for i, clock in enumerate(CLOCKS):
            for j, field in enumerate(analysis["fields"]):
                yield dict(
                    w=arm[0],
                    passes=arm[1],
                    seconds=clock,
                    field=field,
                    mean=analysis["means"][key][i][j],
                    se=se[i, j],
                    signed_error=(
                        0.0 if reference else analysis["differences"][key][i][j]
                    ),
                    simultaneous_halfwidth=widths[i][j],
                    limit=g2.TOL[j] / (4 if reference else 1),
                )


def expand(metrics):
    """Restore all original audit columns from the published aggregates."""
    references = {}
    relative = set(np.array(g2.FIELDS)[g2.LIVE][g2.REL])
    for row in metrics:
        key = row["seconds"], row["field"]
        reference = int(row["w"]) == 0
        if reference:
            references[key] = row["mean"]
        error = float(row["signed_error"])
        width = float(row["simultaneous_halfwidth"])
        limit = float(row["limit"])
        yield dict(
            w=row["w"],
            passes=row["passes"],
            seconds=row["seconds"],
            field=row["field"],
            n=1024 if reference else 256,
            mean=row["mean"],
            se=row["se"],
            reference=references[key],
            contrast="relative" if row["field"] in relative else "absolute",
            signed_error=error,
            simultaneous_halfwidth=width,
            lower=error - width,
            upper=error + width,
            limit=limit,
            used=(abs(error) + width) / limit,
            inside=abs(error) + width <= limit,
        )


def table(rows):
    """Serialize with the original CSV dialect, including CRLF."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def regenerate(archive, output):
    """Require exact recovery before writing either public table."""
    direct = _journal(archive / "direct/rows.jsonl", DIRECT)
    cuda = _journal(archive / "cuda/rows.jsonl", CUDA)
    lines = list(_observations(direct, cuda))
    analysis = dry_score.score(lines)
    score = json.dumps(analysis, allow_nan=False, indent=2).encode()
    _verify(score, SCORE, "cuda/score.json")
    samples = dry_score._samples(lines, historical=False)
    metrics = list(_metrics(analysis, samples))
    observed = table(list(_diagnostics(cuda)))
    _verify(table(list(expand(metrics))), METRICS, "audit/metrics.csv")
    _verify(observed, OBSERVED, "regime/observed.csv")
    output.mkdir()
    for name, data in (
        ("metrics.csv", table(metrics)),
        ("observed.csv", observed),
    ):
        (output / name).write_bytes(data.replace(b"\r\n", b"\n"))
    print("Matched score, 420 audit rows and 12 diagnostic rows exactly.")
    print("Direct jumps", sum(row["events"] for row in direct))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    args = parser.parse_args()
    regenerate(args.archive, args.output)
