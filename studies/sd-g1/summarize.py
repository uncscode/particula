"""Reduce only the successful job. Keep all attempts as separate evidence."""

import json
import sys
from collections import defaultdict
from math import hypot, sqrt
from pathlib import Path
from statistics import mean, median, stdev


def rows(path):
    """Yield evidence records from pytest output."""
    for line in Path(path).read_text().splitlines():
        if "G1 {" in line:
            yield json.loads(line.split("G1 ", 1)[1])


def reduce_log(path):
    """Report independent SE, absolute activity and phase medians."""
    groups = defaultdict(list)
    for row in rows(path):
        if "seed" in row:
            groups[row["N"], row["steps"], row["w"], row["arm"]].append(row)
    estimates = {}
    for key, runs in groups.items():
        n, steps, w, arm = key
        cost = [r["seconds"] * 1000 for r in runs]
        losses = [r["loss"] / n for r in runs]
        events = [sum(p["accepted"] for p in r["passes"]) for r in runs]
        se = stdev(losses) / sqrt(len(losses))
        estimates[key] = mean(losses), se
        print(
            n,
            steps,
            w,
            arm,
            len(runs),
            "loss,sd,se",
            *[round(v, 7) for v in (mean(losses), stdev(losses), se)],
            "events",
            round(mean(events), 2),
            "min",
            min(events),
            "nm,mixed,ess",
            *[
                round(mean(r[k] for r in runs), 6)
                for k in ("mean_nm", "mixed", "ess")
            ],
            "ms",
            *[round(v, 3) for v in (median(cost), min(cost), max(cost))],
            "phases",
            {
                k: round(median(r["phases"][k] * 1000 for r in runs), 3)
                for k in runs[0]["phases"]
            },
        )
    for (n, steps, w, arm), (value, se) in estimates.items():
        if arm not in ("numpy", "sampled"):
            continue
        native, s = estimates[n, steps, 1, "native"]
        print(
            n, steps, w, arm, "minus native, SE", value - native, hypot(se, s)
        )


if __name__ == "__main__":
    reduce_log(sys.argv[1])
