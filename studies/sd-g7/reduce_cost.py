"""Require paired path fingerprints before summarizing window timings."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def load(directory, variant, block):
    """Index a complete block of positive timings with four digests per row."""
    records = json.loads((directory / f"{variant}-{block}.json").read_text())
    rows = {}
    for row in records:
        key = row["backend"], row["weight"], row["passes"], row["index"]
        if key in rows or not 0 < row["seconds"] < math.inf:
            raise ValueError("invalid timing")
        if len(row["checks"]) != 4 or any(
            len(bytes.fromhex(check)) != 32 for check in row["checks"]
        ):
            raise ValueError("invalid checks")
        rows[key] = row
    expected = {
        (backend, w, p, idx)
        for backend in ("cuda:0", "numpy")
        for w in (1, 2, 4)
        for p in (32, 64)
        for idx in (1026 + 2 * block, 1027 + 2 * block)
    }
    if rows.keys() != expected:
        raise ValueError("incomplete block")
    return rows


def compare(directory):
    """Check warm-up, profile and comparison paths within each backend."""
    seen = {}
    for block in (0, 1):
        old = load(directory, "original", block)
        new = load(directory, "candidate", block)
        for key, row in old.items():
            if row["checks"] != new[key]["checks"]:
                raise ValueError(f"changed trajectory for {key}")
            ids = (1024, 1025, 1026 + 2 * block, 1027 + 2 * block)
            for index, digest in zip(ids, row["checks"], strict=True):
                path = (*key[:3], index)
                if seen.setdefault(path, digest) != digest:
                    raise ValueError(f"inconsistent replay for {path}")
            yield (*key, row["seconds"], new[key]["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    records = list(compare(parser.parse_args().directory))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["backend", "weight", "passes", "id", "original_s", "candidate_s"]
    )
    writer.writerows(records)
