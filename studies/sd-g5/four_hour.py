"""Offline four-hour G5d7 budget check. See four_hour.md for scope."""

import hashlib
import json
import sys
from collections import defaultdict
from math import ceil, sqrt
from pathlib import Path

import numpy as np
from admission import OVERHEAD, WET
from scipy.stats import norm
from timing_budget import MARGIN, S2

LIMIT = 4 * 3600
FAMILY = 896
Z = norm.isf(0.025 / FAMILY)
CAP = 350_000  # Largest group accepted by scoring_gpu.
SIZE = 128  # Candidate paths per timed dispatch.
VARIANTS = ("base", "collision", "growth", "cycle")
# S2 baseline endpoints with one to four survivors.
REFERENCE = (1068, 887, 106, 2)
# Mean gross uptake plus release of the same 2,063 paths in kg per box.
GROSS = 8.033569589755753e-22
# Collision-refined minus baseline survivors, from -3 to 2, on 807 paths.
# Halving the cycle gave the same change on every path.
SHIFTS = {
    ("CG", 128): (0, 15, 180, 441, 166, 5),
    ("CG", 256): (0, 4, 140, 497, 164, 2),
    ("GC", 128): (1, 16, 152, 467, 168, 3),
    ("GC", 256): (0, 6, 147, 488, 166, 0),
    ("GCG", 128): (0, 8, 137, 484, 174, 4),
    ("GCG", 256): (0, 6, 160, 477, 159, 5),
}
# Growth-refined minus baseline gross uptake, mean and sample SD in kg.
UPTAKE = {
    ("CG", 128): (-1.1079121388243145e-23, 1.7446280103109812e-24),
    ("CG", 256): (-2.0203089506886052e-24, 2.0583682784779865e-25),
    ("GC", 128): (-1.150038204585742e-23, 1.5719142226409131e-25),
    ("GC", 256): (-2.04332223407788e-24, 1.4467612627491095e-25),
    ("GCG", 128): (-2.0298028680708354e-24, 2.0420482209361847e-25),
    ("GCG", 256): (-8.787630533952467e-25, 8.429643113320741e-26),
}
# Slowest-fit limits per 128-path dispatch in ns, in VARIANTS order.
COST = {
    ("CG", 128): (96429348, 139327224, 117826436, 160771322),
    ("CG", 256): (154842564, 252308408, 191356980, 293127868),
    ("GC", 128): (94447870, 130532768, 112831494, 164410050),
    ("GC", 256): (159089942, 250043744, 207063094, 285791992),
    ("GCG", 128): (123171154, 160212266, 173357528, 206418902),
    ("GCG", 256): (197799648, 285092744, 318257478, 373621570),
}


def moments(values, counts):
    """Return the mean and sample SD of integer outcomes."""
    n = sum(counts)
    mean = sum(v * c for v, c in zip(values, counts, strict=True)) / n
    square = sum(
        c * (v - mean) ** 2 for v, c in zip(values, counts, strict=True)
    )
    return mean, sqrt(square / (n - 1))


def paths(sd, allowance):
    """Normal planning estimate for one simultaneous half-width."""
    return max(128, ceil((Z * sd / allowance) ** 2))


def reference():
    """Size the shared baseline against a quarter of 1% of mean count."""
    mean, sd = moments(range(1, 5), REFERENCE)
    return mean, paths(sd, 0.0025 * mean)


def candidate(mean):
    """Yield required paths and dispatch seconds for every complete cell.

    The scorer pairs all four variants by path, so each cell needs them all
    at the size set by its noisiest quarter-tolerance refinement.
    """
    for cell, counts in SHIFTS.items():
        n = paths(moments(range(-3, 3), counts)[1], 0.0025 * mean)
        yield cell, n, ceil(n / SIZE) * sum(COST[cell]) / 1e9


def growth():
    """Yield mean uptake shifts and half-widths over the quarter limit."""
    quarter = 0.0025 * GROSS
    for cell, (mean, sd) in UPTAKE.items():
        n = sum(SHIFTS[cell])
        yield cell, mean / quarter, Z * sd / sqrt(n) / quarter


def budget(n, mean):
    """Return wet and candidate seconds before any scoring or output."""
    wet = ceil(n / S2.batch) * sum(MARGIN * t for t in WET.values())
    return wet, sum(seconds for _, _, seconds in candidate(mean))


def verify_reference(s2):
    """Recover the survivor counts and gross transfer from the S2 run."""
    ids, counts, gross = [], [], []
    for file in sorted(Path(s2).glob("*/base_wet.npz")):
        with np.load(file) as data:
            for name in data.files:
                box = data[name]["box"]
                box = box[box["observed"] == 1]
                ids.extend(box["path_id"])
                counts.extend((box["a"] + box["b"] > 0).sum(axis=1))
                gross.extend(box["gross"].sum(axis=1))
    if len(set(ids)) != len(ids) or tuple(np.bincount(counts)[1:]) != REFERENCE:
        raise ValueError("Reference endpoints differ")
    if not np.isclose(np.mean(gross), GROSS, rtol=1e-12, atol=0):
        raise ValueError("Reference gross transfer differs")


def verify_candidate(run):
    """Recover paired changes and limits from the 24-setting diagnostic."""
    root = Path(run)
    records = [
        json.loads(line)
        for line in (root / "ledger.jsonl").read_text().splitlines()
    ]
    digests = {r["returned"]: r["sha256"] for r in records if "returned" in r}
    limits = {
        tuple(r["cell"]): r["limit"]
        for r in records
        if "limit" in r and "group" not in r
    }
    rows = defaultdict(list)
    for r in records:
        if "attempt" not in r or r["group"] not in ("fit", "full", "tail"):
            continue
        file = root / f"{r['attempt']:03}.npz"
        if (
            hashlib.sha256(file.read_bytes()).hexdigest()
            != digests[r["attempt"]]
        ):
            raise ValueError("Candidate archive differs")
        with np.load(file) as data:
            # Survivors and gross uptake in METRICS order.
            rows[tuple(r["cell"])].append(
                np.column_stack((data["ids"], data["metrics"][:, [0, 6]]))
            )
    for cell in SHIFTS:
        data = [np.concatenate(rows[(*cell, v)]) for v in VARIANTS]
        base, collision, refined, cycle = data
        if any((d[:, 0] != base[:, 0]).any() for d in data):
            raise ValueError("Unpaired candidate paths")
        change = (collision - base)[:, 1].astype(int)
        uptake = (refined - base)[:, 2]
        if (
            tuple(np.bincount(change + 3, minlength=6)) != SHIFTS[cell]
            or (cycle[:, 1] != collision[:, 1]).any()
            or tuple(limits[(*cell, v)] for v in VARIANTS) != COST[cell]
            or not np.allclose(
                (uptake.mean(), uptake.std(ddof=1)),
                UPTAKE[cell],
                rtol=1e-9,
                atol=0,
            )
        ):
            raise ValueError(f"Candidate inputs differ {cell}")


def report():
    """Print the updated estimate, then the smaller original scenario."""
    print("order level required_paths dispatch_seconds")
    mean, n = reference()
    for cell, size, seconds in candidate(mean):
        print(*cell, size, f"{seconds:.3f}")
    print("order level uptake_shift half_width (quarter limits)")
    for cell, shift, half in growth():
        print(*cell, f"{shift:.3f}", f"{half:.3f}")
    print("reference_paths wet_s candidate_s overhead_s balance_s")
    # 220,575 came from 11 single and 21 double survivors.
    for size, scale in ((n, mean), (220_575, 1.65625)):
        wet, cells = budget(size, scale)
        balance = LIMIT - OVERHEAD - wet - cells
        values = (wet, cells, OVERHEAD, balance)
        print(size, *(f"{x:.3f}" for x in values))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        verify_reference(sys.argv[1])
        verify_candidate(sys.argv[2])
        print("Archived inputs match")
    elif len(sys.argv) != 1:
        raise SystemExit("Usage: four_hour.py [S2_RUN CANDIDATE_RUN]")
    report()
