"""Post-freeze checks on saved development evidence, without resampling."""

from collections import Counter
from math import isfinite

import numpy as np
from scripts.super_droplet_study import development as dev
from scripts.super_droplet_study import reference as ref


def _design(row):
    key = row["law"], row["slots"], row["ceiling"], row["steps"]
    if row["h"] != ref.TARGETS[key[0]] / ref.CLOCK / key[3]:
        raise ValueError("inconsistent timestep")
    return key


def _blocks(cells, rows):
    """Require every design once and every seed once, even after rejection."""
    expected = set(dev.designs())
    indexed = {_design(cell): cell for cell in cells}
    if indexed.keys() != expected or len(indexed) != len(cells):
        raise ValueError("incomplete or duplicate design")
    blocks = {key: {} for key in expected}
    for row in rows:
        key, seed = _design(row), row["seed"]
        if key not in expected or seed not in dev.SEEDS or seed in blocks[key]:
            raise ValueError("unexpected design or duplicate/invalid seed")
        blocks[key][seed] = row
    if any(len(block) != len(dev.SEEDS) for block in blocks.values()):
        raise ValueError("incomplete seed block")
    return indexed, blocks


def _samples(cell, block, reference):
    """Recover endpoint columns only for detecting unsupported constants."""
    rows = [block[seed] for seed in dev.SEEDS]
    failures = Counter()
    for row in rows:
        if "failure" in row:
            if not 0 <= row["done"] < cell["steps"]:
                raise ValueError("invalid failure position")
            failures[row["failure"].split(", maximum h")[0]] += 1
        elif row["done"] != cell["steps"]:
            raise ValueError("incomplete trajectory")
    if dict(failures) != cell["failures"] or cell["passes"] != sum(
        row["done"] for row in rows
    ):
        raise ValueError("inconsistent rejection or pass count")
    if failures:
        if "absolute" in cell or "time" in cell:
            raise ValueError("survivor statistics on rejected cohort")
        return None
    return np.stack(
        [ref.errors(np.asarray(row["bins"]), reference) for row in rows]
    )


def _band(cell, name, samples, critical):
    """Validate archived bands without estimating new means or intervals."""
    if name not in cell:
        raise ValueError(f"missing {name} band")
    # Even an exactly repeated float can differ from its computed mean.
    if not np.isfinite(samples).all() or np.any(
        (samples == samples[0]).all(axis=0)
    ):
        raise ValueError(f"nonfinite or constant {name} column")
    band = cell[name]
    mean, se = np.asarray(band["mean"]), np.asarray(band["se"])
    if (
        mean.shape != (20,)
        or se.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(se).all()
        or (se <= 0).any()
    ):
        raise ValueError(f"invalid {name} endpoints")
    if not isfinite(band["worst"]) or band["worst"] != np.max(
        np.abs(mean) + critical * se
    ):
        raise ValueError(f"inconsistent {name} band")
    return band["worst"] <= 1


def audit(report, rows):
    """Check the full grid and reported decision before table publication."""
    cells, blocks = _blocks(report["cells"], rows)
    critical = report["critical"]
    if not isfinite(critical) or critical <= 0:
        raise ValueError("invalid confidence multiplier")
    samples = {
        key: _samples(
            cell, blocks[key], np.asarray(report["reference"][key[0]])
        )
        for key, cell in cells.items()
    }
    survivors = set(dev.CEILINGS)
    for key, cell in cells.items():
        law, slots, ceiling, steps = key
        values = samples[key]
        if values is None:
            if slots == dev.SLOTS:
                survivors.discard(ceiling)
            continue
        passed = _band(cell, "absolute", values, critical)
        finest = max(k[3] for k in cells if k[:3] == key[:3])
        target = samples[law, slots, ceiling, finest]
        if slots == dev.SLOTS and steps != finest and target is not None:
            time_passed = _band(cell, "time", values - target, critical)
            passed = passed and time_passed
        elif "time" in cell:
            raise ValueError("unexpected time band")
        if slots == dev.SLOTS and (not passed or target is None):
            survivors.discard(ceiling)
    if report["selected"] != max(survivors, default=None):
        raise ValueError("reported selection disagrees with complete evidence")
