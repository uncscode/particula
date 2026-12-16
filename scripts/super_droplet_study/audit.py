"""Post-freeze checks on saved development evidence, without resampling."""

import re
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np
from scripts.super_droplet_study import development as dev
from scripts.super_droplet_study import reference as ref

FROZEN_PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "docs/studies/validation/coagulation/native-sampling"
    / "super-droplet-protocol.md"
)


def verify_inventories():
    """Check the generated binary64 inputs against the frozen protocol."""
    expected = re.findall(
        r"^\| (\d+) \| `([0-9a-f]{64})` \|$",
        FROZEN_PROTOCOL.read_text(encoding="utf-8"),
        re.M,
    )
    if [int(n) for n, _ in expected] != [512, 2048, 4096]:
        raise ValueError("missing frozen inventory hashes")
    for n, digest in expected:
        if dev.inventory(dev.initial(int(n))) != digest:
            raise ValueError(f"inventory mismatch for {n} records")


def _match(name, actual, expected):
    """Allow only binary64 reduction noise, without shape broadcasting."""
    values = np.asarray(actual)
    if (
        values.dtype.kind not in "fiu"
        or values.shape != np.shape(expected)
        or not np.isfinite(values).all()
        or not np.allclose(values, expected, rtol=2e-13, atol=2e-14)
    ):
        raise ValueError(f"inconsistent {name}")


def _bins(values):
    bins = np.asarray(values)
    if (
        bins.shape != (4, 9)
        or bins.dtype.kind not in "fiu"
        or not np.isfinite(bins).all()
        or (bins < 0).any()
        or not (bins.sum(axis=1) > 0).all()
        or abs(bins[2].sum() - 1) > 2e-12
    ):
        raise ValueError("invalid trajectory bins")
    return bins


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
        if (
            key not in expected
            or type(seed) is not int
            or seed not in dev.SEEDS
            or seed in blocks[key]
        ):
            raise ValueError("unexpected design or duplicate/invalid seed")
        blocks[key][seed] = row
    if any(len(block) != len(dev.SEEDS) for block in blocks.values()):
        raise ValueError("incomplete seed block")
    return indexed, blocks


def _failure(row, steps):
    """A post-collection check uniquely counts the failing pass as done."""
    done = row["done"]
    if type(done) is not int or not 0 <= done <= steps:
        raise ValueError("invalid pass count")
    drift = row["peak_drift"]
    if not isfinite(drift) or drift < 0:
        raise ValueError("invalid peak drift")
    if drift > 2e-12 and row.get("failure") != "inventory or deficit":
        raise ValueError("peak drift exceeds the conservation limit")
    if "failure" not in row:
        if done != steps:
            raise ValueError("incomplete trajectory")
        return None
    reason = row["failure"]
    postcheck = reason == "inventory or deficit"
    if (
        not isinstance(reason, str)
        or not reason.split(", maximum h")[0].strip()
        or "bins" in row
        or (done == steps and not postcheck)
        or (done == 0 and postcheck)
    ):
        raise ValueError("invalid failure position or payload")
    return reason.split(", maximum h")[0]


def _samples(cell, block, reference):
    """Check reported work and recover complete columns in seed order."""
    rows = [block[seed] for seed in dev.SEEDS]
    failures = Counter()
    complete = []
    for row in rows:
        if reason := _failure(row, cell["steps"]):
            failures[reason] += 1
        else:
            complete.append(_bins(row["bins"]))
            if not 1 <= row["effective"] <= cell["slots"]:
                raise ValueError("invalid effective sample size")
            if not 0 <= row["omitted"] <= 1:
                raise ValueError("invalid omitted share")
        if not 0 <= row["max_bound"] <= cell["ceiling"]:
            raise ValueError("invalid admission bound")
    if dict(failures) != cell["failures"] or cell["passes"] != sum(
        row["done"] for row in rows
    ):
        raise ValueError("inconsistent rejection or pass count")
    _match("max_bound", cell["max_bound"], max(r["max_bound"] for r in rows))
    _match("drift", cell["drift"], max(r["peak_drift"] for r in rows))
    if failures:
        if cell.keys() & {
            "absolute",
            "time",
            "mean_bins",
            "omitted",
            "min_effective",
        }:
            raise ValueError("survivor statistics on rejected cohort")
        return None
    _match("omitted", cell["omitted"], np.mean([r["omitted"] for r in rows]))
    _match("mean_bins", cell["mean_bins"], np.mean(complete, axis=0))
    _match(
        "min_effective",
        cell["min_effective"],
        min(r["effective"] for r in rows),
    )
    return np.stack([ref.errors(bins, reference) for bins in complete])


def _band(cell, name, samples, critical):
    """Check paired means and standard errors with the stored multiplier."""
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
    _match(f"{name} mean", mean, samples.mean(axis=0))
    _match(
        f"{name} SE", se, samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    )
    if not isfinite(band["worst"]) or band["worst"] != np.max(
        np.abs(mean) + critical * se
    ):
        raise ValueError(f"inconsistent {name} band")
    return band["worst"] <= 1


def _check_multiplier(critical, samples):
    """The frozen estimator returns None only when no cohort completed."""
    if all(values is None for values in samples.values()):
        if critical is not None:
            raise ValueError("unexpected confidence multiplier")
    elif (
        type(critical) not in (float, int)
        or not isfinite(critical)
        or critical <= 0
    ):
        raise ValueError("invalid confidence multiplier")


def audit(report, rows):
    """Check the full grid and reported decision before table publication."""
    cells, blocks = _blocks(report["cells"], rows)
    for law, target in ref.TARGETS.items():
        _match("reference", report["reference"][law], ref.verify(law, target))
    critical = report["critical"]
    samples = {
        key: _samples(
            cell, blocks[key], np.asarray(report["reference"][key[0]])
        )
        for key, cell in cells.items()
    }
    _check_multiplier(critical, samples)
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
    if isinstance(report["selected"], bool) or report["selected"] != max(
        survivors, default=None
    ):
        raise ValueError("reported selection disagrees with complete evidence")


if __name__ == "__main__":
    verify_inventories()
