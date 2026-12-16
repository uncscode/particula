"""Compare a regenerated subset with registered production trajectories."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from campaign import Experiment, key

# The six physical quantities saved by campaign.simulate at each time.
HISTORY_FIELDS = {
    "t_h",
    "primary",
    "suspended",
    "LWP",
    "resident_primary",
    "fresh_primary",
}


def read(path):
    """Index complete campaign records by the normalized experiment."""
    opener = gzip.open if path.suffix == ".gz" else open
    records = {}
    with opener(path, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            name = key(Experiment(**record["experiment"]))
            if name in records:
                raise ValueError(f"Duplicate experiment in {path}: {name}")
            records[name] = record
    return records


def compare_fields(expected, actual, context):
    """Match quantities by name, irrespective of JSON member order."""
    if expected.keys() != actual.keys():
        changed = sorted(expected.keys() ^ actual.keys())
        raise AssertionError(f"{context}: different fields {changed}")
    for field, reference in expected.items():
        value = actual[field]
        label = f"{context}.{field}"
        if isinstance(reference, str):
            np.testing.assert_equal(value, reference, err_msg=label)
        else:
            if any(type(v) not in (int, float) for v in (reference, value)):
                raise AssertionError(f"{label}: expected numeric scalars")
            if not (np.isfinite(reference) and np.isfinite(value)):
                raise AssertionError(f"{label}: nonfinite value")
            np.testing.assert_allclose(
                value, reference, rtol=3e-10, atol=2e-10, err_msg=label
            )


def verify(original, replay):
    """Verify endpoints, diagnostics and ordered samples on the same GPU."""
    production, regenerated = read(original), read(replay)
    if len(regenerated) < 6:
        raise AssertionError("Expected at least six replayed experiments")
    for name, actual in regenerated.items():
        expected = production[name]
        for section in ("values", "diagnostics"):
            reference = expected[section]
            observed = actual[section]
            # Older campaigns did not record the mean liquid water path.
            if section == "diagnostics" and (
                "mean_LWP" not in reference or "mean_LWP" not in observed
            ):
                reference = reference.copy()
                observed = observed.copy()
                reference.pop("mean_LWP", None)
                observed.pop("mean_LWP", None)
            compare_fields(reference, observed, f"{name} {section}")
        history = expected["evolution"]
        replayed = actual["evolution"]
        if not history or len(history) != len(replayed):
            raise AssertionError(f"{name}: empty or unequal history lengths")
        for index, (source, sample) in enumerate(
            zip(history, replayed, strict=True)
        ):
            missing = HISTORY_FIELDS - source.keys()
            if missing:
                raise AssertionError(
                    f"{name} evolution[{index}]: missing {sorted(missing)}"
                )
            compare_fields(source, sample, f"{name} evolution[{index}]")
        if expected["integrator"]["GPU"] != actual["integrator"]["GPU"]:
            raise AssertionError(f"{name}: different GPU")
    return len(regenerated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(
        verify(args.production, args.replay),
        "cleanly replayed cases match source outcomes, water budgets and "
        "saved time histories.",
    )
