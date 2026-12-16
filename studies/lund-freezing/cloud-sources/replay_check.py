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
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}:{number}") from error
            name = key(Experiment(**record["experiment"]))
            if name in records:
                raise ValueError(f"Duplicate experiment in {path}: {name}")
            records[name] = record
    return records


def numeric(value, label):
    """Reject JSON booleans, strings, arrays and nonfinite quantities."""
    if type(value) not in (int, float):
        raise AssertionError(f"{label}: expected numeric scalar")
    if not np.isfinite(value):
        raise AssertionError(f"{label}: nonfinite value")
    return value


def compare_fields(
    expected, actual, context, *, required=(), optional_mean=False
):
    """Match quantities by name, irrespective of JSON member order."""
    missing = set(required) - expected.keys()
    if missing:
        raise AssertionError(f"{context}: missing {sorted(missing)}")
    changed = expected.keys() ^ actual.keys()
    if optional_mean and "mean_LWP" in changed:
        # Only the absence of this older diagnostic is optional.
        supplied = expected if "mean_LWP" in expected else actual
        numeric(supplied["mean_LWP"], f"{context}.mean_LWP")
        changed.remove("mean_LWP")
    if changed:
        raise AssertionError(f"{context}: different fields {sorted(changed)}")
    common = expected.keys() & actual.keys()
    if not common:
        raise AssertionError(f"{context}: no shared measurements")
    for field in sorted(common):
        label = f"{context}.{field}"
        value, reference = actual[field], expected[field]
        if field == "case":
            # cloud.snapshot includes the case name alongside numeric outputs.
            if not isinstance(reference, str) or value != reference:
                raise AssertionError(f"{label}: different case names")
        else:
            np.testing.assert_allclose(
                numeric(value, label),
                numeric(reference, label),
                rtol=3e-10,
                atol=2e-10,
                err_msg=label,
            )


def gpu_name(record):
    """Require the recorded model name, even when both ledgers omit it."""
    model = record["integrator"].get("GPU")
    if not isinstance(model, str) or not model.strip():
        raise AssertionError("Missing GPU model")
    return model


def verify(original, replay):
    """Verify endpoints, diagnostics and ordered samples on the same GPU."""
    production, regenerated = read(original), read(replay)
    if len(regenerated) < 6:
        raise AssertionError("Expected at least six replayed experiments")
    for name, actual in regenerated.items():
        if name not in production:
            raise AssertionError(f"{name}: experiment not in production")
        expected = production[name]
        compare_fields(
            expected["values"],
            actual["values"],
            f"{name} values",
            required=HISTORY_FIELDS | {"IWP"},
        )
        compare_fields(
            expected["diagnostics"],
            actual["diagnostics"],
            f"{name} diagnostics",
            optional_mean=True,
        )
        history = expected["evolution"]
        replayed = actual["evolution"]
        if not history or len(history) != len(replayed):
            raise AssertionError(f"{name}: empty or unequal history lengths")
        for index, (source, sample) in enumerate(
            zip(history, replayed, strict=True)
        ):
            compare_fields(
                source,
                sample,
                f"{name} evolution[{index}]",
                required=HISTORY_FIELDS,
            )
        if gpu_name(expected) != gpu_name(actual):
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
