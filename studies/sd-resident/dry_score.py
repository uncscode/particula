"""Score independent two-clock dry trajectories under the frozen G2 gates."""

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import finite_box
import numpy as np
import observables

G2 = Path(__file__).resolve().parents[1] / "sd-g2"


def _fine_inference():
    """Load a private instance so concurrent G2 users keep all their arms."""
    for dependency in (finite_box, observables):
        if Path(dependency.__file__).resolve().parent != G2:
            raise ImportError(f"Expected {dependency.__name__} from {G2}")
    spec = spec_from_file_location("fine_inference", G2 / "inference.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    # Only the descriptive reductions used the extra diagnostic schedules.
    module.CANDIDATES = module.FINE
    return module


g2 = _fine_inference()


def _cohorts(historical):
    """Map each (weight, passes) to its predeclared trajectory IDs."""
    arms = {g2.REF: range(1024) if historical else range(21000000, 21001024)}
    for index, arm in enumerate(g2.FINE):
        start = 0 if historical else 22000000 + 1000 * index
        arms[arm] = range(start, start + 256)
    return arms


def _unique_keys(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON key")
    return record


def _trajectory(record):
    """Require an ordered pair of raw G2 reductions, before adding changes."""
    keys = {"arm", "id", "times", "x"}
    if not isinstance(record, dict) or record.keys() != keys:
        raise ValueError("expected arm, id, times and x")
    arm, path, values = record["arm"], record["id"], record["x"]
    if (
        not isinstance(arm, list)
        or len(arm) != 2
        or any(type(i) is not int for i in (*arm, path))
    ):
        raise ValueError("expected integer weight, passes and id")
    if record["times"] != [20, 40]:
        raise ValueError("expected observations at 20 and 40 seconds")
    if (
        not isinstance(values, list)
        or len(values) != 2
        or any(
            not isinstance(row, list)
            or len(row) != len(observables.NAMES)
            or any(type(v) not in (int, float) for v in row)
            for row in values
        )
    ):
        raise ValueError("expected two numeric G2 field vectors")
    return tuple(arm), path, values


def _samples(lines, historical):
    cohorts = _cohorts(historical)
    rows = {arm: {} for arm in cohorts}
    for line_no, line in enumerate(lines, start=1):
        try:
            arm, path, values = _trajectory(
                json.loads(line, object_pairs_hook=_unique_keys)
            )
        except ValueError as error:
            raise ValueError(f"journal line {line_no}: {error}") from error
        if arm not in cohorts or path not in cohorts[arm]:
            raise ValueError(
                f"journal line {line_no}: unexpected arm or id {arm} {path}"
            )
        if path in rows[arm]:
            raise ValueError(
                f"journal line {line_no}: duplicate trajectory {arm} {path}"
            )
        rows[arm][path] = values

    samples = {}
    for arm, ids in cohorts.items():
        if len(rows[arm]) != len(ids):
            raise ValueError(f"incomplete cohort {arm}")
        # Bootstrap indices refer to ID order, independent of journal order.
        x = np.array([rows[arm][i] for i in ids], dtype=np.float64)
        number = x[:, :, 0]
        if (
            not np.all(x[:, :, :3] > 0)
            or np.any(number != np.floor(number))
            or np.any(number[:, 1] > number[:, 0])
            or np.any(number[:, 1] > 0.99 * g2.BASE[0])
        ):
            raise ArithmeticError(f"invalid count, loss or moment in {arm}")
        samples[arm] = x
    return samples


def score(lines, *, historical=False):
    """Return the G2 analysis of a complete JSONL cohort, or reject it.

    Historical controls require the original zero-based IDs and seed.
    G2 checks support, structural zeros, spread and resampled denominators.
    """
    root = 0x47324202 if historical else 0x51443101
    if type(np.random.default_rng(root).bit_generator) is not np.random.PCG64:
        raise RuntimeError("G2 requires PCG64")
    return g2.score(_samples(lines, historical), root=root)


def main():
    """Print signed contrasts and simultaneous widths for both clocks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument(
        "--g2-control", action="store_true", help="use original G2 IDs and seed"
    )
    args = parser.parse_args()
    try:
        with args.journal.open(encoding="utf-8") as lines:
            analysis = score(lines, historical=args.g2_control)
        print(json.dumps(analysis, allow_nan=False))
    except (ValueError, ArithmeticError, OSError) as error:
        parser.error(str(error))
    return 0 if analysis["inside"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
