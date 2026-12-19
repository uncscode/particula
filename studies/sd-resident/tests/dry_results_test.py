"""Check the measured dry tables without physical runs or private journals."""

import csv
import hashlib
import math
from collections import Counter
from itertools import product
from pathlib import Path

import dry_results
import pytest

HERE = Path(__file__).resolve().parents[1]
ARMS = list(product((1, 2, 4), (32, 64)))
CRITICAL = 3.7578951659268505
RELATIVE = {
    "number": 0.01,
    "area_m2": 0.01,
    "volume_second_m6": 0.03,
    "loss": 0.10,
    "area_loss": 0.10,
    "second_gain": 0.10,
    "mix_gain": 0.10,
}


def _read(name):
    with (HERE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_archived_tables():
    """Recover both original CSV digests, including endpoints and decisions."""
    audit = list(dry_results.expand(_read("metrics.csv")))
    observed = _read("observed.csv")
    for rows, expected in (
        (audit, dry_results.METRICS),
        (observed, dry_results.OBSERVED),
    ):
        assert hashlib.sha256(dry_results.table(rows)).hexdigest() == expected


def test_all_contrasts_and_precision():
    """Recompute signed errors and delta widths from the two cohort SEs."""
    rows = _read("metrics.csv")
    fields = [r["field"] for r in rows[:30]]
    assert len(set(fields)) == 30
    assert RELATIVE.keys() <= set(fields)
    expected = product([(0, 0), *ARMS], (20, 40), fields)
    references = {}
    used = {True: [], False: []}
    for row, (arm, clock, field) in zip(rows, expected, strict=True):
        assert (int(row["w"]), int(row["passes"])) == arm
        assert int(row["seconds"]) == clock and row["field"] == field
        mean, se = float(row["mean"]), float(row["se"])
        assert mean > 0 and se > 0
        reference = arm == (0, 0)
        if reference:
            references[clock, field] = mean, se
        target, target_se = references[clock, field]
        scale = target if field in RELATIVE else 1
        error = (mean - target) / scale
        gradient = mean / target if field in RELATIVE else 1
        spread = (
            target_se if reference else math.hypot(se, gradient * target_se)
        )
        width = float(row["simultaneous_halfwidth"])
        assert float(row["signed_error"]) == error
        assert math.isclose(width, CRITICAL * (spread / scale), rel_tol=1e-15)
        limit = RELATIVE.get(field, 0.02) / (4 if reference else 1)
        assert float(row["limit"]) == limit
        assert abs(error) + width <= limit
        used[reference].append((abs(error) + width) / limit)
    assert max(used[True]) == 0.3159272948720308
    assert max(used[False]) == 0.6763932775350984


def test_bias_across_fields():
    """Count intervals excluding zero and check the reported directions."""
    rows = [r for r in _read("metrics.csv") if int(r["w"])]
    offsets = [
        r
        for r in rows
        if abs(float(r["signed_error"])) > float(r["simultaneous_halfwidth"])
    ]
    assert len(offsets) == 231
    assert Counter(r["seconds"] for r in offsets) == {"20": 118, "40": 113}
    assert len({r["field"] for r in offsets}) == 26
    for field, sign in (
        ("number", -1),
        ("area_m2", -1),
        ("count_11.5", -1),
        ("mixed", 1),
        ("overflow", 1),
    ):
        errors = [
            float(r["signed_error"]) for r in offsets if r["field"] == field
        ]
        assert errors and all(sign * error > 0 for error in errors)
    changes = [r for r in rows if float(r["limit"]) == 0.10]
    peak = max(changes, key=lambda r: abs(float(r["signed_error"])))
    assert (peak["field"], peak["seconds"], peak["w"], peak["passes"]) == (
        "mix_gain",
        "20",
        "4",
        "32",
    )
    report = " ".join((HERE / "results.md").read_text().split())
    assert "231 excluded zero across 26 of the 30 fields" in report
    assert "118 such intervals at 20 s and 113 at 40 s" in report
    assert (
        f"largest relative offset was {float(peak['signed_error']):+.2%}"
        in report
    )


def test_reported_count_bias():
    """Tie the displayed percent intervals and member offsets to the data."""
    counts = {
        (int(r["w"]), int(r["passes"]), int(r["seconds"])): r
        for r in _read("metrics.csv")
        if r["field"] == "number"
    }
    report = (HERE / "results.md").read_text()
    for w, passes in ARMS:
        cells = []
        for clock in (20, 40):
            row = counts[w, passes, clock]
            d = float(row["signed_error"])
            h = float(row["simultaneous_halfwidth"])
            assert d < 0
            assert (d + h >= 0) == ((w, passes, clock) == (4, 64, 20))
            cells.append(f"{d:.3%} [{d - h:.3%}, {d + h:+.3%}]")
        delta = float(counts[w, passes, 40]["mean"]) - float(
            counts[0, 0, 40]["mean"]
        )
        assert (
            f"| {w} | {passes} | {cells[0]} | {cells[1]} | {delta:.2f} |"
            in report
        )


def test_diagnostic_boundaries():
    """Count cumulative events only at the last clock and distinguish loss."""
    rows = _read("observed.csv")
    for row, ((w, passes), clock) in zip(
        rows, product(ARMS, (20, 40)), strict=True
    ):
        assert (int(row["weight"]), int(row["passes"])) == (w, passes)
        assert float(row["seconds"]) == clock
        assert 0 < int(row["min_events"]) <= int(row["min_loss"])
        assert 0 < float(row["ess_min"]) <= int(row["active_min"])
        assert int(row["active_max"]) <= 8192 // w
        assert int(row["max_weight"]) == w
        assert float(row["drift_max"]) == 0
        assert 0 < float(row["pool_fraction_max"]) <= 1
    final = rows[1::2]
    assert sum(int(r["accepted_pairs"]) for r in final) == 2839058
    assert min(int(r["min_events"]) for r in final) == 873
    assert min(int(r["min_loss"]) for r in final) == 2558
    assert min(float(r["ess_min"]) for r in rows) == 1754.5536110426424
    assert max(int(r["batch_bytes"]) for r in rows) == 78560680


@pytest.mark.parametrize("invalid", ["direct", "cuda"])
def test_wrong_input_stops_before_publication(tmp_path, monkeypatch, invalid):
    """A different journal cannot be relabelled as the measured cohort."""
    for stage in ("direct", "cuda"):
        (tmp_path / stage).mkdir()
        (tmp_path / stage / "rows.jsonl").write_bytes(b"{}\n")
    if invalid == "cuda":
        monkeypatch.setattr(
            dry_results, "DIRECT", hashlib.sha256(b"{}\n").hexdigest()
        )
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256 mismatch") as failure:
        dry_results.regenerate(tmp_path, output)
    assert str(tmp_path / invalid / "rows.jsonl") in str(failure.value)
    assert not output.exists()
