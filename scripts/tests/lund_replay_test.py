"""Exercise the Lund ledger comparison without loading the CUDA solver."""

import gzip
import json
import runpy
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = (
    Path(__file__).resolve().parents[2] / "studies/lund-freezing/cloud-sources"
)


@pytest.fixture
def replay(tmp_path, monkeypatch):
    """Use complete published case settings and synthetic histories."""
    # Campaign imports the historical model. These complete experiment
    # dictionaries need no constructor defaults to build their sorted keys.
    monkeypatch.setitem(
        sys.modules,
        "campaign",
        SimpleNamespace(
            Experiment=dict, key=lambda case: json.dumps(case, sort_keys=True)
        ),
    )
    verify = runpy.run_path(str(SOURCE / "replay_check.py"))["verify"]
    cases = json.loads((SOURCE / "replay-cases.json").read_text())
    sample = {
        "t_h": 1.0,
        "primary": 3.0,
        "suspended": 0.5,
        "LWP": 21.0,
        "resident_primary": 2.0,
        "fresh_primary": 1.0,
    }
    rows = [
        {
            "experiment": case,
            "integrator": {"GPU": "fixture"},
            "values": {**sample, "t_h": 6.0, "IWP": 0.2, "case": case["donor"]},
            "diagnostics": {"mean_LWP": 21.0, "resident_wet_h": 0.5},
            "evolution": [sample.copy(), {**sample, "t_h": 6.0}],
        }
        for case in cases[:6]
    ]
    production = tmp_path / "production.jsonl.gz"
    original = deepcopy(rows)

    def compare(reference=None):
        with gzip.open(production, "wt") as stream:
            for row in original if reference is None else reference:
                stream.write(json.dumps(row) + "\n")
        path = tmp_path / "replay.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return verify(production, path)

    return rows, compare


def test_reordered_history(replay):
    """JSON ordering and the historical optional diagnostic are immaterial."""
    rows, compare = replay
    rows.reverse()
    row = rows[0]
    del row["diagnostics"]["mean_LWP"]
    history = row["evolution"][0]
    history["primary"] = history.pop("primary")
    assert compare() == 6


def test_renamed_history(replay):
    """The same values under a different physical quantity must fail."""
    rows, compare = replay
    history = rows[0]["evolution"][0]
    history["IWP"] = history.pop("fresh_primary")
    with pytest.raises(AssertionError, match="fresh_primary"):
        compare()


@pytest.mark.parametrize("field", ["t_h", "LWP", "resident_primary"])
def test_changed_history(replay, field):
    """Endpoint agreement cannot excuse drift in an intermediate sample."""
    rows, compare = replay
    rows[-1]["evolution"][0][field] += 0.01
    with pytest.raises(AssertionError, match=field):
        compare()


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("values", "primary", 2.0),
        ("values", "case", "wrong"),
        ("diagnostics", "resident_wet_h", 0.6),
        ("integrator", "GPU", "other"),
    ],
)
def test_changed_run(replay, section, field, value):
    """History agreement cannot excuse endpoint, budget or device changes."""
    rows, compare = replay
    rows[0][section][field] = value
    with pytest.raises(AssertionError, match=field):
        compare()


def test_duplicate_experiment(replay):
    """A matching later entry must not hide an earlier mismatch."""
    rows, compare = replay
    rows.append(deepcopy(rows[0]))
    rows[0]["values"]["primary"] = 9.0
    with pytest.raises(ValueError, match="Duplicate experiment"):
        compare()


def test_short_subset(replay):
    """Retain the minimum of six distinct replays."""
    rows, compare = replay
    rows.pop()
    with pytest.raises(AssertionError, match="six"):
        compare()


def test_missing_history(replay):
    """A truncated trajectory cannot pass on its shared prefix."""
    rows, compare = replay
    rows[1]["evolution"].pop()
    with pytest.raises(AssertionError, match="history"):
        compare()


def test_nonfinite_history(replay):
    """Reject nonfinite quantities explicitly, before applying tolerances."""
    rows, compare = replay
    rows[2]["evolution"][0]["suspended"] = float("nan")
    with pytest.raises(AssertionError, match="suspended: nonfinite"):
        compare()


@pytest.mark.parametrize("value", [[1.0], True])
def test_history_requires_scalars(replay, value):
    """A length-one array or Boolean is not an elapsed time in hours."""
    rows, compare = replay
    rows[1]["evolution"][0]["t_h"] = value
    with pytest.raises(AssertionError, match="t_h: expected numeric"):
        compare()


def test_incomplete_reference(replay):
    """Even matching records must contain the saved water path."""
    rows, compare = replay
    del rows[0]["evolution"][0]["LWP"]
    with pytest.raises(AssertionError, match="missing.*LWP"):
        compare(rows)


def test_matching_text_is_not_a_measurement(replay):
    """Reject the same invalid water path in both ledgers."""
    rows, compare = replay
    rows[0]["evolution"][0]["LWP"] = "NaN"
    with pytest.raises(AssertionError, match="LWP: expected numeric"):
        compare(rows)


@pytest.mark.parametrize("missing", ["original", "replay"])
def test_invalid_optional_mean(replay, missing):
    """Omitting the mean on one side cannot hide a bad value on the other."""
    rows, compare = replay
    original = deepcopy(rows)
    old, new = (original, rows) if missing == "original" else (rows, original)
    del old[0]["diagnostics"]["mean_LWP"]
    new[0]["diagnostics"]["mean_LWP"] = float("nan")
    with pytest.raises(AssertionError, match="mean_LWP: nonfinite"):
        compare(original)


@pytest.mark.parametrize("gpu", [None, "", "  "])
def test_matching_missing_device(replay, gpu):
    """GPU parity needs an actual device name in each record."""
    rows, compare = replay
    rows[0]["integrator"]["GPU"] = gpu
    with pytest.raises(AssertionError, match="GPU"):
        compare(rows)


def test_unknown_experiment(replay):
    """A replay must belong to the supplied set of production runs."""
    rows, compare = replay
    rows[0]["experiment"]["seed"] = -1
    with pytest.raises(AssertionError, match="not in production"):
        compare()


@pytest.mark.parametrize("section", ["values", "diagnostics"])
def test_empty_section(replay, section):
    """Equal empty objects provide no endpoint or diagnostic evidence."""
    rows, compare = replay
    rows[0][section].clear()
    with pytest.raises(AssertionError, match=section):
        compare(rows)


def test_reordered_samples(replay):
    """Only the order of fields within a sample is immaterial."""
    rows, compare = replay
    rows[1]["evolution"].reverse()
    with pytest.raises(AssertionError, match="t_h"):
        compare()
