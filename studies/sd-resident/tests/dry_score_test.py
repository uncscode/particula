"""Offline controls with exact inventories and no physical simulation."""

import json
import sys
from functools import cache
from types import SimpleNamespace

import dry_score
import inference
import numpy as np
import observables
import pytest


@cache
def _observation(level, *, grouped, bias):
    """Use monomer counts for the reference and weighted slots for candidates."""
    # Shift B singles into B dimers to remove exactly bias members.
    counts = {
        (1, 0): 4096 - 10 * level,
        (0, 1): 4096 - 3 * level - 2 * bias,
        (2, 0): level,
        (3, 0): level,
        (4, 0): level,
        (1, 1): level,
        (0, 2): level + bias,
    }
    if not grouped:
        return observables.individual(counts, 8).tolist()
    volume = np.array(list(counts)) * [1, 8] * observables.V0
    state = SimpleNamespace(
        population=np.array([list(counts.values())], dtype=float),
        masses=(1400 * volume)[None, :, :],
        radii=(1e-8 * np.cbrt(volume.sum(axis=1) / observables.V0))[None, :],
        charge=np.zeros((1, len(counts))),
    )
    return observables.grouped(state, 1400 * observables.V0, 8).tolist()


def _journal(bias=0, *, historical=False):
    for index, arm in enumerate(inference.FINE):
        start = 0 if historical else 22000000 + 1000 * index
        for offset in range(256):
            yield _row(arm, start + offset, bias if index == 5 else 0)
    for offset in range(1024):
        yield _row((0, 0), offset if historical else 21000000 + offset, 0)


def _row(arm, path, bias):
    grouped = arm != (0, 0)
    pair = [
        _observation(100 + path % 2, grouped=grouped, bias=0),
        _observation(200 + path % 2, grouped=grouped, bias=bias),
    ]
    return json.dumps(dict(arm=arm, id=path, times=[20, 40], x=pair))


@pytest.mark.parametrize("bias", [0, 128])
def test_full_score(bias):
    """A single biased arm at one clock must fail the entire comparison."""
    original = inference.CANDIDATES
    rows = list(_journal(bias))
    result = dry_score.score(reversed(rows))
    if not bias:
        assert result == dry_score.score(rows)
    assert inference.CANDIDATES is original
    assert len(original) == 9
    assert result["inside"] is (bias == 0)
    assert result["reference_precise"]
    arms = {str((w, p)) for w in (1, 2, 4) for p in (32, 64)}
    assert set(result["means"]) == arms | {"(0, 0)"}
    for key in ("differences", "halfwidth", "worst"):
        assert set(result[key]) == arms
    assert np.shape(result["reference_width"]) == (2, 30)
    number = result["fields"].index("number")
    target = "(4, 64)"
    delta = np.array(result["differences"][target])
    widths = np.array(result["halfwidth"][target])
    assert delta.shape == widths.shape == (2, 30)
    assert np.all(widths > 0)
    # Each unit of level removes eight members from the initial inventory.
    expected = -bias / (8192 - 8 * 200.5)
    np.testing.assert_allclose(delta[:, number], [0, expected], atol=1e-15)
    if bias:
        assert delta[1, number] + widths[1, number] < -0.01


@pytest.mark.parametrize(
    "edit",
    [
        {"id": 22000256},
        {"id": 21000000},
        {"arm": [1, 16]},
        {"arm": [True, 32]},
        {"arm": [1, 64]},
        {"times": [40, 20]},
        {"times": [20, 20]},
        {"x": [[0] * 29] * 2},
        {"x": [[0] * 30]},
        {"x": [[True] * 30] * 2},
    ],
)
def test_bad_record(edit):
    """Reject foreign IDs, schedules, clocks and malformed field vectors."""
    row = json.loads(next(_journal()))
    with pytest.raises(ValueError, match="expected"):
        dry_score.score([json.dumps(row | edit)])


def test_membership():
    """Missing and repeated trajectories cannot compensate for each other."""
    first = next(_journal())
    with pytest.raises(ValueError, match="incomplete"):
        dry_score.score([first])
    with pytest.raises(ValueError, match="duplicate trajectory"):
        dry_score.score([first, first])
    with pytest.raises(ValueError, match="duplicate JSON"):
        dry_score.score(['{"id": 1, "id": 2}'])
    with pytest.raises(ValueError, match="unexpected"):
        dry_score.score([first], historical=True)


def test_wrong_cohort_size():
    """A complete reference cannot compensate for one missing candidate."""
    rows = list(_journal())
    with pytest.raises(ValueError, match="incomplete"):
        dry_score.score(rows[1:])
    with pytest.raises(ValueError, match="incomplete"):
        dry_score.score(rows[:-1])


def test_resampled_denominator():
    """One nonzero mixed gain gives spread but can vanish on resampling."""
    rows = list(_journal())
    for i in range(len(rows) - 1024, len(rows) - 1):
        row = json.loads(rows[i])
        row["x"][0][observables.NAMES.index("mixed")] = 0
        rows[i] = json.dumps(row)
    with pytest.raises(ArithmeticError, match="invalid denominator"):
        dry_score.score(rows)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("B_19.5", 1e-20, "support"),
        ("mixed", float("nan"), "support"),
        ("number", 0, "count"),
        ("bin1", 0.2, "spread"),
    ],
)
def test_invalid_support(field, value, match):
    """Even one bad cohort invalidates the shared analysis."""
    rows = list(_journal())
    for i in range(256 if field == "bin1" else 1):
        row = json.loads(rows[i])
        row["x"][1][observables.NAMES.index(field)] = value
        rows[i] = json.dumps(row)
    with pytest.raises(ArithmeticError, match=match):
        dry_score.score(rows)


@pytest.mark.parametrize(
    ("historical", "critical"),
    [(False, 2.8752363477983605), (True, 2.8742032041607883)],
)
def test_bootstrap_streams(historical, critical):
    """Check both ID conventions and their distinct bootstrap roots."""
    # Independent calculation using the fraction of odd indices per draw
    # to mix the two levels, then order statistic 15,975 of 16,384.
    result = dry_score.score(
        _journal(historical=historical), historical=historical
    )
    assert result["critical"] == pytest.approx(critical, rel=1e-12)


@pytest.mark.parametrize("counts", [(7392, 6588.5), (7392, 8000), (8150, 8120)])
def test_invalid_counts(counts):
    """Reject fractional counts, increasing counts and insufficient loss."""
    rows = list(_journal())
    row = json.loads(rows[0])
    row["x"][0][0], row["x"][1][0] = counts
    rows[0] = json.dumps(row)
    with pytest.raises(ArithmeticError, match="invalid count"):
        dry_score.score(rows)


def test_cli_outcomes(tmp_path, monkeypatch, capsys):
    """Distinguish a failed comparison from a journal parsing error."""
    path = tmp_path / "paths.jsonl"
    monkeypatch.setattr(sys, "argv", ["dry_score.py", str(path)])
    path.write_text("\n".join(_journal(128)), encoding="utf-8")
    assert dry_score.main() == 3
    assert json.loads(capsys.readouterr().out)["inside"] is False
    path.write_text(next(_journal()) + "\n\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        dry_score.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "journal line 2" in captured.err
    assert not captured.out
