"""Regression checks for the late CLOUD 1833 score conventions."""

import csv
from pathlib import Path
from runpy import run_path

import numpy as np

STUDY = Path(__file__).resolve().parents[2] / "studies/cloud-1833"
REPLAY = STUDY / "full-transfer/late_scores.py"


def test_cutoff_only_changes_predictions_at_or_below_one():
    """Score each model on one bin and scan, including a resolved observation."""
    scores = run_path(str(REPLAY))["scores"]
    pred = np.array([0.5, 1.0, 1.01])[:, None, None]
    original = pred.copy()
    obs = np.zeros((1, 1))
    factors = scores(pred, obs, np.ones(1))
    np.testing.assert_allclose(
        factors,
        [[1.5, 1, 1.05], [2, 1, 1.1], [2.01, 2.01, 1.101]],
        rtol=1e-14,
    )
    # The matched convention applies to predictions in every scored bin.
    obs[:] = 3
    np.testing.assert_allclose(
        scores(pred, obs, np.ones(1))[:, 1], [4, 4, 4 / 2.01], rtol=1e-14
    )
    np.testing.assert_array_equal(pred, original)


def test_saved_mixed_light_scores():
    """Check the selection, zero counts and independently calculated factors."""
    replay = run_path(str(REPLAY))
    pred, obs, widths = replay["late_spectra"]()
    assert obs.shape == (198, 61)
    assert np.count_nonzero(obs == 0) == 11143
    assert round(float(obs[obs > 0].min()), 2) == 10.94
    assert np.count_nonzero((obs == 0) & (pred[2] > 0) & (pred[2] <= 1)) == 6325
    factors = replay["scores"](pred, obs, widths)
    # Scalar sums of width * abs(ln(x + offset) - ln(y + offset)).
    np.testing.assert_allclose(
        factors,
        [
            [2.717293325413, 2.593015787086, 1.480025035690],
            [2.732051848154, 2.607733441668, 1.481386986849],
            [2.814038622492, 2.668539302176, 1.492583419103],
        ],
        rtol=1e-12,
    )
    with (REPLAY.parent / "stage-scores.csv").open(newline="") as stream:
        published = {
            row["model"]: [float(row["factor"]), float(row["factor_floor10"])]
            for row in csv.DictReader(stream)
            if row["cells"] == "288"
            and row["segment"] == "mixed"
            and row["stage"] == "999"
        }
    np.testing.assert_allclose(
        factors[:, [0, 2]],
        [published[name] for name in replay["MODELS"]],
        rtol=1e-12,
    )


def test_outage_excludes_same_scan_from_both_series(tmp_path):
    """Keep later scans aligned after an unavailable small-instrument reading."""
    (tmp_path / "forcing.csv").write_text(
        "archive_h,stage,small_missing\n0,20,False\n1,21,False\n"
        "2,21,False\n3,22,True\n4,25,False\n"
    )
    obs = np.arange(25).reshape(5, 5)
    np.savez(
        tmp_path / "spectra.npz",
        observed=obs,
        time=np.arange(5),
        stage=[20, 21, 21, 22, 25],
        edges=np.arange(6),
    )
    (tmp_path / "full-transfer").mkdir()
    np.savez(
        tmp_path / "full-transfer/predictions-288.npz",
        mixed=obs[None, 1:] + 1,
    )
    pred, measured, _ = run_path(str(REPLAY))["late_spectra"](tmp_path)
    np.testing.assert_array_equal(measured, [[14], [24]])
    np.testing.assert_array_equal(pred, [[[15], [25]]])
