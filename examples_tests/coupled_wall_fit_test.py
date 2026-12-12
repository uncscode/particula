"""Check calibration and holdout scoring for the CPU wall-fit example."""

import runpy
from pathlib import Path

import numpy as np

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "docs/studies/examples/particle-processes/wall-loss/coupled_wall_fit.py"
)


def test_coupled_fit_and_withheld_scores():
    """Recover a known clean coefficient and recompute noisy holdout scores."""
    example = runpy.run_path(str(SOURCE))
    predict, fit = example["predict"], example["fit_eddy"]
    for coupled in (False, True):
        clean = predict(0.12, coupled)
        np.testing.assert_allclose(clean[0], [40, 35, 25], rtol=1e-14)
        np.testing.assert_allclose(
            fit(clean[1:5].sum(axis=1), coupled), 0.12, rtol=3e-6
        )

    report = example["simulate"]()
    observed = np.array(report["observed_cm3"])
    scores = []
    for label, coupled in [("Neutral", False), ("Coupled", True)]:
        model = report["models"][label]
        eddy = fit(observed[1:5].sum(axis=1), coupled)
        np.testing.assert_allclose(model["eddy_per_s"], eddy, rtol=1e-12)
        error = predict(eddy, coupled)[5:] - observed[5:]
        expected = np.linalg.norm(
            np.column_stack((error.sum(axis=1), error)), axis=0
        ) / np.sqrt(8)
        scores.append([model["total_rmse_cm3"], *model["bin_rmse_cm3"]])
        np.testing.assert_allclose(scores[-1], expected, rtol=1e-12)
    assert np.all(np.array(scores[1]) < scores[0])
