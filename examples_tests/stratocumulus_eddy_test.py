"""Independent checks of the marine eddy tracer example."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scripts.docs_examples import import_study


def test_crossing_and_refinement():
    """Refinement reduces excess width and each grid conserves its tracer."""
    study = import_study("stratocumulus-eddy")
    report = study.simulate("cpu", resolutions=(24, 48))
    np.testing.assert_allclose(
        report["crossing_s"], report["quadrature_s"], atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(report["peak_w_m_s"], 1.0630459786, rtol=1e-8)
    reference = report["marker_width_m"][-1]
    coarse, fine = report["grids"]
    assert (
        0 < fine["width_m"][-1] - reference < coarse["width_m"][-1] - reference
    )
    for case in (coarse, fine):
        assert np.max(np.abs(case["relative_residual"])) < 1e-13


@pytest.mark.parametrize("alignment", ["left", "center", "right"])
def test_replot_saved_sections(alignment):
    """The published run contains three grid sections and two refinements."""
    study = import_study("stratocumulus-eddy")
    saved = (
        Path(__file__).resolve().parents[1]
        / "website/results/stratocumulus-eddy/data.json"
    )
    report = json.loads(saved.read_text())
    fine = report["grids"][-1]
    assert np.shape(fine["sections"]) == (3, fine["n"], fine["n"])
    with plt.rc_context({"axes.titlelocation": alignment}):
        figure = study.plot_results(report)
    try:
        assert [axis.get_title(loc=alignment) for axis in figure.axes[:3]] == [
            "0 min",
            "5 min",
            "10 min",
        ]
    finally:
        plt.close(figure)
