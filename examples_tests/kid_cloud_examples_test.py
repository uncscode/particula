"""End-to-end controls for the published KiD-A cloud sections and release."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scripts.docs_examples import import_study


def test_shower_peak_stages_and_column_pulse():
    """The archived wind sections attain the cited source values."""
    report = import_study("kid-cloud-sections").simulate()
    flux = np.asarray(report["vertical_flux_kg_m2_s"])
    np.testing.assert_allclose(flux.max(axis=(1, 2)), [1, 8, 2])
    assert max(report["column_m_s"]) == 2
    assert max(report["eddy_m_s"]) > 0
    assert report["eddy_m_s"][0] == 0


def test_squall_all_release_fates_and_combined_budget():
    """Prescribed imported aerosol closes with three resolved fates."""
    report = import_study("kid-squall-line").simulate()
    assert report["resolved_count_by_fate"] == [1000, 1000, 1000]
    imported, airborne, deposited, exported = np.asarray(report["budget_kg"]).T
    assert imported[-1] > 0
    assert deposited[-1] == pytest.approx(1e-6)
    np.testing.assert_allclose(
        report["initial_kg"] + imported,
        airborne + deposited + exported,
        rtol=2e-13,
        atol=1e-17,
    )


@pytest.mark.parametrize(
    "key,n_axes", [("kid-cloud-sections", 5), ("kid-squall-line", 3)]
)
def test_published_kid_replot(key, n_axes):
    """Render the indexed examples using only the shipped plot values."""
    root = Path(__file__).resolve().parents[1]
    saved = json.loads(
        (root / "website/results" / key / "data.json").read_text()
    )
    figure = import_study(key).plot_results(saved)
    try:
        assert len(figure.axes) == n_axes
    finally:
        plt.close(figure)


def test_squall_gpu_open_inlet_every_cell_and_time():
    """Compare both open boundaries, all cells and every particle fate."""
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("NVIDIA CUDA unavailable")
    study = import_study("kid-squall-line")
    cpu, _ = study.experiment("cpu")
    gpu, _ = study.experiment("cuda:0")
    for _ in cpu.forcing.frames:
        cpu.advance()
        gpu.advance()
        actual, expected = gpu.snapshot(), cpu.snapshot()
        for key in ("state", "imports", "exports"):
            np.testing.assert_allclose(
                actual[key], expected[key], rtol=2e-13, atol=1e-27
            )
        for key in ("positions", "world", "event_time"):
            np.testing.assert_allclose(
                actual[key], expected[key], rtol=2e-13, atol=1e-9
            )
        for key in ("status", "cells", "ids"):
            np.testing.assert_array_equal(actual[key], expected[key])
        got, want = gpu.budget(), cpu.budget()
        for key in ("airborne", "deposited", "escaped", "pending", "bed_mass"):
            np.testing.assert_allclose(
                got[key], want[key], rtol=2e-13, atol=1e-27
            )
