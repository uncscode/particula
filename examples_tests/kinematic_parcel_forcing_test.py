"""Analytical controls for the prescribed cloud-parcel examples."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scripts.docs_examples import import_study

_RESULTS = Path(__file__).resolve().parents[1] / "website/results"


def test_ascent_water_closure_activation_and_exact_displacement():
    """Identical net lift can produce different activated fractions."""
    report = import_study("transient-parcel").simulate()
    times = np.asarray(report["time_s"])
    pulse, steady = report["cases"]["Pulse"], report["cases"]["Constant"]
    # Composite trapezoid for a half sine on 30 equal intervals.
    lift = 40 / np.tan(np.pi / 60)
    for case in (pulse, steady):
        np.testing.assert_allclose(case["height_m"][-1], lift, atol=1e-9)
        assert case["water_drift_kg_kg"] < 1e-12
    assert max(pulse["activated_fraction"]) == pytest.approx(0.7)
    assert max(steady["activated_fraction"]) == 1
    assert (
        times[np.flatnonzero(pulse["activated_fraction"])[0]]
        > times[np.flatnonzero(steady["activated_fraction"])[0]]
    )
    omega = 2 * np.pi / 600
    dz = (0.3 / omega) * np.sin(omega * np.asarray(report["wave_time_s"]))
    np.testing.assert_allclose(report["wave_displacement_m"], dz, atol=1e-9)


def test_wide_and_narrow_ridge_exposure():
    """A sinusoidal travelling phase yields an exact wide-ridge lift."""
    report = import_study("mountain-wave").simulate()
    wide, narrow, flat = (
        report[name] for name in ("Wide ridge", "Narrow ridge", "Flat")
    )
    # For a propagating wave k*u+m*w=k*U, so its phase advances uniformly.
    phase = 2 * np.pi * np.asarray(wide["time_s"]) / 1200
    np.testing.assert_allclose(
        wide["height_m"], 1000 + 60 * (1 - np.cos(phase)), atol=1e-7
    )
    t_in, t_out = wide["saturation_crossings_s"]
    assert t_in < 600 < t_out
    assert wide["exposure_s"] == pytest.approx(t_out - t_in)
    assert wide["exposure_s"] == pytest.approx(624.66, abs=0.02)
    assert narrow["exposure_s"] == flat["exposure_s"] == 0
    np.testing.assert_allclose(flat["relative_humidity"], 0.97)


@pytest.mark.parametrize(
    "key,panels", [("transient-parcel", 4), ("mountain-wave", 3)]
)
def test_replot_parcel_forcing(key, panels):
    """Both worked cases can plot from their compact saved values."""
    saved = json.loads((_RESULTS / key / "data.json").read_text())
    figure = import_study(key).plot_results(saved)
    try:
        assert len(figure.axes) == panels
        assert all(ax.get_xlabel() and ax.get_ylabel() for ax in figure.axes)
    finally:
        plt.close(figure)
