"""Check the published Pallas diameter spectra against independent band totals."""

import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_pallas_rendered_spectra_recover_probe_band_totals(monkeypatch):
    """Integrating each plotted curve from 6 to 13 µm must recover its probe."""
    data = ROOT / "docs/data/pallas-cloud-probes"
    totals = pl.read_csv(
        data / "attribution.csv", schema_overrides={"day": pl.String}
    ).filter(
        source="CDA",
        stage="refined",
        case="nominal",
        calibration="frozen",
        low_um=6,
        high_um=13,
    )
    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    try:
        runpy.run_path(
            str(
                ROOT
                / "docs/studies/literature/pallas-cloud-probes/pallas_cloud_probes.py"
            )
        )
        for axes, day in zip(figures[0].axes[:2], ["15", "16"], strict=True):
            expected = (
                totals.filter(day=day).select("observed_f", "observed_i").row(0)
            )
            for line, total in zip(axes.patches, expected, strict=True):
                heights, edges, _ = line.get_data()
                band = (edges[:-1] >= 6) & (edges[1:] <= 13)
                widths = np.diff(np.log10(edges))
                assert band.sum() == 5
                np.testing.assert_allclose(
                    heights[band] @ widths[band], total, rtol=1e-12
                )
    finally:
        for figure in figures:
            plt.close(figure)


def test_pallas_card_requires_registration_for_both_probes(
    tmp_path, monkeypatch
):
    """The cutoff illustration needs two confirmed registrations."""
    draw = runpy.run_path(
        str(ROOT / "studies/pallas-cloud-probes/figures/make_toc.py")
    )["draw"]
    monkeypatch.setitem(draw.__globals__, "DOCS", tmp_path)
    data = tmp_path / "data/pallas-cloud-probes"
    data.mkdir(parents=True)
    (data / "method-sizing.csv").write_text(
        "probe,nm,true_um,mean_um,registered\n"
        "F,633,11.96875,12.55,1.0\n"
        "I,633,11.96875,13.42,\n"
    )
    with pytest.raises(ValueError, match="illustrated cutoff"):
        draw()
