"""Regression checks for the CLOUD8 sulfur study and its saved results."""

import importlib
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "studies/cloud8-sulfur"
ARCHIVE = ROOT / "website/public/study-data/cloud8-sulfur/figure-data.zip"


def test_ammonia_ionization(monkeypatch):
    """Check the Kb reference and cold slope from Shah et al. (2020), Table 2."""
    monkeypatch.syspath_prepend(str(STUDY))
    study = importlib.import_module("sensitivity")
    reference = study.constants(298.0)[3]
    cold = study.constants(278.0)[3]
    assert reference == pytest.approx(1.7e-5, rel=1e-12)
    slope = np.log(cold / reference) / (1 / 278 - 1 / 298)
    assert slope == pytest.approx(-450, rel=1e-12)


@pytest.mark.skipif(shutil.which("g++") is None, reason="CLOUD8 requires g++")
def test_cold_cloud_fits(monkeypatch, tmp_path):
    """Recompute both fits and check the two held-out runs as well."""
    monkeypatch.syspath_prepend(str(STUDY))
    study = importlib.import_module("sensitivity")
    monkeypatch.setattr(study, "OUT", tmp_path)
    gains = [study.solve(i, held=True)[0] for i in range(4)]
    np.testing.assert_allclose(
        gains, [3.589841, 5.420586, 2.450931, 2.839442], atol=1e-6, rtol=0
    )
    factors = study.calibrate()
    assert factors["amfit"]["am"] == pytest.approx(2.324371, abs=1e-6)
    assert factors["kfit"]["mult"] == pytest.approx(4.308659, abs=1e-6)
    schema = {"stage": pl.String}
    with ZipFile(ARCHIVE) as archive:
        saved = pl.read_csv(archive.read("fits.csv"), schema_overrides=schema)
    replay = pl.read_csv(tmp_path / "fits.csv", schema_overrides=schema)
    assert_frame_equal(saved, replay, rel_tol=1e-6, abs_tol=0)


def test_saved_chemistry_and_refinement():
    """Check the diagnostic totals and the endpoints chosen for refinement."""
    with ZipFile(ARCHIVE) as archive:
        screen = pl.read_csv(archive.read("screen.csv"))
        water = pl.read_csv(archive.read("water.csv")).sort("j", "delta")
        edges = pl.read_csv(archive.read("edges.csv")).sort("j", "peak")
    assert screen.select("cases", "near", "joint").sum().row(0) == (
        32768,
        3569,
        0,
    )
    growth = water["growth"].to_numpy().reshape(16, 3)
    counts = water["n3"].to_numpy().reshape(16, 3)
    np.testing.assert_array_equal(
        np.rint(np.median(counts, axis=0)), [309, 199, 167]
    )
    assert (growth[:, 2] > growth[:, 0]).all()
    decreases = counts[:, 0] - counts[:, 2]
    assert (decreases > 0).all()
    selected = np.sort(np.argsort(decreases)[[0, 1, -2, -1]])
    np.testing.assert_array_equal(edges["j"], np.repeat(selected, 2))
    np.testing.assert_array_equal(
        edges["old_dn3"], counts[selected, ::2].ravel()
    )
    refined = edges["dn3"].to_numpy().reshape(4, 2)
    assert (refined[:, 0] > refined[:, 1]).all()
