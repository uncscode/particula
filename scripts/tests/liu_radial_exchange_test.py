"""Regression for simultaneous uptake and evaporation in moving Liu shells."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
QUALIFICATION = (
    ROOT / "studies/liu-terpene/viscosity/radial/closed_reservoir.py"
)


def test_closed_box_refinement_and_flux_reversal(tmp_path):
    """Run the study controls and distinguish net exchange from interval flux."""
    subprocess.run(  # noqa: S603 - fixed repository script and interpreter
        [sys.executable, str(QUALIFICATION), str(tmp_path)],
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "OPENBLAS_NUM_THREADS": "1",
        },
        check=True,
    )
    with (tmp_path / "closed-reservoir.csv").open() as report:
        rows = [
            r
            for r in csv.DictReader(report)
            if float(r["diffusivity_m2_s"]) == 1e-14
        ]
    times = [0, 1, 5, 20, 60, 180]
    for species in ("A", "B"):
        lane = [r for r in rows if r["species"] == species]
        assert [int(r["time_s"]) for r in lane] == times
        gas = np.array([float(r["gas"]) for r in lane])
        particle = np.array([float(r["particle"]) for r in lane])
        np.testing.assert_allclose(
            particle + gas, particle[0] + gas[0], atol=1e-9, rtol=0
        )
        flux = np.array([float(r["mean_outward_kg_s"]) for r in lane[1:]])
        if species == "A":
            assert np.all(flux < 0)
        else:
            assert np.all(flux[:3] > 0)
            assert np.all(flux[3:] < 0)
            assert gas[-1] > gas[0]
