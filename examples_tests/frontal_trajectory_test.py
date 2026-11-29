"""Validate ordered WCB selection and source-to-parcel humidity conversion."""

import hashlib
import io
import json
import runpy
import tarfile
from pathlib import Path

import numpy as np
import pytest
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[1]
TOOLS = runpy.run_path(
    str(ROOT / "studies/kinematic-clouds/frontal/retrieve.py")
)
EXAMPLE = runpy.run_path(
    str(
        ROOT
        / "docs/studies/examples/thermodynamics/prescribed-clouds/frontal_trajectory.py"
    )
)


def _member(path):
    """Create three hourly tracks: incomplete, too slow, then qualifying."""
    hours = np.arange(-10, 59)
    with netcdf_file(path, "w") as dataset:
        dataset.createDimension("ntra", 3)
        dataset.createDimension("time", 69)
        for key, unit in TOOLS["UNITS"].items():
            dims = ("time",) if key == "time" else ("ntra", "time")
            var = dataset.createVariable(key, "d", dims)
            var.units = unit
            if key == "time":
                var[:] = hours
            elif key == "p":
                var[:] = np.stack(
                    [
                        1000 - 600 * np.clip(hours / h, 0, 1)
                        for h in (48, 49, 48)
                    ]
                )
            elif key == "t":
                var[:] = 285
                var[0, 24] = np.nan
            elif key == "alt":
                var[:] = np.broadcast_to((hours + 10) * 100, (3, 69))
            elif key == "qv":
                var[:] = 0.01
            else:
                var[:] = 0.001


def test_select_and_replay(tmp_path):
    """Sort by index, require complete hourly ascent and preserve wet/dry units."""
    member = tmp_path / "PPE_WCB_trajs_ID000.nc"
    _member(member)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(member, arcname=member.name)
    buffer.seek(0)
    metadata = TOOLS["extract_members"](buffer, tmp_path)
    assert metadata["ntra_zero_based"] == 2
    assert (
        metadata["member_sha256"]
        == hashlib.sha256(member.read_bytes()).hexdigest()
    )
    report = EXAMPLE["run_example"](tmp_path)
    np.testing.assert_allclose(report["vapor_g_kg_dry"], 10 / 0.985)
    np.testing.assert_allclose(
        report["specific_humidity_residual"], 0, atol=5e-18
    )
    verify = json.loads((tmp_path / "source.json").read_text())
    assert metadata == verify
    with (tmp_path / "source.csv").open("a") as csvfile:
        csvfile.write("tamper")
    with pytest.raises(ValueError, match="checksum"):
        EXAMPLE["run_example"](tmp_path)


def test_kit_trajectory_source_roundtrip():
    """Reproduce the archived ascent and independent source values at hour 0."""
    report = EXAMPLE["run_example"](ROOT / "docs/data/wcb-trajectory")
    assert report["trajectory"] == "PPE_WCB_trajs_ID000.nc-ntra-1"
    assert report["member_sha256"] == (
        "1d624fe6ceba3eb87a220a80afe2ac8362a3a8c0925ba4ebb764ffb340baa147"
    )
    np.testing.assert_array_equal(report["time_h"], np.arange(-10, 59))
    np.testing.assert_allclose(report["height_km"][10], 0.733071106, atol=5e-10)
    np.testing.assert_allclose(report["temperature_k"][10], 291.22674560546875)
    assert (
        report["pressure_hpa"][10] - report["pressure_hpa"][13]
        == 613.9091796875
    )
    np.testing.assert_allclose(
        report["specific_humidity_residual"], 0, atol=1.8e-18
    )
