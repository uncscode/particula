"""NASA flight archive units, inlet metadata and bin-integration checks."""

import numpy as np
import pytest

pytest.importorskip("polars")

from particula.data import save_measurement
from particula.data.measurement import AerodynamicNumberSpectrum
from particula.instruments import read_earthdata_flight
from particula.instruments.tests.atom_amp_test import _flight


def test_sp2_mass(tmp_path):
    """Nanograms at standard conditions become kilograms on the same basis."""
    path = _flight(
        tmp_path / "flight.ict",
        ["BC_mass_90_550_nm, ng std m-3, BC_concentration"],
        ["5,23", "6,-9999"],
        data_info="standard air volume",
    )
    measurement = read_earthdata_flight(path)
    series = measurement.frame["BC_mass_90_550_nm"]
    assert series[0] == pytest.approx(23e-12, abs=1e-18)
    assert series[1] is None
    assert measurement.manifest["data_info"] == "standard air volume"
    assert measurement.manifest["collection_id"] == "C2676881465-ORNL_CLOUD"


def test_aps_width_switch(tmp_path):
    """At exactly 1 µm the archive changes from 20 to 10 bins per decade."""
    path = _flight(
        tmp_path / "aps.ict",
        [
            "APS_Bin01, #/cm3, aerodynamic bin center 900 nm",
            "APS_Bin02, #/cm3, aerodynamic bin center 1000 nm",
        ],
        ["5,20,30"],
        data_info="standard air volume",
        extra="width 0.05 below 1000 nm and 0.1 above",
    )
    path.write_text(path.read_text().replace("\nATom\n", "\nCAMP2Ex\n"))
    result = save_measurement(read_earthdata_flight(path), tmp_path / "saved")
    assert isinstance(result, AerodynamicNumberSpectrum)
    assert result.integrated_number().collect()["integrated_number"][0] == 4e6
    np.testing.assert_allclose(
        result.bin_number_concentration().collect()["bin_number_concentration"][
            0
        ],
        [1e6, 3e6],
    )
