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
        ["5,10,30", "6,-9999,7", "7,4,-8888"],
        scales=[2, 1],
        campaign="CAMP2Ex",
        data_info="standard air volume",
        extra="width 0.05 below 1000 nm and 0.1 above",
    )
    result = save_measurement(read_earthdata_flight(path), tmp_path / "saved")
    assert isinstance(result, AerodynamicNumberSpectrum)
    assert result.integrated_number().collect()["integrated_number"][0] == 4e6
    np.testing.assert_allclose(
        result.bin_number_concentration().collect()["bin_number_concentration"][
            0
        ],
        [1e6, 3e6],
    )
    grid = next(iter(result.grids.values()))
    np.testing.assert_allclose(grid["coordinates"]["diameter"], [900e-9, 1e-6])
    assert result.frame["dNdlogDp"].to_list() == [
        [20e6, 30e6],
        [None, 7e6],
        [8e6, None],
    ]
    assert result.frame["qc_spectrum"].to_list() == [[0, 0], [1, 0], [0, 2]]


@pytest.mark.parametrize(
    ("name", "basis"), [("LAS", "optical"), ("SMPS", "electrical_mobility")]
)
def test_declared_flight_bins(tmp_path, name, basis):
    """Preserve declared centers independently of the logarithmic widths."""
    path = _flight(
        tmp_path / "activate.ict",
        [f"{name}_Bin0{i}, #/cm3, per decade" for i in (1, 2)],
        ["1,2,3", "2,-9999,5", "3,7,11"],
        data_info="standard air volume",
        campaign="ACTIVATE",
        extra="\nMid points: 70,220\nLower Bounds: 50,100\nUpper Bounds: 100,400",
    )
    result = read_earthdata_flight(path)
    grid = next(iter(result.grids.values()))
    assert grid["axes"][0]["basis"] == basis
    np.testing.assert_allclose(grid["coordinates"]["diameter"], [70e-9, 220e-9])
    bins = result.bin_number_concentration().collect()[
        "bin_number_concentration"
    ]
    np.testing.assert_allclose(
        np.asarray(bins.to_list(), dtype=float),
        np.log10(2) * 1e6 * np.array([[2, 6], [np.nan, 10], [7, 22]]),
    )


def test_pcasp_per_bin_counts(tmp_path):
    """Recover raw per-bin counts after conversion to number per decade."""
    path = _flight(
        tmp_path / "pcasp.ict",
        [
            "SPP200_CH1, #/cm3, range 0.1 um to 0.4 um",
            "SPP200_CH2, #/cm3, range 0.4 um to 0.8 um",
        ],
        ["1,3,5", "2,7,-7777", "3,11,13"],
        campaign="ORACLES",
        data_info="standard air volume",
    )
    result = read_earthdata_flight(path)
    grid = next(iter(result.grids.values()))
    np.testing.assert_allclose(
        grid["coordinates"]["diameter"], [2e-7, np.sqrt(32) * 1e-7]
    )
    expected = 1e6 * np.array([[3, 5], [7, np.nan], [11, 13]])
    np.testing.assert_allclose(
        result.frame["dNdlogDp"].to_numpy(), expected / np.log10([4, 2])
    )
    bins = result.bin_number_concentration().collect()[
        "bin_number_concentration"
    ]
    np.testing.assert_allclose(
        np.asarray(bins.to_list(), dtype=float), expected
    )


def test_uhsas_unequal_log_spacing(tmp_path):
    """Midpoint edges give widths of 1, 1.5 and 2 octaves on this grid."""
    path = _flight(
        tmp_path / "uhsas.ict",
        [
            f"dNdlogDp_UHSAS_{i}_TD, #/cm3, bin center {nm} nm"
            for i, nm in enumerate([100, 200, 800], 1)
        ],
        ["1,2,4,5", "2,7,-9999,11"],
        campaign="FIREX-AQ",
        data_info="standard air volume",
        extra="DlogDp varies",
    )
    result = read_earthdata_flight(path)
    grid = next(iter(result.grids.values()))
    np.testing.assert_allclose(
        grid["coordinates"]["diameter"], [1e-7, 2e-7, 8e-7]
    )
    bins = result.bin_number_concentration().collect()[
        "bin_number_concentration"
    ]
    np.testing.assert_allclose(
        np.asarray(bins.to_list(), dtype=float),
        np.log10(2) * 1e6 * np.array([[2, 6, 10], [7, np.nan, 22]]),
    )
