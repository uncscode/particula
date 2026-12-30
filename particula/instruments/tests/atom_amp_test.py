"""ATom AMP flight units, quality flags and Particula spectrum operations."""

from datetime import datetime, timezone

import numpy as np
import pytest

pytest.importorskip("polars")

from particula import citations
from particula.data import save_measurement
from particula.data.measurement import OpticalNumberSpectrum
from particula.instruments import read_atom_amp


def _flight(
    path,
    definitions,
    rows,
    *,
    data_info,
    extra="",
    scales=None,
    campaign="ATom",
):
    """Write a small ICARTT flight fixture with explicit scaling and QC codes."""
    names = [d.split(",")[0] for d in definitions]
    n = len(names)
    comments = [
        "REVISION: R3",
        "LLOD_FLAG: -8888",
        "ULOD_FLAG: -7777",
        "DATA_INFO: " + data_info,
        *("OTHER_COMMENTS: " + extra).splitlines(),
    ]
    lines = [
        "PI",
        "NOAA",
        "AMP",
        campaign,
        "1,1",
        "2016,7,29,2019,2,22",
        "1",
        "Time_UTC_AMP, seconds since midnight",
        str(n),
        ",".join(map(str, scales or [1] * n)),
        ",".join(["-9999"] * n),
        *definitions,
        "0",
        str(len(comments)),
        *comments,
        ",".join(["Time_UTC_AMP", *names]),
    ]
    path.write_text(
        "\n".join([f"{len(lines) + 1}, 1001", *lines, *rows]) + "\n"
    )
    return path


def test_integrated_units_flags_and_utc(tmp_path):
    """Scale valid raw values once and distinguish all three exclusions."""
    names = [
        "N_fine_AMP",
        "S_fine_AMP",
        "V_fine_AMP",
        "calc_ext_532_AMP",
        "asymmetry_532_AMP",
    ]
    path = _flight(
        tmp_path / "renamed.ict",
        names,
        ["86399.5,2,3,4,5,0.7", "", "86400.5,-9999,-8888,-7777,5,0.8"],
        scales=[2, 1, 1, 1, 1],
        data_info=(
            "#/cm^3, um^2/cm^3, um^3/cm^3 at 1013 hPa and 0 Celsius "
            "for N, S, and V, and Mm^-1 for extinction"
        ),
    )
    with citations.collect() as run:
        product = read_atom_amp(path)
    assert run.cite().snapshots()[0].data()["observed"] == [
        "instrument.amp.integrated"
    ]
    frame = product.frame
    np.testing.assert_allclose(
        frame.select(names).row(0), [4e6, 3e-6, 4e-12, 5e-6, 0.7]
    )
    assert frame.select(names[:3]).row(1) == (None, None, None)
    assert frame.select(["qc_" + s for s in names[:3]]).row(1) == (1, 2, 3)
    assert frame["time_utc"][1] == datetime(
        2016, 7, 30, 0, 0, 0, 500000, tzinfo=timezone.utc
    )
    assert frame["source_line_start"][1] - frame["source_line_start"][0] == 2
    assert product.manifest["reference_pressure_pa"] == 101300


def test_spectrum_width_partial_scan_and_snapshot(tmp_path):
    """Use the archive width despite rounded diameter centers and null bins."""
    names = [f"dNdlogDp_dry_{i + 1}_AMP" for i in range(66)]
    definitions = [
        f"{n}, #/cm3, per_dlog10Dp_for_bin_center_"
        f"amm_sulf_equivalent_optical_diameter_at_{2.7 * 10 ** (i * 0.05):.1f}nm_AMP"
        for i, n in enumerate(names)
    ]
    path = _flight(
        tmp_path / "sd.ict",
        definitions,
        [",".join(["10"] + ["2"] * 66), ",".join(["11", "-8888"] + ["2"] * 65)],
        data_info="dry (<40% RH) at 273.15K and 1013 hPa",
        extra="dlogDp is a constant 0.05",
    )
    with citations.collect() as run:
        spectrum = read_atom_amp(path)
    assert run.cite().snapshots()[0].data()["observed"] == [
        "instrument.amp.spectrum",
        "instrument.per_decade",
    ]
    assert isinstance(spectrum, OpticalNumberSpectrum)
    grid = next(iter(spectrum.grids.values()))
    assert grid["coordinates"]["diameter"][0] == pytest.approx(
        2.7e-9, abs=1e-18
    )
    saved = save_measurement(spectrum, tmp_path / "snapshot")
    assert isinstance(saved, OpticalNumberSpectrum)
    assert saved.integrated_number().collect()[
        "integrated_number"
    ].to_list() == [6600000.0, None]
    assert saved.frame["qc_spectrum"][1][0] == 2
    bins = saved.bin_number_concentration().collect()[
        "bin_number_concentration"
    ]
    assert bins[1][0] is None and bins[1][1] == 100000
    path.write_text(path.read_text().replace("constant 0.05", "constant 0.10"))
    with pytest.raises(ValueError, match="grid"):
        read_atom_amp(path)
