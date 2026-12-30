"""Read matching MODIS HDF4 parameter and quality tiles without network I/O."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from particula import citations
from particula.data import mcd43
from particula.data.mcd43 import _tile, read_mcd43_surface


def _write_tiles(paths):
    sd = pytest.importorskip("pyhdf.SD")
    with _tile(paths[0], sd.SDC.WRITE | sd.SDC.CREATE) as tile:
        for i in (1, 2):
            field = tile.create(
                f"BRDF_Albedo_Parameters_Band{i}", sd.SDC.INT16, (2, 2, 3)
            )
            field[:] = np.full((2, 2, 3), i * 50, dtype=np.int16)
            field.endaccess()
    with _tile(paths[1], sd.SDC.WRITE | sd.SDC.CREATE) as tile:
        for i in (1, 2):
            field = tile.create(
                f"BRDF_Albedo_Band_Quality_Band{i}", sd.SDC.UINT8, (2, 2)
            )
            field[:] = np.array([[1, 0], [2, 255]], dtype=np.uint8)
            field.endaccess()


@pytest.mark.parametrize("backend", ["memory", "hdf4"])
def test_local_mcd43_tile(tmp_path, monkeypatch, backend):
    """Check credit and QA even when the optional HDF4 reader is absent."""
    paths = [
        tmp_path / f"{product}.A2001317.h21v06.061.1.hdf"
        for product in ("MCD43A1", "MCD43A2")
    ]
    if backend == "hdf4":
        _write_tiles(paths)
    else:
        sd = SimpleNamespace(SDC=SimpleNamespace(READ=1))
        monkeypatch.setitem(sys.modules, "pyhdf.SD", sd)
        monkeypatch.setattr(
            mcd43, "_tile", lambda path, mode: nullcontext(path)
        )

        def pixel(tile, field, row, col, with_parameters=False):
            if tile == paths[1]:
                return 1 if row == 0 else 2
            return [50 * int(field[-1])] * 3

        monkeypatch.setattr(mcd43, "_pixel", pixel)

    options = dict(wavelength_m=[645e-9, 858e-9], band_ids=[1, 2])
    with citations.collect() as accepted:
        surface = read_mcd43_surface(*paths, row=0, col=0, **options)
    assert all(path.name in surface.source for path in paths)
    assert {
        item["work"]["DOI"]: item["priority"]
        for item in accepted.cite().data()["works"].values()
        if item["work"]["type"] == "dataset"
    } == {"10.5067/MODIS/MCD43A1.061": "P1", "10.5067/MODIS/MCD43A2.061": "P2"}
    np.testing.assert_allclose(
        surface.coefficients, np.tile([0.05, 0.1], (3, 1))
    )
    with (
        citations.collect() as rejected,
        pytest.raises(ValueError, match="full inversion unavailable"),
    ):
        read_mcd43_surface(*paths, row=1, col=0, **options)
    assert not rejected.cite().data()["works"]
    with pytest.raises(ValueError, match="matching tile"):
        read_mcd43_surface(
            paths[0],
            tmp_path / "MCD43A2.A2001333.h21v06.061.1.hdf",
            row=0,
            col=0,
            **options,
        )
