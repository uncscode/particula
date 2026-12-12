"""Offline ACTRIS discovery, EBAS replay and mobility-spectrum regression tests."""

import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from email.message import Message

import numpy as np
import pytest
from particula.data import sources
from particula.data.sources import _http, ebas
from particula.data.sources.__main__ import main

DOI = "https://doi.org/10.48597/55XV-K3VB"
START = "2016-01-01T00:00:00Z"
END = "2016-01-01T02:00:00Z"
INST = "NILU_DMPSmodel2_BIR"
NAME = "particle_number_size_distribution_amean"


def hit(code="55XV-K3VB", instrument=INST, restricted=False):
    """Build a minimal ACTRIS search hit, including a transfer size in bytes."""
    doi = DOI.rsplit("/", 1)[0] + "/" + code
    url = f"https://thredds.nilu.no/thredds/fileServer/ebas_doi/{code[:2]}/{code[2:4]}/{code[5:7]}/{code}.nc"
    return {
        "sort": [doi],
        "_source": {
            "facility": {"identifier": "9cxe"},
            "identification": {"identifier": {"pid": doi}},
            "temporal_extent": {
                "time_period_begin": START,
                "time_period_end": END,
            },
            "dataset_metadata": {"time_content_revised": START},
            "usage_information": {
                "citation": "EBAS fixture",
                "data_licence": "CC-BY-4.0",
            },
            "distribution_information": [
                {
                    "data_format": "netCDF download",
                    "dataset_url": url,
                    "access_restriction": {"restricted": restricted},
                    "transfersize": {"size": 112303505.0, "unit": "B"},
                }
            ],
            "variables": [
                {
                    "extra_metadata": {"insitu": {"nc_varname": "v_" + NAME}},
                    "instrument": [
                        {
                            "instrument_name": instrument,
                            "extra_metadata": {
                                "insitu": {"ebas_instrument_type": "dmps"}
                            },
                            "validtime_start": START,
                            "validtime_end": END,
                        }
                    ],
                }
            ],
        },
    }


def page(items):
    """Wrap a page in the ACTRIS search response structure."""
    return {"response": {"hits": {"hits": items}}}


def test_preview_and_saved_selection(monkeypatch, capsys):
    """Resolve a public DOI across pages and retain transfer size and version."""
    monkeypatch.setattr(ebas, "_PAGE_SIZE", 2)
    pages = iter(
        [
            [
                hit("10XX-0000", restricted=True),
                hit("20XX-0000", instrument="other"),
            ],
            [hit()],
        ]
    )
    cursors = []

    def response(url, *, payload):
        cursors.append(payload["search"].get("search_after"))
        return page(next(pages))

    monkeypatch.setattr(_http, "json_response", response)
    main(["ebas-search", START, END])
    (record,) = [
        sources.EbasRecord(**r) for r in json.loads(capsys.readouterr().out)
    ]
    assert record.doi == DOI and record.filename == "55XV-K3VB.nc"
    assert record.size_bytes == 112303505 and type(record.size_bytes) is int
    assert record.url.endswith("/55/XV/K3/55XV-K3VB.nc")
    assert cursors == [None, ["https://doi.org/10.48597/20XX-0000"]]
    assert record.license == "CC-BY-4.0" and record.revision == START


@pytest.mark.parametrize(
    "variant",
    ["empty", "epoch", "facility", "optical", "unbound", "other_host"],
)
def test_catalog_filters(monkeypatch, variant):
    """Require one matching instrument epoch on the distribution itself."""
    row = hit()
    item = row["_source"]
    field = item["variables"][0]
    ins = field["instrument"][0]
    if variant == "epoch":
        ins["validtime_end"] = START
    elif variant == "facility":
        item["facility"]["identifier"] = "other"
    elif variant == "optical":
        ins["extra_metadata"]["insitu"]["ebas_instrument_type"] = "optical"
    elif variant == "unbound":
        field["extra_metadata"]["insitu"]["nc_varname"] = "v_temperature"
    elif variant == "other_host":
        item["distribution_information"][0]["dataset_url"] = (
            "https://example.org/file"
        )
    monkeypatch.setattr(
        _http,
        "json_response",
        lambda *a, **k: page([] if variant == "empty" else [row]),
    )
    assert sources.search_ebas(START, END) == []


@pytest.mark.parametrize(
    "start,end", [("2016-01-01", END), (END, START), (END, END)]
)
def test_invalid_search(start, end):
    """Reject naive or non-increasing intervals before any transfer."""
    with pytest.raises(ValueError):
        sources.search_ebas(start, end)


def test_no_silent_incomplete_search(monkeypatch):
    """Report a stalled cursor or failed shard rather than a partial catalog."""
    monkeypatch.setattr(ebas, "_PAGE_SIZE", 1)
    monkeypatch.setattr(_http, "json_response", lambda *a, **k: page([hit()]))
    with pytest.raises(sources.DownloadError, match="advance"):
        sources.search_ebas(START, END)
    monkeypatch.setattr(
        _http,
        "json_response",
        lambda *a, **k: {
            "response": {"hits": {"hits": []}, "_shards": {"failed": 1}}
        },
    )
    with pytest.raises(sources.DownloadError, match="Incomplete"):
        sources.search_ebas(START, END)


def make_file(path, centers=(10.0, 100.0), bounds=True):
    """Write a compact EBAS-style NetCDF with distinct QC and metadata epochs."""
    nc = pytest.importorskip("netCDF4")
    with nc.Dataset(path, "w") as ds:
        ds.setncatts(
            {
                "doi": DOI,
                "ebas_station_code": "NO0002R",
                "ebas_instrument_name": INST,
                "citation": "Test citation",
                "license": "CC BY 4.0",
                "ebas_revision_date": START,
                "ebas_data_level": "2",
                "ebas_version": "1",
            }
        )
        for name, count in [
            ("d_D", 2),
            ("time", 2),
            ("metadata_time", 2),
            ("edges", 2),
            ("flags", 2),
        ]:
            ds.createDimension(name, count)
        for n in ("time", "metadata_time"):
            v = ds.createVariable(n, "f8", (n,))
            v.units = "hours since 2016-01-01 00:00:00"
            v.bounds = n + "_bnds"
            v[:] = [0.5, 1.5]
            ds.createVariable(v.bounds, "f8", (n, "edges"))[:] = [
                [0, 1],
                [1, 2],
            ]
        d = ds.createVariable("d_D", "f8", ("d_D",))
        d[:] = centers
        if bounds:
            d.bounds = "diameter_edges"
            edges = ds.createVariable(d.bounds, "f8", ("d_D", "edges"))
            edges[:] = [
                [centers[0] / 2, centers[0] * 2],
                [centers[1] / 2, centers[1] * 4],
            ]
        v = ds.createVariable(
            "v_" + NAME, "f8", ("d_D", "time"), fill_value=-999.0
        )
        v.setncatts(
            {
                "ebas_instrument_type": "dmps",
                "ebas_statistics": "arithmetic mean",
                "units": "1/cm3",
            }
        )
        v[:] = [[5, 7], [3, -999.0]]
        flags = ds.createVariable(
            "qc_" + NAME, "i4", ("d_D", "flags", "time"), fill_value=0
        )
        flags[:] = 0
        flags[:, 0, 1] = [390, 999]
        flags[1, 1, 1] = 456
        meta = ds.createVariable("meta_" + NAME, str, ("d_D", "metadata_time"))
        for i, center in enumerate(centers):
            for t, inlet in enumerate(["inlet A", "inlet B"]):
                meta[i, t] = json.dumps(
                    {
                        "ebas_characteristic D": f"{center} nm",
                        "ebas_inlet_description": inlet,
                    }
                )
    return path


def test_source_grid_flags_and_integral(tmp_path):
    """Use reported edges and preserve the distinction between flags and NaN."""
    path = make_file(tmp_path / "spectrum.nc")
    first = sources.read_ebas_spectrum(path, "2015-12-31T17:00:00-07:00")
    assert first.start.isoformat() == "2016-01-01T00:00:00+00:00"
    assert first.end.isoformat() == "2016-01-01T01:00:00+00:00"
    assert first.units == "1/cm3" and first.station == "NO0002R"
    assert first.citation == "Test citation" and first.license == "CC BY 4.0"
    np.testing.assert_array_equal(first.dndlog10, [5, 3])
    np.testing.assert_array_equal(first.diameter_nm, [10, 100])
    assert first.integrated_number() == pytest.approx(
        5 * np.log10(4) + 3 * np.log10(8)
    )
    second = sources.read_ebas_spectrum(path, "2016-01-01T01:00:00Z")
    assert second.bin_metadata[0]["ebas_inlet_description"] == "inlet B"
    np.testing.assert_array_equal(second.dndlog10, [7, np.nan])
    np.testing.assert_array_equal(second.flags, [[390, 0], [999, 456]])
    with pytest.raises(ValueError, match="flagged or missing"):
        second.integrated_number()
    with pytest.raises(ValueError, match="interval"):
        sources.read_ebas_spectrum(path, END)


def test_changed_diameter_grid(tmp_path):
    """Equal-length files retain their distinct physical bin coordinates."""
    old = make_file(tmp_path / "old.nc")
    new = make_file(tmp_path / "new.nc", centers=(20.0, 80.0), bounds=False)
    a = sources.read_ebas_spectrum(old, START)
    b = sources.read_ebas_spectrum(new, START)
    np.testing.assert_array_equal(b.diameter_nm, [20, 80])
    assert not np.array_equal(a.diameter_nm, b.diameter_nm)
    assert b.diameter_bounds_nm is None
    with pytest.raises(ValueError, match="no reported"):
        b.integrated_number()


@pytest.mark.parametrize(
    "case,error",
    [
        ("grid", "metadata"),
        ("edge", "bounds"),
        ("epoch", "boundary"),
        ("instrument", "Level 2"),
    ],
)
def test_invalid_source(tmp_path, case, error):
    """Reject ambiguous metadata epochs, invalid grids and unrelated files."""
    path = make_file(tmp_path / "bad.nc")
    import netCDF4

    with netCDF4.Dataset(path, "r+") as ds:
        if case == "grid":
            ds["d_D"][0] = 11
        elif case == "edge":
            ds["diameter_edges"][1] = [0, 400]
        elif case == "epoch":
            ds["metadata_time_bnds"][0] = [0, 0.5]
        else:
            ds["v_" + NAME].ebas_instrument_type = "optical"
    with pytest.raises(ValueError, match=error):
        sources.read_ebas_spectrum(path, START)


def test_download_replay_and_rollback(tmp_path, monkeypatch, capsys):
    """Retain original bytes, provenance and previous valid copy after failure."""
    raw = make_file(tmp_path / "sample.nc").read_bytes()
    obj = hit()["_source"]
    obj["distribution_information"][0]["transfersize"]["size"] = len(raw)
    monkeypatch.setattr(
        _http, "json_response", lambda *a, **k: page([{"_source": obj}])
    )
    (record,) = sources.search_ebas(START, END)

    @contextmanager
    def response(url, **kwargs):
        assert url == record.url
        stream = io.BytesIO(raw)
        stream.headers = Message()
        stream.headers["Content-Length"] = str(len(raw))
        yield stream

    monkeypatch.setattr(_http, "response", response)
    digest = hashlib.sha256(raw).hexdigest()
    saved = tmp_path / "selection.json"
    saved.write_text(json.dumps([asdict(record)]))
    main(
        [
            "ebas-download",
            str(saved),
            record.doi,
            str(tmp_path),
            "--sha256",
            digest,
        ]
    )
    path = tmp_path / record.filename
    assert capsys.readouterr().out.strip() == str(path)
    receipt = sources.verify_download(path)
    assert (
        receipt["sha256"] == digest
        and receipt["file_metadata"]["version"] == "1"
    )
    assert receipt["file_metadata"]["station"] == "NO0002R"
    with pytest.raises(sources.DownloadError, match="SHA-256"):
        sources.download_ebas(record, tmp_path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="differs"):
        sources.download_ebas(
            replace(record, instrument="wrong DMPS"), tmp_path
        )
    with pytest.raises(ValueError, match="revision"):
        sources.download_ebas(replace(record, revision=END), tmp_path)
    assert path.read_bytes() == raw and sources.verify_download(path) == receipt
