"""Offline MAAP discovery, original-file receipts and ATLID grid checks."""

import hashlib
import io
import json
from dataclasses import asdict, replace
from email.message import Message
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from particula.data import sources
from particula.data.sources import _http, _maap, auth
from particula.data.sources.__main__ import main

START = "2025-10-30T21:30:00Z"
END = "2025-10-30T21:41:00Z"
BOX = (-110, 36, -100, 46)
EBD = "ATL_EBD_2A"
TC = "ATL_TC__2A"
CATALOG = "https://catalog.maap.eo.esa.int"
EXT = "particle_extinction_coefficient_355nm"


def item(kind, baseline="BB", frame="D"):
    """Build the orbit 8090 STAC subset with independent ESA asset paths."""
    name = f"ECA_EX{baseline}_{kind}_20251030T212956Z_20251030T231535Z_08090{frame}"
    return {
        "id": name,
        "collection": "EarthCAREL2Validated_MAAP",
        "properties": {
            "product:type": kind,
            "version": baseline,
            "sat:absolute_orbit": 8090,
            "grid:code": f"WRS-8090-{frame}",
            "start_datetime": "2025-10-30T21:29:56.000Z",
            "end_datetime": "2025-10-30T21:41:43.000Z",
            "sci:doi": "10.57780/eca-e7e0502"
            if kind == EBD
            else "10.57780/eca-bb53b79",
        },
        "assets": {
            "enclosure_h5": {
                "file:local_path": name + ".h5",
                "file:size": 57523816 if kind == EBD else 23640771,
                "href": (
                    f"{CATALOG}/data/earthcare-pdgs-01/EarthCARE/{kind}/"
                    f"{baseline}/2025/10/30/{name}/{name}/{name}.h5"
                ),
            }
        },
    }


def catalog(monkeypatch, *items):
    """Install a public catalog response and return the request spy."""
    request = Mock(return_value={"features": list(items), "links": []})
    monkeypatch.setattr(_http, "json_response", request)
    return request


@pytest.fixture
def pair(monkeypatch):
    """Select the pilot products without a network call."""
    catalog(monkeypatch, item(EBD), item(TC))
    (result,) = sources.search_earthcare(START, END, bbox=BOX)
    return result


def test_paginated_selection_and_replay(monkeypatch, capsys):
    """Pair by observation across pages and round-trip the exact selection."""
    next_page = CATALOG + "/catalogue/search?startRecord=3"
    request = Mock(
        side_effect=[
            {
                "features": [item(EBD), item(TC, "BA")],
                "links": [{"rel": "next", "href": next_page}],
            },
            {"features": [item(TC), item(TC, frame="E")], "links": []},
        ]
    )
    monkeypatch.setattr(_http, "json_response", request)
    main(["earthcare-search", START, END, "--bbox", *map(str, BOX)])
    query = parse_qs(urlsplit(request.call_args_list[0].args[0]).query)
    assert query["datetime"] == [f"{START}/{END}"]
    assert query["bbox"] == ["-110.0,36.0,-100.0,46.0"]
    assert request.call_args.args == (next_page,)
    (saved,) = json.loads(capsys.readouterr().out)
    restored = sources.EarthcarePair.from_dict(saved)
    assert (restored.orbit, restored.frame, restored.baseline) == (
        8090,
        "D",
        "BB",
    )
    assert restored.extinction.product_id == item(EBD)["id"]
    assert restored.classification.product_id == item(TC)["id"]
    assert (
        restored.extinction.size_bytes + restored.classification.size_bytes
        == 81164587
    )
    saved["classification"]["product_id"] = item(TC, "BA")["id"]
    with pytest.raises(ValueError, match="frame"):
        sources.EarthcarePair.from_dict(saved)


@pytest.mark.parametrize("other", [[], [item(TC, "BA")], [item(TC, frame="E")]])
def test_no_pair(monkeypatch, other):
    """Unpaired, cross-baseline and cross-frame products are excluded."""
    catalog(monkeypatch, item(EBD), *other)
    assert sources.search_earthcare(START, END, bbox=BOX) == []


def test_equivalent_sensing_times(monkeypatch):
    """Match both UTC endpoints regardless of precision or offset."""
    target = item(TC)
    target["properties"].update(
        start_datetime="2025-10-30T21:29:56Z",
        end_datetime="2025-10-30T15:41:43.123456-06:00",
    )
    extinction = item(EBD)
    extinction["properties"]["end_datetime"] = "2025-10-30T21:41:43.123456Z"
    catalog(monkeypatch, target, extinction)
    (result,) = sources.search_earthcare(START, END, bbox=BOX)
    assert result.start == "2025-10-30T21:29:56.000Z"
    assert result.end == "2025-10-30T21:41:43.123456Z"
    assert sources.EarthcarePair.from_dict(asdict(result)) == result


@pytest.mark.parametrize("endpoint", ["start_datetime", "end_datetime"])
def test_distinct_sensing_times(monkeypatch, endpoint):
    """A real subsecond difference at either endpoint prevents pairing."""
    target = item(TC)
    props = target["properties"]
    props[endpoint] = props[endpoint].replace(".000Z", ".000001Z")
    catalog(monkeypatch, item(EBD), target)
    assert sources.search_earthcare(START, END, bbox=BOX) == []


def test_reject_wrong_origin_and_loop(monkeypatch):
    """Reject swapped download origins and repeated pagination."""
    wrong = item(EBD)
    wrong["assets"]["enclosure_h5"]["href"] = "https://example.org/file.h5"
    request = catalog(monkeypatch, wrong, item(TC))
    with pytest.raises(ValueError, match="asset"):
        sources.search_earthcare(START, END, bbox=BOX)
    request.return_value["features"] = []
    request.return_value["links"] = [
        {"rel": "next", "href": CATALOG + "/catalogue/search?startRecord=2"}
    ]
    with pytest.raises(sources.DownloadError, match="pagination"):
        sources.search_earthcare(START, END, bbox=BOX)


def response(data):
    """Simulate a streamed ESA HDF5 response."""
    stream = io.BytesIO(data)
    stream.headers = Message()
    stream.headers["Content-Type"] = "application/x-hdf5"
    return stream


@pytest.mark.parametrize("offline", [False, True])
def test_download_and_receipts(pair, frames, monkeypatch, tmp_path, offline):
    """Verify the paired selection, authenticated requests and both hashes."""
    contents = [
        (frames / asset.filename).read_bytes()
        for asset in (pair.extinction, pair.classification)
    ]
    destination = tmp_path / "download"
    digest = (
        "d50110" + hashlib.md5(contents[0], usedforsecurity=False).hexdigest()
        if offline
        else "1220" + hashlib.sha256(contents[0]).hexdigest()
    )
    pair = replace(
        pair,
        extinction=replace(
            pair.extinction,
            size_bytes=len(contents[0]),
            checksum=digest,
        ),
        classification=replace(
            pair.classification, size_bytes=len(contents[1])
        ),
    )
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps([asdict(pair)]), encoding="utf-8")
    exchange = Mock(return_value="fixture-token")
    monkeypatch.setattr(_maap, "access_token", exchange)
    if offline:
        monkeypatch.delenv("PARTICULA_EARTHCARE_TOKEN", raising=False)
        stored = json.dumps({"offline_token": "offline-only"})
        monkeypatch.setattr(auth, "_stored", lambda provider: stored)
    else:
        monkeypatch.setenv("PARTICULA_EARTHCARE_TOKEN", "fixture-token")
    opener = Mock()
    monkeypatch.setattr(_http, "build_opener", lambda *_: opener)
    opener.open.side_effect = [response(data) for data in contents]
    main(
        [
            "earthcare-download",
            str(selection),
            pair.extinction.product_id,
            str(destination),
        ]
    )
    if offline:
        exchange.assert_called_once_with("offline-only")
    else:
        exchange.assert_not_called()
    for i, asset in enumerate((pair.extinction, pair.classification)):
        req = opener.open.call_args_list[i].args[0]
        assert req.full_url == asset.url
        assert req.get_header("Authorization") == "Bearer fixture-token"
        receipt = sources.verify_download(destination / asset.filename)
        assert receipt["sha256"] == hashlib.sha256(contents[i]).hexdigest()
        assert receipt["product_id"] == asset.product_id
        assert receipt["pair"]["bbox"] == list(BOX)
        assert "fixture-token" not in json.dumps(receipt)
        assert "offline-only" not in json.dumps(receipt)
    damaged = bytearray(contents[0])
    damaged[-1] ^= 1
    opener.open.side_effect = [response(bytes(damaged))]
    with pytest.raises(
        sources.DownloadError, match="MD5" if offline else "SHA-256"
    ):
        sources.download_earthcare(pair, destination)
    assert (destination / pair.extinction.filename).read_bytes() == contents[0]


@pytest.fixture
def frames(pair, tmp_path):
    """Two small HDF5 originals with shared coordinates and coded targets."""
    h5py = pytest.importorskip("h5py")
    for asset in (pair.extinction, pair.classification):
        with h5py.File(tmp_path / asset.filename, "w") as handle:
            handle["HeaderData/FixedProductHeader/File_Name"] = asset.product_id
            group = handle.create_group("ScienceData")
            group["time"] = [815175000.0, 815175001.0, 815175002.0]
            group["time"].attrs["units"] = "seconds since 2000-01-01 00:00:00"
            group["latitude"] = [47.0, 42.0, 36.0]
            group["longitude"] = [-108.0, -108.0, -110.0]
            group["latitude"].attrs["units"] = "degree_north"
            group["longitude"].attrs["units"] = "degree_east"
            group["mie_detection_status"] = np.zeros((3, 3), dtype=np.int8)
            group["rayleigh_detection_status"] = np.ones((3, 3), dtype=np.int8)
            group["height"] = [[3000.0, 2000.0, 1000.0]] * 3
            group["height"].attrs["units"] = "m"
            group["quality_status"] = [4, 0, 1]
            if asset == pair.extinction:
                group[EXT] = [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, -999.0, 0.0],
                ]
                group[EXT].attrs["scale_factor"] = 1e-5
                group[EXT].attrs["_FillValue"] = -999.0
                group[EXT].attrs["units"] = "m-1"
                group["retrieval_status"] = np.arange(9).reshape(3, 3)
            else:
                group["classification"] = [[1, 2, 3], [10, -1, -3], [-2, 13, 0]]
    return tmp_path


def test_regional_profiles(pair, frames):
    """Keep native heights, status and true zeros, masking unusable bins."""
    profiles = sources.read_earthcare_profiles(pair, frames)
    np.testing.assert_array_equal(profiles.indices, [1, 2])
    np.testing.assert_array_equal(profiles.time, [815175001.0, 815175002.0])
    assert profiles.time_units.startswith("seconds since 2000")
    np.testing.assert_array_equal(profiles.height, [[3000, 2000, 1000]] * 2)
    np.testing.assert_array_equal(
        profiles.classification, [[10, -1, -3], [-2, 13, 0]]
    )
    np.testing.assert_allclose(
        profiles.extinction,
        [[4e-5, np.nan, np.nan], [np.nan, np.nan, 0]],
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_array_equal(
        profiles.extinction_flags["retrieval_status"], [[3, 4, 5], [6, 7, 8]]
    )
    np.testing.assert_array_equal(
        profiles.classification_flags["quality_status"], [0, 1]
    )
    empty = sources.read_earthcare_profiles(
        replace(pair, bbox=(0, 0, 1, 1)), frames
    )
    assert empty.extinction.shape == (0, 3)
    with pytest.raises(ValueError, match="science field"):
        sources.read_earthcare_profiles(pair, frames, resolution="medium")


@pytest.mark.parametrize(
    "coordinate", ["time", "latitude", "longitude", "height"]
)
def test_reject_shift_outside_region(pair, frames, coordinate):
    """A displaced first sample invalidates the pairing even outside the box."""
    import h5py

    with h5py.File(frames / pair.classification.filename, "r+") as file:
        field = file["ScienceData"][coordinate]
        field[0] += 0.001
    with pytest.raises(ValueError, match=coordinate):
        sources.read_earthcare_profiles(pair, frames)


def test_reject_renamed_frame(pair, frames):
    """A renamed file from a different acquisition cannot identify this pair."""
    import h5py

    with h5py.File(frames / pair.classification.filename, "r+") as file:
        file["HeaderData/FixedProductHeader/File_Name"][()] = item(
            TC, frame="E"
        )["id"]
    with pytest.raises(ValueError, match="header"):
        sources.read_earthcare_profiles(pair, frames)


@pytest.mark.parametrize("resolution", ["medium", "low"])
def test_resolution_and_fill(pair, frames, resolution):
    """Read the requested pair of smoothed retrievals, including class fills."""
    import h5py

    suffix = f"_{resolution}_resolution"
    for asset, field in (
        (pair.extinction, EXT),
        (pair.classification, "classification"),
    ):
        with h5py.File(frames / asset.filename, "r+") as file:
            group = file["ScienceData"]
            group.copy(field, field + suffix)
            selected = group[field + suffix]
            if field == EXT:
                selected[1, 0] = 8
            else:
                selected[1, 0] = 12
                selected[2, 2] = -127
                selected.attrs["_FillValue"] = -127
    result = sources.read_earthcare_profiles(
        pair, frames, resolution=resolution
    )
    assert result.resolution == resolution
    assert result.classification[0, 0] == 12
    assert result.extinction[0, 0] == pytest.approx(8e-5)
    assert np.isnan(result.extinction[1, 2])
    assert np.isnan(result.classification[1, 2])


def test_ignore_unrelated_and_boundary_records(monkeypatch):
    """Other products and observations ending at the start are excluded."""
    left = item(EBD)
    left["properties"]["end_datetime"] = START
    catalog(
        monkeypatch,
        left,
        item(TC),
        {"properties": {"product:type": "ATL_ICE_2A"}},
    )
    assert not sources.search_earthcare(START, END, bbox=BOX)


def test_ambiguous_processing_revision(monkeypatch):
    """Two extinction revisions must never lead to an arbitrary choice."""
    newer = json.loads(json.dumps(item(EBD)).replace("231535Z", "231536Z"))
    catalog(monkeypatch, item(EBD), item(TC), newer)
    with pytest.raises(sources.DownloadError, match="Ambiguous"):
        sources.search_earthcare(START, END, bbox=BOX)


@pytest.mark.parametrize("bad", ["not-hdf", "truncated", "wrong-id"])
def test_reject_bad_second_download(pair, frames, tmp_path, monkeypatch, bad):
    """Publish a receipt only for the valid original and allow a retry."""
    pair = replace(
        pair,
        extinction=replace(pair.extinction, size_bytes=None),
        classification=replace(pair.classification, size_bytes=None),
    )
    monkeypatch.setenv("PARTICULA_EARTHCARE_TOKEN", "fixture-token")
    opener = Mock()
    monkeypatch.setattr(_http, "build_opener", lambda *_: opener)
    destination = tmp_path / "download"
    first = (frames / pair.extinction.filename).read_bytes()
    second = (frames / pair.classification.filename).read_bytes()
    invalid = {
        "not-hdf": b"wrong bytes",
        "truncated": second[:8],
        "wrong-id": first,
    }
    opener.open.side_effect = [
        response(first),
        response(invalid[bad]),
        response(first),
        response(second),
    ]
    with pytest.raises(sources.DownloadError, match="HDF5"):
        sources.download_earthcare(pair, destination)
    sources.verify_download(destination / pair.extinction.filename)
    assert not (destination / pair.classification.filename).exists()
    assert not (
        destination / ".particula-provenance" / pair.classification.filename
    ).exists()
    for path in sources.download_earthcare(pair, destination):
        sources.verify_download(path)


def test_mismatched_retrieval_grid(pair, frames):
    """Reject same-track retrievals with different vertical counts."""
    import h5py

    with h5py.File(frames / pair.classification.filename, "r+") as file:
        group = file["ScienceData"]
        del group["classification"]
        group["classification"] = np.zeros((3, 2))
    with pytest.raises(ValueError, match="grid"):
        sources.read_earthcare_profiles(pair, frames)


def test_gportal_originals(pair, frames):
    """Preserve alternate basenames and verify both ESA processing IDs."""
    names = ("ECA_E_ATL_EBD_2AS_example.h5", "ECA_E_ATL_TC__2AS_example.h5")
    ebd, tc = [
        (frames / asset.filename).rename(frames / name)
        for asset, name in zip(
            (pair.extinction, pair.classification), names, strict=True
        )
    ]
    local = replace(
        pair,
        extinction=replace(pair.extinction, size_bytes=ebd.stat().st_size),
        classification=replace(
            pair.classification, size_bytes=tc.stat().st_size
        ),
    )
    profiles = sources.read_earthcare_profiles(local, frames, filenames=names)
    np.testing.assert_array_equal(profiles.indices, [1, 2])
    assert not (frames / ".particula-provenance").exists()
    with pytest.raises(ValueError, match="size differs"):
        sources.read_earthcare_profiles(pair, frames, filenames=names)
    revised = replace(
        local.classification,
        product_id=local.classification.product_id.replace(
            "231535Z", "231536Z"
        ),
    )
    with pytest.raises(ValueError, match="header differs"):
        sources.read_earthcare_profiles(
            replace(local, classification=revised), frames, filenames=names
        )


@pytest.mark.parametrize(
    "missing", ["HeaderData", "HeaderData/FixedProductHeader/File_Name"]
)
@pytest.mark.parametrize("explicit_names", [False, True])
def test_require_identity(pair, frames, missing, explicit_names):
    """Neither ESA nor alternate filenames can establish product identity."""
    import h5py

    names = (pair.extinction.filename, pair.classification.filename)
    with h5py.File(frames / names[0], "r+") as handle:
        del handle[missing]
    with pytest.raises(ValueError, match="Missing EarthCARE product name"):
        sources.read_earthcare_profiles(
            pair, frames, filenames=names if explicit_names else None
        )


def test_only_fixed_header_identifies_product(pair, frames):
    """A referenced input filename does not identify the output product."""
    import h5py

    with h5py.File(frames / pair.extinction.filename, "r+") as handle:
        handle["HeaderData/VariableProductHeader/Input/File_Name"] = "input.h5"
    profiles = sources.read_earthcare_profiles(pair, frames)
    np.testing.assert_array_equal(profiles.indices, [1, 2])


@pytest.mark.parametrize("names", [("one.h5",), ("../one.h5", "two.h5")])
def test_invalid_earthcare_names(pair, frames, names):
    """Require exactly two local basenames before opening either file."""
    with pytest.raises(ValueError, match="two EarthCARE file basenames"):
        sources.read_earthcare_profiles(pair, frames, filenames=names)


@pytest.mark.parametrize("coordinate", ["latitude", "longitude"])
@pytest.mark.parametrize("units", [None, "radian"])
def test_require_angular_degrees(pair, frames, coordinate, units):
    """Matching angular units must also be compatible with the search box."""
    import h5py

    for asset in (pair.extinction, pair.classification):
        with h5py.File(frames / asset.filename, "r+") as handle:
            attrs = handle["ScienceData"][coordinate].attrs
            if units is None:
                del attrs["units"]
            else:
                attrs["units"] = units
    with pytest.raises(ValueError, match="degree"):
        sources.read_earthcare_profiles(pair, frames)


def test_dual_attenuation_overrides_clear_and_aerosol_codes(pair, frames):
    """Both channels can be attenuated even with a finite retrieval."""
    import h5py

    with h5py.File(frames / pair.extinction.filename, "r+") as handle:
        group = handle["ScienceData"]
        group["mie_detection_status"][1] = [-1, -1, 0]
        group["rayleigh_detection_status"][1] = [-1, -1, -1]
        group[EXT][1] = [0, 5, 6]
    with h5py.File(frames / pair.classification.filename, "r+") as handle:
        handle["ScienceData/classification"][1] = [0, 13, 0]
    profiles = sources.read_earthcare_profiles(pair, frames)
    np.testing.assert_array_equal(profiles.classification[0], [0, 13, 0])
    np.testing.assert_allclose(
        profiles.extinction[0], [np.nan, np.nan, 6e-5], rtol=1e-12, atol=0
    )
    assert profiles.extinction[1, 2] == 0


def test_channel_status_must_match_grid(pair, frames):
    """Never broadcast a single detection flag across heights."""
    import h5py

    with h5py.File(frames / pair.extinction.filename, "r+") as handle:
        group = handle["ScienceData"]
        del group["rayleigh_detection_status"]
        group["rayleigh_detection_status"] = np.full((3, 1), -1)
    with pytest.raises(ValueError, match="grid"):
        sources.read_earthcare_profiles(pair, frames)


def test_require_ascii_asset_metadata(pair):
    """Reject non-ASCII digits in the processing timestamp and digest."""
    asset = pair.extinction
    with pytest.raises(ValueError, match="product ID"):
        replace(asset, product_id=asset.product_id.replace("231535", "２31535"))
    with pytest.raises(ValueError, match="checksum"):
        replace(asset, checksum="1220" + "０" * 64)


def test_untyped_catalog_items(monkeypatch):
    """Ignore unrelated items but surface incomplete ATLID metadata."""
    other = {"id": "other-product", "properties": {}}
    catalog(monkeypatch, other, item(EBD), item(TC))
    assert len(sources.search_earthcare(START, END, bbox=BOX)) == 1
    broken = item(EBD)
    del broken["properties"]["product:type"]
    catalog(monkeypatch, broken, item(TC))
    with pytest.raises(sources.DownloadError, match="Incomplete"):
        sources.search_earthcare(START, END, bbox=BOX)


@pytest.mark.parametrize("selection", [{}, [], ["duplicate"]])
def test_invalid_cli_selection(pair, tmp_path, selection):
    """Require a JSON list with exactly one matching extinction product."""
    if selection:
        selection = [asdict(pair)] * 2
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(
            [
                "earthcare-download",
                str(path),
                pair.extinction.product_id,
                str(tmp_path),
            ]
        )
    assert error.value.code == 1


def test_download_requires_hdf5_before_login(pair, tmp_path, monkeypatch):
    """Fail before credential access when the optional reader is absent."""
    import sys

    monkeypatch.setitem(sys.modules, "h5py", None)
    monkeypatch.setattr(auth, "_credential", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="particula\\[earthcare"):
        sources.download_earthcare(pair, tmp_path)
