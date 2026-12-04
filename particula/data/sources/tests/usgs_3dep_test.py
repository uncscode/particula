"""Offline contracts for public USGS discovery, frozen editions and terrain."""

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from particula.data import sources
from particula.data.sources import (
    _http,
    _usgs_collection,
    _usgs_transfer,
    auth,
    usgs_3dep,
)
from particula.data.sources.__main__ import main
from particula.data.sources.tests.archive_test import reply
from particula.data.sources.usgs_terrain import inspect_terrain, sample_terrain

FIX = Path(__file__).parent / "fixtures" / "3dep"
BOX = (-112.01, 33.50, -111.99, 33.58)
TIFF = (FIX / "tiny.tif").read_bytes()
SHA = hashlib.sha256(TIFF).hexdigest()


def catalog():
    """Load the recorded two-edition edge query."""
    return json.loads((FIX / "edge.json").read_text())


def records():
    """Scale catalog byte counts to the synthetic rasters."""
    return [
        replace(usgs_3dep._tile(i), size_bytes=len(TIFF))
        for i in catalog()["items"]
    ]


def xml(tile):
    """Encode independent edition and reference metadata."""
    return (
        f"<metadata><idinfo><citation><citeinfo><title>USGS 1 Arc Second {tile.tile_id} {tile.edition}</title>"
        "</citeinfo></citation></idinfo><altdatum>NAVD88</altdatum><altunits>metres</altunits></metadata>"
    ).encode()


@pytest.fixture
def archive(monkeypatch):
    """Serve exact dated URLs and reject credential lookups."""
    tiles = records()

    def resolve(request, timeout):
        url = request.full_url
        assert not request.get_header("Authorization")
        for tile in tiles:
            if url == tile.metadata_url:
                return reply(xml(tile))
            if url == tile.download_url:
                return reply(TIFF)
            if url == f"{usgs_3dep.SCIENCEBASE}{tile.source_id}?format=json":
                return reply(
                    {
                        "id": tile.source_id,
                        "title": tile.tile_id,
                        "dates": [
                            {
                                "type": "Publication",
                                "dateString": tile.publication_date,
                            }
                        ],
                        "spatial": {
                            "boundingBox": dict(
                                zip(
                                    ("minX", "minY", "maxX", "maxY"),
                                    tile.bounds,
                                    strict=True,
                                )
                            )
                        },
                        "webLinks": [
                            {
                                "type": "download",
                                "uri": tile.download_url,
                                "length": len(TIFF),
                            }
                        ],
                    }
                )
        raise AssertionError(url)

    opener = Mock()
    opener.open.side_effect = resolve
    monkeypatch.setattr(_http, "build_opener", lambda *_: opener)
    monkeypatch.setattr(
        auth,
        "_vault",
        Mock(side_effect=AssertionError("Unexpected credential lookup")),
    )
    return opener.open


def test_preview_cli_and_identity(monkeypatch, tmp_path, capsys):
    """The CLI exposes the two real footprints, total bytes and dated URLs."""
    mock = Mock(return_value=catalog())
    monkeypatch.setattr(_http, "json_response", mock)
    saved = tmp_path / "edge.json"
    main(["usgs-3dep-search", "--bbox", *map(str, BOX), "--save", str(saved)])
    doc = json.loads(capsys.readouterr().out)
    assert json.loads(saved.read_text()) == doc
    assert doc["known_bytes"] == 105121736 and doc["unknown_sizes"] == 0
    assert [t["tile_id"] for t in doc["tiles"]] == ["n34w112", "n34w113"]
    query = parse_qs(urlsplit(mock.call_args.args[0]).query)
    assert query["datasets"] == [
        "National Elevation Dataset (NED) 1 arc-second Current"
    ]
    assert query["bbox"] == ["-112.01,33.5,-111.99,33.58"]


def test_discovery_pages(monkeypatch):
    """Overlap is deduplicated across pages, missing size stays unknown."""
    first, second = catalog()["items"]
    first = {**first, "sizeInBytes": None}
    get = Mock(
        side_effect=[
            {"total": 102, "items": [first] * 100},
            {"total": 102, "items": [first, second]},
        ]
    )
    monkeypatch.setattr(_http, "json_response", get)
    tiles = sources.search_usgs_3dep(bbox=BOX)
    assert len(tiles) == 2
    assert "offset=100" in get.call_args.args[0]
    assert _usgs_collection.selection_for(BOX, tiles)["unknown_sizes"] == 1


@pytest.mark.parametrize(
    "box",
    [
        (0, 0, 0, 1),
        (float("nan"), 0, 1, 2),
        (0, 89, 1, 91),
        (179, 0, -179, 1),
        (1, 2),
    ],
)
def test_invalid_box(box):
    """Invalid geographic requests fail before network I/O."""
    with pytest.raises(ValueError):
        sources.search_usgs_3dep(bbox=box)


def test_discovery_boundaries(monkeypatch):
    """Handle empty, conflicting, incomplete and provider-error pages."""
    monkeypatch.setattr(
        _http, "json_response", lambda _: {"total": 0, "items": []}
    )
    assert sources.search_usgs_3dep(bbox=BOX) == []
    with pytest.raises(ValueError, match="one arc-second"):
        sources.search_usgs_3dep(bbox=BOX, resolution_arcsec=2)
    item = catalog()["items"][0]
    for page in (
        {"total": 1, "items": []},
        {"total": 0, "items": [], "errors": ["bad"]},
        {"total": 2, "items": [item, {**item, "sourceId": "0" * 24}]},
    ):
        monkeypatch.setattr(_http, "json_response", Mock(return_value=page))
        with pytest.raises(_http.DownloadError):
            sources.search_usgs_3dep(bbox=BOX)
    monkeypatch.setattr(
        _http, "json_response", lambda _: {"total": 300, "items": [item] * 100}
    )
    with pytest.raises(_http.DownloadError, match="stalled"):
        sources.search_usgs_3dep(bbox=BOX)


def test_originals_and_replay(archive, tmp_path, capsys):
    """Single, ID and bulk retrieval agree and survive an offline move."""
    tiles = records()
    tile = tiles[0]
    first = sources.download_usgs_3dep(tile, tmp_path / "python.tif")
    main(["usgs-3dep-download", tile.source_id, str(tmp_path / "cli.tif")])
    for path in (first, tmp_path / "cli.tif"):
        r = sources.verify_download(path)
        assert (r["sha256"], r["source_id"], r["vertical_datum"]) == (
            SHA,
            tile.source_id,
            "NAVD88",
        )
        assert (
            sources.verify_download(path.with_suffix(".xml"))["url"]
            == tile.metadata_url
        )
    doc = _usgs_collection.selection_for(BOX, tiles)
    saved = _usgs_collection._save_new(doc, tmp_path / "select.json")
    directory = tmp_path / "originals"
    main(
        [
            "usgs-3dep-download",
            "--selection",
            str(saved),
            "--directory",
            str(directory),
        ]
    )
    manifest = next(directory.glob("acquisition-*.json"))
    members = json.loads(manifest.read_text())["members"]
    assert set(members) == {t.source_id for t in tiles}
    moved = tmp_path / "moved"
    shutil.move(directory, moved)
    archive.side_effect = AssertionError("Offline replay attempted transfer")
    pinned = moved / manifest.name
    assert sources.download_usgs_3dep_selection(pinned, moved) == pinned
    member = members[tile.source_id]["tiff"]
    main(["verify", str(moved / member["path"])])
    assert SHA in capsys.readouterr().out
    assert (moved / member["receipt"]).is_file()


def test_resume_and_checksum_change(archive, tmp_path):
    """A later failed asset leaves prior originals available for replay."""
    tiles = records()
    saved = _usgs_collection._save_new(
        _usgs_collection.selection_for(BOX, tiles), tmp_path / "selection.json"
    )
    dest = tmp_path / "out"
    real = archive.side_effect

    def fail(req, timeout):
        if req.full_url == tiles[1].download_url:
            return reply(b"bad")
        return real(req, timeout)

    archive.side_effect = fail
    with pytest.raises(_http.DownloadError, match="Incomplete"):
        sources.download_usgs_3dep_selection(saved, dest)
    assert not list(dest.glob("acquisition-*.json"))
    assert len(list(dest.glob("*/*/*.tif"))) == 1
    archive.side_effect = real
    manifest = sources.download_usgs_3dep_selection(saved, dest)
    doc = json.loads(manifest.read_text())
    bad = "0" * 64
    doc["members"][tiles[0].source_id]["tiff"]["sha256"] = bad
    pin = _usgs_collection._save_new(doc, tmp_path / "bad.json")
    with pytest.raises(ValueError, match=f"{bad}, observed {SHA}"):
        sources.download_usgs_3dep_selection(pin, tmp_path / "new")
    assert not list((tmp_path / "new").rglob("*.tif"))
    path = dest / doc["members"][tiles[0].source_id]["tiff"]["path"]
    assert sources.verify_download(path)["sha256"] == SHA
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=f"expected sha256 {SHA}, observed"):
        sources.download_usgs_3dep_selection(manifest, dest)
    assert path.read_bytes() == b"corrupt"


def test_concurrent(archive, tmp_path):
    """Two independent acquisitions publish only complete originals."""
    tile = records()[0]
    saved = _usgs_collection._save_new(
        _usgs_collection.selection_for(BOX, [tile]), tmp_path / "select.json"
    )
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(
            lambda _: sources.download_usgs_3dep_selection(
                saved, tmp_path / "out"
            ),
            range(2),
        )
    assert a == b
    assert (
        sources.verify_download(next(a.parent.rglob("*.tif")))["sha256"] == SHA
    )


def test_validation_before_publication(archive, monkeypatch, tmp_path):
    """Failed checksums, XML, signature or receipt never publish a TIFF."""
    tile = records()[0]
    target = tmp_path / "site.tif"
    with pytest.raises(ValueError, match="observed"):
        sources.download_usgs_3dep(
            replace(tile, checksum={"type": "SHA-256", "value": "0" * 64}),
            target,
        )
    assert not target.exists()
    archive.side_effect = [reply(xml(records()[1]))]
    with pytest.raises(_http.DownloadError, match="edition"):
        sources.download_usgs_3dep(tile, target)
    archive.side_effect = [reply(xml(tile)), reply(b"x" * len(TIFF))]
    with pytest.raises(ValueError, match="TIFF"):
        sources.download_usgs_3dep(tile, target)
    archive.side_effect = [reply(xml(tile))]
    monkeypatch.setattr(
        _http, "_record", Mock(side_effect=OSError("receipt failure"))
    )
    with pytest.raises(OSError, match="receipt failure"):
        sources.download_usgs_3dep(tile, target)
    assert not target.exists()


def test_terrain_geometry_and_masks(tmp_path):
    """Known cells, including negative terrain and masked ground, roundtrip."""
    rio = pytest.importorskip("rasterio")
    import numpy as np

    tile = records()[0]
    path = tmp_path / "local.tif"
    shutil.copy(FIX / "tiny.tif", path)
    path.with_suffix(".xml").write_bytes(xml(tile))
    info = inspect_terrain(path)
    assert info["crs"] == "EPSG:4269" and info["shape"] == [2, 3]
    assert (
        info["spacing"] == pytest.approx([1 / 3600] * 2)
        and info["spacing_units"] == "degrees"
    )
    assert info["nodata"] == -999999 and info["mask_flags"] == ["nodata"]
    assert (
        info["registration"] == "Area" and info["datum_source"] == "edition XML"
    )
    coords = [(-113 + (i + 0.5) / 3600, 34 - 0.5 / 3600) for i in range(3)]
    assert [sample_terrain(path, *xy) for xy in coords] == [0, -12, None]
    with pytest.raises(ValueError, match="outside"):
        sample_terrain(path, -100, 22)
    with rio.open(path, "r+") as src:
        src.write_mask(np.array([[0, 255, 0], [255, 255, 255]], dtype="uint8"))
    assert "per_dataset" in inspect_terrain(path)["mask_flags"]
    assert sample_terrain(path, *coords[0]) is None
    path.with_suffix(".xml").unlink()
    assert inspect_terrain(path)["vertical_datum"] is None
    with pytest.raises(ValueError, match="datum"):
        sample_terrain(path, *coords[1])


def test_one_tile_search_and_saved_python_selection(monkeypatch, tmp_path):
    """Python previews and freezes the Glendale edition without a download."""
    item = catalog()["items"][1]
    monkeypatch.setattr(
        _http, "json_response", lambda _: {"total": 1, "items": [item]}
    )
    bounds = (-112.25, 33.50, -112.15, 33.58)
    tiles = sources.search_usgs_3dep(bbox=bounds)
    assert len(tiles) == 1
    saved = sources.save_usgs_3dep_selection(
        tiles, tmp_path / "glendale.json", bbox=bounds
    )
    record = json.loads(saved.read_text())["tiles"][0]
    assert (record["tile_id"], record["source_id"], record["edition"]) == (
        "n34w113",
        "6a1e3b82b66b019f32f2b307",
        "20260601",
    )
    assert record["download_url"].endswith(record["filename"])


def test_restore_missing_sidecar_requires_original_bytes(archive, tmp_path):
    """The TIFF receipt binds its companion even on single-file reuse."""
    tile = records()[0]
    path = sources.download_usgs_3dep(tile, tmp_path / tile.filename)
    path.with_suffix(".xml").unlink()
    archive.side_effect = [reply(xml(tile) + b"\n")]
    with pytest.raises(ValueError, match="observed"):
        sources.download_usgs_3dep(tile, path)
    assert sources.verify_download(path)["sha256"] == SHA
    assert not path.with_suffix(".xml").exists()


def test_external_mask_retained_and_replayed(archive, tmp_path):
    """GDAL's external mask overrides the numeric band nodata convention."""
    import numpy as np

    rio = pytest.importorskip("rasterio")
    tile = records()[0]
    tile = replace(tile, mask_url=tile.download_url + ".msk")
    raster = tmp_path / "make-mask.tif"
    raster.write_bytes(TIFF)
    with rio.Env(GDAL_TIFF_INTERNAL_MASK=False), rio.open(raster, "r+") as src:
        src.write_mask(np.array([[0, 255, 0], [255, 255, 255]], dtype="uint8"))
    mask = Path(str(raster) + ".msk").read_bytes()
    archive.side_effect = [reply(xml(tile)), reply(mask), reply(TIFF)]
    dest = sources.download_usgs_3dep(tile, tmp_path / "received.tif")
    assert (
        sources.verify_download(Path(str(dest) + ".msk"))["url"]
        == tile.mask_url
    )
    assert inspect_terrain(dest)["mask_flags"] == ["per_dataset"]
    assert sample_terrain(dest, -113 + 0.5 / 3600, 34 - 0.5 / 3600) is None


def test_conflicting_vertical_references(tmp_path):
    """Scientific sampling rejects inconsistent elevation datums or units."""
    rio = pytest.importorskip("rasterio")
    path = tmp_path / "conflict.tif"
    path.write_bytes(TIFF)
    path.with_suffix(".xml").write_bytes(xml(records()[0]))
    with rio.open(path, "r+") as src:
        src.update_tags(VERTICAL_DATUM="NGVD29")
        src.set_band_unit(1, "feet")
    assert len(inspect_terrain(path)["issues"]) == 2
    with pytest.raises(ValueError, match="consistent"):
        sample_terrain(path, -113, 34)


def test_replaced_remote_bytes_preserve_previous_edition(archive, tmp_path):
    """Replaying a frozen edition detects same-length changes at its URL."""
    tile = records()[0]
    saved = sources.save_usgs_3dep_selection(
        [tile], tmp_path / "select.json", bbox=BOX
    )
    dest = tmp_path / "verified"
    manifest = sources.download_usgs_3dep_selection(saved, dest)
    replaced = TIFF[:-1] + bytes([TIFF[-1] ^ 1])
    changed = hashlib.sha256(replaced).hexdigest()
    archive.side_effect = [reply(xml(tile)), reply(replaced)]
    with pytest.raises(
        ValueError, match=f"expected sha256 {SHA}, observed {changed}"
    ):
        sources.download_usgs_3dep_selection(manifest, tmp_path / "fresh")
    original = dest / tile.source_id / tile.edition / tile.filename
    assert sources.verify_download(original)["sha256"] == SHA
    assert not list((tmp_path / "fresh").glob("*/*/*.tif"))


def test_declared_checksum_and_etag(archive, tmp_path):
    """Independent provider checksum and HTTP ETag retain distinct meanings."""
    tile = replace(records()[0], checksum={"type": "SHA-256", "value": SHA})
    archive.side_effect = [
        reply(xml(tile)),
        reply(TIFF, ETag='"opaque-provider-tag"'),
    ]
    path = sources.download_usgs_3dep(tile, tmp_path / "site.tif")
    receipt = sources.verify_download(path)
    assert receipt["checksum"] == tile.checksum
    assert receipt["sha256"] == SHA
    assert receipt["http_etag"] == '"opaque-provider-tag"'


def test_compound_crs_agrees_with_edition_xml(tmp_path):
    """A vertical CRS named NAVD88 height uses the NAVD88 datum."""
    rio = pytest.importorskip("rasterio")
    path = tmp_path / "compound.tif"
    with rio.open(FIX / "tiny.tif") as original:
        profile = dict(
            original.profile, crs=rio.crs.CRS.from_string("EPSG:4269+5703")
        )
        with rio.open(path, "w", **profile) as output:
            output.write(original.read(1), 1)
    info = inspect_terrain(path)
    assert info["vertical_datum"] == "North American Vertical Datum 1988"
    assert info["datum_source"] == "GeoTIFF"
    assert info["elevation_units"] in ("metre", "m")
    path.with_suffix(".xml").write_bytes(xml(records()[0]))
    assert inspect_terrain(path)["issues"] == []
    assert sample_terrain(path, -113 + 0.5 / 3600, 34 - 0.5 / 3600) == 0


def test_revised_preview_size_preserves_cached_edition(archive, tmp_path):
    """A known catalog size must agree even when the local receipt verifies."""
    tile = records()[0]
    dest = tmp_path / "originals"
    first = sources.save_usgs_3dep_selection(
        [tile], tmp_path / "first.json", bbox=BOX
    )
    completed = sources.download_usgs_3dep_selection(first, dest)
    revised = replace(tile, size_bytes=len(TIFF) + 1)
    second = sources.save_usgs_3dep_selection(
        [revised], tmp_path / "second.json", bbox=BOX
    )
    archive.side_effect = AssertionError(
        "Existing original should be checked offline"
    )
    with pytest.raises(
        ValueError,
        match=f"selected {len(TIFF) + 1} bytes, verified {len(TIFF)}",
    ):
        sources.download_usgs_3dep_selection(second, dest)
    assert list(dest.glob("acquisition-*.json")) == [completed]
    original = dest / tile.source_id / tile.edition / tile.filename
    assert sources.verify_download(original)["sha256"] == SHA


@pytest.mark.parametrize("remove_mask", [False, True])
def test_cached_mask_cannot_be_omitted(archive, tmp_path, remove_mask):
    """A revised preview cannot discard the edition's bound validity mask."""
    tile = records()[0]
    masked = replace(tile, mask_url=tile.download_url + ".msk")
    target = tmp_path / "data" / tile.source_id / tile.edition / tile.filename
    archive.side_effect = [reply(xml(tile)), reply(TIFF), reply(TIFF)]
    sources.download_usgs_3dep(masked, target)
    if remove_mask:
        Path(str(target) + ".msk").unlink()
    saved = sources.save_usgs_3dep_selection(
        [tile], tmp_path / "new.json", bbox=BOX
    )
    archive.side_effect = AssertionError("Cache mismatches must fail locally")
    with pytest.raises(ValueError, match="companions differ"):
        sources.download_usgs_3dep_selection(saved, tmp_path / "data")
    assert not list((tmp_path / "data").glob("acquisition-*.json"))
    assert sources.verify_download(target)["companion_sha256"]["mask"] == SHA


def test_interrupted_masked_download_requires_mask_on_retry(
    archive, tmp_path, monkeypatch
):
    """A retry must account for the mask already published beside the TIFF."""
    tile = records()[0]
    masked = replace(tile, mask_url=tile.download_url + ".msk")
    dest = tmp_path / "data"
    target = dest / tile.source_id / tile.edition / tile.filename
    saved = sources.save_usgs_3dep_selection(
        [tile], tmp_path / "unmasked.json", bbox=BOX
    )
    publish = _usgs_transfer._publish

    def interrupt(staged, path, receipt):
        if path == target:
            raise OSError("Interrupted TIFF publication")
        publish(staged, path, receipt)

    archive.side_effect = [reply(xml(tile)), reply(TIFF), reply(TIFF)]
    with monkeypatch.context() as patch:
        patch.setattr(_usgs_transfer, "_publish", interrupt)
        with pytest.raises(OSError, match="Interrupted TIFF publication"):
            sources.download_usgs_3dep(masked, target)

    archive.reset_mock()
    archive.side_effect = [reply(TIFF)]
    with pytest.raises(ValueError, match="unselected mask"):
        sources.download_usgs_3dep_selection(saved, dest)
    archive.assert_not_called()
    assert not target.exists()
    assert not list(dest.glob("acquisition-*.json"))
    assert sources.verify_download(Path(str(target) + ".msk"))["sha256"] == SHA

    assert sources.download_usgs_3dep(masked, target) == target
    assert sources.verify_download(target)["companion_sha256"]["mask"] == SHA
    assert archive.call_count == 1


def test_unmasked_cache_rejects_adjacent_mask(archive, tmp_path):
    """GDAL would use an adjacent mask even when the receipt omits it."""
    tile = records()[0]
    target = sources.download_usgs_3dep(tile, tmp_path / tile.filename)
    Path(str(target) + ".msk").write_bytes(TIFF)
    archive.reset_mock()
    with pytest.raises(ValueError, match="unselected mask"):
        sources.download_usgs_3dep(tile, target)
    archive.assert_not_called()


def test_incomplete_pixel_strip_fails_before_publication(archive, tmp_path):
    """An HTTP length matching a shortened original cannot verify its pixels."""
    tile = replace(records()[0], size_bytes=None)
    saved = sources.save_usgs_3dep_selection(
        [tile], tmp_path / "saved.json", bbox=BOX
    )
    incomplete = TIFF[:-1]
    archive.side_effect = [
        reply(xml(tile)),
        reply(incomplete, **{"Content-Length": str(len(incomplete))}),
    ]
    with pytest.raises(ValueError, match="pixel block"):
        sources.download_usgs_3dep_selection(saved, tmp_path / "originals")
    assert not list((tmp_path / "originals").rglob("*.tif"))
    assert not list((tmp_path / "originals").glob("acquisition-*.json"))


@pytest.mark.parametrize("kind", ["YES", "NO"])
@pytest.mark.parametrize("endian", ["BIG", "LITTLE"])
def test_tiled_storage_tables(tmp_path, kind, endian):
    """Check all four blocks, including out-of-line arrays in both TIFF formats."""
    import numpy as np
    from particula.data.sources._usgs_transfer import _tiff

    rio = pytest.importorskip("rasterio")
    path = tmp_path / "tiled.tif"
    with rio.open(FIX / "tiny.tif") as src:
        profile = dict(
            src.profile,
            tiled=True,
            blockxsize=16,
            blockysize=16,
            height=32,
            width=32,
            BIGTIFF=kind,
            ENDIANNESS=endian,
        )
    with rio.open(path, "w", **profile) as dst:
        dst.write(np.arange(1024, dtype=np.float32).reshape(32, 32), 1)
    _tiff(path)
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match="pixel block"):
        _tiff(path)


@pytest.mark.parametrize(
    "placeholder", ["Unknown", "   ", "N/A", "Unspecified"]
)
def test_placeholder_datum(tmp_path, placeholder):
    """Only an identified datum can qualify the elevation for sampling."""
    rio = pytest.importorskip("rasterio")
    path = tmp_path / "site.tif"
    path.write_bytes(TIFF)
    path.with_suffix(".xml").write_bytes(
        xml(records()[0]).replace(b"NAVD88", placeholder.encode())
    )
    assert inspect_terrain(path)["vertical_datum"] is None
    assert inspect_terrain(path)["datum_source"] is None
    with pytest.raises(ValueError, match="vertical datum"):
        sample_terrain(path, -113, 34)
    with rio.open(path, "r+") as src:
        src.update_tags(VERTICAL_DATUM="NAVD88")
    assert inspect_terrain(path)["datum_source"] == "GeoTIFF"
    assert sample_terrain(path, -113, 34) == 0


def test_original_receipt_without_companion_digests(archive, tmp_path):
    """Pre-digest receipts still verify their original selected companion files."""
    tile = records()[0]
    target = sources.download_usgs_3dep(tile, tmp_path / tile.filename)
    receipt_file = next(
        (target.parent / ".particula-provenance" / target.name).glob("*.json")
    )
    legacy = json.loads(receipt_file.read_text())
    del legacy["companion_sha256"]
    receipt_file.write_text(json.dumps(legacy))
    archive.side_effect = AssertionError("Verified local files must be reused")
    assert sources.download_usgs_3dep(tile, target) == target
    with pytest.raises(ValueError, match="companions differ"):
        sources.download_usgs_3dep(
            replace(tile, mask_url=tile.download_url + ".msk"), target
        )
