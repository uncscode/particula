"""Check ESA Map discovery and original categorical raster replay offline."""

import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from email.message import Message
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from particula.data import sources
from particula.data.sources import _http
from particula.data.sources.__main__ import main

PREFIX = "v200/2021/map/ESA_WorldCover_10m_2021_v200_"
BBOX = (-112.60, 33.34, -112.58, 33.36)
ETAG = "0123456789abcdef0123456789abcdef-2"
LEGEND = """10 Tree cover
20 Shrubland
30 Grassland
40 Cropland
50 Built-up
60 Bare/sparse vegetation
70 Snow and ice
80 Permanent water bodies
90 Herbaceous wetland
95 Mangroves
100 Moss and lichen"""


@pytest.fixture
def catalog(monkeypatch):
    """Serve paged records including neighboring tiles and an unrelated layer."""
    calls = []
    pages = [
        (["N33W111_Map", "N33W114_Map"], "more+rows"),
        (["N36W114_Map", "N33W114_InputQuality"], None),
    ]

    @contextmanager
    def response(url, **kwargs):
        args = parse_qs(urlsplit(url).query)
        calls.append(args)
        ids, token = pages[int("continuation-token" in args)]
        root = ET.Element(
            "ListBucketResult", xmlns="http://s3.amazonaws.com/doc/2006-03-01/"
        )
        ET.SubElement(root, "Prefix").text = args["prefix"][0]
        ET.SubElement(root, "IsTruncated").text = str(token is not None).lower()
        if token is not None:
            ET.SubElement(root, "NextContinuationToken").text = token
        for name in ids:
            item = ET.SubElement(root, "Contents")
            ET.SubElement(item, "Key").text = PREFIX + name + ".tif"
            ET.SubElement(item, "ETag").text = f'"{ETAG}"'
            ET.SubElement(item, "Size").text = "120157309"
        yield io.BytesIO(ET.tostring(root))

    monkeypatch.setattr(_http, "response", response)
    return calls, pages


def test_saved_selection_and_tile_edges(catalog, capsys):
    """A whole tile excludes neighbors touching only its north or east edge."""
    calls, _ = catalog
    main(["worldcover-search", "--bbox", "-114", "33", "-111", "36"])
    (data,) = json.loads(capsys.readouterr().out)
    tile = sources.WorldCoverTile(**data)
    assert (tile.tile_id, tile.bounds, tile.size_bytes, tile.etag) == (
        "N33W114",
        (-114, 33, -111, 36),
        120157309,
        ETAG,
    )
    assert calls[0]["prefix"] == [PREFIX + "N33"]
    assert calls[1]["continuation-token"] == ["more+rows"]
    tiles = sources.search_worldcover((-112, 35, -110, 37))
    assert [t.tile_id for t in tiles] == ["N33W111", "N33W114", "N36W114"]
    assert calls[-1]["prefix"] == [PREFIX]
    assert not sources.search_worldcover((0, 0, 1, 1))


def test_catalog_repeated_continuation(catalog):
    """Fail explicitly when pagination cannot return a complete selection."""
    _, pages = catalog
    pages[1] = ([], "more+rows")
    with pytest.raises(sources.DownloadError, match="Incomplete"):
        sources.search_worldcover(BBOX)


@pytest.mark.parametrize(
    "year,version", [(2020, "v200"), (2021, "v100"), (2020, "v100")]
)
def test_edition_rejected_before_lookup(catalog, year, version):
    """A request or saved selection for another edition cannot fall back."""
    with pytest.raises(ValueError, match="2021 v200"):
        sources.search_worldcover(BBOX, year=year, version=version)
    with pytest.raises(ValueError, match="2021 v200"):
        sources.WorldCoverTile("N33W114", year, version, 10, ETAG)
    assert not catalog[0]


@pytest.mark.parametrize(
    "tile_id", ["../other", "N33W115", "S00E000", "N90W114", "N33E180"]
)
def test_invalid_saved_tile(tile_id):
    """Only canonical southwest corners on the three-degree grid are usable."""
    with pytest.raises(ValueError, match="WorldCover"):
        sources.WorldCoverTile(tile_id, 2021, "v200", 100, ETAG)


@pytest.fixture
def original(tmp_path):
    """Make a sparse native-grid GeoTIFF with known classes and a nodata pixel."""
    rio = pytest.importorskip("rasterio")
    path = tmp_path / "fixture.tif"
    with rio.open(
        path,
        "w",
        driver="GTiff",
        count=1,
        width=36000,
        height=36000,
        dtype="uint8",
        crs="EPSG:4326",
        nodata=0,
        transform=rio.transform.from_origin(-114, 36, 1 / 12000, 1 / 12000),
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        SPARSE_OK=True,
    ) as ds:
        ds.update_tags(
            product_type="LandCover Map",
            product_tile="N33W114",
            product_version="V2.0.0",
            algorithm_version="V2.0.0",
            time_start="2021-01-01T00:00:00Z",
            time_end="2021-12-31T23:59:59Z",
            legend=LEGEND,
        )
        ds.write(
            np.array([[60, 0], [95, 80]], dtype=np.uint8),
            1,
            window=rio.windows.Window(0, 0, 2, 2),
        )
    return path


@pytest.fixture
def transfer(monkeypatch, original):
    """Capture conditional transfer requests and serve the fixture bytes."""
    requests = []

    @contextmanager
    def response(url, *, headers):
        requests.append((url, headers))
        body = original.read_bytes()
        stream = io.BytesIO(body)
        stream.headers = Message()
        stream.headers["Content-Type"] = "image/tiff"
        stream.headers["Content-Length"] = str(len(body))
        yield stream

    monkeypatch.setattr(_http, "response", response)
    return requests


def test_download_and_pinned_replay(transfer, original, tmp_path, capsys):
    """Replay original bytes, native cell positions, numeric codes and masks."""
    import rasterio

    tile = sources.WorldCoverTile(
        "N33W114", 2021, "v200", original.stat().st_size, ETAG
    )
    selected = tmp_path / "selection.json"
    selected.write_text(json.dumps([asdict(tile)]))
    cache = tmp_path / "data"
    main(["worldcover-download", str(selected), str(cache)])
    path = cache / tile.filename
    assert capsys.readouterr().out.strip() == str(path)
    assert transfer == [(tile.url, {"If-Match": f'"{ETAG}"'})]
    receipt = sources.verify_download(path)
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    assert receipt["sha256"] == digest
    assert receipt["legend"]["95"] == "Mangroves" and receipt["nodata"] == 0
    assert (receipt["year"], receipt["version"], receipt["doi"]) == (
        2021,
        "v200",
        "https://doi.org/10.5281/zenodo.7254221",
    )
    assert receipt["bounds"] == [-114, 33, -111, 36]
    replay = sources.download_worldcover(
        tile, tmp_path / "replay", expected_sha256=digest
    )
    with rasterio.open(replay) as ds:
        data = ds.read(
            1, window=rasterio.windows.Window(0, 0, 2, 2), masked=True
        )
        assert ds.bounds == tuple(tile.bounds)
        assert data.dtype == np.uint8
        np.testing.assert_array_equal(data.data, [[60, 0], [95, 80]])
        np.testing.assert_array_equal(
            data.mask, [[False, True], [False, False]]
        )
    with pytest.raises(sources.DownloadError, match="SHA-256"):
        sources.download_worldcover(tile, cache, expected_sha256="0" * 64)
    with pytest.raises(sources.DownloadError, match="MD5"):
        sources.download_worldcover(replace(tile, etag="a" * 32), cache)
    assert sources.verify_download(path)["sha256"] == digest


def test_wrong_map_rejected_before_publication(transfer, original, tmp_path):
    """A different tile or edition cannot masquerade as the selected file."""
    import rasterio

    tile = sources.WorldCoverTile(
        "N33W111", 2021, "v200", original.stat().st_size, ETAG
    )
    cache = tmp_path / "data"
    with pytest.raises(ValueError, match="edition or tile"):
        sources.download_worldcover(tile, cache)
    with rasterio.open(original, "r+") as ds:
        ds.update_tags(product_version="V1.0.0")
    with pytest.raises(ValueError, match="edition or tile"):
        sources.download_worldcover(
            replace(
                tile, tile_id="N33W114", size_bytes=original.stat().st_size
            ),
            cache,
        )
    assert not list(cache.iterdir())


@pytest.mark.parametrize(
    "alteration,diagnostic", [("grid", "grid"), ("legend", "legend")]
)
def test_changed_classification_metadata(
    transfer, original, tmp_path, alteration, diagnostic
):
    """Reject aligned-looking pixels with the wrong grid or incomplete legend."""
    import rasterio

    with rasterio.open(original, "r+") as ds:
        if alteration == "grid":
            ds.transform = rasterio.transform.from_origin(
                -114, 36, 1 / 6000, 1 / 6000
            )
        else:
            ds.update_tags(legend="60 Bare/sparse vegetation")
    tile = sources.WorldCoverTile(
        "N33W114", 2021, "v200", original.stat().st_size, ETAG
    )
    cache = tmp_path / "data"
    with pytest.raises(ValueError, match=diagnostic):
        sources.download_worldcover(tile, cache)
    assert not list(cache.iterdir())
