"""Verify AERONET query, archive, replay and native-channel contracts."""

import gzip
import io
import json
import math
from contextlib import contextmanager
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from particula.data.sources import (
    AeronetQuery,
    DownloadError,
    _http,
    download_aeronet,
    read_aeronet,
    verify_download,
)
from particula.data.sources.__main__ import main

FIXTURES = Path(__file__).parent / "fixtures" / "aeronet"
SHA = "cc54d0954f3eed0955d5a25442812fd712f77a60b196f8ccf94ba85146e29d69"
DATES = {"start": "2000-06-01", "end": "2000-06-14"}


@pytest.fixture
def archive(monkeypatch):
    """Serve immutable response bytes through the normal transport path."""
    state = {
        "body": gzip.decompress((FIXTURES / "cart-aod.csv.gz").read_bytes()),
        "urls": [],
    }

    @contextmanager
    def response(url, **kwargs):
        state["urls"].append(url)
        stream = io.BytesIO(state["body"])
        stream.headers = Message()
        stream.headers["Content-Type"] = "text/plain"
        stream.headers["Content-Length"] = str(len(state["body"]))
        yield stream

    monkeypatch.setattr(_http, "response", response)
    return state


def test_official_site_example_and_replay(archive, tmp_path, capsys):
    """Reproduce the official response, native channel and missing sentinel."""
    args = [
        "--site",
        "Cart_Site",
        "--start",
        DATES["start"],
        "--end",
        DATES["end"],
    ]
    main(["aeronet-preview", *args])
    selection = json.loads(capsys.readouterr().out)
    assert not archive["urls"]
    assert parse_qs(urlsplit(selection["url"]).query) == {
        "site": ["Cart_Site"],
        "year": ["2000"],
        "month": ["6"],
        "day": ["1"],
        "year2": ["2000"],
        "month2": ["6"],
        "day2": ["14"],
        "AVG": ["10"],
        "AOD20": ["1"],
        "if_no_html": ["1"],
    }
    target = tmp_path / "data.csv"
    main(["aeronet-download", str(target), *args, "--sha256", SHA])
    record = verify_download(target)
    assert record["sha256"] == SHA and record["size_bytes"] == 206959
    assert record["sites"] == ["Cart_Site"] and record["row_count"] == 187
    assert "Rick_Wagener_and_Lynn_Ma" in record["preamble"][-1]
    assert record["url"] == selection.pop("url") == archive["urls"][0]
    assert record["selection"] == selection
    rows = list(read_aeronet(target))
    assert len(rows) == 187
    first = rows[0]
    assert first.timestamp_utc == datetime(2000, 6, 1, 13, 28, 29, tzinfo=UTC)
    assert first.numeric("AOD_500nm") == 0.160403
    assert first.numeric("Exact_Wavelengths_of_AOD(um)_500nm") == 0.500600
    assert math.isnan(first.numeric("AOD_1640nm"))
    with pytest.raises(ValueError, match="exactly one"):
        first.numeric("AOD_Empty")
    query = AeronetQuery(site="Cart_Site", **DATES)
    archive["body"] += b"\n"
    with pytest.raises(DownloadError, match="SHA-256 mismatch"):
        download_aeronet(query, target, expected_sha256=SHA)
    assert verify_download(target) == record


@pytest.mark.parametrize(
    ("filename", "options", "field", "value"),
    [
        (
            "cart-sda.csv",
            {"product": "SDA"},
            "Fine_Mode_AOD_500nm[tau_f]",
            0.083284,
        ),
        ("cart-daily.csv", {"averaging": "daily"}, "N[AOD_500nm]", 34),
        (
            "gsfc-lunar.csv",
            {"illumination": "lunar", "level": "1.5"},
            "AOD_500nm",
            0.037696,
        ),
    ],
)
def test_distinct_products(archive, tmp_path, filename, options, field, value):
    """Keep the provider's SDA, daily and provisional lunar fields distinct."""
    archive["body"] = (FIXTURES / filename).read_bytes()
    lunar = options.get("illumination") == "lunar"
    dates = {"start": "2023-01-01", "end": "2023-01-31"} if lunar else DATES
    query = AeronetQuery(
        site="GSFC" if lunar else "Cart_Site", **dates, **options
    )
    target = download_aeronet(query, tmp_path / filename)
    [row] = read_aeronet(target)
    assert row.numeric(field) == value
    assert (
        verify_download(target)["selection"]["illumination"]
        == query.illumination
    )
    params = parse_qs(urlsplit(query.url).query)
    if lunar:
        assert params["lunar_merge"] == ["1"] and "AOD15" in params
    elif options.get("averaging") == "daily":
        assert params["AVG"] == ["20"]
        assert row.timestamp_utc == datetime(2000, 5, 31, 12, tzinfo=UTC)
    else:
        assert "SDA20" in params


def test_region_request(archive, tmp_path):
    """Map lon/lat bounds to NASA parameters and check returned coordinates."""
    query = AeronetQuery(bbox=(-97.6, 36.5, -97.4, 36.7), **DATES)
    params = parse_qs(urlsplit(query.url).query)
    assert [params[k][0] for k in ("lon1", "lat1", "lon2", "lat2")] == [
        "-97.6",
        "36.5",
        "-97.4",
        "36.7",
    ]
    target = download_aeronet(query, tmp_path / "region.csv")
    assert verify_download(target)["sites"] == ["Cart_Site"]
    with pytest.raises(ValueError, match="outside"):
        download_aeronet(AeronetQuery(bbox=(10, 10, 11, 11), **DATES), target)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"site": " "},
        {"site": "x", "bbox": (0, 0, 1, 1)},
        {"bbox": (0, 91, 2, 94)},
        {"site": "x", "product": "SDA", "illumination": "lunar"},
        {"site": "x", "level": "1.0"},
        {"site": "x", "averaging": "hourly"},
        {"site": "x", "illumination": "mixed"},
        {"site": "x", "end": "1999-06-01"},
    ],
)
def test_bad_selection(options):
    """Reject ambiguous or unsupported requests before network access."""
    with pytest.raises(ValueError):
        AeronetQuery(**(DATES | options))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"site": "GSFC"}, "different site"),
        ({"averaging": "daily"}, "averaging mode"),
        ({"product": "SDA"}, "product or quality"),
        ({"illumination": "lunar"}, "product or quality"),
    ],
)
def test_inconsistent_response(archive, tmp_path, options, message):
    """A mismatched response cannot produce a verified acquisition."""
    query = AeronetQuery(**(DATES | {"site": "Cart_Site"} | options))
    with pytest.raises(ValueError, match=message):
        download_aeronet(query, tmp_path / "out.csv")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "tail", [b"", b"AERONET_Site,Date(dd:mm:yyyy),Time(hh:mm:ss)\n"]
)
def test_no_data(archive, tmp_path, tail):
    """NASA can return only its banner when the query has no observations."""
    archive["body"] = b"AERONET Data Download (Version 3 Direct Sun)\n" + tail
    with pytest.raises(ValueError):
        download_aeronet(
            AeronetQuery(site="Cart_Site", **DATES), tmp_path / "out.csv"
        )
    assert not list(tmp_path.iterdir())


def test_sda_daily_trailing_header_delimiter(archive, tmp_path):
    """NASA appends a delimiter to the header of this daily SDA response."""
    archive["body"] = (FIXTURES / "cart-sda-daily.csv").read_bytes()
    query = AeronetQuery(
        site="Cart_Site", product="SDA", averaging="daily", **DATES
    )
    [row] = read_aeronet(download_aeronet(query, tmp_path / "sda.csv"))
    assert row.numeric("N[Total_AOD_500nm[tau_a]]") == 32
    assert row.numeric("Site_Elevation(m)") == 318.0


@pytest.mark.parametrize(
    ("original", "changed", "message"),
    [
        (b"Time(hh:mm:ss)", b"wrong", "date/time"),
        (b",lev20,", b",lev15,", "row quality"),
        (b",solar,", b",lunar,", "row illumination"),
        (b"Total_AOD_500nm[tau_a]", b"other", "optical-depth columns"),
    ],
)
def test_invalid_header_or_row(archive, tmp_path, original, changed, message):
    """Conflicting metadata must never be recorded as verified observations."""
    body = (FIXTURES / "cart-sda.csv").read_bytes()
    if original == b"Time(hh:mm:ss)":
        original = b"Time_(hh:mm:ss)"
    assert original in body
    archive["body"] = body.replace(original, changed)
    with pytest.raises(ValueError, match=message):
        download_aeronet(
            AeronetQuery(site="Cart_Site", product="SDA", **DATES),
            tmp_path / "bad.csv",
        )


@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        (b"", "No AERONET observations"),
        (b"Cart_Site,broken\n", "Incomplete"),
        (b'"unterminated\n', "Malformed"),
    ],
)
def test_empty_or_truncated_rows(archive, tmp_path, suffix, message):
    """No-data and partial responses preserve the prior destination."""
    header = b"".join(archive["body"].splitlines(keepends=True)[:6])
    archive["body"] = header + b"\n" + suffix
    target = tmp_path / "prior.csv"
    target.write_bytes(b"prior original")
    with pytest.raises(ValueError, match=message):
        download_aeronet(AeronetQuery(site="Cart_Site", **DATES), target)
    assert target.read_bytes() == b"prior original"
    assert not (tmp_path / ".particula-provenance").exists()


def test_bad_replay_digest(archive, tmp_path):
    """Reject an invalid digest before downloading."""
    with pytest.raises(ValueError, match="64-digit"):
        download_aeronet(
            AeronetQuery(site="Cart_Site", **DATES),
            tmp_path / "a.csv",
            expected_sha256="wrong",
        )
    assert not archive["urls"]
