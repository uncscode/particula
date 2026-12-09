"""Offline NEXRAD archive traversal, original-byte and header checks."""

import base64
import gzip
import hashlib
import io
import json
import struct
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from email.message import Message
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree as ET

import pytest
from particula.data import sources
from particula.data.sources import _http, nexrad
from particula.data.sources.__main__ import main

FIRST = "2021/07/10/KIWA/KIWA20210710_235800_V06"
SECOND = "2021/07/11/KIWA/KIWA20210711_000139_V06"
START = "2021-07-10T23:55:00Z"
END = "2021-07-11T00:05:00Z"
MULTIPART = "0123456789abcdef0123456789abcdef-2"


@pytest.fixture
def catalog(monkeypatch):
    """Serve a paged archive with midnight scans, metadata and outside times."""
    calls = []

    @contextmanager
    def response(url, **kwargs):
        query = parse_qs(urlsplit(url).query)
        calls.append(query)
        (prefix,) = query["prefix"]
        continuation = None
        if prefix == "2021/07/10/KIWA/":
            if "continuation-token" in query:
                names = [FIRST, FIRST + "_MDM"]
            else:
                names = [FIRST.replace("235800", "235458")]
                continuation = "next/+"
        else:
            names = [
                SECOND,
                SECOND.replace("000139", "000500"),
                SECOND + ".md5",
            ]
        root = ET.Element(
            "ListBucketResult", xmlns="http://s3.amazonaws.com/doc/2006-03-01/"
        )
        ET.SubElement(root, "Prefix").text = prefix
        ET.SubElement(root, "IsTruncated").text = str(
            bool(continuation)
        ).lower()
        if continuation:
            ET.SubElement(root, "NextContinuationToken").text = continuation
        for key in names:
            item = ET.SubElement(root, "Contents")
            for tag, value in [
                ("Key", key),
                ("Size", "2048"),
                ("ETag", f'"{MULTIPART}"'),
            ]:
                ET.SubElement(item, tag).text = value
        yield io.BytesIO(ET.tostring(root))

    monkeypatch.setattr(_http, "response", response)
    return calls


def test_discover_across_midnight(catalog, capsys):
    """Include the first second, exclude the end, and discard metadata records."""
    main(["nexrad-search", "kiwa", "2021-07-10T16:58:00-07:00", END])
    records = [
        sources.NexradVolume(**item)
        for item in json.loads(capsys.readouterr().out)
    ]
    assert [v.key for v in records] == [FIRST, SECOND]
    assert records[0].station == "KIWA" and records[1].size_bytes == 2048
    assert records[1].scan_time == datetime(2021, 7, 11, 0, 1, 39, tzinfo=UTC)
    assert catalog[1]["continuation-token"] == ["next/+"]
    assert catalog[-1]["prefix"] == ["2021/07/11/KIWA/"]


def test_empty_and_midnight_end(catalog, tmp_path, capsys):
    """An empty selection is explicit and midnight needs no next-day listing."""
    assert sources.search_nexrad("KIWA", START, "2021-07-10T23:56:00Z") == []
    volumes = sources.search_nexrad("KIWA", START, "2021-07-11T00:00:00Z")
    assert [v.key for v in volumes] == [FIRST]
    assert all(q["prefix"] == ["2021/07/10/KIWA/"] for q in catalog)
    saved = tmp_path / "empty.json"
    saved.write_text("[]")
    with pytest.raises(SystemExit):
        main(["nexrad-download", str(saved), str(tmp_path)])
    assert "No NEXRAD volumes" in capsys.readouterr().err


@pytest.mark.parametrize(
    "station,start,end",
    [
        ("KI/.", START, END),
        ("KIWA", END, START),
        ("KIWA", START, START),
        ("KIWA", "2021-07-10", END),
    ],
)
def test_invalid_interval_before_request(catalog, station, start, end):
    """Ambiguous or invalid searches never reach the archive."""
    with pytest.raises(ValueError):
        sources.search_nexrad(station, start, end)
    assert not catalog


@pytest.mark.parametrize(
    "key",
    [
        FIRST + "_MDM",
        FIRST.replace("/10/", "/11/"),
        FIRST + "?q",
        "../" + FIRST,
    ],
)
def test_invalid_original_key(key):
    """Validate IDs and directory/filename consistency in saved selections."""
    with pytest.raises(ValueError):
        sources.NexradVolume(key, 100, MULTIPART)


def raw_header(identity=b"AR2V0006.400", day=18819, ms=86280504, radar=b"KIWA"):
    """Encode the published Archive II tape header and stand-in message bytes."""
    return (
        struct.pack(">12sII4s", identity, day, ms, radar) + b"fixture-message"
    )


@pytest.fixture
def archive(monkeypatch):
    """Model immutable-object requests and optional archive checksum headers."""
    state = {"bytes": raw_header(), "headers": {}, "calls": []}

    @contextmanager
    def response(url, *, method=None, headers):
        state["calls"].append((method or "GET", url, headers))
        stream = io.BytesIO(b"" if method == "HEAD" else state["bytes"])
        stream.headers = Message()
        stream.headers["Content-Type"] = "application/octet-stream"
        for k, v in state["headers"].items():
            stream.headers[k] = v
        yield stream

    monkeypatch.setattr(_http, "response", response)
    return state


def test_archive_download_and_rejection(archive, tmp_path, capsys):
    """Check provider and replay hashes and retain the last accepted original."""
    data = archive["bytes"]
    etag = hashlib.md5(data, usedforsecurity=False).hexdigest()
    saved = tmp_path / "selection.json"
    saved.write_text(
        json.dumps([{"key": FIRST, "size_bytes": len(data), "etag": etag}])
    )
    main(["nexrad-download", str(saved), str(tmp_path)])
    path = tmp_path / FIRST.rsplit("/", 1)[1]
    assert capsys.readouterr().out.strip() == str(path)
    assert path.read_bytes() == data
    assert all(
        headers["If-Match"] == f'"{etag}"' for _, _, headers in archive["calls"]
    )
    receipt = sources.verify_download(path)
    assert receipt["station"] == receipt["header_station"] == "KIWA"
    assert receipt["scan_time"] == "2021-07-10T23:58:00+00:00"
    assert receipt["header_time"] == "2021-07-10T23:58:00.504000+00:00"
    assert receipt["key"] == FIRST and receipt["header_time_matches_key"]
    assert receipt["sha256"] == hashlib.sha256(data).hexdigest()
    volume = sources.NexradVolume(FIRST, len(data), etag)
    with pytest.raises(sources.DownloadError, match="SHA-256"):
        sources.download_nexrad(volume, tmp_path, expected_sha256="0" * 64)
    archive["headers"]["x-amz-checksum-crc64nvme"] = "incorrect"
    with pytest.raises(sources.DownloadError, match="CRC-64"):
        sources.download_nexrad(replace(volume, etag=MULTIPART), tmp_path)
    archive["bytes"] = data[:-1] + b"!"
    with pytest.raises(sources.DownloadError, match="MD5"):
        sources.download_nexrad(volume, tmp_path)
    assert path.read_bytes() == data


@pytest.mark.parametrize(
    "date,ms,radar,message",
    [
        (18819, 86281504, b"KIWA", "time"),
        (18819, 86280504, b"KTLX", "station"),
        (18819, 86_400_000, b"KIWA", "timestamp"),
        (0, 1234, b"KIWA", "timestamp"),
    ],
)
def test_mislabeled_header(archive, tmp_path, date, ms, radar, message):
    """Reject mismatched volume identity or impossible header date/time."""
    archive["bytes"] = raw_header(day=date, ms=ms, radar=radar)
    vol = sources.NexradVolume(FIRST, len(archive["bytes"]), MULTIPART)
    with pytest.raises(ValueError, match=message):
        sources.download_nexrad(vol, tmp_path)
    assert not list(tmp_path.iterdir())


def test_legacy_gzip(archive, tmp_path):
    """Keep compressed originals and distinguish absent legacy header evidence."""
    data = gzip.compress(
        raw_header(
            identity=b"ARCHIVE2.354", day=10958, ms=1029922, radar=b"    "
        )
    )
    archive["bytes"] = data
    vol = sources.NexradVolume(
        "2000/01/01/KTLX/KTLX20000101_001719.gz", len(data), MULTIPART
    )
    path = sources.download_nexrad(vol, tmp_path)
    receipt = sources.verify_download(path)
    assert path.read_bytes() == data and receipt["station"] == "KTLX"
    assert (
        receipt["header_station"] is None
        and not receipt["header_time_matches_key"]
    )
    assert receipt["header_time"] == "2000-01-01T00:17:09.922000+00:00"


def test_crc64nvme_reference(tmp_path):
    """Use the standard CRC-64/NVME check value for ASCII 123456789."""
    path = tmp_path / "check"
    path.write_bytes(b"123456789")
    assert base64.b64decode(nexrad._crc64nvme(path)).hex() == "ae8b14860a799888"
