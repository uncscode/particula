"""Offline HRRR inventory, range transfer and decoded science contracts."""

import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import replace
from email.message import Message

import pytest
from particula.data import sources
from particula.data.sources import _http
from particula.data.sources.__main__ import main

CYCLE = "2021-07-11T00:00:00Z"
LEVEL = "10 m above ground"
TAG = '"' + "a" * 32 + '"'
INDEX = (
    b"1:0:d=2021071100:TMP:2 m above ground:1 hour fcst:\n"
    b"2:80:d=2021071100:UGRD:10 m above ground:1 hour fcst:\n"
    b"3:280:d=2021071100:VGRD:10 m above ground:1 hour fcst:\n"
)


@pytest.fixture
def archive(monkeypatch):
    """Serve a mutable index and parent, recording every conditional range."""
    state = {
        "index": INDEX,
        "size": 480,
        "etag": TAG,
        "payload": b"x" * 200,
        "status": 206,
        "range": "bytes 80-279/480",
        "requests": [],
    }

    @contextmanager
    def response(url, method="GET", headers=None):
        state["requests"].append((url, method, headers))
        data = b""
        metadata = Message()
        status = 200
        if url.endswith(".idx"):
            data = state["index"]
            metadata["ETag"] = state.get(
                "index_etag",
                hashlib.md5(data, usedforsecurity=False).hexdigest(),
            )
        elif method == "HEAD":
            metadata["ETag"] = state["etag"]
            metadata["Content-Length"] = str(state["size"])
        else:
            data = state["payload"]
            status = state["status"]
            metadata["Content-Range"] = state["range"]
            metadata["Content-Length"] = str(len(data))
        stream = io.BytesIO(data)
        stream.status = status
        stream.headers = metadata
        yield stream

    monkeypatch.setattr(_http, "response", response)
    return state


def preview():
    """Select the middle message of the mock operational surface product."""
    return sources.preview_hrrr(CYCLE, 1, "UGRD", LEVEL)


def test_two_cycles_same_valid_time(archive, capsys):
    """The two initializations retain distinct keys and ranges on replay."""
    main(["hrrr-preview", "2021-07-10T17:00:00-07:00", "1", "UGRD", LEVEL])
    fcst = sources.HrrrMessage(**json.loads(capsys.readouterr().out))
    assert fcst.size_bytes == 200 and (fcst.start, fcst.stop) == (80, 280)
    assert fcst.index_sha256 == hashlib.sha256(INDEX).hexdigest()
    assert fcst.key == "hrrr.20210711/conus/hrrr.t00z.wrfsfcf01.grib2"
    archive["index"] = INDEX.replace(b"071100", b"071101").replace(
        b"1 hour fcst", b"anl"
    )
    analysis = sources.preview_hrrr("2021-07-11T01:00Z", 0, "VGRD", LEVEL)
    assert analysis.valid_time == fcst.valid_time == "2021-07-11T01:00:00+00:00"
    assert (analysis.start, analysis.stop) == (280, 480)
    assert analysis.key == "hrrr.20210711/conus/hrrr.t01z.wrfsfcf00.grib2"


def test_alaska_pressure_key(archive):
    """The Alaska pressure product carries its domain-specific suffix."""
    archive["index"] = INDEX.replace(b"10 m above ground", b"850 mb")
    field = sources.preview_hrrr(
        CYCLE, 1, "UGRD", "850 mb", domain="alaska", product="wrfprs"
    )
    assert field.key.endswith("/alaska/hrrr.t00z.wrfprsf01.ak.grib2")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cycle": "2021-07-11T00:00"},
        {"cycle": "2021-07-11T00:01Z"},
        {"lead": -1},
        {"lead": True},
        {"domain": "bad"},
        {"product": "wrfsubh"},
        {"variable": "bogus"},
        {"level": "top"},
    ],
)
def test_invalid_selection_before_network(archive, kwargs):
    """Reject ambiguous times and unsupported selectors before network access."""
    opts = {
        "cycle": CYCLE,
        "lead": 1,
        "variable": "UGRD",
        "level": LEVEL,
        **kwargs,
    }
    with pytest.raises(ValueError):
        sources.preview_hrrr(**opts)
    assert not archive["requests"]


@pytest.mark.parametrize(
    "old,new",
    [
        (b"2:80:", b"3:80:"),
        (b"2:80:", b"2:0:"),
        (b"3:280:", b"3:500:"),
        (b"1:0:", b"1:1:"),
        (b"071100", b"071101"),
        (b"2:80:", b"2:x:"),
    ],
)
def test_reject_invalid_inventory(archive, old, new):
    """Reject gaps in message numbering, dates and impossible byte offsets."""
    archive["index"] = INDEX.replace(old, new)
    with pytest.raises(sources.DownloadError):
        preview()


@pytest.mark.parametrize("variable", [b"TMP", b"UGRD"])
def test_absent_or_duplicate_field(archive, variable):
    """Require exactly one instantaneous occurrence of a requested field."""
    if variable == b"TMP":
        archive["index"] = INDEX.replace(b"UGRD", b"TMP")
    else:
        archive["index"] = INDEX.replace(b"VGRD", b"UGRD")
    with pytest.raises(ValueError, match="exactly one"):
        preview()


@pytest.mark.parametrize("change", ["index", "etag", "size", "range"])
def test_replay_checks_both_sources_before_transfer(archive, tmp_path, change):
    """Detect a changed index, parent or saved selection before range access."""
    message = preview()
    if change == "index":
        archive["index"] = INDEX.replace(b"2 m above ground", b"surface")
    elif change == "etag":
        archive["etag"] = '"' + "b" * 32 + '"'
    elif change == "size":
        archive["size"] += 1
    else:
        message = replace(message, stop=200)
    with pytest.raises(sources.DownloadError, match="changed"):
        sources.download_hrrr(message, tmp_path)
    assert not list(tmp_path.iterdir())


def test_bad_index_checksum(archive):
    """Reject damaged inventories when a provider digest is available."""
    archive["index_etag"] = '"' + "0" * 32 + '"'
    with pytest.raises(sources.DownloadError, match="checksum"):
        preview()


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("status", 200, "byte range"),
        ("range", "bytes 81-280/480", "byte range"),
        ("payload", b"x" * 199, "Incomplete download"),
    ],
)
def test_reject_misdelivered_range(archive, tmp_path, key, value, error):
    """Verify HTTP range semantics and byte count before publishing."""
    archive[key] = value
    with pytest.raises(sources.DownloadError, match=error):
        sources.download_hrrr(preview(), tmp_path)
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def wind_bytes(*, category=2, number=2, level=10, lead=1, cycle=0, flags=8):
    """Encode a complete 2 by 2 Lambert grid independently using ecCodes."""
    ec = pytest.importorskip("eccodes")
    handle = ec.codes_grib_new_from_samples("GRIB2")
    try:
        for k, v in (
            ("gridType", "lambert"),
            ("Nx", 2),
            ("Ny", 2),
            ("dataDate", 20210711),
            ("dataTime", cycle),
            ("forecastTime", lead),
            ("typeOfLevel", "heightAboveGround"),
            ("level", level),
            ("parameterCategory", category),
            ("parameterNumber", number),
            ("resolutionAndComponentFlags", flags),
        ):
            ec.codes_set(handle, k, v)
        ec.codes_set_values(handle, [1.0, 2.0, 3.0, 4.0])
        return ec.codes_get_message(handle)
    finally:
        ec.codes_release(handle)


@pytest.mark.parametrize(
    "flags,orientation", [(8, "grid-relative"), (0, "earth-relative")]
)
def test_decode_and_replay(archive, tmp_path, flags, orientation, capsys):
    """Verify exact slice, units, grid, wind frame and unchanged local replay."""
    data = wind_bytes(flags=flags)
    archive["payload"] = data
    assert len(data) == 200
    main(["hrrr-preview", CYCLE, "1", "UGRD", LEVEL])
    saved = tmp_path / "saved.json"
    saved.write_text(capsys.readouterr().out)
    digest = hashlib.sha256(data).hexdigest()
    main(["hrrr-download", str(saved), str(tmp_path), "--sha256", digest])
    path = next(tmp_path.rglob("*.grib2"))
    assert capsys.readouterr().out.strip() == str(path)
    assert archive["requests"][-1][2] == {
        "Range": "bytes=80-279",
        "If-Match": TAG,
    }
    receipt = sources.verify_download(path)
    assert path.read_bytes() == data and receipt["sha256"] == digest
    assert receipt["grid"]["Nx"] == receipt["grid"]["Ny"] == 2
    assert receipt["grid"]["gridType"] == "lambert"
    assert receipt["wind_orientation"] == orientation
    assert receipt["units"] == "m s**-1"
    assert (receipt["start"], receipt["stop"], receipt["parent_size"]) == (
        80,
        280,
        480,
    )
    assert receipt["cycle"] != receipt["valid_time"] and receipt["lead"] == 1
    with pytest.raises(sources.DownloadError, match="SHA-256"):
        sources.download_hrrr(preview(), tmp_path, expected_sha256="0" * 64)
    assert sources.verify_download(path) == receipt


@pytest.mark.parametrize(
    "override",
    [
        {"number": 3},
        {"level": 2},
        {"lead": 0},
        {"cycle": 100, "lead": 0},
    ],
)
def test_mislabeled_grib(archive, tmp_path, override):
    """A plausible byte range can contain a different field or initialization."""
    archive["payload"] = wind_bytes(**override)
    with pytest.raises(sources.DownloadError, match="differs"):
        sources.download_hrrr(preview(), tmp_path)
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def test_truncated_index_does_not_publish_multiple_messages(archive, tmp_path):
    """Reject a range spanning two messages when the inventory ends early."""
    data = wind_bytes()
    archive.update(
        index=INDEX.rsplit(b"3:280", 1)[0],
        payload=data * 2,
        range="bytes 80-479/480",
    )
    with pytest.raises(sources.DownloadError, match="complete GRIB2"):
        sources.download_hrrr(preview(), tmp_path)
    assert archive["requests"][-1][2] == {
        "Range": "bytes=80-479",
        "If-Match": TAG,
    }
    assert not any(p.is_file() for p in tmp_path.rglob("*"))
