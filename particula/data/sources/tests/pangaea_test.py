"""Offline PANGAEA DOI, original-file selection and flight-replay checks."""

import base64
import hashlib
import io
import json
from contextlib import contextmanager
from email.message import Message
from importlib.resources import files

import pytest
from particula.data import sources
from particula.data.sources import _http
from particula.data.sources.__main__ import main

DOI = "10.1594/PANGAEA."
HOST = "https://doi.pangaea.de/"
BINARY = "https://download.pangaea.de/dataset/965027/files/RF05.nc"
FILE = b"original bytes\x00\xff"
TABLE = b"Date/Time\tCTH [m]\n2017-05-25T08:45:00\t\n"


def metadata(number, *, role="table", access="unrestricted"):
    """Build a reduced PAN-MD record with the archive's field names."""
    fields = {
        "loginOption": access,
        "mimeType": "text/tab-separated-values",
        "filename": "cloud-tops",
    }
    if role == "series":
        fields.update(
            hierarchyLevel="parent", collectionChilds="D899939,D899940"
        )
    parent = (
        f"<parentURI>https://doi.org/{DOI}899962</parentURI>"
        if role == "child"
        else ""
    )
    matrix = {
        "binary": '<matrixColumn type="filename"/>',
        "url": '<matrixColumn type="uri"><parameter><shortName>URL file</shortName></parameter></matrixColumn>',
    }.get(role, "")
    entries = "".join(
        f'<entry key="{k}" value="{v}"/>' for k, v in fields.items()
    )
    return f"""<MetaData xmlns="http://www.pangaea.de/MetaData"><citation>
        <author><lastName>Hartmann</lastName><firstName>Jörg</firstName></author>
        <year>2019</year><title>Flight data</title>
        <URI>https://doi.org/{DOI}{number}</URI>{parent}</citation>
        <license><URI>https://creativecommons.org/licenses/by/4.0/</URI></license>
        {matrix}<technicalInfo>{entries}</technicalInfo></MetaData>""".encode()


@pytest.fixture
def archive(monkeypatch):
    """Serve metadata and originals independently and track every request."""
    endpoints = {}
    for number, role in [
        ("899939", "child"),
        ("965027", "binary"),
        ("899962", "series"),
        ("902849", "url"),
    ]:
        url = HOST + DOI + number
        endpoints[url + "?format=metadata_panmd"] = metadata(number, role=role)
        endpoints[url + "?format=textfile"] = TABLE
        endpoints[url + "?format=html"] = (
            f'<a class="dl-link" href="https://hs.pangaea.de/wrong"></a>'
            f'<table class="dditable"><tr><td><a class="dl-link" href="{BINARY}">RF05.nc</a></td></tr></table>'
        ).encode()
    endpoints[BINARY] = FILE
    state = {"bodies": endpoints, "headers": {}, "calls": []}

    @contextmanager
    def response(url, *, method=None, headers=None):
        state["calls"].append((method or "GET", url))
        body = endpoints[url]
        stream = io.BytesIO(b"" if method == "HEAD" else body)
        stream.headers = Message()
        stream.headers["Content-Type"] = "application/octet-stream"
        for key, value in state["headers"].items():
            stream.headers[key] = value
        yield stream

    monkeypatch.setattr(_http, "response", response)
    return state


def test_series_and_child_receipt(archive, tmp_path):
    """Resolve the child separately and preserve even an empty retrieval cell."""
    series = sources.preview_pangaea("doi:" + DOI.lower() + "899962")
    assert series.kind == "series"
    assert series.children == (DOI + "899939", DOI + "899940")
    assert not series.assets
    with pytest.raises(ValueError, match="child DOI"):
        sources.download_pangaea(series.doi, tmp_path)
    child = sources.preview_pangaea(series.children[0])
    assert child.kind == "table" and child.parent_doi == series.doi
    path = sources.download_pangaea(child.doi, tmp_path)
    assert path == tmp_path / "899939" / "cloud-tops.tab"
    assert path.read_bytes() == TABLE
    receipt = sources.verify_download(path)
    assert receipt["doi"] == child.doi and receipt["parent_doi"] == series.doi
    assert receipt["license"] == "https://creativecommons.org/licenses/by/4.0/"
    assert "Hartmann, Jörg (2019): Flight data" in receipt["citation"]
    assert receipt["access"] == "unrestricted"
    assert receipt["sha256"] == hashlib.sha256(TABLE).hexdigest()


@pytest.mark.parametrize("number", ["965027", "902849"])
def test_inventory_and_named_preview(archive, number, capsys):
    """Preview both link layouts, issuing HEAD only for a selected file."""
    record = sources.preview_pangaea("https://doi.org/" + DOI + number)
    assert record.kind == "file-inventory"
    assert [a.filename for a in record.assets] == ["cloud-tops.tab", "RF05.nc"]
    assert all(a.size_bytes is None for a in record.assets)
    archive["headers"]["Content-Length"] = str(len(FILE))
    main(["pangaea-preview", record.doi, "--filename", "RF05.nc"])
    (asset,) = json.loads(capsys.readouterr().out)["assets"]
    assert (asset["size_bytes"], asset["url"]) == (len(FILE), BINARY)
    assert ("HEAD", BINARY) in archive["calls"]
    assert ("GET", BINARY) not in archive["calls"]


def test_cli_replay_and_checksum_failure(archive, tmp_path, capsys):
    """Reject changed bytes or mismatched sizes before replacing a good file."""
    digest = hashlib.sha256(FILE).hexdigest()
    md5 = hashlib.md5(FILE, usedforsecurity=False).digest()
    archive["headers"]["Content-MD5"] = base64.b64encode(md5).decode()
    main(
        [
            "pangaea-download",
            DOI + "965027",
            str(tmp_path),
            "--filename",
            "RF05.nc",
            "--sha256",
            digest,
        ]
    )
    path = tmp_path / "965027" / "RF05.nc"
    assert capsys.readouterr().out.strip() == str(path)
    assert sources.verify_download(path)["provider_md5"] == md5.hex()
    for header, value, error in [
        ("Content-MD5", base64.b64encode(bytes(16)).decode(), "MD5"),
        ("Content-Length", "1000", "Incomplete download"),
    ]:
        archive["headers"] = {header: value}
        with pytest.raises(sources.DownloadError, match=error):
            sources.download_pangaea(
                DOI + "965027", tmp_path, filename="RF05.nc"
            )
        assert path.read_bytes() == FILE
    archive["headers"] = {}
    with pytest.raises(sources.DownloadError, match="SHA-256 mismatch"):
        sources.download_pangaea(
            DOI + "965027",
            tmp_path,
            filename="RF05.nc",
            expected_sha256="a" * 64,
        )
    assert sources.verify_download(path)["sha256"] == digest


def test_restricted_record_retains_terms(archive, tmp_path):
    """A restricted record remains citable without exposing a download."""
    doi = DOI + "899939"
    archive["bodies"][HOST + doi + "?format=metadata_panmd"] = metadata(
        "899939", access="restricted"
    )
    record = sources.preview_pangaea(doi)
    assert record.access == "restricted" and not record.assets
    with pytest.raises(sources.DownloadError, match="restricted"):
        sources.download_pangaea(doi, tmp_path)
    assert all(url.endswith("metadata_panmd") for _, url in archive["calls"])


@pytest.mark.parametrize("name", [None, "wrong.nc", "../RF05.nc"])
def test_invalid_inventory_selection(archive, tmp_path, name):
    """An inventory requires an explicit unambiguous asset from its matrix."""
    with pytest.raises(ValueError, match="exact"):
        sources.download_pangaea(DOI + "965027", tmp_path, filename=name)
    assert ("GET", BINARY) not in archive["calls"]


def test_doi_and_metadata_must_match(archive, tmp_path):
    """Fail before any original transfer for invalid or inconsistent DOIs."""
    with pytest.raises(ValueError, match="explicit"):
        sources.preview_pangaea("899962")
    with pytest.raises(ValueError, match="digest"):
        sources.download_pangaea(
            DOI + "899939", tmp_path, expected_sha256="short"
        )
    assert not archive["calls"]
    archive["bodies"][HOST + DOI + "899939?format=metadata_panmd"] = metadata(
        "899940"
    )
    with pytest.raises(ValueError, match="different DOI"):
        sources.preview_pangaea(DOI + "899939")


def test_packaged_flight_selection():
    """Keep the curated selection pinned to three independently citable records."""
    manifest = json.loads(
        files(sources).joinpath("acloud-polar5-20170525.json").read_text()
    )
    assert manifest["event"] == "P5_206_ACLOUD_2017_1705250701"
    selections = manifest["instruments"]
    assert [
        selections[k]["doi"] for k in ("meteorology", "radar", "lidar")
    ] == [DOI + "902849", DOI + "965027", DOI + "899939"]
    assert selections["lidar"]["parent_doi"] == DOI + "899962"
    assert all(
        len(bytes.fromhex(item["sha256"])) == 32 for item in selections.values()
    )


@pytest.mark.parametrize(
    "header,value",
    [
        ("Content-Length", "-1"),
        ("Content-MD5", "invalid"),
        ("Content-MD5", "eA=="),
    ],
)
def test_invalid_provider_integrity_headers(archive, header, value):
    """A named preview must not publish an invalid size or checksum."""
    archive["headers"][header] = value
    with pytest.raises(ValueError, match=header):
        sources.preview_pangaea(DOI + "965027", filename="RF05.nc")


def test_ambiguous_file_identity(archive, tmp_path):
    """The same name at two different archive URLs cannot select an original."""
    doi = DOI + "965027"
    url = HOST + doi + "?format=html"
    second = b'<a class="dl-link" href="https://hs.pangaea.de/other/RF05.nc">RF05.nc</a>'
    archive["bodies"][url] = archive["bodies"][url].replace(
        b"</td>", second + b"</td>"
    )
    with pytest.raises(ValueError, match="unambiguous"):
        sources.download_pangaea(doi, tmp_path, filename="RF05.nc")
    assert ("GET", BINARY) not in archive["calls"]


def test_invalid_provider_name(archive, tmp_path):
    """Reject a provider link that decodes to a nested destination."""
    doi = DOI + "965027"
    url = HOST + doi + "?format=html"
    archive["bodies"][url] = archive["bodies"][url].replace(
        b"RF05.nc", b"..%2Fother.nc"
    )
    with pytest.raises(ValueError, match="Invalid PANGAEA filename"):
        sources.download_pangaea(doi, tmp_path, filename="other.nc")
    assert not list(tmp_path.iterdir())
