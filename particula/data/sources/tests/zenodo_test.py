"""Offline fixtures for version resolution, named transfers and receipts."""

import hashlib
import io
import json
import unicodedata
from contextlib import contextmanager
from email.message import Message
from pathlib import Path
from urllib.parse import unquote

import pytest
from particula.data import sources
from particula.data.sources import _http
from particula.data.sources.__main__ import main


@pytest.fixture
def archive(monkeypatch):
    """Two versions of one concept with a changing JSON file and empty CSV."""
    versions = {"101": b'{"value":1}', "102": b'{"value":2}'}
    state = {"latest": "101", "corrupt": False, "requests": []}

    def contents(identifier):
        return {
            "data 1.json": versions[identifier],
            "empty.csv": b"",
            **state.get("extras", {}),
        }

    def metadata(url):
        identifier = url.rsplit("/", 1)[1]
        if identifier == "100":
            identifier = state["latest"]
        return {
            "id": int(identifier),
            "conceptrecid": "100",
            "doi": f"10.5281/zenodo.{identifier}",
            "conceptdoi": "10.5281/zenodo.100",
            "metadata": {
                "title": "Particle observations",
                "creators": [{"name": "A. Researcher"}],
                "license": {"id": "cc-by-4.0"},
            },
            "files": [
                {
                    "key": name,
                    "size": len(body),
                    "checksum": "md5:"
                    + hashlib.md5(body, usedforsecurity=False).hexdigest(),
                }
                for name, body in contents(identifier).items()
            ],
        }

    @contextmanager
    def transfer(url, **kwargs):
        state["requests"].append(url)
        _, identifier, _, name, _ = url.rsplit("/", 4)
        name = unquote(name)
        body = contents(identifier)[name]
        if state["corrupt"]:
            body = b"x" * len(body)
        stream = io.BytesIO(body)
        stream.headers = Message()
        stream.headers["Content-Type"] = "application/json"
        yield stream

    monkeypatch.setattr(_http, "json_response", metadata)
    monkeypatch.setattr(_http, "response", transfer)
    return state


def test_concept_advances_and_version_replays(archive, tmp_path, capsys):
    """A new version changes the concept preview while the old replay matches."""
    main(["zenodo-preview", "https://doi.org/10.5281/zenodo.100"])
    preview = json.loads(capsys.readouterr().out)
    assert preview["record_id"] == "101"
    names = [entry["filename"] for entry in preview["files"]]
    assert names == ["data 1.json", "empty.csv"]
    assert not archive["requests"]
    main(["zenodo-download", preview["doi"], str(tmp_path / "one"), *names])
    archive["latest"] = "102"
    assert sources.preview_zenodo(100).record_id == "102"
    with pytest.raises(ValueError, match="Pin the version"):
        sources.download_zenodo_files("10.5281/zenodo.100", names, tmp_path)
    replay = sources.download_zenodo_files(101, names, tmp_path / "two")
    for name, path in zip(names, replay, strict=True):
        original = tmp_path / "one" / "101" / name
        receipt = sources.verify_download(path)
        assert receipt["sha256"] == sources.verify_download(original)["sha256"]
        assert receipt["provider_checksum"] == next(
            file["checksum"]
            for file in preview["files"]
            if file["filename"] == name
        )
        assert receipt["doi"] == "10.5281/zenodo.101"
        assert receipt["concept_doi"] == "10.5281/zenodo.100"
        assert receipt["creators"] == ["A. Researcher"]
        assert receipt["license"] == "cc-by-4.0"
    assert replay[0].read_bytes() == b'{"value":1}'
    assert replay[1].read_bytes() == b""
    assert len(archive["requests"]) == 4


def test_missing_name_preflight_and_failed_replacement(archive, tmp_path):
    """Unavailable names fail before transfer and corrupt bytes stay private."""
    with pytest.raises(ValueError, match="unavailable"):
        sources.download_zenodo_files(101, ["empty.csv", "lost"], tmp_path)
    assert not archive["requests"]
    names = ["data 1.json"]
    (path,) = sources.download_zenodo_files(101, names, tmp_path)
    receipt = sources.verify_download(path)
    archive["corrupt"] = True
    with pytest.raises(sources.DownloadError, match="MD5"):
        sources.download_zenodo_files(101, names, tmp_path)
    assert sources.verify_download(path) == receipt
    assert path.read_bytes() == b'{"value":1}'


@pytest.mark.parametrize(
    "bad_name", ["../data", "D:other", ".particula-provenance"]
)
def test_bad_provider_filename(monkeypatch, archive, bad_name):
    """Invalid file names cannot escape or overlap the receipt directory."""
    metadata = _http.json_response("https://zenodo.org/api/records/101")
    metadata["files"][0]["key"] = bad_name
    monkeypatch.setattr(_http, "json_response", lambda url: metadata)
    with pytest.raises(ValueError, match="filename"):
        sources.preview_zenodo(101)


@pytest.mark.parametrize(
    "identifier", [0, "10.1234/example", "10.5281/zenodo."]
)
def test_invalid_identifier_before_lookup(monkeypatch, identifier):
    """Reject unsupported identifiers before contacting the provider."""
    monkeypatch.setattr(_http, "json_response", lambda url: pytest.fail(url))
    with pytest.raises(ValueError, match="record ID"):
        sources.preview_zenodo(identifier)


@pytest.mark.parametrize(
    ("names", "message"),
    [
        ([], "one or more"),
        ("empty.csv", "sequence"),
        (["empty.csv"] * 2, "once"),
    ],
)
def test_invalid_selection_writes_nothing(archive, tmp_path, names, message):
    """Validate the complete selection before opening a destination."""
    with pytest.raises(ValueError, match=message):
        sources.download_zenodo_files(101, names, tmp_path)
    assert not archive["requests"]
    assert not list(tmp_path.iterdir())


@pytest.fixture
def record_payload(archive, monkeypatch):
    """Expose the response for testing incomplete or inconsistent previews."""
    payload = _http.json_response("https://zenodo.org/api/records/101")
    monkeypatch.setattr(_http, "json_response", lambda url: payload)
    return payload


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("size", -1, "size"),
        ("size", True, "size"),
        ("checksum", "md5:ff", "MD5"),
    ],
)
def test_invalid_file_metadata(record_payload, key, value, message):
    """Listed sizes and checksums must support byte-for-byte verification."""
    record_payload["files"][0][key] = value
    with pytest.raises(ValueError, match=message):
        sources.preview_zenodo(101)


def test_unrelated_version(record_payload):
    """A pinned request must resolve to the requested record."""
    record_payload["id"] = 102
    with pytest.raises(ValueError, match="unrelated"):
        sources.preview_zenodo(101)


def test_duplicate_archive_names(record_payload):
    """A published name must identify a single file in the version."""
    record_payload["files"].append(record_payload["files"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        sources.preview_zenodo(101)


def test_required_attribution(record_payload):
    """A malformed creator entry cannot produce a citable receipt."""
    del record_payload["metadata"]["creators"][0]["name"]
    with pytest.raises(ValueError, match="Incomplete"):
        sources.preview_zenodo(101)


def test_record_without_listed_files_or_license(record_payload):
    """Expose absent optional metadata on a valid public record."""
    del record_payload["metadata"]["license"]
    del record_payload["conceptdoi"]
    del record_payload["files"]
    record = sources.preview_zenodo("doi:10.5281/zenodo.101")
    assert record.files == ()
    assert record.license is None
    assert record.concept_doi == "10.5281/zenodo.100"


def test_partial_collection_retry(archive, tmp_path):
    """An earlier verified file survives a later failure and a pinned retry."""
    names = ["empty.csv", "data 1.json"]
    archive["corrupt"] = True
    with pytest.raises(sources.DownloadError, match="checksum"):
        sources.download_zenodo_files(101, names, tmp_path)
    directory = tmp_path / "101"
    assert sources.verify_download(directory / "empty.csv")["size_bytes"] == 0
    assert not (directory / "data 1.json").exists()
    assert not (directory / ".particula-provenance" / "data 1.json").exists()
    archive["corrupt"] = False
    assert sources.download_zenodo_files(101, names, tmp_path) == [
        directory / name for name in names
    ]
    assert (directory / names[1]).read_bytes() == b'{"value":1}'


def test_destination_name_collision_before_transfer(
    record_payload, archive, tmp_path, monkeypatch
):
    """A case-folding volume must reject aliased names before either transfer."""
    names = ["A.csv", "a.csv"]
    for entry, name in zip(record_payload["files"], names, strict=True):
        entry["key"] = name

    # Model exclusive creation on a case-insensitive volume on Linux CI.
    touch = Path.touch

    def casefold_touch(path, **kwargs):
        return touch(path.with_name(path.name.casefold()), **kwargs)

    monkeypatch.setattr(Path, "touch", casefold_touch)
    with pytest.raises(ValueError, match="collision"):
        sources.download_zenodo_files(101, names, tmp_path)
    assert not archive["requests"]
    assert not list((tmp_path / "101").iterdir())


def test_existing_filename_alias(
    record_payload, archive, tmp_path, monkeypatch
):
    """A separate retrieval preserves an existing differently spelled file."""
    destination = tmp_path / "101"
    destination.mkdir()
    original = destination / "A.csv"
    original.write_bytes(b"previous original")
    record_payload["files"][0]["key"] = "a.csv"
    exists = Path.exists

    def casefold_exists(path):
        if path == destination / "a.csv":
            return exists(original)
        return exists(path)

    monkeypatch.setattr(Path, "exists", casefold_exists)
    with pytest.raises(ValueError, match="aliases"):
        sources.download_zenodo_files(101, ["a.csv"], tmp_path)
    assert not archive["requests"]
    assert original.read_bytes() == b"previous original"


def test_distinct_case_on_native_volume(archive, tmp_path):
    """Keep both originals when the volume can represent their exact names."""
    archive["extras"] = {"DATA 1.JSON": b"second measurement"}
    marker = tmp_path / "probe"
    marker.touch()
    names = ["data 1.json", "DATA 1.JSON"]
    if (tmp_path / "PROBE").exists():
        with pytest.raises(ValueError, match="collision"):
            sources.download_zenodo_files(101, names, tmp_path)
        assert not archive["requests"]
    else:
        files = sources.download_zenodo_files(101, names, tmp_path)
        assert [p.read_bytes() for p in files] == [
            b'{"value":1}',
            b"second measurement",
        ]
        assert [sources.verify_download(p)["filename"] for p in files] == names


def test_normalized_spelling_replays_only_matching_original(
    archive, tmp_path, monkeypatch
):
    """Use the verified receipt when an OS decomposes an archived filename."""
    composed = "café.csv"
    decomposed = unicodedata.normalize("NFD", composed)
    archive["extras"] = {composed: b"archived data", decomposed: b"other data"}
    # Model an OS that resolves both names to the decomposed directory entry.
    # Keep Path.name as originally passed for receipt identity. Only the OS
    # representation used by open/stat/replace sees the decomposed spelling.
    native_path = Path.__fspath__

    def os_path(path):
        return unicodedata.normalize("NFD", native_path(path))

    monkeypatch.setattr(Path, "__fspath__", os_path)
    (original,) = sources.download_zenodo_files(101, [composed], tmp_path)
    assert [p.name for p in original.parent.iterdir() if p.is_file()] == [
        decomposed
    ]
    (replay,) = sources.download_zenodo_files(101, [composed], tmp_path)
    assert sources.verify_download(replay)["filename"] == composed
    with pytest.raises(ValueError, match="aliases"):
        sources.download_zenodo_files(101, [decomposed], tmp_path)
    assert replay.read_bytes() == b"archived data"

    # Moving a verified file and its receipt from another version cannot
    # authorize replacing an ambiguous existing entry in this version.
    other_dir = tmp_path / "other"
    sources.download_zenodo_files(102, [composed], other_dir)
    imported = other_dir / "102"
    imported.rename(other_dir / "101")
    with pytest.raises(ValueError, match="another record"):
        sources.download_zenodo_files(101, [composed], other_dir)
