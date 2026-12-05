"""Offline fixtures for version resolution, named transfers and receipts."""

import hashlib
import io
import json
from contextlib import contextmanager
from email.message import Message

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
        return {"data 1.json": versions[identifier], "empty.csv": b""}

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
        name = name.replace("%20", " ")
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
