"""Offline checks for fixture selection, byte identity and retry behavior."""

import hashlib
import io
import json
from contextlib import contextmanager
from email.message import Message
from pathlib import PurePosixPath

import pytest
from particula.data import sources
from particula.data.sources import _http, e3sm
from particula.data.sources.__main__ import main

CASS = "atm/cam/scam/iop/CASS_iopfile_4scam.nc"
SPA = "atm/scream/init/spa_from_v3LRamip_CMIP6_2010_clim_ne2_c20260930.nc"


def test_published_collection(capsys):
    """List unique original paths, exact pins and the two gas-optics pairs."""
    main(["e3sm-list"])
    manifest = json.loads(capsys.readouterr().out)
    assert (
        manifest["upstream_revision"]
        == "d5d5a0d7438a95c67a43e58121d4def7d328b1e4"
    )
    entries = {item["path"]: item for item in manifest["files"]}
    assert len(manifest["files"]) == len(entries) == 16
    assert sum(entry["size_bytes"] for entry in entries.values()) == 129397187
    assert (
        entries[CASS]["sha256"]
        == "bbe208eee10cf5b011167673cd37e662b6c5a38fa4f3dd45b7cd662851de55d6"
    )
    assert (
        entries[SPA]["sha256"]
        == "9847a856689fea44cfd5d926cf4c86f1d30b4d2388383e7ebd2fdd5b1e8b87b0"
    )
    for path, item in entries.items():
        assert PurePosixPath(path).parts[0] == "atm"
        assert ".." not in PurePosixPath(path).parts
        assert (
            item["url"]
            == "https://web.lcrc.anl.gov/public/e3sm/inputdata/" + path
        )
        assert item["role"] and len(bytes.fromhex(item["sha256"])) == 32
        assert set(item["configurations"]) <= manifest["configurations"].keys()
    gas_tables = {
        config: {
            PurePosixPath(name).name
            for name, item in entries.items()
            if "rrtmgp-data" in name and config in item["configurations"]
        }
        for config in manifest["configurations"]
    }
    assert (
        gas_tables["periodic-cass-spa"]
        == gas_tables["column-spa"]
        == {"rrtmgp-data-sw-g112-210809.nc", "rrtmgp-data-lw-g128-210809.nc"}
    )
    assert gas_tables["rrtmgp-standalone"] == {
        "rrtmgp-data-sw-g224-2018-12-04.nc",
        "rrtmgp-data-lw-g256-2018-12-04.nc",
    }


@pytest.fixture
def archive(monkeypatch):
    """Substitute two small pinned originals while retaining the real transfer."""
    manifest = sources.list_e3sm_inputs()
    entries = [
        item for item in manifest["files"] if item["path"] in (CASS, SPA)
    ]
    manifest["files"] = entries
    data = {}
    for item in entries:
        body = b"CDF\x01" + item["role"].encode()
        item["sha256"] = hashlib.sha256(body).hexdigest()
        item["size_bytes"] = len(body)
        data[item["url"]] = body
    calls = []

    @contextmanager
    def response(url, **kwargs):
        assert "Particula" in kwargs["headers"]["User-Agent"]
        calls.append(url)
        stream = io.BytesIO(data[url])
        stream.headers = Message()
        stream.headers["Content-Type"] = "application/octet-stream"
        yield stream

    monkeypatch.setattr(e3sm, "list_e3sm_inputs", lambda: manifest)
    monkeypatch.setattr(_http, "response", response)
    return entries, data, calls


def test_fresh_download_and_offline_verification(archive, tmp_path, capsys):
    """Keep relative paths and provenance, then reuse an existing offline cache."""
    entries, data, calls = archive
    main(["e3sm-download", str(tmp_path)])
    paths = [tmp_path / item["path"] for item in entries]
    assert capsys.readouterr().out.splitlines() == list(map(str, paths))
    assert calls == [item["url"] for item in entries]
    for path, item in zip(paths, entries, strict=True):
        assert path.read_bytes() == data[item["url"]]
        receipt = sources.verify_download(path)
        assert receipt["sha256"] == item["sha256"]
        assert receipt["relative_path"] == item["path"]
        assert receipt["url"] == item["url"]
        assert (
            receipt["upstream_revision"]
            == "d5d5a0d7438a95c67a43e58121d4def7d328b1e4"
        )
    calls.clear()
    data.clear()
    main(["e3sm-verify", str(tmp_path)])
    assert capsys.readouterr().out.splitlines() == list(map(str, paths))
    assert sources.download_e3sm_inputs(tmp_path) == paths
    assert not calls


def test_preexisting_cache_without_receipts(archive, tmp_path):
    """Check a model's existing inputdata directory with no archive access."""
    entries, data, calls = archive
    for entry in entries:
        path = tmp_path / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data[entry["url"]])
    assert len(sources.verify_e3sm_inputs(tmp_path)) == 2
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match=path.name):
        sources.verify_e3sm_inputs(tmp_path)
    with pytest.raises(ValueError, match=path.name):
        sources.download_e3sm_inputs(tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError, match=path.name):
        sources.verify_e3sm_inputs(tmp_path)
    assert not calls


@pytest.mark.parametrize("replacement", ["same size", "truncated"])
def test_interrupted_collection_retries_only_missing_file(
    archive, tmp_path, replacement
):
    """Reject a bad transfer before publication and retain completed originals."""
    entries, data, calls = archive
    first, last = entries
    good = data[last["url"]]
    data[last["url"]] = (
        b"x" * len(good) if replacement == "same size" else good[:-1]
    )
    with pytest.raises(
        sources.DownloadError, match="SHA-256|Incomplete download"
    ):
        sources.download_e3sm_inputs(tmp_path)
    assert (tmp_path / first["path"]).read_bytes() == data[first["url"]]
    assert not list((tmp_path / last["path"]).parent.iterdir())
    data[last["url"]] = good
    calls.clear()
    sources.download_e3sm_inputs(tmp_path)
    assert calls == [last["url"]]
