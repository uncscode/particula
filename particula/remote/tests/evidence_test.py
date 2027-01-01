"""Re-qualify locally rehashed archives against the approved scientific input."""

import errno
import io
import json
import os
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from particula.execution.analysis_io import load_analysis
from particula.execution.archive import write_archive
from particula.remote import _evidence, _local
from particula.remote._records import read, write
from particula.remote.tests.conftest import spec
from particula.remote.tests.local_test import _attempt, _cli, _ids, _submit


def _republish(client, ref):
    """Simulate a faulty runner publishing consistent hashes and receipt."""
    attempt = _attempt(client, ref)
    run = read(attempt.parents[1] / "compute-run.json")
    write(attempt / "outputs.json", _evidence.manifest(run, attempt / "work"))
    write(attempt / "receipt.json", _evidence.receipt(run, attempt))
    assert (
        client.request("outputs", **_ids(ref))["error"]["code"] == "integrity"
    )


def _edit(recipe, update):
    job = json.loads(recipe.read_bytes())
    source = recipe.parent / "files/simulation.json"
    config = json.loads(source.read_bytes())
    update(config)
    source.write_text(json.dumps(config))
    job["recipe"] = spec(source, "simulation")
    recipe.write_text(json.dumps(job))


@pytest.mark.remote_integration
def test_rehashed_provenance(client, recipe):
    """Valid archive structure and fresh hashes cannot override a plan."""
    ref = _submit(client, recipe)
    work = _attempt(client, ref) / "work"
    path = work / "history.analysis"
    original = load_analysis(path)
    for section, key, value in (
        ("source_identity", "aerosol_sha256", "0" * 64),
        ("source_identity", "extra", "unexpected"),
        ("numerical_settings", "algorithm_mode", "reference"),
        ("numerical_settings", "sub_steps", True),
        ("numerical_settings", "time_step_s", 1.0),
        ("numerical_settings", "root_seed", 1),
        ("science", "gas_names", ["other"]),
        ("science", "gas_molar_mass_kg_mol", [0.031]),
        ("science", "gas_partitioning", [True]),
        ("science", "material_density_kg_m3", [1500.0]),
        ("science", "distribution_type", "particle_resolved"),
        ("configuration", "steps", 100.0),
        (None, "package_version", "0.0.0"),
    ):
        meta = deepcopy(original.metadata)
        if section == "configuration":
            meta[section]["integration"][key] = value
        elif section:
            meta[section][key] = value
        else:
            meta[key] = value
        write_archive(
            path, kind="analysis", metadata=meta, arrays=original.arrays
        )
        load_analysis(path)
        _republish(client, ref)

    for fault in ("volume", "slots", "dtype", "initial"):
        meta = deepcopy(original.metadata)
        arrays = deepcopy(original.arrays)
        if fault == "volume":
            arrays["volume"][-1] = 1.0
        elif fault == "slots":
            meta["science"]["dimensions"]["slot"] = 4
            for name in ("particle_population", "particle_masses"):
                arrays[name] = arrays[name][:, :, :4]
        elif fault == "dtype":
            arrays["number_density"] = arrays["number_density"].astype(
                np.float32
            )
        else:
            arrays["particle_population"][0] += 1.0
        write_archive(path, kind="analysis", metadata=meta, arrays=arrays)
        load_analysis(path)
        _republish(client, ref)

    write_archive(
        path,
        kind="analysis",
        metadata=original.metadata,
        arrays=original.arrays,
    )
    summary = work / "summary.json"
    write(summary, {**read(summary), "observations": 11.0})
    _republish(client, ref)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "fields", [["number_density"], ["particle_masses"], ["volume"]]
)
def test_subsets_and_staged_input(client, recipe, fields, monkeypatch):
    """Use only the approved staged input and recorded runtime for recovery."""

    def subset(config):
        config["observations"]["fields"] = fields
        config["processes"][0].update(algorithm_mode="reference", sub_steps=2)
        config["integration"]["steps"] = 3

    _edit(recipe, subset)
    ref = _submit(client, recipe)
    assert ref["state"] == "succeeded"
    (recipe.parent / "files/initial.aerosol").unlink()
    import particula

    monkeypatch.setattr(particula, "__version__", "later-runtime")
    assert client.request("fetch", **_ids(ref))["ok"]
    work = _attempt(client, ref) / "work"
    (work / "initial.aerosol").write_bytes(b"changed staged input")
    assert client.request("status", **_ids(ref))["error"]["code"] == "integrity"


@pytest.mark.remote_integration
def test_reject_upgraded_v1(client, recipe):
    """The legacy reader can upgrade unit volumes, but Compute requires v2."""
    from particula.recipes import save_aerosol
    from particula.recipes.tests.brownian_test import _initial

    _edit(recipe, lambda c: c["observations"].update(fields=["volume"]))
    aerosol = recipe.parent / "files/initial.aerosol"
    save_aerosol(_initial(1.0), aerosol)
    job = json.loads(recipe.read_bytes())
    job["inputs"]["aerosol"] = spec(aerosol, "aerosol")
    recipe.write_text(json.dumps(job))
    ref = _submit(client, recipe)
    path = _attempt(client, ref) / "work/history.analysis"
    history = load_analysis(path)
    metadata = {**history.metadata, "version": 1}
    write_archive(
        path, kind="analysis", metadata=metadata, arrays=history.arrays
    )
    assert load_analysis(path).metadata["source_analysis_version"] == 1
    _republish(client, ref)


@pytest.mark.parametrize(
    ("section", "field", "value", "code"),
    [
        (None, "execution_mode", "warp_prepared", "unsupported"),
        ("processes", "operation", "unregistered", "unsupported"),
        ("processes", "algorithm_mode", "experimental", "unsupported"),
        ("integration", "time_step_s", -1.0, "invalid"),
        ("integration", "steps", 0, "invalid"),
        ("observations", "fields", ["unknown"], "invalid"),
        ("processes", "sub_steps", 0, "invalid"),
        ("integration", "arbitrary-user-key", "/private/sensitive", "invalid"),
    ],
)
def test_safe_diagnostics(client, recipe, section, field, value, code):
    """Expose a known field without forwarding arbitrary keys or values."""

    def change(config):
        target = config[section] if section else config
        if section == "processes":
            target = target[0]
        target[field] = value

    _edit(recipe, change)
    error = client.request("plan", job=recipe)["error"]
    assert error["code"] == code
    expected = section if field == "arbitrary-user-key" else field
    assert expected in error["message"]
    for text in (
        "arbitrary-user-key",
        "/private/sensitive",
        "unregistered",
        str(recipe.parent),
    ):
        assert text not in error["message"]
    assert not client.root.exists()


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        [],
        {"distribution_type": "discrete", "arbitrary-user-key": "/private"},
        {"distribution_type": "unregistered"},
    ],
)
def test_safe_parameter_diagnostics(client, recipe, parameters):
    """Name the rejected field without echoing submitted keys or values."""
    _edit(recipe, lambda c: c["processes"][0].update(parameters=parameters))
    error = client.request("plan", job=recipe)["error"]
    if parameters == {"distribution_type": "unregistered"}:
        assert error["code"] == "unsupported"
        assert (
            error["message"] == "parameters.distribution_type must be discrete"
        )
    else:
        assert error["code"] == "invalid"
        assert (
            error["message"] == "Invalid recipe field: processes[0].parameters"
        )
    assert not client.root.exists()


_STREAM_FAULTS = ["deflate", "lzma", "bzip2"]
if hasattr(zipfile, "ZIP_ZSTANDARD"):
    _STREAM_FAULTS.append("zstd")


def _damage_archive(path, fault):
    from zipfile import ZIP_DEFLATED, ZIP_LZMA, ZipFile

    from particula.recipes.tests.aerosol_test import _change_encoding

    member = "manifest.json"
    if fault == "truncated":
        path.write_bytes(b"PK")
    elif fault == "manifest":
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read(member))
        with ZipFile(path, "w") as archive:
            archive.writestr(member, json.dumps({**manifest, "arrays": []}))
    elif fault in ("lzma", "zstd", "bzip2"):
        if fault == "bzip2":
            pytest.importorskip("bz2")
            codec = zipfile.ZIP_BZIP2
            error = OSError
        elif fault == "lzma":
            codec = ZIP_LZMA
            error = pytest.importorskip("lzma").LZMAError
        else:
            codec = zipfile.ZIP_ZSTANDARD
            error = pytest.importorskip("compression.zstd").ZstdError
        with ZipFile(path) as archive:
            payload = archive.read(member)
        with ZipFile(path, "w", compression=codec) as archive:
            archive.writestr(member, payload)
            info = archive.getinfo(member)
        data = bytearray(path.read_bytes())
        start = info.header_offset + 30 + len(member)
        if fault == "lzma":
            # The LZMA stream begins with four bytes of version and size.
            data[start + 4] = 255
        else:
            data[start] ^= 255
        path.write_bytes(data)
        with pytest.raises(error) as caught:
            load_analysis(path)
        if fault == "bzip2":
            assert caught.value.errno is None
    elif fault == "deflate":
        with ZipFile(path) as archive:
            info = archive.getinfo(member)
        assert info.compress_type == ZIP_DEFLATED
        data = bytearray(path.read_bytes())
        data[info.header_offset + 30 + len(member)] |= 0b110
        path.write_bytes(data)
    else:
        offset, value = {
            "encrypted": (2, 1),
            "method": (4, 255),
            "version": (0, 255),
        }[fault]
        _change_encoding(path, member, "both", offset, value)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "fault",
    [
        *_STREAM_FAULTS,
        "encrypted",
        "method",
        "version",
        "manifest",
        "truncated",
    ],
)
def test_malformed_history_recovery(client, recipe, fault):
    """Fresh hashes cannot qualify an unreadable or malformed analysis."""
    ref = _submit(client, recipe)
    _damage_archive(_attempt(client, ref) / "work/history.analysis", fault)
    _republish(client, ref)
    for op in ("status", "fetch"):
        reply = client.request(op, **_ids(ref))
        assert reply["error"]["code"] == "integrity"
    duplicate = client.request(
        "submit", job=recipe, plan_sha256=ref["plan_sha256"]
    )
    assert duplicate["error"]["code"] == "integrity"
    if fault == "zstd":
        result = _cli(
            client.root,
            "status",
            "--run-id",
            ref["run_id"],
            "--attempt",
            ref["attempt"],
        )
        assert result.returncode != 0 and not result.stderr
        assert json.loads(result.stdout)["error"]["code"] == "integrity"


@pytest.mark.remote_integration
def test_verification_io_after_exit(client, recipe, monkeypatch):
    """A real zero exit followed by a disk failure is a failed attempt."""

    def fail(path):
        raise OSError(errno.EIO, "private read failure", str(path))

    monkeypatch.setattr(_evidence, "load_analysis", fail)
    ref = _submit(client, recipe)
    assert ref["state"] == "failed" and ref["error"] == "local_io"
    status = client.request("status", **_ids(ref))["result"]
    assert status["exit_status"] == 0 and status["error"] == "local_io"
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    assert _submit(client, recipe) == ref


def _check_read_failure(client, recipe, ref):
    for op in ("status", "outputs", "fetch"):
        reply = client.request(op, **_ids(ref))
        assert reply["error"]["code"] == "local_io" and "result" not in reply
        assert str(client.root) not in json.dumps(reply)
    duplicate = client.request(
        "submit", job=recipe, plan_sha256=ref["plan_sha256"]
    )
    assert duplicate["error"]["code"] == "local_io"
    assert duplicate["result"] == {
        **ref,
        "state": "unknown",
        "error": "local_io",
    }
    assert not (client.root / ref["run_id"] / "copies").exists()


@pytest.mark.remote_integration
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX permissions")
def test_evidence_permissions(client, recipe, monkeypatch):
    """Temporary read denials never damage a successful reservation."""
    ref = _submit(client, recipe)
    attempt = _attempt(client, ref)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    for name in ("status.json", "receipt.json", "work/history.analysis"):
        path = attempt / name
        mode = path.stat().st_mode
        path.chmod(0)
        try:
            if os.access(path, os.R_OK):
                pytest.skip("Account bypasses read permissions")
            _check_read_failure(client, recipe, ref)
            cli = _cli(
                client.root,
                "status",
                "--run-id",
                ref["run_id"],
                "--attempt",
                ref["attempt"],
            )
            assert cli.returncode == 1 and not cli.stderr
            assert json.loads(cli.stdout)["error"]["code"] == "local_io"
            assert str(client.root) not in cli.stdout
        finally:
            path.chmod(mode)
        assert _submit(client, recipe) == ref
    assert client.request("fetch", **_ids(ref))["ok"]


@pytest.mark.remote_integration
@pytest.mark.parametrize("operation", ["seek", "read"])
def test_zip_io_error(client, recipe, monkeypatch, operation):
    """ZIP directory reads may fail even after the sequential hash passes."""
    ref = _submit(client, recipe)
    history = _attempt(client, ref) / "work/history.analysis"
    original = io.open

    class FaultyFile:
        at_end_record = False

        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def __getattr__(self, key):
            return getattr(self.stream, key)

        def seek(self, offset, whence=0):
            self.at_end_record = (offset, whence) == (-22, os.SEEK_END)
            if self.at_end_record and operation == "seek":
                raise OSError(errno.EIO, "private seek failure", str(history))
            return self.stream.seek(offset, whence)

        def read(self, size=-1):
            if self.at_end_record and operation == "read":
                raise OSError(errno.EIO, "private read failure", str(history))
            return self.stream.read(size)

    def faulty_open(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        return FaultyFile(stream) if str(path) == str(history) else stream

    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    with monkeypatch.context() as patch:
        patch.setattr(io, "open", faulty_open)
        _check_read_failure(client, recipe, ref)
    assert _submit(client, recipe) == ref
    assert client.request("fetch", **_ids(ref))["ok"]


@pytest.mark.remote_integration
def test_evidence_stat_errors(client, recipe, monkeypatch):
    """Path predicates can hide I/O errors on Python 3.14."""
    ref = _submit(client, recipe)
    attempt = _attempt(client, ref)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    lstat = Path.lstat

    def fail(path):
        if path == blocked:
            raise OSError(errno.EIO, "private read failure", str(path))
        return lstat(path)

    for name in (
        "status.json",
        "outputs.json",
        "work",
        "work/history.analysis",
    ):
        blocked = attempt / name
        with monkeypatch.context() as patch:
            patch.setattr(Path, "lstat", fail)
            _check_read_failure(client, recipe, ref)
    assert _submit(client, recipe) == ref


@pytest.mark.remote_integration
@pytest.mark.parametrize("fault", _STREAM_FAULTS)
def test_malformed_history_supervision(client, recipe, monkeypatch, fault):
    """A zero-exit child with a corrupt stream fails supervision."""
    from particula.remote import _local

    launch = _local._launch

    def damaged(run, attempt, trusted):
        code = launch(run, attempt, trusted)
        assert code == 0
        _damage_archive(attempt / "work/history.analysis", fault)
        write(
            attempt / "outputs.json", _evidence.manifest(run, attempt / "work")
        )
        write(attempt / "receipt.json", _evidence.receipt(run, attempt))
        return code

    monkeypatch.setattr(_local, "_launch", damaged)
    ref = _submit(client, recipe)
    assert ref["state"] == "failed" and ref["error"] == "integrity"
    status = client.request("status", **_ids(ref))["result"]
    assert status["state"] == "failed" and status["exit_status"] == 0
    assert not client.request("fetch", **_ids(ref))["ok"]


@pytest.mark.remote_integration
def test_missing_lzma_codec(client, recipe, monkeypatch):
    """An unavailable optional ZIP decoder is a local integrity failure."""
    from particula.recipes.tests.aerosol_test import _change_encoding

    ref = _submit(client, recipe)
    path = _attempt(client, ref) / "work/history.analysis"
    _change_encoding(path, "manifest.json", "both", 4, zipfile.ZIP_LZMA)
    monkeypatch.setattr(zipfile, "lzma", None)
    _republish(client, ref)


def test_unrelated_runtime_error(monkeypatch, tmp_path):
    """Propagate unexpected loader defects outside the archive error set."""

    def error(path):
        raise RuntimeError("application failure")

    monkeypatch.setattr(_evidence, "load_analysis", error)
    (tmp_path / "history.analysis").touch()
    with pytest.raises(RuntimeError, match="application failure"):
        _evidence.summary({}, tmp_path)


def _deep_json():
    return (
        b'{"schema_version":"1","files":' + b"[" * 20000 + b"]" * 20000 + b"}"
    )


@pytest.mark.remote_integration
def test_deep_manifest_supervision(client, recipe, monkeypatch):
    """Malformed evidence after zero exit must leave a durable failure."""
    from particula.remote import _local

    launch = _local._launch

    def damaged(run, attempt, trusted):
        code = launch(run, attempt, trusted)
        assert code == 0
        (attempt / "outputs.json").write_bytes(_deep_json())
        return code

    monkeypatch.setattr(_local, "_launch", damaged)
    plan = client.request("plan", job=recipe)["result"]
    reply = client.request(
        "submit", job=recipe, plan_sha256=plan["plan_sha256"]
    )
    assert not reply["ok"] and reply["error"]["code"] == "integrity"
    ref = reply["result"]
    assert ref["state"] == "failed"
    retained = client.request("lookup", submission_id="brownian-001")["result"]
    assert _ids(retained) == _ids(ref)
    status = client.request("status", **_ids(retained))["result"]
    assert status["state"] == "failed" and status["error"] == "integrity"
    assert status["exit_status"] == 0


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "record", ["outputs.json", "receipt.json", "work/summary.json"]
)
def test_deep_json_readback(client, recipe, record):
    """Excessive nesting in a retained record is an integrity failure."""
    ref = _submit(client, recipe)
    (_attempt(client, ref) / record).write_bytes(_deep_json())
    if record == "work/summary.json":
        # Refresh hashes so verification reaches the summary JSON itself.
        _republish(client, ref)
    for operation in ("status", "outputs", "fetch"):
        reply = client.request(operation, **_ids(ref))
        assert not reply["ok"] and reply["error"]["code"] == "integrity"


def test_deep_job_json(client, recipe):
    """Malformed submissions still fail before reservation as invalid."""
    recipe.write_bytes(_deep_json())
    reply = client.request("submit", job=recipe, plan_sha256="unused")
    assert not reply["ok"] and reply["error"]["code"] == "invalid"
    assert "result" not in reply and not client.root.exists()
