"""Exercise transfer failures and remote record checks without a VM."""

import json
import time
from types import SimpleNamespace

import pytest

from particula.remote import _evidence, _results, _ssh, _ssh_worker
from particula.remote._records import ComputeError, digest, write
from particula.remote.tests.conftest import FIXTURES


@pytest.fixture
def records(tmp_path):
    """Provide synthetic closed products without running a simulation."""
    run = {
        "run_id": "a" * 64,
        "attempt": "b" * 32,
        "request_sha256": "c" * 64,
        "plan_sha256": "d" * 64,
        "job": {"kind": "script", "outputs": ["sample.png", "second.json"]},
        "backend": "python",
    }
    attempt = tmp_path / "runs" / run["run_id"] / "attempts" / run["attempt"]
    work = attempt / "work"
    work.mkdir(parents=True)
    (work / "sample.png").write_bytes(b"\x89PNG")
    (work / "second.json").write_bytes(b"{}")
    manifest = _evidence.manifest(run, work)
    write(attempt / "outputs.json", manifest)
    write(attempt / "receipt.json", _evidence.receipt(run, attempt))
    store = tmp_path / "store"
    store.mkdir()
    return run, attempt, manifest, store


def test_partial_store(records, monkeypatch):
    """Keep the last independently verified location through transfer errors."""
    _, attempt, manifest, store = records
    source = _results.local_source(attempt / "work")

    def interrupted(filename, dest):
        if filename == "second.json":
            raise PermissionError
        source(filename, dest)

    expiry = int(time.time()) + 600

    def transfer(args):
        return _results.transfer(
            attempt, manifest, "ssh_at_completion", interrupted, args
        )

    saved = transfer({"to": store, "expires_unix": expiry})
    assert saved["transfer_error"] == "local_io" and saved["verified"] == [
        "sample.png"
    ]
    first, other = saved["locations"]
    assert (
        first["durable"]["store"] == str(store) and first["downloaded"] is None
    )
    assert other["durable"] is None
    args = {"from_store": store, "only": ["sample.png"]}
    path = store / manifest["run_id"] / attempt.name / "sample.png"
    path.write_bytes(b"fake")
    failed = transfer(args)
    assert (
        failed["transfer_error"] == "integrity"
        and failed["locations"] == saved["locations"]
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            _results.shutil, "disk_usage", lambda _: SimpleNamespace(free=0)
        )
        full = transfer(args)
        assert (
            full["transfer_error"] == "capacity"
            and full["locations"] == saved["locations"]
        )
    with monkeypatch.context() as patch:
        patch.setattr(time, "time", lambda: expiry)
        expired = transfer(args)
        assert (
            expired["transfer_error"] == "expired"
            and expired["locations"][0]["durable"]["expired"]
        )
    path.write_bytes(b"\x89PNG")
    assert transfer(args)["verified"] == ["sample.png"]


def test_copy_conflict(records):
    """Preserve existing bytes on conflict or a bad replacement."""
    _, attempt, manifest, _ = records
    source = _results.local_source(attempt / "work")

    def fetch(sender=source, **options):
        return _results.transfer(
            attempt, manifest, "ssh_at_completion", sender, options
        )

    for invalid in (["../second.json"], [], ["second.json"] * 2, "sample.png"):
        with pytest.raises(ComputeError):
            fetch(only=invalid)
    copies = attempt.parents[1] / "copies" / attempt.name
    assert not copies.exists()
    options = {"only": ["second.json"]}
    assert fetch(**options)["verified"] == ["second.json"]
    dest = copies / "second.json"
    dest.write_bytes(b"keep")
    assert fetch(**options)["transfer_error"] == "conflict"
    bad = fetch(
        lambda _, staged: staged.write_bytes(b"bad"), **options, overwrite=True
    )
    assert bad["transfer_error"] == "integrity" and dest.read_bytes() == b"keep"
    assert fetch(**options, overwrite=True)["verified"] == ["second.json"]
    assert dest.read_bytes() == b"{}"


@pytest.mark.parametrize(
    "field,value",
    [
        ("path", "../escape"),
        ("bytes", True),
        ("sha256", "z" * 64),
        ("schema", "other"),
        ("source_run_id", "another"),
    ],
)
def test_remote_metadata(records, field, value):
    """A self-consistent receipt cannot change the declared inventory."""
    run, attempt, manifest, _ = records
    assert _results.metadata(run, attempt) == manifest
    manifest["files"][0][field] = value
    write(attempt / "outputs.json", manifest)
    write(attempt / "receipt.json", _evidence.receipt(run, attempt))
    with pytest.raises(ComputeError, match="Invalid remote inventory"):
        _results.metadata(run, attempt)


def test_ssh_protocol(client, tmp_path, monkeypatch):
    """Discovery and malformed profiles must never invoke system executables."""
    monkeypatch.setenv("PATH", str(tmp_path))
    fixture = json.loads((FIXTURES / "ssh.json").read_bytes())
    for op, response in fixture.items():
        assert client.request(op, target="ssh") == response
    with pytest.raises(ComputeError, match="Install ssh and rsync"):
        _ssh._call(["ssh"])
    profile = dict(
        schema_version="1",
        alias="private",
        host="worker",
        uid=123,
        directory="/work",
        device="CPU",
        versions=client.request("capabilities")["result"]["script_environment"],
    )
    for patch in (
        {"alias": "-oForwardAgent=yes"},
        {"alias": "user@host"},
        {"alias": "two words"},
        {"directory": "/work/../root"},
        {"directory": "relative"},
        {"directory": "/work;id"},
        {"device": "auto"},
    ):
        with pytest.raises(ComputeError):
            _ssh_worker.profile_terms({**profile, **patch})


def test_worker_refuses_device(client, tmp_path, monkeypatch):
    """A CPU-only synthetic probe cannot satisfy an L4 profile."""
    versions = client.request("capabilities")["result"]["script_environment"]
    monkeypatch.setattr(
        _ssh_worker._plan,
        "environment",
        lambda: {
            "system": "Linux",
            "versions": versions,
            "code_sha256": "code",
        },
    )
    monkeypatch.setattr(
        _ssh_worker._colab_bootstrap, "probe", lambda *_: {"gpu": None}
    )
    with pytest.raises(ComputeError, match="accelerator"):
        _ssh_worker._probe(
            {"versions": versions, "device": "L4"},
            tmp_path,
            {"code_sha256": "code"},
        )


def test_failed_completion(records):
    """Require the exact attempt before settling an SSH failure."""
    run, attempt, _, _ = records
    start = {
        "schema_version": "1",
        **_evidence.identifiers(run),
        "started_at": 1,
    }
    completion = {
        **start,
        "finished_at": 2,
        "exit_status": 1,
        "timeout": False,
        "diagnostics_sha256": None,
    }
    status = {"state": "unknown"}
    records = {"start.json": start, "completion.json": completion}
    with pytest.raises(ComputeError, match="Invalid completion"):
        _ssh._complete(
            run,
            status,
            attempt,
            {**records, "completion.json": {**completion, "attempt": "other"}},
        )
    assert status == {"state": "unknown"}
    _ssh._complete(run, status, attempt, records)
    assert status["state"] == "failed" and status["error"] == "runner_failed"
    assert status["completion_sha256"] == digest(completion)


def test_staged_ssh_input(client, script, tmp_path, monkeypatch):
    """Changed remote bytes must stop before any launch marker or process."""
    from particula.remote import _colab_worker

    monkeypatch.setenv("PATH", str(tmp_path))
    remote = tmp_path / "remote"
    remote.mkdir()
    profile = tmp_path / "host.json"
    write(
        profile,
        {
            "alias": "private",
            "host": "synthetic",
            "uid": 101,
            "device": "CPU",
            "directory": "/study",
            "versions": client.request("capabilities")["result"][
                "script_environment"
            ],
        },
    )
    run = _ssh._proposal(
        client.root / "ssh", {"job": script, "profile": profile}
    )
    run.update(run_id=digest(run["job"]["submission_id"]), attempt="d" * 32)
    attempt = remote / run["run_id"] / "attempts" / run["attempt"]
    work = attempt / "work"
    work.mkdir(parents=True)
    request = _ssh._request(run)
    write(attempt / "request.json", request)
    for source in (script.parent / "files").iterdir():
        (work / source.name).write_bytes(source.read_bytes())
    (work / "value.txt").write_bytes(b"5")
    with pytest.raises(ComputeError, match="digest mismatch"):
        _colab_worker._supervise(attempt, digest(request), time.time() + 60)
    assert not (attempt / "started").exists()
    assert not (work / "result.txt").exists()


def test_unexpected_ssh_owner(tmp_path, monkeypatch, client):
    """Reject a retargeted alias before staging files on the wrong host."""
    profile = dict(
        schema_version="1",
        alias="private",
        host="original",
        uid=101,
        directory="/study",
        device="CPU",
        versions=client.request("capabilities")["result"]["script_environment"],
    )
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(_ssh_worker, "Path", lambda _: tmp_path)
    monkeypatch.setattr(_ssh_worker.platform, "node", lambda: "replacement")
    with pytest.raises(ComputeError, match="Wrong host"):
        _ssh_worker.dispatch({"action": "prepare", "profile": profile})
    assert not list(tmp_path.iterdir())
