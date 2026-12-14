"""Exercise transfer failures and remote record checks without a VM."""

import errno
import json
import os
import time
from pathlib import Path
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


@pytest.mark.parametrize("persist", [False, True])
def test_interrupted_publication(records, persist):
    """Exit after linking, before normal cleanup, then retry offline."""
    import os
    import subprocess
    import sys

    import particula

    _, attempt, manifest, store = records
    args = {"only": ["second.json"]}
    if persist:
        args["to"] = str(store)
    code = """
import json,os,sys
from pathlib import Path
from particula.remote import _results
from particula.remote._records import read
attempt=Path(sys.argv[1])
link=Path.hardlink_to
def crash(dest,src):
    link(dest,src)
    os._exit(72)
Path.hardlink_to=crash
_results.transfer(attempt,read(attempt/'outputs.json'),'ssh_at_completion',
                  _results.local_source(attempt/'work'),json.loads(sys.argv[2]))
"""
    root = attempt.parents[2]
    process = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, str(attempt), json.dumps(args)],
        cwd=root,
        check=False,
        env={
            **os.environ,
            "HOME": str(root),
            "PATH": str(root),
            "PYTHONPATH": str(Path(particula.__file__).parents[1]),
        },
    )
    assert process.returncode == 72
    folder = (
        store / manifest["run_id"] if persist else attempt.parents[1] / "copies"
    ) / attempt.name
    dest = folder / "second.json"
    assert dest.stat().st_nlink == 2 and dest.read_bytes() == b"{}"

    def offline(*_):
        pytest.fail("unexpected re-transfer")

    if not persist:
        args["overwrite"] = True

    def retry():
        return _results.transfer(attempt, manifest, "released", offline, args)

    extra = store / "third-link"
    extra.hardlink_to(dest)
    assert retry()["transfer_error"] == "conflict"
    assert dest.stat().st_nlink == 3
    extra.unlink()
    dest.write_bytes(b"[]")
    assert retry()["transfer_error"] == "conflict"
    assert dest.stat().st_nlink == 2 and dest.read_bytes() == b"[]"
    dest.write_bytes(b"{}")
    result = retry()
    assert result["verified"] == ["second.json"], result
    assert list(folder.iterdir()) == [dest] and dest.stat().st_nlink == 1
    assert result["locations"][1]["durable" if persist else "downloaded"]
    assert not list(attempt.glob("publish-*.json"))
    assert retry()["verified"] == ["second.json"]


def test_unrelated_hardlink(records):
    """Do not remove extra links or overwrite a linked destination."""
    _, attempt, manifest, store = records
    source = _results.local_source(attempt / "work")
    args = {"only": ["second.json"]}
    _results.transfer(attempt, manifest, "ssh_at_completion", source, args)
    dest = attempt.parents[1] / "copies" / attempt.name / "second.json"
    other = store / "other"
    other.hardlink_to(dest)
    for overwrite in (False, True):
        result = _results.transfer(
            attempt,
            manifest,
            "ssh_at_completion",
            source,
            {**args, "overwrite": overwrite},
        )
        assert result["transfer_error"] == "conflict"
        assert dest.samefile(other) and dest.read_bytes() == b"{}"


@pytest.mark.parametrize(
    "change", ["before", "during", "format", "before_code", "during_code"]
)
def test_worker_parent_reservation(records, monkeypatch, change):
    """Reject an inconsistent job or changed reservation on the shared worker."""
    from particula.remote import _analysis, _colab_worker, _plan

    parent, attempt, _, _ = records
    root = attempt.parents[2]
    parent["job"]["resources"] = {"walltime_s": 60}
    parent.update(
        schema_version="1",
        identity=_plan.identity(root),
        environment={"versions": {}, "code_sha256": "f" * 64},
        request_sha256=digest(parent["job"]),
        scientific_sha256="e" * 64,
    )
    record = attempt.parents[1] / "compute-run.json"
    write(record, parent)
    original = record.read_bytes()
    write(
        attempt / "request.json",
        {
            **_evidence.identifiers(parent),
            "job": parent["job"],
            "versions": {},
            "scientific_sha256": parent["scientific_sha256"],
        },
    )
    manifest = _evidence.manifest(parent, attempt / "work")
    write(attempt / "outputs.json", manifest)
    write(attempt / "receipt.json", _evidence.receipt(parent, attempt))
    child = {
        **parent,
        "parent": {
            **_analysis.binding(parent, manifest),
            "reservation_sha256": digest(parent),
        },
        "run_id": "1" * 64,
        "attempt": "2" * 32,
    }
    folder = root / child["run_id"] / "attempts" / child["attempt"]
    (folder / "work").mkdir(parents=True)
    launched = []

    def mutate():
        data = json.loads(record.read_bytes())
        if change.endswith("_code"):
            data["environment"]["code_sha256"] = "0" * 64
            write(record, data)
        else:
            if change != "format":
                data["job"]["resources"]["walltime_s"] += 1
            record.write_text(json.dumps(data))

    def execute(*_):
        launched.append(True)
        if not change.startswith("before"):
            mutate()
        return 0, False, None

    if change.startswith("before"):
        mutate()
    monkeypatch.setattr(_colab_worker, "_execute", execute)
    assert (
        _colab_worker._run_resolved(folder, "unused", time.time() + 60, child)
        == 74
    )
    assert bool(launched) == (not change.startswith("before"))
    assert (
        json.loads((folder / "completion.json").read_bytes())["exit_status"]
        == 74
    )
    assert record.read_bytes() != original


def _sample_transfer(records, persist):
    _, attempt, manifest, store = records
    args = {"only": ["sample.png"]}
    if persist:
        args["to"] = store
    folder = (
        store / manifest["run_id"] if persist else attempt.parents[1] / "copies"
    ) / attempt.name
    return args, folder / "sample.png"


@pytest.mark.parametrize("persist", [False, True])
@pytest.mark.parametrize("lost_link_reply", [False, True])
def test_stage_unlink_failure(records, monkeypatch, persist, lost_link_reply):
    """Keep both links and their journal until storage recovers."""
    _, attempt, manifest, store = records
    args, dest = _sample_transfer(records, persist)
    link = Path.hardlink_to
    unlink = os.unlink

    def ambiguous_link(path, staged):
        link(path, staged)
        raise OSError(errno.EIO, "link created but acknowledgement lost")

    def deny_stage(path, *args, **kwargs):
        # Cover both Path.unlink and recursive cleanup using dir_fd.
        if Path(path).name == dest.name and dest.stat().st_nlink == 2:
            raise OSError(errno.EIO, "temporary staging failure")
        return unlink(path, *args, **kwargs)

    def offline(*_):
        pytest.fail("retried transfer")

    def transfer(sender=offline):
        return _results.transfer(
            attempt, manifest, "ssh_at_completion", sender, args
        )

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", deny_stage)
        if lost_link_reply:
            patch.setattr(Path, "hardlink_to", ambiguous_link)
        failed = transfer(_results.local_source(attempt / "work"))
        assert failed["transfer_error"] == "local_io"
        assert dest.stat().st_nlink == 2 and dest.read_bytes() == b"\x89PNG"
        inode = dest.stat().st_ino
        (marker,) = attempt.glob("publish-*.json")
        scratch = (
            dest.parent.parent / json.loads(marker.read_bytes())["scratch"]
        )
        staged = scratch / dest.name
        for _ in range(2):
            assert transfer()["transfer_error"] == "local_io"
            assert marker.exists() and staged.samefile(dest)
    extra = store / "other"
    extra.hardlink_to(dest)
    if not persist and not lost_link_reply:
        args["overwrite"] = True
    assert transfer()["transfer_error"] == "conflict"
    assert (
        marker.exists() and extra.samefile(staged) and dest.stat().st_nlink == 3
    )
    extra.unlink()
    for _ in range(2):
        result = transfer()
        assert result["verified"] == [dest.name]
        assert result["locations"][0]["durable" if persist else "downloaded"]
        assert dest.stat().st_ino == inode and dest.stat().st_nlink == 1
        assert dest.read_bytes() == b"\x89PNG"
        assert not marker.exists() and not staged.exists()


@pytest.mark.parametrize("race", ["denied", "equal", "conflicting"])
def test_link_outcomes(records, monkeypatch, race):
    """An aborted publication must not block a later explicit replacement."""
    _, attempt, manifest, _ = records
    source = _results.local_source(attempt / "work")
    dest = attempt.parents[1] / "copies" / attempt.name / "sample.png"
    link = Path.hardlink_to

    def compete(path, staged):
        assert path == dest
        if race == "denied":
            raise PermissionError
        path.write_bytes(staged.read_bytes() if race == "equal" else b"keep")
        link(path, staged)

    def transfer(**options):
        return _results.transfer(
            attempt,
            manifest,
            "ssh_at_completion",
            source,
            {"only": [dest.name], **options},
        )

    with monkeypatch.context() as patch:
        patch.setattr(Path, "hardlink_to", compete)
        result = transfer()
    if race == "denied":
        assert result["transfer_error"] == "local_io" and not dest.exists()
    elif race == "conflicting":
        assert result["transfer_error"] == "conflict"
        assert dest.read_bytes() == b"keep"
    else:
        assert result["verified"] == [dest.name] and dest.stat().st_nlink == 1
    assert not list(attempt.glob("publish-*.json"))
    assert transfer(overwrite=race == "conflicting")["verified"] == [dest.name]
    assert dest.read_bytes() == b"\x89PNG"


@pytest.mark.parametrize("persist", [False, True])
def test_marker_unlink_failure(records, monkeypatch, persist):
    """A transient journal cleanup error must not strand a published file."""
    _, attempt, manifest, store = records
    args, dest = _sample_transfer(records, persist)
    source = _results.local_source(attempt / "work")
    unlink = Path.unlink

    def deny_marker(path, *args, **kwargs):
        if path.name.startswith("publish-"):
            raise OSError(errno.EIO, "temporary removal failure")
        unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", deny_marker)
        failed = _results.transfer(
            attempt, manifest, "ssh_at_completion", source, args
        )
    assert failed["transfer_error"] == "local_io"
    (marker,) = attempt.glob("publish-*.json")
    assert dest.stat().st_nlink == 1 and dest.read_bytes() == b"\x89PNG"
    original = dest.stat().st_ino
    scratch = dest.parent.parent / json.loads(marker.read_bytes())["scratch"]
    assert scratch.is_dir()
    if not persist:
        # Older clients cleaned the directory even if the marker survived.
        scratch.rmdir()

    def offline(*_):
        pytest.fail("unexpected re-transfer")

    def retry():
        return _results.transfer(attempt, manifest, "released", offline, args)

    other = store / "unrelated"
    other.hardlink_to(dest)
    assert retry()["transfer_error"] == "conflict"
    assert other.samefile(dest) and marker.exists()
    other.unlink()
    dest.write_bytes(b"fake")
    assert retry()["transfer_error"] == "conflict"
    assert dest.read_bytes() == b"fake" and marker.exists()
    dest.write_bytes(b"\x89PNG")
    for _ in range(2):
        result = retry()
        assert result["verified"] == ["sample.png"], result
        assert result["locations"][0]["durable" if persist else "downloaded"]
        assert dest.stat().st_ino == original and not marker.exists()
        assert not scratch.exists()


def test_legacy_success_without_reservation_hash(records):
    """Recover older exports but require durable evidence for a new child."""
    from particula.remote import _analysis
    from particula.remote._records import read

    run, attempt, manifest, _ = records
    start = {
        "schema_version": "1",
        **_evidence.identifiers(run),
        "started_at": 1,
    }
    completion = {
        **start,
        "finished_at": 2,
        "exit_status": 0,
        "timeout": False,
        "diagnostics_sha256": None,
    }
    products = {
        "start.json": start,
        "completion.json": completion,
        "outputs.json": manifest,
        "receipt.json": read(attempt / "receipt.json"),
    }
    status = {"state": "unknown"}
    for invalid in (None, "bad", 0):
        with pytest.raises(ComputeError, match="Invalid completion"):
            _ssh._complete(
                run,
                status,
                attempt,
                {
                    **products,
                    "completion.json": {
                        **completion,
                        "reservation_sha256": invalid,
                    },
                },
            )
    _ssh._complete(run, status, attempt, products)
    assert status["state"] == "succeeded"
    assert _ssh._inventory(run, status, attempt) == manifest
    with pytest.raises(ComputeError, match="did not record"):
        _analysis.remote_binding(run, manifest, status, attempt)
