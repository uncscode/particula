"""Guard isolated launch, durable recovery and concurrent local copies."""

import ctypes
import errno
import json
import os
import shutil
import subprocess
import sys
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PosixPath, PureWindowsPath
from threading import Barrier
from types import SimpleNamespace
from unittest import mock

import pytest

import particula
from particula.remote import _local, _plan
from particula.remote.tests.conftest import spec
from particula.remote.tests.local_test import (
    _attempt,
    _ids,
    _submit,
)
from particula.remote.tests.local_test import (
    _plan as approval,
)


@pytest.mark.remote_integration
def test_parent_relative_interpreter(client, recipe):
    """A real ../venv/bin/python invocation must agree with the CLI path."""
    # Windows resolves the executable against the caller's cwd and the
    # interpreter and pytest temp directory may be on different drives.
    if os.name == "nt":
        executable = str(
            Path(sys.executable).parent
            / ".."
            / Path(sys.executable).parent.name
            / Path(sys.executable).name
        )
    else:
        executable = os.path.relpath(sys.executable, recipe.parent)
    assert ".." in Path(executable).parts
    code = """
import json, sys
sys.path.insert(0, sys.argv[1])
from particula.remote import ComputeClient
client = ComputeClient("runs")
plan = client.request("plan", job="job.json")["result"]
reply = client.request("submit", job="job.json", plan_sha256=plan["plan_sha256"])
print(json.dumps([plan["environment"]["executable"], plan["plan_sha256"], reply]))
"""
    child = subprocess.run(  # noqa: S603
        [
            executable,
            "-I",
            "-c",
            code,
            str(Path(particula.__file__).parents[1]),
        ],
        cwd=recipe.parent,
        text=True,
        capture_output=True,
        check=True,
    )
    recorded, digest, reply = json.loads(child.stdout)
    assert recorded == os.path.abspath(sys.executable)
    assert digest == approval(client, recipe)
    assert reply["ok"] and reply["result"]["state"] == "succeeded"


def test_isolated_runtime_missing(client, recipe, monkeypatch):
    """Client imports do not establish that the isolated runner has NumPy."""
    empty = recipe.parent / "empty"
    venv.EnvBuilder(with_pip=False).create(empty)
    binary = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    monkeypatch.setattr(sys, "executable", str(empty / binary))
    result = client.request(
        "submit", job=recipe, plan_sha256=approval(client, recipe)
    )
    assert result["error"]["code"] == "environment"
    assert "result" not in result
    assert not client.root.exists()


@pytest.mark.remote_integration
def test_status_binding(client, recipe):
    """Reject altered success status on every path that relies on it."""
    ref = _submit(client, recipe)
    status = _attempt(client, ref) / "status.json"
    original = json.loads(status.read_bytes())
    for patch in (
        {"state": "typo"},
        {"state": "unknown"},
        {"state": "failed"},
        {"environment": {}},
        {"backend": "warp_prepared"},
        {"device": "cuda:0"},
        {"identity": {}},
        {"resource": "attached"},
        {"provider_handle": "job"},
        {"cleanup": "done"},
        {"exit_status": False},
        {"error": "timeout"},
        {"started_at": None},
        {"finished_at": "1999-01-01T00:00:00+00:00"},
        {"finished_at": "yesterday"},
        {"elapsed_s": True},
        {"elapsed_s": -1},
    ):
        status.write_text(json.dumps({**original, **patch}))
        for operation in ("status", "outputs", "fetch"):
            reply = client.request(operation, **_ids(ref))
            assert reply["error"]["code"] == "integrity", (patch, reply)
        reply = client.request(
            "submit", job=recipe, plan_sha256=ref["plan_sha256"]
        )
        assert reply["error"]["code"] == "integrity"
    assert not (status.parents[2] / "copies").exists()


def test_failed_status(client, script, monkeypatch):
    """Only a genuine runner failure can carry a nonzero return code."""
    monkeypatch.setattr(_local, "_launch", lambda *_: 2)
    ref = _submit(client, script)
    status = _attempt(client, ref) / "status.json"
    original = client.request("status", **_ids(ref))["result"]
    assert original["error"] == "runner_failed"
    for patch in (
        {"error": "invented"},
        {"error": "timeout"},
        {"exit_status": 0},
        {"exit_status": True},
        {"finished_at": None},
        {"elapsed_s": "1"},
    ):
        status.write_text(json.dumps({**original, **patch}))
        assert (
            client.request("status", **_ids(ref))["error"]["code"]
            == "integrity"
        )


def test_retained_submission(client, script, monkeypatch):
    """Recovery checks bytes and approval independently of the live runtime."""
    ref = _submit(client, script)
    original = ref["plan_sha256"]
    current = _plan.environment()
    monkeypatch.setattr(
        _plan, "environment", lambda: {**current, "code_sha256": "a" * 64}
    )
    monkeypatch.setattr(_local, "_reserve", lambda *_: pytest.fail("relaunch"))
    new = approval(client, script)
    assert new != original

    def repeat(digest, trust=True):
        return client.request(
            "submit", job=script, plan_sha256=digest, trust_script=trust
        )

    assert repeat(original)["result"] == repeat(new)["result"] == ref
    assert repeat(original, False)["error"]["code"] == "trust_required"
    assert repeat("unapproved")["error"]["code"] == "stale_plan"
    monkeypatch.setattr(_plan, "pins", lambda: {"python": "other"})
    assert repeat(original)["result"] == ref
    (script.parent / "files/value.txt").write_bytes(b"5")
    assert repeat(original)["error"]["code"] == "input_changed"


@pytest.mark.usefixtures("stored_script")
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX permissions")
def test_retained_store_permissions(client, script, monkeypatch):
    """An inaccessible reservation cannot be treated as absent or replaced."""
    key = {"submission_id": "private-001"}
    assert client.request("lookup", **key)["error"]["code"] == "not_found"
    ref = _submit(client, script)
    ids = _ids(ref)
    options = dict(
        job=script, plan_sha256=ref["plan_sha256"], trust_script=True
    )
    monkeypatch.setattr(_local, "_reserve", lambda *_: pytest.fail("reserve"))
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    before = _snapshot(client.root)
    mode = client.root.stat().st_mode
    client.root.chmod(0)
    try:
        if os.access(client.root, os.X_OK):
            pytest.skip("Account bypasses directory permissions")
        for operation, args in (
            ("runs", {}),
            ("lookup", key),
            ("status", ids),
            ("fetch", ids),
            ("submit", options),
        ):
            reply = client.request(operation, **args)
            assert reply["error"]["code"] == "local_io", operation
            assert "result" not in reply and str(client.root) not in json.dumps(
                reply
            )
    finally:
        client.root.chmod(mode)
    assert _snapshot(client.root) == before
    assert client.request("submit", **options)["result"] == ref


def _snapshot(folder):
    return {
        p.relative_to(folder): p.read_bytes() if p.is_file() else None
        for p in folder.rglob("*")
    }


@pytest.mark.usefixtures("stored_script")
@pytest.mark.parametrize(
    ("stage", "level"),
    [
        ("source", "root"),
        ("source", "run"),
        ("source", "attempts"),
        ("source", "attempt"),
        ("source", "work"),
        ("staged", "root"),
        ("staged", "copies"),
        ("staged", "copy"),
        ("published", "root"),
        ("published", "work"),
        ("published", "copies"),
        ("published", "copy"),
    ],
)
def test_fetch_redirection(client, script, monkeypatch, stage, level):
    """A path changed after verification must not receive data or records."""
    ref = _submit(client, script)
    attempt = _attempt(client, ref)
    run = attempt.parents[1]
    copies = run / "copies"
    record = run / "copies.json"
    original = record.read_bytes()
    clone = client.root.parent / "clone"
    saved = client.root.parent / "saved"
    verify = _local.verify
    verify_copy = _local._verify_copy
    redirected = []

    def redirect(folder):
        selected = {
            "root": client.root,
            "run": run,
            "attempts": attempt.parent,
            "attempt": attempt,
            "work": attempt / "work",
            "copies": copies,
            "copy": folder,
        }[level]
        shutil.copytree(selected, clone)
        selected.rename(saved)
        selected.symlink_to(clone, target_is_directory=True)
        redirected.append((selected, _snapshot(clone)))

    def after_source(*args):
        expected = verify(*args)
        if stage == "source":
            redirect(None)
        return expected

    def after_copy(run, folder, expected):
        verify_copy(run, folder, expected)
        if stage == (
            "published" if folder.name == ref["attempt"] else "staged"
        ):
            redirect(folder)

    with monkeypatch.context() as patch:
        patch.setattr(_local, "verify", after_source)
        patch.setattr(_local, "_verify_copy", after_copy)
        reply = client.request("fetch", **_ids(ref))
    [(selected, before)] = redirected
    assert not reply["ok"] and "result" not in reply
    assert reply["error"]["code"] == (
        "integrity" if level in ("copies", "copy") else "identity"
    )
    assert _snapshot(clone) == before
    assert record.read_bytes() == original
    selected.unlink()
    saved.rename(selected)
    assert client.request("fetch", **_ids(ref))["ok"]
    assert (copies / ref["attempt"] / "result.txt").read_bytes() == b"10.0"


@pytest.mark.usefixtures("stored_script")
def test_concurrent_first_fetch(client, script, monkeypatch):
    """Synchronize the rename so both callers observe an absent copy."""
    ref = _submit(client, script)
    publish = Path.rename
    barrier = Barrier(2)

    def race(path, target):
        barrier.wait(timeout=10)
        return publish(path, target)

    monkeypatch.setattr(Path, "rename", race)
    with ThreadPoolExecutor(2) as pool:
        replies = list(
            pool.map(lambda _: client.request("fetch", **_ids(ref)), range(2))
        )
    assert replies[0]["ok"] and replies[0] == replies[1]


@pytest.mark.usefixtures("stored_script")
@pytest.mark.parametrize(
    ("fault", "value"),
    [
        (errno.ENOTEMPTY, b"corrupt"),
        (errno.ENOTEMPTY, b"\xff"),
        (errno.EACCES, b"10.0"),
    ],
)
def test_fetch_rename_error(client, script, monkeypatch, fault, value):
    """A competing copy must be verified. Other I/O errors must propagate."""
    ref = _submit(client, script)

    def race(path, target):
        target.mkdir()
        (target / "result.txt").write_bytes(value)
        raise OSError(fault, "rename failed")

    monkeypatch.setattr(Path, "rename", race)
    result = client.request("fetch", **_ids(ref))
    expected = "integrity" if fault == errno.ENOTEMPTY else "local_io"
    assert result["error"]["code"] == expected


@pytest.mark.parametrize("suffix", [b"\xff", b"\xe2\x82", "€".encode()])
def test_script_text_encoding(client, script, suffix):
    """Reject invalid and truncated sequences while accepting split UTF-8."""
    entry = script.parent / "files/scale.py"
    entry.write_text(
        "from pathlib import Path\n"
        f"Path('result.txt').write_bytes(b'a' * 65535 + {suffix!r})\n"
    )
    job = json.loads(script.read_bytes())
    job["entry_point"] = spec(entry, "python")
    script.write_text(json.dumps(job))
    ref = _submit(client, script)
    valid = suffix == "€".encode()
    assert ref["state"] == ("succeeded" if valid else "failed")
    assert client.request("fetch", **_ids(ref))["ok"] == valid


@pytest.mark.usefixtures("stored_script")
def test_clock_rollback(client, script, monkeypatch):
    """A backwards UTC step must not invalidate a completed attempt."""
    start = "2026-12-13T23:00:00.500000+00:00"
    clock = iter([start, "2026-12-13T22:59:59+00:00"])
    monkeypatch.setattr(_local, "_now", clock.__next__)
    ref = _submit(client, script)
    assert ref["state"] == "succeeded"
    status = client.request("status", **_ids(ref))["result"]
    assert status["finished_at"] == status["started_at"] == start
    assert status["elapsed_s"] > 0
    assert _submit(client, script) == ref
    assert client.request("fetch", **_ids(ref))["ok"]


def _check_unverifiable_status(client, options, ref):
    """Only an approved repeat may return the bound reference."""
    ids = _ids(ref)
    found = client.request("lookup", submission_id=ref["submission_id"])
    assert _ids(found["result"]) == ids
    assert client.request("runs")["result"]["runs"] == [found["result"]]
    duplicate = client.request("submit", **options)
    assert not duplicate["ok"] and duplicate["error"]["code"] == "integrity"
    assert duplicate["result"] == ref
    for operation in ("status", "outputs", "fetch"):
        reply = client.request(operation, **ids)
        assert reply["error"]["code"] == "integrity" and "result" not in reply

    other = options["job"].with_name("other.json")
    job = json.loads(options["job"].read_bytes())
    job["resources"]["memory_mib"] += 1
    other.write_text(json.dumps(job))
    for change, code in (
        ({"plan_sha256": "0" * 64}, "stale_plan"),
        ({"trust_script": False}, "trust_required"),
        ({"job": other, "plan_sha256": approval(client, other)}, "conflict"),
    ):
        reply = client.request("submit", **{**options, **change})
        assert reply["error"]["code"] == code and "result" not in reply


@pytest.mark.parametrize("stage", ["before", "plan", "record", "publish"])
def test_reservation_redirection(client, script, monkeypatch, stage):
    """Do not write, publish or remove staging files through a changed root."""
    root = client.root
    root.mkdir()
    moved = root.with_name("moved")
    plan, write, reserve = _local.plan, _local.write, _local._reserve
    snapshots = []

    def redirect():
        root.rename(moved)
        root.symlink_to(moved, target_is_directory=True)
        snapshots.append(_snapshot(moved))

    def before(*args):
        if stage == "before":
            redirect()
        return reserve(*args)

    def after_plan(job, files, root):
        if stage == "before":
            assert files.name != "work"
        result = plan(job, files, root)
        if stage == "plan" and files.name == "work":
            redirect()
        return result

    def after_write(path, record):
        write(path, record)
        if (stage, path.name) in (
            ("record", "compute-run.json"),
            ("publish", "status.json"),
        ):
            redirect()

    monkeypatch.setattr(_local, "_reserve", before)
    monkeypatch.setattr(_local, "plan", after_plan)
    monkeypatch.setattr(_local, "write", after_write)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("launch"))
    reply = client.request(
        "submit",
        job=script,
        plan_sha256=approval(client, script),
        trust_script=True,
    )
    assert reply["error"]["code"] == "identity" and "result" not in reply
    assert snapshots == [_snapshot(moved)]
    root.unlink()
    moved.rename(root)
    assert client.request("runs")["result"]["runs"] == []


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX permissions")
def test_unsearchable_reserved_run(client, script, monkeypatch):
    """After reservation a denied directory read retains the unknown IDs."""
    reserve = _local._reserve
    committed = {}

    def block(root, run, files):
        assert reserve(root, run, files)
        path = root / run["run_id"]
        committed.update(ids=_ids(run), path=path, mode=path.stat().st_mode)
        path.chmod(0)
        if os.access(path, os.X_OK):
            pytest.skip("Account bypasses directory permissions")
        return True

    monkeypatch.setattr(_local, "_reserve", block)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("launch"))
    try:
        ref = _submit(client, script)
        assert ref["state"] == "unknown" and ref["error"] == "local_io"
        assert _ids(ref) == committed["ids"]
    finally:
        if committed:
            committed["path"].chmod(committed["mode"])
    assert client.request("status", **_ids(ref))["result"]["state"] == "unknown"
    assert _submit(client, script) == {**ref, "error": "unknown"}


@pytest.mark.parametrize("fault", ["denied", "missing", "binary"])
def test_script_finalizer_failure(client, script, monkeypatch, fault):
    """The finalizer's diagnostic must not replace the script's zero exit."""
    launch = _local._launch

    def change_output(run, attempt, trusted):
        code = launch(run, attempt, trusted)
        assert code == 0
        output = attempt / "work/result.txt"
        if fault == "denied":
            if os.name != "posix" or os.geteuid() == 0:
                pytest.skip("Requires enforced POSIX permissions")
            output.chmod(0)
        elif fault == "missing":
            output.unlink()
        else:
            output.write_bytes(b"\xff")
        return code

    monkeypatch.setattr(_local, "_launch", change_output)
    ref = _submit(client, script)
    attempt = _attempt(client, ref)
    if fault == "denied":
        (attempt / "work/result.txt").chmod(0o600)
    error = "local_io" if fault == "denied" else "integrity"
    assert ref["state"] == "failed" and ref["error"] == error
    assert not (attempt / "receipt.json").exists()
    status = client.request("status", **_ids(ref))["result"]
    assert status["exit_status"] == 0 and status["error"] == error
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    assert _submit(client, script) == ref


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("move", "identity"),
        ("invalid", "integrity"),
        ("io", "local_io"),
        ("read", "local_io"),
    ],
)
def test_supervisor_initialization(client, script, monkeypatch, fault, code):
    """Preserve the committed IDs even if supervision cannot start."""
    reserve = _local._reserve
    moved = client.root.with_name("moved")
    committed = {}

    def after_reserve(root, run, files):
        assert reserve(root, run, files)
        status = _attempt(client, run) / "status.json"
        committed.update(ids=_ids(run), status=status.read_bytes())
        if fault == "move":
            root.rename(moved)
        elif fault == "invalid":
            status.write_bytes(b"{")
        elif fault == "read":
            read = _local.read

            def denied(path):
                if path == status:
                    raise PermissionError(
                        errno.EACCES, "private status", str(path)
                    )
                return read(path)

            patch.setattr(_local, "read", denied)
        else:
            patch.setattr(
                _local, "check_workspace", mock.Mock(side_effect=OSError)
            )
        return True

    options = dict(
        job=script, plan_sha256=approval(client, script), trust_script=True
    )
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("launch"))
    with monkeypatch.context() as patch:
        patch.setattr(_local, "_reserve", after_reserve)
        reply = client.request("submit", **options)
        if fault == "read":
            assert client.request("submit", **options) == reply
            assert str(client.root) not in json.dumps(reply)
    assert not reply["ok"] and reply["error"]["code"] == code
    ref = reply["result"]
    ids = committed["ids"]
    assert ref["state"] == "unknown" and _ids(ref) == ids
    if fault == "move":
        assert not client.root.exists()
        moved.rename(client.root)
    attempt = _attempt(client, ref)
    status = attempt / "status.json"
    if fault == "invalid":
        _check_unverifiable_status(client, options, ref)
        assert status.read_bytes() == b"{"
        status.write_bytes(committed["status"])
    assert status.read_bytes() == committed["status"]
    assert not (attempt / "log.txt").exists()
    assert not (attempt / "receipt.json").exists()
    found = client.request("lookup", submission_id="private-001")
    assert _ids(found["result"]) == ids
    assert client.request("status", **ids)["result"]["state"] == "unknown"
    duplicate = client.request("submit", **options)
    assert duplicate["error"]["code"] == "unknown"
    assert _ids(duplicate["result"]) == ids


def test_terminal_publication_failure(client, script, monkeypatch):
    """A completed run without durable final status stays unknown."""
    replace = Path.replace

    def fail_terminal(path, target):
        if target.name == "status.json" and target.exists():
            assert json.loads(path.read_bytes())["state"] == "succeeded"
            raise OSError(errno.ENOSPC, "full store")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_terminal)
    options = {"job": script, "trust_script": True}
    rejected = client.request("submit", **options, plan_sha256="stale")
    assert rejected["error"]["code"] == "stale_plan"
    assert "result" not in rejected and not client.root.exists()

    options["plan_sha256"] = approval(client, script)
    response = client.request("submit", **options)
    assert not response["ok"] and response["error"]["code"] == "local_io"
    ref = response["result"]
    assert ref["state"] == "unknown"
    ids = _ids(ref)
    attempt = _attempt(client, ref)
    assert (attempt / "receipt.json").is_file()
    assert (attempt / "work/result.txt").read_text() == "10.0"
    assert (
        json.loads((attempt / "status.json").read_bytes())["state"] == "unknown"
    )
    recovered = client.request("lookup", submission_id="private-001")
    assert _ids(recovered["result"]) == ids
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    repeated = client.request("submit", **options)
    assert not repeated["ok"] and repeated["error"]["code"] == "unknown"
    duplicate = repeated["result"]
    assert _ids(duplicate) == ids and duplicate["state"] == "unknown"
    assert client.request("status", **ids)["result"]["state"] == "unknown"
    assert client.request("fetch", **ids)["error"]["code"] == "unavailable"


@pytest.mark.usefixtures("stored_script")
def test_damaged_text_copy(client, script, monkeypatch):
    """Classify damaged copy contents separately from actual read errors."""
    ref = _submit(client, script)
    ids = _ids(ref)
    assert client.request("fetch", **ids)["ok"]
    folder = client.root / ref["run_id"] / "copies" / ref["attempt"]
    output = folder / "result.txt"
    original = output.read_bytes()
    output.write_bytes(b"\xff")
    assert client.request("fetch", **ids)["error"]["code"] == "integrity"
    output.unlink()
    assert client.request("fetch", **ids)["error"]["code"] == "integrity"
    output.write_bytes(original)
    original_open = Path.open

    def deny(path, *args, **kwargs):
        if path == output:
            raise PermissionError(errno.EACCES, "cannot read copy")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny)
    assert client.request("fetch", **ids)["error"]["code"] == "local_io"


@pytest.mark.parametrize("filename", ["scale.py", "value.txt"])
def test_invalid_input_encoding(client, script, filename):
    """Invalid source and text input bytes never reserve an attempt."""
    job = json.loads(script.read_bytes())
    path = script.parent / "files" / filename
    path.write_bytes(b"\xff")
    if filename == "scale.py":
        job["entry_point"] = spec(path, "python")
    else:
        job["inputs"]["value"] = spec(path, "text")
    script.write_text(json.dumps(job))
    response = client.request(
        "submit", job=script, plan_sha256="unused", trust_script=True
    )
    assert response["error"]["code"] == "invalid"
    assert "result" not in response and not client.root.exists()


def test_account_without_geteuid(client, monkeypatch):
    """Simulate the Windows account API in a stripped child environment."""

    def get_account(kind, buffer, size):
        assert kind == 2
        buffer.value = "DOMAIN\\operator"
        return 1

    dll = SimpleNamespace(GetUserNameExW=get_account)
    monkeypatch.delattr(os, "geteuid", raising=False)
    monkeypatch.setitem(sys.modules, "pwd", None)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: dll, raising=False)
    keys = ("LOGNAME", "USER", "LNAME", "USERNAME")
    for key in keys:
        monkeypatch.setenv(key, "not-the-account")
    parent = _plan.identity(client.root)
    for key in keys:
        monkeypatch.delenv(key)
    assert parent == _plan.identity(client.root)
    assert parent["owner"] == "DOMAIN\\operator"


def test_preflight_rejects_different_owner(client, script, monkeypatch):
    """Compare the child OS identity before publishing a reservation."""
    identity = _plan.identity(client.root)
    monkeypatch.setattr(
        _plan,
        "identity",
        lambda root: {**identity, "owner": "different-account"},
    )
    result = client.request(
        "submit",
        job=script,
        plan_sha256=approval(client, script),
        trust_script=True,
    )
    assert result["error"]["code"] == "identity"
    assert "result" not in result and not client.root.exists()


@pytest.mark.parametrize("nested", [False, True])
def test_cli_looping_root(tmp_path, nested):
    """A self-loop reports one sanitized JSON error without a traceback."""
    from particula.remote import ComputeClient
    from particula.remote.tests.local_test import _cli

    root = tmp_path / "private-loop"
    root.symlink_to(root, target_is_directory=True)
    path = tmp_path / "missing" / ".." / root.name if nested else root
    result = _cli(path, "runs", cwd=tmp_path)
    assert result.returncode != 0 and not result.stderr
    assert root.name not in result.stdout
    reply = json.loads(result.stdout)
    assert reply["schema_version"] == "1" and not reply["ok"]
    assert reply["error"]["code"] == "local_io"
    with pytest.raises(OSError):
        ComputeClient(path)
    assert not (tmp_path / "missing").exists()


def test_cli_root_errors(monkeypatch, capsys):
    """Map only root I/O failures. Leave unrelated runtime errors visible."""
    from particula.remote.__main__ import main

    monkeypatch.setattr(
        sys, "argv", ["particula-compute", "runs", "--root", "private-store"]
    )

    def denied(*args, **kwargs):
        raise PermissionError("private-store")

    monkeypatch.setattr(os.path, "realpath", denied)
    assert main() != 0
    response = capsys.readouterr()
    assert not response.err and "private-store" not in response.out
    assert json.loads(response.out)["error"]["code"] == "local_io"

    def unexpected(*args, **kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(os.path, "realpath", unexpected)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        main()


def test_store_outside_source_bundle(script):
    """Reject alias and nested source stores before any files are copied."""
    from particula.remote import ComputeClient

    files = script.parent / "files"
    alias = script.parent / "alias"
    alias.symlink_to(files, target_is_directory=True)
    before = {path.name: path.read_bytes() for path in files.iterdir()}
    for base in (files, alias):
        for store in (base, base / "runs", base / "nested" / "runs"):
            client = ComputeClient(store)
            for operation in ("plan", "estimate", "submit"):
                options = (
                    {"plan_sha256": "unused", "trust_script": True}
                    if operation == "submit"
                    else {}
                )
                reply = client.request(operation, job=script, **options)
                assert not reply["ok"] and reply["error"]["code"] == "invalid"
                assert "store" in reply["error"]["message"].lower()
    # The store can become an alias between approval and submission.
    redirected = ComputeClient(script.parent / "redirected")
    approved = approval(redirected, script)
    redirected.root.symlink_to(files, target_is_directory=True)
    response = redirected.request(
        "submit", job=script, plan_sha256=approved, trust_script=True
    )
    assert response["error"]["code"] == "invalid"
    assert before == {path.name: path.read_bytes() for path in files.iterdir()}
    sibling = ComputeClient(script.parent / "runs")
    first = _submit(sibling, script)
    assert first["state"] == "succeeded"
    assert _submit(sibling, script) == first


@pytest.mark.parametrize("override", [None, "AMD64"])
def test_windows_architecture_fallback(monkeypatch, override):
    """Keep CPython's Windows fallback stable without unrelated variables."""
    import platform

    def unavailable(*args):
        raise OSError("WMI unavailable")

    monkeypatch.setattr(platform, "_wmi_query", unavailable, raising=False)
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "x86" if override else "AMD64")
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432", raising=False)
    if override:
        monkeypatch.setenv("PROCESSOR_ARCHITEW6432", override)
    monkeypatch.setenv("USERNAME", "private")
    monkeypatch.setenv("OTHER_PROCESSOR_VARIABLE", "private")

    def architecture():
        query = getattr(platform, "_get_machine_win32", None)
        if query:
            return query()
        return os.environ.get("PROCESSOR_ARCHITEW6432") or os.environ.get(
            "PROCESSOR_ARCHITECTURE"
        )

    def capture(cmd, **kwargs):
        env = kwargs["env"]
        assert "USERNAME" not in env and "OTHER_PROCESSOR_VARIABLE" not in env
        with mock.patch.dict(os.environ, env, clear=True):
            observed.append(architecture())
        return SimpleNamespace(returncode=0)

    observed = []
    assert architecture() == "AMD64"
    monkeypatch.setattr(subprocess, "run", capture)
    for system in ("nt", "posix"):
        monkeypatch.setattr(
            _local, "os", SimpleNamespace(name=system, environ=os.environ)
        )
        _local._isolated({"environment": {"executable": sys.executable}}, "")
    assert observed[0] == "AMD64" and not observed[1]


@pytest.mark.parametrize("legacy", [False, True])
def test_store_resolution(tmp_path, monkeypatch, legacy):
    """Missing directories are allowed without hiding later OS errors."""
    from particula.remote import ComputeClient

    if legacy:
        monkeypatch.setattr(_plan, "_ALLOW_MISSING", None)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    prefix = alias / "missing" / ".."
    client = ComputeClient(prefix / "new" / "store")
    assert client.root == tmp_path.resolve() / "new/store"
    assert client.request("runs")["result"]["runs"] == []
    loop = tmp_path / "loop"
    loop.symlink_to(loop, target_is_directory=True)
    indirect = tmp_path / "indirect"
    indirect.symlink_to(prefix / "loop", target_is_directory=True)
    for path in (prefix / "loop", indirect):
        with pytest.raises(OSError):
            ComputeClient(path)
    assert not (tmp_path / "missing").exists()
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_nonterminal_link_loop(tmp_path, monkeypatch, legacy):
    """A later parent component cannot cancel an earlier link loop."""
    from particula.remote import ComputeClient

    if legacy:
        monkeypatch.setattr(_plan, "_ALLOW_MISSING", None)
    (tmp_path / "loop").symlink_to("loop", target_is_directory=True)
    bad = tmp_path / "bad"
    bad.symlink_to("missing/../loop/../store", target_is_directory=True)
    good = tmp_path / "good"
    good.symlink_to("missing/../store", target_is_directory=True)
    before = set(tmp_path.iterdir())
    with pytest.raises(OSError) as exc:
        ComputeClient(bad)
    if os.name == "posix":
        assert exc.value.errno == errno.ELOOP
    expected = tmp_path.resolve() / "store"
    assert ComputeClient(good).root == expected
    assert ComputeClient(good / "new").root == expected / "new"
    assert ComputeClient(tmp_path / "store").root == expected
    assert set(tmp_path.iterdir()) == before


@pytest.mark.usefixtures("stored_script")
@pytest.mark.parametrize("case_only", [False, True])
def test_moved_store_identity(client, script, monkeypatch, case_only):
    """A retained client must reject the same redirection as a fresh one."""
    from particula.remote import ComputeClient

    ref = _submit(client, script)
    assert ref["state"] == "succeeded"
    original = client.root.with_name("original")
    moved = original
    if case_only:
        moved = client.root.with_name("Runs")
        if os.name != "posix" or moved.exists():
            pytest.skip("Requires distinct case-sensitive POSIX paths")
        shutil.copytree(client.root, moved)
        assert not client.root.samefile(moved)

        # Model WindowsPath comparison while keeping real filesystem access.
        class FoldedPath(PosixPath):
            def __eq__(self, other):
                return PureWindowsPath(self) == PureWindowsPath(other)

        resolve = _plan.resolve_store
        monkeypatch.setattr(
            _plan, "resolve_store", lambda p: FoldedPath(resolve(p))
        )
        assert _plan.resolve_store(moved) == client.root
    client.root.rename(original)
    client.root.symlink_to(moved, target_is_directory=True)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    requests = {
        "fetch": _ids(ref),
        "runs": {},
        "lookup": {"submission_id": "private-001"},
        "submit": {
            "job": script,
            "plan_sha256": ref["plan_sha256"],
            "trust_script": True,
        },
        **{op: _ids(ref) for op in ("status", "logs", "outputs")},
    }
    record = moved / ref["run_id"] / "copies.json"
    before = record.read_bytes()
    for bound in (ComputeClient(client.root), client):
        for operation, args in requests.items():
            response = bound.request(operation, **args)
            assert not response["ok"], operation
            assert response["error"]["code"] == "identity"
            assert "result" not in response
    assert not (moved / ref["run_id"] / "copies").exists()
    assert record.read_bytes() == before
    assert [p.name for p in moved.iterdir()] == [ref["run_id"]]
    client.root.unlink()
    original.rename(client.root)
    assert (
        client.request("status", **_ids(ref))["result"]["state"] == "succeeded"
    )
    assert client.request("fetch", **_ids(ref))["ok"]
    copy = client.root / ref["run_id"] / "copies" / ref["attempt"]
    assert (copy / "result.txt").read_bytes() == b"10.0"


@pytest.mark.usefixtures("stored_script")
@pytest.mark.skipif(os.name != "posix", reason="POSIX double-root spelling")
@pytest.mark.parametrize("legacy", [False, True])
def test_double_root_store(script, monkeypatch, legacy):
    """Equivalent absolute spellings must share plans and bundle exclusions."""
    from particula.remote import ComputeClient

    if legacy:
        monkeypatch.setattr(_plan, "_ALLOW_MISSING", None)
    files = script.parent / "files"
    root = script.parent / "runs"
    expected = ComputeClient(root)
    approved = approval(expected, script)
    for folder in (files, root):
        doubled = "/" + str(folder)
        alias = folder.with_suffix(".alias")
        alias.symlink_to(doubled, target_is_directory=True)
        for spelling in (Path(doubled), alias):
            if folder == root:
                client = ComputeClient(spelling)
                assert client.root == expected.root
                assert approval(client, script) == approved
            else:
                for store in (spelling, spelling / "runs"):
                    reply = ComputeClient(store).request("plan", job=script)
                    assert (
                        not reply["ok"] and reply["error"]["code"] == "invalid"
                    )
    assert not root.exists() and not (files / "runs").exists()
    alias_client = ComputeClient(root.with_suffix(".alias"))
    ref = _submit(alias_client, script)
    assert ref["state"] == "succeeded"
    for spelling in (root, "/" + str(root), root.with_suffix(".alias")):
        client = ComputeClient(spelling)
        found = client.request("lookup", submission_id="private-001")
        assert _ids(found["result"]) == _ids(ref)
        assert _submit(client, script) == ref


def _legacy_double_root(client, script, monkeypatch, state):
    """Create a reservation with the spelling used by the older resolver."""
    root = client.root
    doubled = "/" + str(root)
    legacy = {**_plan.identity(root), "endpoint": doubled}

    def interrupted(*args):
        if state == "unknown":
            raise KeyboardInterrupt
        return 1

    # Older resolvers kept the double slash in both approval and status.
    with monkeypatch.context() as old:
        old.setattr(_plan, "identity", lambda _: legacy)
        old.setattr(_local, "_preflight", lambda *_: None)
        old.setattr(_local, "_launch", interrupted)
        original = approval(client, script)
        if state == "unknown":
            with pytest.raises(KeyboardInterrupt):
                _submit(client, script)
        else:
            assert _submit(client, script)["error"] == "runner_failed"

    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    return original, legacy


@pytest.mark.skipif(os.name != "posix", reason="POSIX double-root spelling")
@pytest.mark.parametrize("state", ["unknown", "failed"])
def test_legacy_double_root_recovery(client, script, monkeypatch, state):
    """Read an older reservation without rebinding or relaunching it."""
    from particula.remote import ComputeClient

    root = client.root
    original, legacy = _legacy_double_root(client, script, monkeypatch, state)
    doubled = legacy["endpoint"]

    def snapshot():
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    key = {"submission_id": "private-001"}
    current = approval(client, script)
    assert current != original
    for bound in (client, ComputeClient(doubled)):
        ref = bound.request("lookup", **key)["result"]
        assert ref["plan_sha256"] == original
        assert bound.request("runs")["result"]["runs"] == [ref]
        status = bound.request("status", **_ids(ref))["result"]
        assert status["identity"] == legacy and status["state"] == state
        for approved in (original, current):
            reply = bound.request(
                "submit", job=script, plan_sha256=approved, trust_script=True
            )
            error = "unknown" if state == "unknown" else "runner_failed"
            assert not reply["ok"] and reply["error"]["code"] == error
            assert reply["result"] == {**ref, "state": state, "error": error}
    assert snapshot() == before
    for module, func in ((_plan, "_owner"), (_plan.platform, "node")):
        with monkeypatch.context() as changed:
            changed.setattr(module, func, lambda: "other")
            assert (
                client.request("lookup", **key)["error"]["code"] == "identity"
            )
    moved = root.rename(root.with_name("moved"))
    root.symlink_to(moved, target_is_directory=True)
    for bound in (client, ComputeClient(doubled)):
        assert bound.request("lookup", **key)["error"]["code"] == "identity"


@pytest.mark.skipif(os.name != "posix", reason="POSIX double-root spelling")
@pytest.mark.parametrize("state", ["unknown", "failed"])
@pytest.mark.parametrize("fault", ["missing", "corrupt", "success"])
def test_legacy_double_root_status(client, script, monkeypatch, state, fault):
    """Recover IDs independently of status without qualifying legacy outputs."""
    from particula.remote import ComputeClient, _evidence
    from particula.remote._records import read, write

    original, legacy = _legacy_double_root(client, script, monkeypatch, state)
    ref = client.request("lookup", submission_id="private-001")["result"]
    attempt = _attempt(client, ref)
    path = attempt / "status.json"
    if fault == "missing":
        path.unlink()
    elif fault == "corrupt":
        path.write_bytes(b"{")
    else:
        # Even internally consistent success evidence cannot authorize a copy.
        run = read(attempt.parents[1] / "compute-run.json")
        work = attempt / "work"
        (work / "result.txt").write_bytes(b"10.0")
        write(attempt / "outputs.json", _evidence.manifest(run, work))
        write(attempt / "receipt.json", _evidence.receipt(run, attempt))
        _evidence.verify(run, attempt)
        status = read(path)
        status.pop("error", None)
        status.update(
            state="succeeded",
            exit_status=0,
            finished_at=status["started_at"],
            elapsed_s=0.0,
        )
        write(path, status)
        assert _local._status(run, attempt)["state"] == "succeeded"

    def snapshot():
        return {
            p: p.read_bytes() for p in client.root.rglob("*") if p.is_file()
        }

    before = snapshot()
    expected = {**ref, "state": "unknown", "error": "integrity"}
    for bound in (client, ComputeClient(legacy["endpoint"])):
        if fault == "success":
            result = bound.request(
                "fetch", **_ids(ref), from_store=script.parent
            )
            assert result["error"]["code"] == "integrity"
        for approved in (original, approval(bound, script)):
            options = dict(job=script, plan_sha256=approved, trust_script=True)
            _check_unverifiable_status(bound, options, expected)
    assert snapshot() == before
    assert not (attempt.parents[1] / "copies").exists()


def _redirect_submission(monkeypatch, stage, level, root):
    """Replace one directory at a specific boundary of a real submission."""
    launch = _local._launch
    verify = _local.verify
    isolated = _local._isolated
    links = []

    def redirect(attempt):
        folder = {
            "root": root,
            "run": attempt.parents[1],
            "attempts": attempt.parent,
            "attempt": attempt,
            "work": attempt / "work",
        }[level]
        # Move verified data outside the store. For the child cases only
        # a literal workspace component changes under the run.
        parent = root.parent if stage == "verified" else folder.parent
        moved = folder.rename(parent / ("archived-" + level))
        folder.symlink_to(moved, target_is_directory=True)
        links.append((folder, moved))

    def around_launch(run, attempt, trusted):
        if stage == "launch":
            redirect(attempt)
        code = launch(run, attempt, trusted)
        if stage in ("exit", "failed", "timeout"):
            assert code == (7 if stage == "failed" else 0)
            redirect(attempt)
        if stage == "timeout":
            raise subprocess.TimeoutExpired("script", 1)
        return code

    def before_child(run, action, *args, **options):
        # Redirect after the parent has checked and opened the log.
        if "cwd" in options and (
            (stage == "child" and action.startswith("main("))
            or (stage == "finalizer" and action.startswith("finalize_script("))
        ):
            redirect(options["cwd"].parent)
        return isolated(run, action, *args, **options)

    def after_verify(run, attempt):
        outputs = verify(run, attempt)
        if stage == "verified":
            redirect(attempt)
        return outputs

    monkeypatch.setattr(_local, "_launch", around_launch)
    monkeypatch.setattr(_local, "_isolated", before_child)
    monkeypatch.setattr(_local, "verify", after_verify)
    return links


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    ("stage", "level"),
    [
        ("exit", "root"),
        ("failed", "root"),
        ("timeout", "root"),
        ("verified", "root"),
        ("verified", "run"),
        ("verified", "attempts"),
        ("verified", "attempt"),
        ("failed", "attempt"),
        ("timeout", "attempts"),
        ("launch", "attempts"),
        ("launch", "work"),
        ("child", "attempts"),
        ("child", "work"),
        ("finalizer", "work"),
    ],
)
def test_redirect_during_submission(client, script, monkeypatch, stage, level):
    """Never launch or publish through a redirected workspace."""
    if stage == "failed":
        source = script.parent / "files/scale.py"
        source.write_text(source.read_text() + "\nraise SystemExit(7)\n")
        job = json.loads(script.read_bytes())
        job["entry_point"] = spec(source, "python")
        script.write_text(json.dumps(job))
    root = client.root
    links = _redirect_submission(monkeypatch, stage, level, root)
    options = dict(
        job=script, trust_script=True, plan_sha256=approval(client, script)
    )
    reply = client.request("submit", **options)
    assert not reply["ok"] and reply["error"]["code"] == "identity"
    ref = reply["result"]
    assert ref["state"] == "unknown"
    [(folder, moved)] = links
    folder.unlink()
    moved.rename(folder)
    path = root / ref["run_id"]
    attempt = _attempt(client, ref)
    if stage == "launch":
        assert not (attempt / "log.txt").exists()
    if stage in ("launch", "child"):
        assert not (attempt / "work/result.txt").exists()
    if stage == "finalizer":
        assert (attempt / "work/result.txt").read_bytes() == b"10.0"
    assert not (path / "copies.json").exists()
    for name in ("receipt.json", "outputs.json"):
        assert (attempt / name).exists() == (stage == "verified")
    assert (
        json.loads((attempt / "status.json").read_bytes())["state"] == "unknown"
    )

    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    ids = _ids(ref)
    assert (
        _ids(client.request("lookup", submission_id="private-001")["result"])
        == ids
    )
    assert client.request("status", **ids)["result"]["state"] == "unknown"
    for operation in ("outputs", "fetch"):
        assert (
            client.request(operation, **ids)["error"]["code"] == "unavailable"
        )
    duplicate = client.request("submit", **options)
    assert not duplicate["ok"] and duplicate["error"]["code"] == "unknown"
    assert _ids(duplicate["result"]) == ids


def test_finalizer_rejects_moved_store(client, script, monkeypatch):
    """The receipt writer must itself bind the workspace to the reservation."""
    from particula.remote import _runner
    from particula.remote._records import ComputeError, digest, read

    ref = _submit(client, script)
    moved = client.root.rename(client.root.with_name("moved"))
    path = moved / ref["run_id"]
    attempt = path / "attempts" / ref["attempt"]
    for name in ("outputs.json", "receipt.json"):
        (attempt / name).unlink()
    run = read(path / "compute-run.json")
    monkeypatch.chdir(attempt / "work")
    with pytest.raises(ComputeError) as exc:
        _runner.finalize_script(digest(run))
    assert exc.value.code == "identity"
    assert not (attempt / "outputs.json").exists()
    assert not (attempt / "receipt.json").exists()


@pytest.mark.parametrize("marker", ["compute-run.json", "attempts"])
def test_dangling_reservation_marker(client, marker):
    """A dangling marker identifies a damaged run, even by itself."""
    submission = "private-001"
    path = client.root / _local.run_id(submission)
    path.mkdir(parents=True)
    assert client.request("runs")["result"]["runs"] == []
    link = path / marker
    link.symlink_to("missing", target_is_directory=marker == "attempts")
    for reply in (
        client.request("lookup", submission_id=submission),
        client.request("runs"),
    ):
        assert not reply["ok"] and reply["error"]["code"] == "integrity"
    assert link.is_symlink() and not link.exists()


def test_interrupted_attempt_binding(client, script, monkeypatch):
    """Unknown attempts remain discoverable only with an intact reservation."""
    from uuid import uuid4

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(_local, "_launch", interrupt)
    options = dict(
        job=script, trust_script=True, plan_sha256=approval(client, script)
    )
    with pytest.raises(KeyboardInterrupt):
        client.request("submit", **options)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    key = {"submission_id": "private-001"}
    # Ignore temporary and unrelated entries without hiding damaged runs.
    (client.root / "temporary" / "attempts").mkdir(parents=True)
    (client.root / ("x" * 64) / "attempts").mkdir(parents=True)
    (client.root / ("a" * 64)).mkdir()
    ref = client.request("lookup", **key)["result"]
    assert client.request("runs")["result"]["runs"] == [ref]
    attempt = _attempt(client, ref)
    record = attempt.parents[1] / "compute-run.json"
    original = record.read_bytes()
    status = (attempt / "status.json").read_bytes()
    assert json.loads(status)["state"] == "unknown"

    def reject():
        before = record.read_bytes() if record.exists() else None
        for operation, args in (
            ("lookup", key),
            ("runs", {}),
            ("status", _ids(ref)),
            ("submit", options),
        ):
            reply = client.request(operation, **args)
            assert not reply["ok"] and reply["error"]["code"] == "integrity"
            assert "result" not in reply
        if before is None:
            assert not record.exists()
        else:
            assert record.read_bytes() == before

    for data in (original[:50], b"[" * 20000 + b"]" * 20000):
        record.write_bytes(data)
        reject()
    record.unlink()
    reject()
    for change in (
        {"attempt": None},
        {"attempt": "../outside"},
        {"attempt": uuid4().hex},
        {"parent_attempt": uuid4().hex},
    ):
        record.write_text(json.dumps({**json.loads(original), **change}))
        reject()
    invalid = attempt.rename(attempt.with_name("not-a-uuid"))
    record.write_text(
        json.dumps({**json.loads(original), "attempt": invalid.name})
    )
    reject()
    record.write_bytes(original)
    attempt.symlink_to(invalid, target_is_directory=True)
    reject()
    attempt.unlink()
    invalid.rename(attempt)
    assert (attempt / "status.json").read_bytes() == status
    assert client.request("lookup", **key)["result"] == ref
    assert client.request("runs")["result"]["runs"] == [ref]
