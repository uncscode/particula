"""Exercise Windows recovery boundaries, including on POSIX test hosts."""

import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from particula.remote import _local, _plan
from particula.remote._records import ComputeError
from particula.remote.tests.local_test import _attempt, _ids, _submit
from particula.remote.tests.local_test import _plan as approval


def _info(file_id, attributes=0):
    return SimpleNamespace(
        st_dev=1,
        st_ino=file_id,
        st_file_attributes=attributes,
        st_mode=stat.S_IFDIR,
    )


@pytest.mark.parametrize(
    ("state", "endpoint"),
    [
        ("unknown", r"C:\cases\runs"),
        ("failed", r"C:\cases\runs"),
        ("succeeded", r"C:\cases\runs"),
        ("unknown", r"\\?\C:\Cases\Runs"),
        ("succeeded", r"\\?\C:\cases\runs"),
    ],
)
def test_legacy_windows_recovery(client, script, monkeypatch, state, endpoint):
    """Recover real v1 records without changing their identity or approval."""
    legacy = {**_plan.identity(client.root), "endpoint": endpoint}
    current = {**legacy, "endpoint": r"C:\Cases\Runs"}
    with monkeypatch.context() as old:
        # Use the same legacy spelling in the supervisor and isolated runner.
        old.setattr(_plan, "identity", lambda _: legacy)
        old.setattr(
            _local,
            "_BOOTSTRAP",
            _local._BOOTSTRAP
            + "from particula.remote import _plan\n"
            + f"_plan.identity = lambda _: {legacy!r}\n",
        )
        original = approval(client, script)
        if state == "unknown":
            old.setattr(_local, "_launch", Mock(side_effect=KeyboardInterrupt))
            with pytest.raises(KeyboardInterrupt):
                _submit(client, script)
        else:
            if state == "failed":
                old.setattr(_local, "_launch", lambda *_: 1)
            assert _submit(client, script)["state"] == state

    def snapshot():
        return {
            p: p.read_bytes() for p in client.root.rglob("*") if p.is_file()
        }

    before = snapshot()
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    monkeypatch.setattr(_local, "identity", lambda _: current)
    monkeypatch.setattr(_plan, "identity", lambda _: current)
    windows = SimpleNamespace(name="nt", path=os.path, lstat=lambda _: _info(5))
    monkeypatch.setattr(_local, "os", windows)
    key = {"submission_id": "private-001"}
    ref = client.request("lookup", **key)["result"]
    assert ref["plan_sha256"] == original
    assert client.request("runs")["result"]["runs"] == [ref]
    status = client.request("status", **_ids(ref))["result"]
    assert status["identity"] == legacy and status["state"] == state
    for approved in (original, approval(client, script)):
        reply = client.request(
            "submit", job=script, plan_sha256=approved, trust_script=True
        )
        assert reply["ok"] == (state == "succeeded")
        assert reply["result"]["state"] == state
        assert _ids(reply["result"]) == _ids(ref)
    if state == "succeeded":
        assert client.request("outputs", **_ids(ref))["ok"]
    assert snapshot() == before
    if state == "succeeded":
        assert client.request("fetch", **_ids(ref))["ok"]

    # This exception is only for reading. It never authorizes publication.
    run = {**ref, "identity": legacy}
    with pytest.raises(ComputeError, match="workspace identity"):
        _plan.check_workspace(run, _attempt(client, ref) / "work")
    windows.lstat = Mock(side_effect=AssertionError("unexpected path probe"))
    for field in ("host", "owner", "target", "endpoint"):
        changed = {**current, field: "different"}
        monkeypatch.setattr(_local, "identity", lambda _, ident=changed: ident)
        assert client.request("lookup", **key)["error"]["code"] == "identity"


@pytest.mark.parametrize(
    "other",
    [
        _info(6),
        _info(5, stat.FILE_ATTRIBUTE_REPARSE_POINT),
        _info(5, None),
        _info(0),
        FileNotFoundError(),
    ],
)
@pytest.mark.parametrize("endpoint", [r"C:\cases\runs", r"\\?\C:\cases\runs"])
def test_distinct_windows_ancestor(monkeypatch, other, endpoint):
    """Stop at the first different, redirected or unverifiable component."""
    current = {"endpoint": r"C:\Cases\Runs"}
    retained = {"endpoint": endpoint}

    def inspect(path):
        assert path.name in ("Cases", "cases")
        if path.name == "Cases":
            return _info(5)
        if isinstance(other, OSError):
            raise other
        return other

    windows = SimpleNamespace(name="nt", path=os.path, lstat=inspect)
    monkeypatch.setattr(_local, "os", windows)
    assert not _local._legacy_windows_store(retained, current)


def test_windows_nonlocal_and_alias_paths(monkeypatch):
    """Do not probe a UNC, device, relative or unrelated recorded path."""
    probe = Mock(side_effect=AssertionError("unexpected path probe"))
    windows = SimpleNamespace(name="nt", path=os.path, lstat=probe)
    monkeypatch.setattr(_local, "os", windows)
    for endpoint in (
        r"\\host\share\Runs",
        r"\\?\C:\Runs",
        r"C:Runs",
        r"\Runs",
        "Runs",
    ):
        assert not _local._legacy_windows_store(
            {"endpoint": endpoint.lower()}, {"endpoint": endpoint}
        )
    # Matching the exact extended drive spelling needs no filesystem probe.
    assert _local._legacy_windows_store(
        {"endpoint": r"\\?\C:\Runs"}, {"endpoint": r"C:\Runs"}
    )
    for endpoint in (
        r"C:\tmp\..\runs",
        r"C:\alias",
        r"D:\runs",
        r"\\?\C:\alias",
        r"\\?\D:\Runs",
        r"\\?\C:Runs",
        r"\\?\C:\tmp\..\Runs",
        r"\\?\C:\.\Runs",
        r"\\?\C:\\Runs",
        r"\\?\C:\Runs.",
        r"\\?\C:/Runs",
        r"\\?\UNC\host\share\Runs",
        r"\\?\GLOBALROOT\Device\Runs",
        r"\\.\C:\Runs",
        r"\??\C:\Runs",
        r"\\?\\\?\C:\Runs",
        None,
    ):
        assert not _local._legacy_windows_store(
            {"endpoint": endpoint}, {"endpoint": r"C:\Runs"}
        )
    windows.name = "posix"
    assert not _local._legacy_windows_store(
        {"endpoint": r"C:\runs"}, {"endpoint": r"C:\Runs"}
    )


@pytest.mark.parametrize(
    "level", ["run", "attempts", "attempt", "work", "copies", "copy", "files"]
)
def test_compute_junction(client, script, monkeypatch, level):
    """Reject junctions even if their target contains all expected bytes."""
    ref = _submit(client, script)
    ids = _ids(ref)
    assert client.request("fetch", **ids)["ok"]
    attempt = _attempt(client, ref)
    run = attempt.parents[1]
    copies = run / "copies"
    junction = {
        "run": run,
        "attempts": attempt.parent,
        "attempt": attempt,
        "work": attempt / "work",
        "copies": copies,
        "copy": copies / attempt.name,
        "files": script.parent / "files",
    }[level]
    monkeypatch.setattr(Path, "is_junction", lambda self: self == junction)
    if level == "files":
        reply = client.request("plan", job=script)
        assert reply["error"]["code"] == "invalid"
        return
    if level in ("run", "attempts", "attempt"):
        assert client.request("runs")["error"]["code"] == "integrity"
    reply = client.request("fetch", **ids)
    assert reply["error"]["code"] == "integrity"
