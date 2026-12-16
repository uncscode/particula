"""Exercise Windows recovery boundaries, including on POSIX test hosts."""

import errno
import json
import ntpath
import os
import stat
import sys
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from particula.remote import ComputeClient, _local, _plan, _records
from particula.remote import client as client_api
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


@pytest.mark.parametrize("extended_store", [True, False])
def test_windows_bundle_suffix(monkeypatch, extended_store):
    """An unusual suffix cannot hide that a store lies inside the bundle."""
    prefix = "\\\\?\\"
    store_prefix, files_prefix = (
        (prefix, "") if extended_store else ("", prefix)
    )
    files = PureWindowsPath(files_prefix + r"C:\case\files")
    monkeypatch.setattr(_plan, "resolve_store", lambda root: root)
    monkeypatch.setattr(PureWindowsPath, "resolve", lambda p: p, raising=False)
    for suffix in ("runs", "runs.", "runs ", "NUL", r"runs.\nested"):
        store = PureWindowsPath(store_prefix + r"C:\case\files") / suffix
        with pytest.raises(ComputeError, match="outside"):
            _plan.check_store(store, files)
    _plan.check_store(
        PureWindowsPath(store_prefix + r"C:\case\files2\runs."), files
    )
    _plan.check_store(
        PureWindowsPath(store_prefix + r"D:\case\files\runs."), files
    )


def test_current_dos_device(monkeypatch):
    """A stale mapping after the first NUL never authorizes recovery."""

    def query(drive, buffer, size):
        assert size == len(buffer)
        value = "\\??\\C:\\case\0\\??\\C:\\prior\0\0"
        buffer[: len(value)] = value
        return len(value) if drive == "R:" else 0

    dll = SimpleNamespace(QueryDosDeviceW=query)
    monkeypatch.setattr(_local.ctypes, "WinDLL", lambda _: dll, raising=False)
    assert _local._dos_device("R:") == r"\??\C:\case"
    assert _local._dos_device("S:") is None


@pytest.mark.parametrize(
    ("alias", "root"),
    [(r"R:\runs", r"C:\case\runs"), (r"R:\RUNSTO~1", r"C:\case\Run Store")],
)
def test_subst_recovery(client, script, monkeypatch, alias, root):
    """Recover an interrupted alias only through the same current mapping."""
    legacy = {**_plan.identity(client.root), "endpoint": alias}
    current = {**legacy, "endpoint": root}
    with monkeypatch.context() as old:
        old.setattr(_plan, "identity", lambda _: legacy)
        old.setattr(
            _local,
            "_BOOTSTRAP",
            _local._BOOTSTRAP
            + "from particula.remote import _plan\n"
            + f"_plan.identity = lambda _: {legacy!r}\n",
        )
        old.setattr(_local, "_launch", Mock(side_effect=KeyboardInterrupt))
        original = approval(client, script)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script)

    def snapshot():
        return {
            p: p.read_bytes() for p in client.root.rglob("*") if p.is_file()
        }

    before = snapshot()
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    monkeypatch.setattr(_local, "identity", lambda _: current)
    monkeypatch.setattr(_plan, "identity", lambda _: current)
    monkeypatch.setattr(client_api, "resolve_store", lambda _: client.root)
    windows = SimpleNamespace(name="nt", path=os.path, lstat=lambda _: _info(7))
    monkeypatch.setattr(_local, "os", windows)
    mapping = {"R:": r"\??\C:\case", "C:": r"\Device\HarddiskVolume1"}
    query = Mock(side_effect=mapping.get)
    monkeypatch.setattr(_local, "_dos_device", query)
    short = Mock(return_value=r"C:\case\RUNSTO~1")
    monkeypatch.setattr(_local, "_windows_short_path", short)
    key = {"submission_id": "private-001"}
    for spelling in (
        current["endpoint"],
        r"S:\runs",
        r"R:\other",
        alias.replace("\\", "/./"),
        alias.replace("\\", "//"),
        alias.lower(),
    ):
        assert (
            ComputeClient(spelling).request("lookup", **key)["error"]["code"]
            == "identity"
        )
    query.assert_not_called()
    recovered = ComputeClient(alias)
    for field in ("owner", "host", "target"):
        assert not _local._legacy_windows_store(
            {**legacy, field: "different"}, current, alias
        )
    query.assert_not_called()
    ref = recovered.request("lookup", **key)["result"]
    for spelling in (alias.replace("\\", "/"), alias + "\\"):
        assert ComputeClient(spelling).request("lookup", **key)["result"] == ref
        assert not _local._legacy_windows_store(
            {**legacy, "endpoint": spelling}, current, alias
        )
    assert recovered.request("runs")["result"]["runs"] == [ref]
    assert (
        recovered.request("status", **_ids(ref))["result"]["state"] == "unknown"
    )
    for approved in (original, approval(recovered, script)):
        reply = recovered.request(
            "submit", job=script, plan_sha256=approved, trust_script=True
        )
        assert reply["error"]["code"] == "unknown"
        assert _ids(reply["result"]) == _ids(ref)
    assert {call.args[0] for call in query.call_args_list} == {"C:", "R:"}
    assert short.called is ("~" in alias)
    assert all(call.args == (root,) for call in short.call_args_list)
    with pytest.raises(ComputeError, match="workspace identity"):
        _plan.check_workspace(
            {**ref, "identity": legacy}, _attempt(client, ref) / "work"
        )
    windows.lstat = lambda path: _info(8 if path.drive == "R:" else 7)
    assert recovered.request("lookup", **key)["error"]["code"] == "identity"

    def redirected(path):
        assert path.name == "case"
        return _info(7, stat.FILE_ATTRIBUTE_REPARSE_POINT)

    windows.lstat = redirected
    assert recovered.request("lookup", **key)["error"]["code"] == "identity"
    windows.lstat = Mock(side_effect=AssertionError("unexpected path probe"))
    short.reset_mock()
    mapping["C:"] = r"\Device\Mup\server\share"
    assert recovered.request("lookup", **key)["error"]["code"] == "identity"
    short.assert_not_called()
    mapping["C:"] = r"\Device\HarddiskVolume1"
    for target in (
        None,
        r"\??\C:\other",
        r"\??\UNC\host\share",
        r"\??\\\?\C:\case",
        r"\??\C:\other\..\case",
        r"\Device\Mup",
        r"\??\D:\case",
    ):
        mapping["R:"] = target
        assert recovered.request("lookup", **key)["error"]["code"] == "identity"
        reply = recovered.request(
            "submit", job=script, plan_sha256=original, trust_script=True
        )
        assert reply["error"]["code"] == "identity" and "result" not in reply
    assert before == snapshot()


def test_subst_root_separators(monkeypatch):
    """Keep the drive root and leave non-ordinary caller paths strict."""
    monkeypatch.setattr(_local, "os", SimpleNamespace(name="nt"))
    root = PureWindowsPath(r"C:\case")
    for spelling in ("R:/", "R:\\", "R://"):
        assert _local.configured_alias(spelling, root) == "R:\\"
    for spelling in (
        "R:",
        "R:run/",
        "R:/../runs/",
        r"\\?\R:/runs",
        r"\\.\R:/runs",
    ):
        assert _local.configured_alias(spelling, root) is None


def test_subst_short_name_checks(monkeypatch):
    """Check the mapped short component before reaching the caller's drive."""
    root = r"C:\case\Run Store"
    mapping = {"R:": r"\??\C:\case", "C:": r"\Device\HarddiskVolume1"}
    monkeypatch.setattr(_local, "_dos_device", mapping.get)
    short = Mock(return_value=r"C:\case\RUNSTO~1")
    monkeypatch.setattr(_local, "_windows_short_path", short)
    probe = Mock(side_effect=AssertionError("unexpected path probe"))
    windows = SimpleNamespace(name="nt", path=os.path, lstat=probe)
    monkeypatch.setattr(_local, "os", windows)
    assert not _local._subst_store(r"R:\RUNSTO~2", root)
    short.assert_called_once_with(root)
    for other in (
        _info(0),
        _info(6),
        _info(5, stat.FILE_ATTRIBUTE_REPARSE_POINT),
    ):
        windows.lstat = Mock(side_effect=[_info(1), _info(1), _info(5), other])
        assert not _local._subst_store(r"R:\RUNSTO~1", root)
        windows.lstat.assert_called_with(PureWindowsPath(short.return_value))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("prefix", ["", "\\\\?\\"])
@pytest.mark.parametrize("target_prefix", ["", "\\\\?\\"])
def test_windows_junction_parent(monkeypatch, native, prefix, target_prefix):
    """Expand a junction before '..' and keep only a caller's drive prefix."""

    class Drive(PureWindowsPath):
        def absolute(self):
            return self

        def lstat(self):
            return _info(5)

        def is_junction(self):
            return self.name == "alias"

        def readlink(self):
            return Drive(target_prefix + r"C:\archive\child")

        def resolve(self):
            return self

        def iterdir(self):
            raise FileNotFoundError

    strictness = object() if native else None

    def realpath(path, *, strict=None):
        assert strict is strictness
        return ntpath.normpath(path)

    windows = SimpleNamespace(
        name="nt", path=SimpleNamespace(realpath=realpath)
    )
    monkeypatch.setattr(_plan, "_ALLOW_MISSING", strictness)
    monkeypatch.setattr(_plan, "os", windows)
    monkeypatch.setattr(_plan, "Path", Drive)
    selected = ComputeClient(prefix + r"C:\case\alias\..\runs")
    assert str(selected.root) == prefix + r"C:\archive\runs"
    _plan.check_store(selected.root, Drive(r"C:\case"))
    with pytest.raises(ComputeError, match="outside"):
        _plan.check_store(selected.root, Drive(r"C:\archive"))


def _simulate_windows(patch, native):
    """Model the Windows lexical collapse using real local directories."""

    def realpath(path, *, strict=None):
        assert strict is _plan._ALLOW_MISSING
        return os.path.normpath(path)

    patch.setattr(_plan, "_ALLOW_MISSING", object() if native else None)
    windows = SimpleNamespace(
        name="nt", path=SimpleNamespace(realpath=realpath)
    )
    patch.setattr(_plan, "os", windows)


@pytest.mark.usefixtures("stored_script")
@pytest.mark.parametrize("native", [False, True])
def test_windows_ordered_recovery(tmp_path, script, monkeypatch, native):
    """Simulate Windows realpath collapsing '..' before opening a link."""
    archive = tmp_path / "archive"
    child = archive / "child"
    child.mkdir(parents=True)
    case = tmp_path / "case"
    case.mkdir()
    link = case / "alias"
    link.symlink_to(child, target_is_directory=True)
    original = ComputeClient(archive / "runs")
    ref = _submit(original, script)
    with monkeypatch.context() as windows:
        _simulate_windows(windows, native)
        recovered = ComputeClient(link / ".." / "runs")
    assert recovered.root == original.root
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    assert _submit(recovered, script) == ref
    previous = case / "runs"
    assert not previous.exists()
    previous.write_bytes(b"ordinary file")
    with monkeypatch.context() as windows:
        _simulate_windows(windows, native)
        recovered = ComputeClient(link / ".." / "runs")
    assert recovered.root == original.root
    assert _submit(recovered, script) == ref
    assert previous.read_bytes() == b"ordinary file"
    previous.unlink()
    # A second spelling of the same store is not a competing reservation.
    previous.symlink_to(original.root, target_is_directory=True)
    with monkeypatch.context() as windows:
        _simulate_windows(windows, native)
        assert ComputeClient(link / ".." / "runs").root == original.root


@pytest.mark.usefixtures("stored_script")
@pytest.mark.parametrize("native", [False, True])
def test_windows_ambiguous_store(tmp_path, script, monkeypatch, capsys, native):
    """Require explicit paths when a prior lexical store has a reservation."""
    from particula.remote.__main__ import main

    child = tmp_path / "archive" / "child"
    child.mkdir(parents=True)
    link = tmp_path / "alias"
    link.symlink_to(child, target_is_directory=True)
    selected = link / ".." / "runs"
    lexical = tmp_path / "runs"
    ordered = child.parent / "runs"
    prior = ComputeClient(lexical)
    ref = _submit(prior, script)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    with monkeypatch.context() as windows:
        _simulate_windows(windows, native)
        with pytest.raises(OSError, match="canonical"):
            ComputeClient(selected)
        windows.setattr(
            sys, "argv", ["compute", "runs", "--root", str(selected)]
        )
        assert main() == 1
        response = capsys.readouterr()
        assert not response.err and str(tmp_path) not in response.out
        error = json.loads(response.out)["error"]
        assert error["code"] == "local_io" and "canonical" in error["message"]
        assert not ordered.exists()
        recovered = ComputeClient(lexical)
        assert ComputeClient(ordered).root == ordered
        ordered.mkdir()
        with pytest.raises(OSError, match="canonical"):
            ComputeClient(selected)
    assert _submit(recovered, script) == ref
    assert not list(ordered.iterdir())


@pytest.mark.parametrize("native", [False, True])
def test_windows_previous_markers(tmp_path, monkeypatch, native):
    """Ignore unrelated entries but catch damaged or dangling reservations."""
    child = tmp_path / "archive" / "child"
    child.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(child, target_is_directory=True)
    selected = alias / ".." / "runs"
    previous = tmp_path / "runs"
    run = previous / ("a" * 64)
    run.mkdir(parents=True)
    (previous / "compute-run.json").touch()
    _simulate_windows(monkeypatch, native)
    assert ComputeClient(selected).root == child.parent / "runs"
    for marker in ("attempts", "compute-run.json"):
        link = run / marker
        link.symlink_to("missing")
        with pytest.raises(OSError, match="canonical"):
            ComputeClient(selected)
        link.unlink()
    monkeypatch.setattr(Path, "iterdir", Mock(side_effect=PermissionError))
    with pytest.raises(PermissionError):
        ComputeClient(selected)


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX mode bits")
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("blocked", ["root", "run"])
def test_store_scan_permission(tmp_path, monkeypatch, capsys, native, blocked):
    """An unreadable store or unsearchable run must never look empty."""
    from particula.remote.__main__ import main

    child = tmp_path / "archive" / "child"
    child.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(child, target_is_directory=True)
    selected = alias / ".." / "runs"
    previous = tmp_path / "runs"
    client = ComputeClient(previous)
    assert client.request("runs")["result"]["runs"] == []
    assert not previous.exists()
    run = previous / ("a" * 64)
    run.mkdir(parents=True)
    (run / "compute-run.json").touch()
    denied = previous if blocked == "root" else run
    _simulate_windows(monkeypatch, native)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("launch"))
    denied.chmod(0)
    try:
        if os.access(denied, os.R_OK | os.X_OK):
            pytest.skip("Account bypasses directory permissions")
        reply = client.request("runs")
        assert reply["error"]["code"] == "local_io" and "result" not in reply
        assert str(tmp_path) not in json.dumps(reply)
        with pytest.raises(PermissionError):
            ComputeClient(selected)
        for root, operation in ((previous, "runs"), (selected, "submit")):
            monkeypatch.setattr(
                sys, "argv", ["compute", operation, "--root", str(root)]
            )
            assert main() == 1
            response = capsys.readouterr()
            assert not response.err and str(tmp_path) not in response.out
            assert json.loads(response.out)["error"]["code"] == "local_io"
    finally:
        denied.chmod(0o700)
    assert not (child.parent / "runs").exists()
    with pytest.raises(_plan.AmbiguousStoreError):
        ComputeClient(selected)


def test_run_marker_links(tmp_path, monkeypatch):
    """Recognize a dangling run link or junction without probing children."""
    link = tmp_path / ("a" * 64)
    link.symlink_to("missing", target_is_directory=True)
    assert list(_records.run_entries(tmp_path)) == [link]
    monkeypatch.setattr(_records, "sys", SimpleNamespace(platform="win32"))
    tag = 0xA0000003
    monkeypatch.setattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", tag, raising=False)
    junction = Mock()
    junction.lstat.return_value = SimpleNamespace(
        st_mode=stat.S_IFDIR, st_reparse_tag=tag
    )
    assert _records.has_run_marker(junction)


@pytest.mark.parametrize("marker", ["", "compute-run.json", "attempts"])
def test_store_marker_io_error(client, monkeypatch, marker):
    """Propagate non-missing probe errors, including on the second marker."""
    run = client.root / ("b" * 64)
    run.mkdir(parents=True)
    (client.root / ("a" * 64)).touch()
    assert client.request("runs")["result"]["runs"] == []
    lstat = Path.lstat

    def fail(path):
        if path == run / marker:
            raise OSError(errno.EIO, "private failure", str(path))
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", fail)
    reply = client.request("runs")
    assert reply["error"]["code"] == "local_io" and "result" not in reply
    assert "private failure" not in json.dumps(reply)
    with pytest.raises(OSError) as error:
        _plan._check_previous_store(client.root, client.root.parent)
    assert error.value.errno == errno.EIO


def test_windows_parent_strict_error(tmp_path, monkeypatch):
    """Forward native strictness for the ordered endpoint and propagate I/O."""
    child = tmp_path / "archive" / "child"
    child.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(child, target_is_directory=True)
    _simulate_windows(monkeypatch, True)
    realpath = Mock(side_effect=PermissionError)
    monkeypatch.setattr(_plan.os.path, "realpath", realpath)
    with pytest.raises(PermissionError):
        ComputeClient(alias / ".." / "runs")
    realpath.assert_called_once_with(
        child.parent / "runs", strict=_plan._ALLOW_MISSING
    )


@pytest.mark.parametrize("result", ["success", "unavailable", "too small"])
def test_windows_short_path(monkeypatch, result):
    """Do not accept a partial or unavailable DOS name from Windows."""
    root = r"C:\Long Directory\Runs"
    short = r"C:\LONGDI~1\Runs"

    def query(path, buffer, size):
        assert path == root and size == len(buffer)
        buffer.value = short
        return {"success": len(short), "unavailable": 0, "too small": size + 1}[
            result
        ]

    dll = SimpleNamespace(GetShortPathNameW=query)
    monkeypatch.setattr(_local.ctypes, "WinDLL", lambda _: dll, raising=False)
    assert _local._windows_short_path(root) == (
        short if result == "success" else None
    )


@pytest.mark.remote_integration
@pytest.mark.parametrize("prefix", ["", "\\\\?\\"], ids=["drive", "extended"])
@pytest.mark.parametrize(
    ("state", "endpoint"),
    [
        ("unknown", r"C:\long directory\output runs"),
        ("failed", r"C:\long directory\output runs"),
        ("succeeded", r"C:\long directory\output runs"),
        ("unknown", r"\\?\c:\Long Directory\Output Runs"),
        ("succeeded", r"\\?\C:\long directory\output runs"),
        ("unknown", r"C:\LONGDI~1\output runs"),
        ("unknown", r"\\?\C:\LONGDI~1\Output Runs"),
        ("failed", r"C:\Long Directory\OUTPUT~1"),
        ("succeeded", r"\\?\c:\longdi~1\OUTPUT~1"),
    ],
)
def test_legacy_windows_recovery(
    client, script, monkeypatch, state, endpoint, prefix
):
    """Recover real v1 records without changing their identity or approval."""
    legacy = {**_plan.identity(client.root), "endpoint": endpoint}
    current = {**legacy, "endpoint": prefix + r"C:\Long Directory\Output Runs"}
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

    def inspect(path):
        assert path.anchor == prefix + "C:\\"
        return _info(5)

    windows = SimpleNamespace(name="nt", path=os.path, lstat=inspect)
    monkeypatch.setattr(_local, "os", windows)

    def short_path(root):
        assert root == current["endpoint"]
        return prefix + r"C:\LONGDI~1\OUTPUT~1"

    monkeypatch.setattr(_local, "_windows_short_path", short_path)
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
@pytest.mark.parametrize(
    "endpoint",
    [
        r"C:\long directory\runs",
        r"\\?\C:\long directory\runs",
        r"C:\LONGDI~1\Runs",
    ],
)
def test_distinct_windows_ancestor(monkeypatch, other, endpoint):
    """Stop at the first different, redirected or unverifiable component."""
    current = {"endpoint": r"C:\Long Directory\Runs"}
    retained = {"endpoint": endpoint}

    def inspect(path):
        assert path.name in ("Long Directory", "long directory", "LONGDI~1")
        if path.name == "Long Directory":
            return _info(5)
        if isinstance(other, OSError):
            raise other
        return other

    windows = SimpleNamespace(name="nt", path=os.path, lstat=inspect)
    monkeypatch.setattr(_local, "os", windows)
    monkeypatch.setattr(
        _local, "_windows_short_path", lambda _: r"C:\LONGDI~1\Runs"
    )
    assert not _local._legacy_windows_store(retained, current)


@pytest.mark.parametrize("prefix", ["", "\\\\?\\"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("same", [False, True])
def test_windows_ordinal_case(monkeypatch, prefix, mixed, same):
    """Final sigma can match capital sigma only with matching directory IDs."""
    current = {"endpoint": prefix + r"C:\Long Directory\ςRuns"}
    parent = "LONGDI~1" if mixed else "Long Directory"
    retained = {"endpoint": f"C:\\{parent}\\ΣRuns"}
    short = Mock(return_value=r"C:\LONGDI~1\RUNS~1" if mixed else None)
    monkeypatch.setattr(_local, "_windows_short_path", short)

    def compare(left, nleft, right, nright, ignore_case):
        assert (nleft, nright, ignore_case) == (-1, -1, 1)
        return 2 if {left, right} == {"ΣRuns", "ςRuns"} else 1

    dll = SimpleNamespace(CompareStringOrdinal=compare)
    monkeypatch.setattr(_local.ctypes, "WinDLL", lambda _: dll, raising=False)
    inspected = []

    def inspect(path):
        assert path.anchor == prefix + "C:\\"
        inspected.append(path.name)
        return _info(6 if path.name == "ΣRuns" and not same else 5)

    windows = SimpleNamespace(name="nt", path=os.path, lstat=inspect)
    monkeypatch.setattr(_local, "os", windows)
    assert _local._legacy_windows_store(retained, current) is same
    assert inspected == (["Long Directory", "LONGDI~1"] if mixed else []) + [
        "ςRuns",
        "ΣRuns",
    ]
    assert short.called is mixed


def test_windows_ordinal_rejection(monkeypatch):
    """Do not probe near matches or names Windows could not compare."""
    probe = Mock(side_effect=AssertionError("unexpected path probe"))
    windows = SimpleNamespace(name="nt", path=os.path, lstat=probe)
    monkeypatch.setattr(_local, "os", windows)
    monkeypatch.setattr(_local, "_windows_short_path", lambda _: None)
    dll = SimpleNamespace(CompareStringOrdinal=Mock())
    monkeypatch.setattr(_local.ctypes, "WinDLL", lambda _: dll, raising=False)
    for result in (0, 1, 3):
        dll.CompareStringOrdinal.return_value = result
        assert not _local._legacy_windows_store(
            {"endpoint": r"C:\Straße"}, {"endpoint": r"C:\Strasse"}
        )


def test_unverified_short_names(monkeypatch):
    """Only aligned short names from the bound drive may reach lstat."""
    probe = Mock(side_effect=AssertionError("unexpected path probe"))
    windows = SimpleNamespace(name="nt", path=os.path, lstat=probe)
    monkeypatch.setattr(_local, "os", windows)
    current = {"endpoint": r"C:\Long Directory\Output Runs"}
    short = Mock(return_value=r"C:\LONGDI~1\OUTPUT~1")
    monkeypatch.setattr(_local, "_windows_short_path", short)
    for endpoint in (
        r"C:\LONGDI~2\OUTPUT~1",
        r"C:\OUTPUT~1\LONGDI~1",
        r"C:\LONGDI~1\OUTPUT~1.",
        r"C:\LONGDI~1\\OUTPUT~1",
        r"C:\LONGDI~1\.\OUTPUT~1",
        r"C:\LONGDI~1\..\OUTPUT~1",
        r"\\?\D:\LONGDI~1\OUTPUT~1",
        r"C:\LONGDI~1\OUTPUT~1:stream",
    ):
        assert not _local._legacy_windows_store({"endpoint": endpoint}, current)
    for value in (
        None,
        current["endpoint"],
        r"D:\LONGDI~1\OUTPUT~1",
        r"C:\LONGDI~1",
    ):
        short.return_value = value
        assert not _local._legacy_windows_store(
            {"endpoint": r"C:\LONGDI~1\Output Runs"}, current
        )
    assert all(c.args == (current["endpoint"],) for c in short.call_args_list)


def test_windows_nonlocal_and_alias_paths(monkeypatch):
    """Do not probe a UNC, device, relative or unrelated recorded path."""
    probe = Mock(side_effect=AssertionError("unexpected path probe"))
    windows = SimpleNamespace(name="nt", path=os.path, lstat=probe)
    monkeypatch.setattr(_local, "os", windows)
    monkeypatch.setattr(_local, "_windows_short_path", probe)
    for endpoint in (
        r"\\host\share\Runs",
        r"\\?\UNC\host\share\Runs",
        r"\\?\GLOBALROOT\Device\Runs",
        r"\\?\Volume{123}\Runs",
        r"\\.\C:\Runs",
        r"\\?\\\?\C:\Runs",
        r"\\?\C:Runs",
        r"\\?\C:\.\Runs",
        r"\\?\C:\tmp\..\Runs",
        r"\\?\C:\\Runs",
        r"\\?\C:\Runs.",
        "\\\\?\\C:\\Runs ",
        r"\\?\C:\Runs:stream",
        r"\\?\C:\NUL\Runs",
        r"\\?\C:/Runs",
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
    assert _local._legacy_windows_store(
        {"endpoint": r"C:\Runs"}, {"endpoint": r"\\?\C:\Runs"}
    )
    monkeypatch.setattr(_local, "_windows_short_path", lambda _: None)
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


@pytest.mark.usefixtures("stored_script")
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


@pytest.mark.remote_integration
def test_legacy_windows_parent_analysis(client, script, monkeypatch):
    """Read a checked alias as parent while writing a canonical child."""
    from particula.remote.tests.conftest import spec

    legacy = {**_plan.identity(client.root), "endpoint": r"C:\case\runs"}
    current = {**legacy, "endpoint": r"C:\case\Runs"}
    bootstrap = _local._BOOTSTRAP + "from particula.remote import _plan\n"

    def bind(identity):
        monkeypatch.setattr(_plan, "identity", lambda _: identity)
        monkeypatch.setattr(_local, "identity", lambda _: identity)
        monkeypatch.setattr(
            _local,
            "_BOOTSTRAP",
            bootstrap + f"_plan.identity = lambda _: {identity!r}\n",
        )

    bind(legacy)
    parent = _submit(client, script)
    assert parent["state"] == "succeeded"
    record = client.root / parent["run_id"] / "compute-run.json"
    before = record.read_bytes()

    bind(current)
    windows = SimpleNamespace(
        name="nt", path=os.path, lstat=lambda _: _info(5), environ=os.environ
    )
    monkeypatch.setattr(_local, "os", windows)
    assert client.request("outputs", **_ids(parent))["ok"]
    source = script.parent / "files/scale.py"
    source.write_text(
        "from pathlib import Path\n"
        'Path("result.txt").write_bytes(Path("../parent/result.txt").read_bytes())\n'
    )
    job = json.loads(script.read_bytes())
    job.update(
        submission_id="legacy-analysis", entry_point=spec(source, "python")
    )
    script.write_text(json.dumps(job))
    args = dict(job=script, **_ids(parent))
    plan = client.request("plan", **args)["result"]
    assert plan["parent"]["plan_sha256"] == parent["plan_sha256"]
    approved = dict(**args, trust_script=True, plan_sha256=plan["plan_sha256"])
    windows.lstat = lambda p: _info(6 if p.name == "runs" else 5)
    denied = client.request("analyze", **approved)
    assert denied["error"]["code"] == "identity", denied
    assert not (client.root / _local.run_id(job["submission_id"])).exists()
    windows.lstat = lambda _: _info(5)
    reply = client.request("analyze", **approved)
    assert reply["ok"], reply
    child = reply["result"]
    assert (
        client.request("status", **_ids(child))["result"]["identity"] == current
    )
    assert (_attempt(client, child) / "work/result.txt").read_bytes() == b"10.0"
    assert record.read_bytes() == before
