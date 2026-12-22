"""Check preview staging, independent artifact pins and failure cleanup."""

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import asdict, replace
from unittest.mock import Mock

import build
import pytest
from scripts import development_package as package
from scripts.development_release import DevelopmentBuild

BUILD = DevelopmentBuild("0.5.7", "2026-12-22", "a" * 40, "0.6.0.dev20261222")
PREFIX = "particula-0.6.0.dev20261222"
WHEEL = PREFIX + "-py3-none-any.whl"
SDIST = PREFIX + ".tar.gz"
METADATA = "Name: particula\nVersion: 0.6.0.dev20261222\n"


def test_export_ignores_dirty_and_untracked_files(tmp_path, monkeypatch):
    """Stage the specified commit without touching the checkout or dist."""
    repo = tmp_path / "repo"
    monkeypatch.setattr(package.release, "ROOT", repo)
    source = repo / "particula/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_text('__version__ = "0.5.7"\nraise RuntimeError\n')
    git = package.release.command
    git("git", "init", "--object-format=sha1", "-q")
    git("git", "add", "particula")
    tree = git("git", "write-tree")
    sha = git(
        "git",
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=test@example.org",
        "commit-tree",
        tree,
        "-m",
        "Fixture",
    )
    source.write_text("uncommitted")
    (repo / "dist").mkdir()
    stable = repo / "dist/stable.whl"
    stable.write_bytes(b"original")
    root = tmp_path / "scratch"
    root.mkdir()
    with pytest.raises(ValueError, match="commit object"):
        package._export(root, tree, BUILD.utc_day)
    with pytest.raises(ValueError, match="commit SHA"):
        package._export(root, "HEAD", BUILD.utc_day)
    assert package._export(root, sha, BUILD.utc_day) == replace(
        BUILD, commit=sha
    )
    assert (root / "source/particula/__init__.py").read_text() == (
        '__version__ = "0.6.0.dev20261222"\nraise RuntimeError\n'
    )
    assert not (root / "source/dist").exists()
    assert source.read_text() == "uncommitted"
    assert stable.read_bytes() == b"original"


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("sdist", "Mixed archive"),
        ("wheel", "Mixed wheel"),
        ("source metadata", "metadata"),
        ("wheel metadata", "metadata"),
        ("docs", "documentation"),
        ("extra", "inventory"),
    ],
)
def test_audit_rejects_mixed_inputs(tmp_path, monkeypatch, fault, reason):
    """Matching filenames alone cannot establish a consistent pair."""
    source = tmp_path / "source"
    (source / "particula").mkdir(parents=True)
    files = ["particula/__init__.py", "particula_docs.py"]
    for name in files:
        (source / name).write_text("staged")
    info = tmp_path / "PKG-INFO"
    info.write_text("Name: other" if fault == "source metadata" else METADATA)
    sdist = tmp_path / SDIST
    with tarfile.open(sdist, "w:gz") as archive:
        archive.add(info, f"{PREFIX}/PKG-INFO")
        for name in files:
            path = info if fault == "sdist" else source / name
            archive.add(path, f"{PREFIX}/{name}")
    wheel = tmp_path / WHEEL
    with zipfile.ZipFile(wheel, "w") as archive:
        metadata = (
            METADATA + "Version: 0.5.7\n"
            if fault == "wheel metadata"
            else METADATA
        )
        archive.writestr(f"{PREFIX}.dist-info/METADATA", metadata)
        for name in files:
            archive.writestr(name, "wrong" if fault == "wheel" else "staged")
        if fault == "extra":
            archive.writestr("particula/old.py", "stale")
    check = Mock(return_value={"version": "0.5.7"})
    monkeypatch.setattr(package.check_doc_bundle, "check", check)
    with pytest.raises(ValueError, match=reason):
        package._audit(source, wheel, sdist, BUILD.version)
    assert check.called == (fault == "docs")


@pytest.fixture
def handoff(tmp_path):
    """Make a small two-file candidate with independently computed hashes."""
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / WHEEL).write_bytes(b"wheel")
    record = {
        "build": asdict(BUILD),
        "version": BUILD.version,
        "wheel": WHEEL,
        "sdist": SDIST,
        "wheel_size_bytes": 5,
        "wheel_sha256": hashlib.sha256(b"wheel").hexdigest(),
        "offline_sdist_rebuild": "passed",
        "isolated_installations": "passed",
    }
    data = json.dumps(record).encode()
    (candidate / "manifest.json").write_bytes(data)
    return candidate, hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "only"),
        ("extra", "only"),
        ("manifest", "manifest digest"),
        ("commit", "requested build"),
        ("corrupt", "audited artifact"),
        ("truncated", "audited artifact"),
    ],
)
def test_reject_before_install(tmp_path, handoff, fault, reason):
    """Reject stale provenance, wrong counts and same-length substitutions."""
    candidate, digest = handoff
    identity = BUILD
    if fault == "missing":
        (candidate / WHEEL).unlink()
    elif fault == "extra":
        (candidate / "old.whl").touch()
    elif fault == "manifest":
        (candidate / "manifest.json").write_bytes(b"{}")
    elif fault == "commit":
        identity = replace(identity, commit="b" * 40)
    else:
        (candidate / WHEEL).write_bytes(b"other" if fault == "corrupt" else b"")
    with pytest.raises(ValueError, match=reason):
        package._receive(tmp_path, identity, candidate, digest)


def test_failed_install_cleans_scratch(monkeypatch, tmp_path, handoff):
    """An install failure aborts verification and removes the private copy."""
    candidate, digest = handoff
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setattr(package, "_export", Mock(return_value=BUILD))
    monkeypatch.setattr(package.venv.EnvBuilder, "create", Mock())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package",
            "verify",
            "--candidate",
            str(candidate),
            "--commit",
            BUILD.commit,
            "--utc-day",
            BUILD.utc_day,
            "--manifest-sha256",
            digest,
        ],
    )

    def fail(command, *, cwd, env, check):
        assert check and not env["PYTHONPATH"]
        assert env["TMPDIR"] == env["TEMP"] == env["TMP"] == str(cwd)
        assert command[1:5] == ("-I", "-m", "pip", "install")
        assert cwd.parent == scratch and command[5] == cwd / WHEEL
        assert command[5].read_bytes() == b"wheel"
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(package.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        package.main()
    assert not list(scratch.iterdir())
    assert (candidate / WHEEL).read_bytes() == b"wheel"


@pytest.mark.parametrize("count", [0, 2])
def test_build_requires_one_wheel(tmp_path, monkeypatch, count):
    """Never emit a handoff from a partial or ambiguous build."""
    candidate = tmp_path / "candidate"
    output = tmp_path / "dist"
    output.mkdir()
    (output / SDIST).touch()
    if count:
        (output / WHEEL).touch()
        (output / "unexpected.whl").touch()
    monkeypatch.setattr(build, "ProjectBuilder", Mock())
    with pytest.raises(ValueError, match="exactly one"):
        package._build(tmp_path, BUILD, candidate)
    assert not candidate.exists()


def test_build_handoff_and_copy_failure(tmp_path, monkeypatch):
    """Keep only audited bytes and remove partial output on a copy failure."""
    output = tmp_path / "dist"
    output.mkdir()
    (output / SDIST).write_bytes(b"source")
    (output / WHEEL).write_bytes(b"wheel")
    monkeypatch.setattr(build, "ProjectBuilder", Mock())
    report = {
        "version": BUILD.version,
        "wheel_size_bytes": 5,
        "wheel_sha256": hashlib.sha256(b"wheel").hexdigest(),
        "sdist_size_bytes": 6,
        "sdist_sha256": hashlib.sha256(b"source").hexdigest(),
        "offline_sdist_rebuild": "passed",
        "isolated_installations": "passed",
    }
    monkeypatch.setattr(package, "_audit", Mock(return_value=report))
    candidate = tmp_path / "candidate"
    digest = package._build(tmp_path, BUILD, candidate)
    data = (candidate / "manifest.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    record = json.loads(data)
    assert record["build"] == asdict(BUILD)
    assert record["sdist"] == SDIST
    assert report.items() <= record.items()
    assert set(record["toolchain"]) == {"python", "pip", "build", "flit_core"}
    wheel, pinned = package._receive(tmp_path, BUILD, candidate, digest)
    assert wheel.read_bytes() == b"wheel"
    assert pinned == report["wheel_sha256"]

    (output / WHEEL).write_bytes(b"other")
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="changed during handoff"):
        package._build(tmp_path, BUILD, failed)
    assert not failed.exists()
    assert (candidate / WHEEL).read_bytes() == b"wheel"
