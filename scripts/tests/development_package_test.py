"""Check preview staging, independent artifact pins and failure cleanup."""

import base64
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import asdict, replace
from importlib import invalidate_caches
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock

import build
import flit_core
import pytest
from scripts import development_package as package
from scripts.development_release import DevelopmentBuild

BUILD = DevelopmentBuild("0.5.7", "2026-12-22", "a" * 40, "0.6.0.dev20261222")
PREFIX = "particula-0.6.0.dev20261222"
WHEEL = PREFIX + "-py3-none-any.whl"
SDIST = PREFIX + ".tar.gz"
METADATA = "Name: particula\nVersion: 0.6.0.dev20261222\nRequires-Dist: numpy\n"


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """Create an isolated commit with a file subject to export substitution."""
    repo = tmp_path / "repo"
    monkeypatch.setattr(package.release, "ROOT", repo)
    source = repo / "particula/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_text('__version__ = "0.5.7"\nraise RuntimeError\n')
    (source.parent / "revision").write_bytes(b"$Format:%H$")
    (source.parent / "link").symlink_to("revision")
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
    return repo, tree, sha


def test_export_ignores_dirty_and_untracked_files(tmp_path, repository):
    """Stage the specified commit without touching the checkout or dist."""
    repo, tree, sha = repository
    source = repo / "particula/__init__.py"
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
    assert (root / "source/particula/link").is_symlink()
    assert source.read_text() == "uncommitted"
    assert stable.read_bytes() == b"original"


@pytest.mark.parametrize("attribute", ["export-ignore", "export-subst"])
def test_local_attributes_abort_before_version_edit(
    tmp_path, monkeypatch, repository, attribute
):
    """Reject both omitted and rewritten files without changing Git config."""
    repo, _, sha = repository
    attributes = repo / ".git/info/attributes"
    if attribute == "export-subst":
        attributes = tmp_path / "attributes"
        monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
        monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.attributesFile")
        monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(attributes))
    attributes.write_text(f"particula/revision {attribute}\n")
    with pytest.raises(ValueError, match="Git export .*revision"):
        package._export(tmp_path, sha, BUILD.utc_day)
    staged = tmp_path / "source/particula/__init__.py"
    assert staged.read_text().startswith('__version__ = "0.5.7"')


def test_export_rejects_changed_link_target(tmp_path, repository):
    """Even an equivalent target path must match the committed link bytes."""
    repo, _, sha = repository
    package._export(tmp_path, sha, BUILD.utc_day)
    staged = tmp_path / "source"
    version = "particula/__init__.py"
    (staged / version).write_bytes((repo / version).read_bytes())
    package._verify_export(staged, sha)
    link = staged / "particula/link"
    link.unlink()
    link.symlink_to("./revision")
    with pytest.raises(ValueError, match="Git export .*link"):
        package._verify_export(staged, sha)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("sdist", "Mixed archive"),
        ("wheel", "Mixed wheel"),
        ("source metadata", "metadata"),
        ("requirements", "metadata"),
        ("wheel metadata", "metadata"),
        ("docs", "documentation"),
        ("extra", "inventory"),
        ("alias", "Unexpected source member"),
        ("duplicate", "Unexpected source member"),
        ("excluded", "Unexpected source member"),
        ("missing", "Incomplete source archive"),
    ],
)
def test_audit_rejects_mixed_inputs(tmp_path, monkeypatch, fault, reason):
    """Matching filenames alone cannot establish a consistent pair."""
    source = tmp_path / "source"
    (source / "particula").mkdir(parents=True)
    files = ["particula/__init__.py", "particula_docs.py"]
    for name in files:
        (source / name).write_text("staged")
    (source / "pyproject.toml").write_text(
        '[project]\nname = "particula"\nversion = "0.6.0.dev20261222"\n'
        'description = "fixture"\n[tool.flit.sdist]\n'
        'include = ["particula_docs.py", "assets/"]\n'
        'exclude = ["assets/private"]\n'
    )
    (source / "assets").mkdir()
    (source / "assets/public").touch()
    (source / "assets/private").touch()
    info = tmp_path / "PKG-INFO"
    info.write_text(
        {
            "source metadata": "Name: other",
            "requirements": METADATA.replace("numpy", "other"),
        }.get(fault, METADATA)
    )
    sdist = tmp_path / SDIST
    with tarfile.open(sdist, "w:gz") as archive:
        archive.add(info, f"{PREFIX}/PKG-INFO")
        archive.add(source / "pyproject.toml", f"{PREFIX}/pyproject.toml")
        if fault != "missing":
            archive.add(source / "assets/public", f"{PREFIX}/assets/public")
        if fault in {"alias", "duplicate", "excluded"}:
            name = {
                "alias": "./assets/public",
                "duplicate": "assets/public",
                "excluded": "assets/private",
            }[fault]
            archive.add(source / name, f"{PREFIX}/{name}")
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
    if check.called:
        check.assert_called_once_with(
            wheel, sdist, source, check_rebuild=package._compare_wheels
        )


@pytest.fixture
def archive_pair(tmp_path):
    """Write an independent tar with a member larger than the inflate buffer."""
    source = tmp_path / "source"
    (source / "particula").mkdir(parents=True)
    (source / "particula/__init__.py").write_bytes(b"#" * (1024 * 1024 + 1))
    (source / "pyproject.toml").write_text(
        '[project]\nname = "particula"\nversion = "0.6.0.dev20261222"\n'
        'description = "fixture"\n'
    )
    info = tmp_path / "PKG-INFO"
    info.write_bytes(METADATA.encode())
    sdist = tmp_path / SDIST
    with tarfile.open(sdist, "w:gz") as archive:
        for name in ("pyproject.toml", "particula/__init__.py"):
            archive.add(source / name, f"{PREFIX}/{name}")
        archive.add(info, f"{PREFIX}/PKG-INFO")
        end = archive.offset
    return source, sdist, end


def test_complete_source_stream(archive_pair):
    """Accept an intact single gzip member with canonical tar padding."""
    source, sdist, _ = archive_pair
    package._check_archive(source, sdist, BUILD.version, METADATA.encode())


@pytest.mark.parametrize(
    "change", ["crc", "size", "missing", "torn", "surplus", "second gzip"]
)
def test_gzip_trailer(archive_pair, change):
    """Require the checksum, byte count and exact end of the gzip stream."""
    source, sdist, _ = archive_pair
    data = bytearray(sdist.read_bytes())
    if change in {"crc", "size"}:
        data[-8 if change == "crc" else -4] ^= 1
    elif change in {"missing", "torn"}:
        del data[-8 if change == "missing" else -1 :]
    else:
        data += gzip.compress(b"") if change == "second gzip" else b"extra"
    sdist.write_bytes(data)
    with pytest.raises(ValueError, match="gzip stream"):
        package._check_archive(source, sdist, BUILD.version, METADATA.encode())


@pytest.mark.parametrize(
    "change", ["missing", "one block", "torn", "nonzero", "second tar", "extra"]
)
def test_tar_terminator(archive_pair, change):
    """Reject malformed tar endings even when gzip itself is intact."""
    source, sdist, end = archive_pair
    data = gzip.decompress(sdist.read_bytes())
    if change == "missing":
        data = data[:end]
    elif change == "one block":
        data = data[: end + 512]
    elif change == "torn":
        data = data[:-1]
    elif change == "nonzero":
        data = data[:-1] + b"x"
    else:
        data += data if change == "second tar" else bytes(512)
    sdist.write_bytes(gzip.compress(data))
    with pytest.raises(ValueError, match="tar ending"):
        package._check_archive(source, sdist, BUILD.version, METADATA.encode())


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
        "wheel_content_match": "passed",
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
        ("unchecked rebuild", "requested build"),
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
    elif fault == "unchecked rebuild":
        manifest = candidate / "manifest.json"
        record = json.loads(manifest.read_bytes())
        del record["wheel_content_match"]
        manifest.write_text(json.dumps(record))
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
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
        subprocess, "check_output", Mock(return_value="pip 26.3")
    )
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


@pytest.mark.parametrize("action", ["build", "verify"])
def test_preview_scopes_installer_settings(tmp_path, monkeypatch, action):
    """Both paths filter pip overrides and restore the parent on failure."""
    blocked = {
        "PIP_TARGET",
        "PIP_USER",
        "PIP_PREFIX",
        "PIP_ROOT",
        "PIP_PYTHON",
        "PIP_PRE",
        "PIP_NO_DEPS",
        "PIP_REQUIREMENT",
        "PIP_CONSTRAINT",
        "PIP_ONLY_BINARY",
        "VIRTUAL_ENV",
    }
    kept = {
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": str(tmp_path / "links"),
        "PIP_INDEX_URL": "https://example.invalid/simple",
        "PIP_CERT": str(tmp_path / "cert"),
    }
    for key in blocked:
        monkeypatch.setenv(key, "override")
    for key, value in kept.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PIP_CONFIG_FILE", str(tmp_path / "pip.conf"))
    before = os.environ.copy()

    def stop(*args, **kwargs):
        env = kwargs.get("env", os.environ)
        assert not blocked.intersection(env)
        assert env["PIP_CONFIG_FILE"] == os.devnull
        assert all(env[k] == v for k, v in kept.items())
        raise RuntimeError("installer reached")

    if action == "build":
        (tmp_path / "source").mkdir()
        monkeypatch.setattr(build, "ProjectBuilder", Mock())
        output = tmp_path / "dist"
        output.mkdir()
        (output / SDIST).touch()
        (output / WHEEL).touch()
        monkeypatch.setattr(package, "_audit", stop)
        with pytest.raises(RuntimeError, match="installer reached"):
            package._build(tmp_path, BUILD, tmp_path / "candidate")
    else:
        monkeypatch.setattr(subprocess, "check_output", stop)
        with pytest.raises(RuntimeError, match="installer reached"):
            package._verify(tmp_path, tmp_path / WHEEL, BUILD)
    assert os.environ == before


@pytest.fixture
def isolated_pip(tmp_path, monkeypatch):
    """Shadow the parent's metadata without changing the outer interpreter."""
    expected = subprocess.check_output(  # noqa: S603 - isolated interpreter
        [sys.executable, "-I", "-m", "pip", "--version"], text=True
    ).split()[1]
    fake = tmp_path / "pip-0.0.dist-info"
    fake.mkdir()
    (fake / "METADATA").write_text("Name: pip\nVersion: 0.0\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert version("pip") == "0.0" != expected
    return expected


def test_profile_pip_ignores_parent_metadata(
    tmp_path, monkeypatch, isolated_pip
):
    """Probe the actual resolver before installing anything in scratch."""
    monkeypatch.setenv("PYTHONHOME", str(tmp_path))
    monkeypatch.setattr(package.venv.EnvBuilder, "create", Mock())
    real_run = subprocess.run
    commands = []

    def run(command, **kwargs):
        commands.append((command, kwargs["cwd"], kwargs["env"]))
        if command[1:] == ["-m", "pip", "--version"]:
            return real_run(command, **kwargs)
        return None

    monkeypatch.setattr(package.subprocess, "run", run)
    assert package._verify(tmp_path, tmp_path / WHEEL, BUILD) == isolated_pip
    probe, profile = commands[0], commands[-1]
    assert profile[0][2].name == "check_install_profiles.py"
    assert probe[0] == [profile[0][0], "-m", "pip", "--version"]
    assert profile[1:] == probe[1:]
    assert profile[2]["PYTHONPATH"] == ""
    assert "PYTHONHOME" not in profile[2]


def test_nested_profile_resolver_excludes_user_site(tmp_path, monkeypatch):
    """An exported harness's non-isolated child must ignore user-site pip."""
    # A venv usually disables the user site already. Use its base interpreter
    # for the control and the nested invocation, even if it has no system pip.
    base = sys._base_executable
    monkeypatch.delenv("PYTHONNOUSERSITE", raising=False)
    monkeypatch.setenv("PYTHONUSERBASE", str(tmp_path / "user"))
    user = subprocess.check_output(  # noqa: S603 - local Python
        [base, "-c", "import site; print(site.getusersitepackages())"],
        cwd=tmp_path,
        text=True,
    ).strip()
    pip = Path(user) / "pip"
    assert pip.is_relative_to(tmp_path)
    pip.mkdir(parents=True)
    (pip / "__init__.py").touch()
    (pip / "__main__.py").write_text("print('pip user-site')")
    command = [base, "-m", "pip", "--version"]
    assert (
        subprocess.check_output(  # noqa: S603 - local fixture
            command, cwd=tmp_path, text=True
        ).strip()
        == "pip user-site"
    )

    monkeypatch.setattr(package.venv.EnvBuilder, "create", Mock())
    real_run = subprocess.run

    def run(args, **kwargs):
        if args[1:] == ["-m", "pip", "--version"]:
            return real_run(args, **kwargs)
        if str(args[2]).endswith("check_install_profiles.py"):
            env = kwargs["env"]
            assert env["PYTHONNOUSERSITE"] == "1"
            assert "PYTHONUSERBASE" not in env
            result = real_run(
                command,
                env=env,
                cwd=kwargs["cwd"],
                check=False,
                text=True,
                capture_output=True,
            )
            assert "user-site" not in result.stdout
            assert (
                result.returncode == 0 or "No module named pip" in result.stderr
            )
        return None

    monkeypatch.setattr(subprocess, "run", run)
    package._verify(tmp_path, tmp_path / WHEEL, BUILD)


def test_missing_profile_pip_stops_before_smoke(tmp_path, monkeypatch):
    """Do not start a smoke installation with an unavailable resolver."""
    create = Mock()
    monkeypatch.setattr(package.venv.EnvBuilder, "create", create)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        Mock(side_effect=subprocess.CalledProcessError(1, "pip")),
    )
    with pytest.raises(subprocess.CalledProcessError):
        package._verify(tmp_path, tmp_path / WHEEL, BUILD)
    create.assert_not_called()


@pytest.mark.parametrize("count", [0, 2])
def test_build_requires_one_wheel(tmp_path, monkeypatch, count):
    """Never emit a handoff from a partial or ambiguous build."""
    (tmp_path / "source").mkdir()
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


@pytest.mark.parametrize("overlay_version", ["0.0", flit_core.__version__])
def test_build_rejects_parent_flit_overlay(
    tmp_path, monkeypatch, overlay_version
):
    """Even a same-version Flit at a different path invalidates the audit."""
    (tmp_path / "source").mkdir()
    overlay = tmp_path / "overlay"
    module = overlay / "flit_core"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text(f"__version__ = {overlay_version!r}\n")
    monkeypatch.setenv("PYTHONPATH", str(overlay))
    monkeypatch.syspath_prepend(str(overlay))
    monkeypatch.delitem(sys.modules, "flit_core")
    candidate = tmp_path / "candidate"
    with pytest.raises(ValueError, match="Flit mismatch") as error:
        package._build(tmp_path, BUILD, candidate)
    assert str(module) in str(error.value)
    assert not candidate.exists()


def test_build_handoff_and_copy_failure(tmp_path, monkeypatch, isolated_pip):
    """Keep only audited bytes and remove partial output on a copy failure."""
    (tmp_path / "source").mkdir()
    for name in ("build", "flit_core"):
        fake = tmp_path / f"{name}-0.0.dist-info"
        fake.mkdir()
        (fake / "METADATA").write_text(f"Name: {name}\nVersion: 0.0\n")
        # The pip fixture already searched this directory. Its mtime may repeat.
        invalidate_caches()
        assert version(name) == "0.0"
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
        "wheel_content_match": "passed",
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
    assert record["toolchain"]["pip"] == isolated_pip
    assert record["toolchain"]["build"] == build.__version__ != "0.0"
    assert record["toolchain"]["flit_core"] == flit_core.__version__ != "0.0"
    wheel, pinned = package._receive(tmp_path, BUILD, candidate, digest)
    assert wheel.read_bytes() == b"wheel"
    assert pinned == report["wheel_sha256"]

    (output / WHEEL).write_bytes(b"other")
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="changed during handoff"):
        package._build(tmp_path, BUILD, failed)
    assert not failed.exists()
    assert (candidate / WHEEL).read_bytes() == b"wheel"


def _write_wheel(path, files, year):
    """Write a self-consistent wheel inventory even after a payload edit."""
    rows = []
    record = f"{PREFIX}.dist-info/RECORD"
    with zipfile.ZipFile(path, "w") as wheel:
        for name, data in files.items():
            checksum = hashlib.sha256(data).digest()
            digest = base64.urlsafe_b64encode(checksum).rstrip(b"=").decode()
            rows.append(f"{name},sha256={digest},{len(data)}\n")
            wheel.writestr(zipfile.ZipInfo(name, (year, 1, 1, 0, 0, 0)), data)
        wheel.writestr(record, "".join(rows) + f"{record},,\n")


@pytest.mark.parametrize(
    "change", ["runtime", "requirements", "entry", "extra", "timestamp"]
)
def test_offline_rebuild_payload(tmp_path, monkeypatch, change):
    """A valid RECORD and matching docs cannot certify a different runtime."""
    docs = package.check_doc_bundle
    direct, rebuilt = tmp_path / "direct.whl", tmp_path / "rebuilt.whl"
    runtime = "particula/__init__.py"
    metadata = f"{PREFIX}.dist-info/METADATA"
    entry = f"{PREFIX}.dist-info/entry_points.txt"
    manifest = {"version": BUILD.version, "files": {}, "size_bytes": 0}
    files = {
        runtime: b"value = 1",
        metadata: METADATA.encode(),
        entry: b"[console_scripts]\nparticula=particula:main",
        "particula_docs.py": b"locator",
        "particula/docs/bundle-manifest.json": json.dumps(manifest).encode(),
    }
    _write_wheel(direct, files, 2025)
    if change == "runtime":
        files[runtime] = b"value = 2"
    elif change == "requirements":
        files[metadata] += b"Requires-Dist: other\n"
    elif change == "entry":
        files[entry] = b"[console_scripts]\nparticula=other:main"
    elif change == "extra":
        files["particula/other.py"] = b"extra"
    _write_wheel(rebuilt, files, 2026)
    assert docs.verify_wheel(rebuilt, {}) == docs.verify_wheel(direct, {})
    monkeypatch.setattr(docs, "hashes", Mock(return_value={}))
    monkeypatch.setattr(docs, "study_archives", Mock(return_value={}))
    monkeypatch.setattr(docs, "rebuild_and_verify", Mock(return_value=rebuilt))
    monkeypatch.setattr(docs, "install_and_check", Mock(return_value=manifest))
    sdist = tmp_path / SDIST
    sdist.touch()
    if change == "timestamp":
        assert direct.read_bytes() != rebuilt.read_bytes()
        docs.check(
            direct, sdist, tmp_path, check_rebuild=package._compare_wheels
        )
    else:
        with pytest.raises(ValueError, match="Offline rebuild changed wheel"):
            docs.check(
                direct, sdist, tmp_path, check_rebuild=package._compare_wheels
            )
