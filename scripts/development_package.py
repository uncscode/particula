"""Build or verify a local development wheel for one trusted Git commit."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from email.parser import BytesParser
from pathlib import Path
from typing import IO, BinaryIO

from scripts import check_doc_bundle, release
from scripts.development_release import DevelopmentBuild, plan

MANIFEST = "manifest.json"
GIT = ("git", "--no-replace-objects")
PIP_CONNECTION = {
    "PIP_NO_INDEX",
    "PIP_FIND_LINKS",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "PIP_TRUSTED_HOST",
    "PIP_CERT",
    "PIP_CLIENT_CERT",
    "PIP_PROXY",
    "PIP_TIMEOUT",
    "PIP_DEFAULT_TIMEOUT",
    "PIP_RETRIES",
    "PIP_RESUME_RETRIES",
    "PIP_NO_INPUT",
    "PIP_KEYRING_PROVIDER",
}


@contextmanager
def _preview_environment() -> Iterator[None]:
    """Scope installer isolation to the preview and its nested subprocesses."""
    # The documentation checker inherits the process environment. The exported
    # profile harness also launches Python again without -I for its resolver.
    overrides = {
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONPATH": "",
        "PYTHONNOUSERSITE": "1",
        "PYTHONSAFEPATH": "1",
    }
    keys = set(overrides) | {"VIRTUAL_ENV", "PYTHONHOME", "PYTHONUSERBASE"}
    keys.update(
        k
        for k in os.environ
        if k.startswith("PIP_") and k not in PIP_CONNECTION
    )
    original = {k: os.environ[k] for k in keys if k in os.environ}
    try:
        for key in original:
            del os.environ[key]
        os.environ.update(overrides)
        yield
    finally:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update(original)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_export(source: Path, commit: str) -> None:
    """Detect local archive attributes that omit or transform tracked blobs."""
    tree = release.command(*GIT, "ls-tree", "-rz", "--full-tree", commit)
    expected = {}
    for entry in tree.removesuffix("\0").split("\0"):
        header, name = entry.split("\t", 1)
        mode, kind, oid = header.split()
        if kind != "blob":
            raise ValueError(f"Unsupported Git entry: {name}")
        expected[name] = (mode, oid)

    for path in source.rglob("*"):
        if path.is_symlink():
            data = os.fsencode(os.readlink(path))
            mode = "120000"
        elif path.is_dir():
            continue
        else:
            data = path.read_bytes()
            mode = "100755" if path.stat().st_mode & stat.S_IXUSR else "100644"
        # Git's 40-character object names include the type and byte length.
        blob = hashlib.sha1(
            f"blob {len(data)}\0".encode(), usedforsecurity=False
        )
        blob.update(data)
        name = path.relative_to(source).as_posix()
        if expected.pop(name, None) != (mode, blob.hexdigest()):
            raise ValueError(f"Git export differs from commit: {name}")
    if expected:
        raise ValueError(f"Git export omitted: {min(expected)}")


def _export(root: Path, commit: str, utc_day: str) -> DevelopmentBuild:
    """Export only committed inputs and change the literal in that copy."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a full lowercase commit SHA")
    if release.command(*GIT, "cat-file", "-t", commit) != "commit":
        raise ValueError("Expected a commit object")
    archive = root / "export.tar"
    release.command(*GIT, "archive", f"--output={archive}", commit)
    with tarfile.open(archive) as files:
        files.extractall(root / "source", filter="data")
    archive.unlink()
    _verify_export(root / "source", commit)

    path = root / "source" / release.VERSION_PATH
    source = path.read_bytes().decode("utf-8")
    stable = release.read_version(source)
    # Derive the identity only. Eligibility and history belong to the caller.
    identity = plan(
        stable_version=stable, utc_day=utc_day, commit=commit, successful=()
    ).build
    literal = f'__version__ = "{stable}"'
    if source.splitlines().count(literal) != 1 or source.count(literal) != 1:
        raise ValueError("Expected one canonical version assignment")
    path.write_text(
        source.replace(literal, f'__version__ = "{identity.version}"'),
        encoding="utf-8",
        newline="",
    )
    return identity


def _metadata(content: bytes, expected: str) -> None:
    metadata = BytesParser().parsebytes(content, headersonly=True)
    if metadata.get_all("Name") != ["particula"] or metadata.get_all(
        "Version"
    ) != [expected]:
        raise ValueError("Distribution metadata differs from planned build")


@contextmanager
def _validated_gzip(sdist: Path) -> Iterator[BinaryIO]:
    """Inflate exactly one gzip member to scratch, validating CRC and size."""
    decoder = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    with sdist.open("rb") as compressed, tempfile.TemporaryFile() as raw:
        # tarfile can stop at a zero block before gzip checks the trailer.
        while not decoder.eof:
            chunk = decoder.unconsumed_tail or compressed.read(65536)
            if not chunk:
                raise ValueError("Truncated gzip stream")
            try:
                raw.write(decoder.decompress(chunk, max_length=1024 * 1024))
            except zlib.error as error:
                raise ValueError("Invalid gzip stream") from error
        if decoder.unused_data or compressed.read(1):
            raise ValueError("Surplus data after gzip stream")
        raw.seek(0)
        yield raw


def _check_tar_end(raw: BinaryIO, end: int) -> None:
    """Require Flit's final block padding, two zero blocks and record fill."""
    stop = end + (-end % tarfile.BLOCKSIZE) + 2 * tarfile.BLOCKSIZE
    stop += -stop % tarfile.RECORDSIZE
    raw.seek(end)
    if raw.read(stop - end + 1) != bytes(stop - end):
        raise ValueError("Invalid tar ending")


def _matches_source(stream: IO[bytes], path: Path) -> bool:
    """Compare a member against its source in bounded chunks."""
    with path.open("rb") as original:
        while chunk := stream.read(1024 * 1024):
            if original.read(len(chunk)) != chunk:
                return False
        return not original.read(1)


def _check_archive(
    source: Path, sdist: Path, expected: str, metadata: bytes
) -> None:
    """Compare archive members in stream order before executing its backend."""
    from flit_core.sdist import SdistBuilder

    project = SdistBuilder.from_ini_path(source / "pyproject.toml")
    selected = project.apply_includes_excludes(project.select_files())
    prefix = f"particula-{expected}/"
    remaining = {Path(name).as_posix() for name in selected} | {"PKG-INFO"}
    with (
        _validated_gzip(sdist) as raw,
        tarfile.open(fileobj=raw, mode="r:") as archive,
    ):
        end = 0
        for member in archive:
            end = member.offset_data + member.size
            name = member.name.removeprefix(prefix)
            if (
                name == member.name
                or name not in remaining
                or not member.isfile()
                or Path(name).is_absolute()
                or ".." in Path(name).parts
            ):
                raise ValueError(f"Unexpected source member: {member.name}")
            remaining.remove(name)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Missing source file: {name}")
            if name == "PKG-INFO":
                if member.size != len(metadata) or stream.read() != metadata:
                    raise ValueError("Source and wheel metadata differ")
            elif not _matches_source(stream, source / name):
                raise ValueError(f"Mixed archive sources at {name}")
        if remaining:
            raise ValueError(f"Incomplete source archive: {min(remaining)}")
        _check_tar_end(raw, end)


def _compare_wheels(direct: Path, rebuilt: Path) -> None:
    """Require identical uncompressed members, including metadata and RECORD."""
    with zipfile.ZipFile(direct) as first, zipfile.ZipFile(rebuilt) as second:
        if sorted(first.namelist()) != sorted(second.namelist()):
            raise ValueError("Offline rebuild changed wheel inventory")
        for name in first.namelist():
            if first.read(name) != second.read(name):
                raise ValueError(f"Offline rebuild changed wheel file: {name}")


def _audit(source: Path, wheel: Path, sdist: Path, expected: str) -> dict:
    """Check the staged package in both formats before the offline rebuild."""
    required = {
        path.relative_to(source).as_posix()
        for path in (source / "particula").rglob("*")
        if path.is_file()
    } | {"particula_docs.py"}
    with zipfile.ZipFile(wheel) as package:
        prefix = f"particula-{expected}.dist-info/"
        metadata = package.read(prefix + "METADATA")
        _metadata(metadata, expected)
        _check_archive(source, sdist, expected, metadata)
        files = {
            name
            for name in package.namelist()
            if not name.startswith((prefix, check_doc_bundle.DOC_PREFIX))
        }
        if files != required:
            raise ValueError("Unexpected wheel inventory")
        for name in files:
            if package.read(name) != (source / name).read_bytes():
                raise ValueError(f"Mixed wheel sources at {name}")
    report = check_doc_bundle.check(
        wheel, sdist, source, check_rebuild=_compare_wheels
    )
    if report["version"] != expected:
        raise ValueError("Bundled documentation version differs from plan")
    return {**report, "wheel_content_match": "passed"}


def _wheel_name(identity: DevelopmentBuild) -> str:
    return f"particula-{identity.version}-py3-none-any.whl"


def _pip_version(
    root: Path, *flags: str, env: dict[str, str] | None = None
) -> str:
    """Probe pip with the same Python flags as the corresponding installer."""
    resolver = subprocess.check_output(  # noqa: S603 - outer Python and pip
        [sys.executable, *flags, "-m", "pip", "--version"],
        cwd=root,
        env=env,
        text=True,
    ).split()
    if len(resolver) < 2 or resolver[0] != "pip":
        raise ValueError("Unable to identify pip")
    return resolver[1]


def _backend_flit(source: Path) -> str:
    """Require the offline backend and the parent sdist audit to share Flit."""
    import flit_core

    # Run through the same interpreter, offline wrapper and cleaned environment
    # as the backend hooks. Keep both probe files outside the exported source.
    probe = source.parent / "probe_flit.py"
    result = source.parent / "flit.json"
    probe.write_text(
        "import flit_core, json, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps("
        "[flit_core.__version__, flit_core.__file__]))\n"
    )
    check_doc_bundle.offline_runner([sys.executable, probe, result], cwd=source)
    version, location = json.loads(result.read_text())
    if (
        version != flit_core.__version__
        or Path(location).resolve() != Path(flit_core.__file__).resolve()
    ):
        raise ValueError(
            f"Flit mismatch: backend uses {version} from {location}, "
            f"audit uses {flit_core.__version__} from {flit_core.__file__}"
        )
    return version


@_preview_environment()
def _build(root: Path, identity: DevelopmentBuild, candidate: Path) -> str:
    """Build in private scratch. Hand off only the wheel and audit manifest."""
    import build

    source = root / "source"
    output = root / "dist"
    flit_version = _backend_flit(source)
    builder = build.ProjectBuilder(
        source, runner=check_doc_bundle.offline_runner
    )
    builder.build("sdist", output)
    builder.build("wheel", output)
    wheel = output / _wheel_name(identity)
    sdist = output / f"particula-{identity.version}.tar.gz"
    if set(output.iterdir()) != {wheel, sdist}:
        raise ValueError(
            "Expected exactly one planned wheel and source archive"
        )
    report = _audit(source, wheel, sdist, identity.version)
    manifest = {
        "build": asdict(identity),
        "toolchain": {
            "python": platform.python_version(),
            "build": build.__version__,
            "flit_core": flit_version,
            "pip": _pip_version(root, "-I"),
        },
        "wheel": wheel.name,
        "sdist": sdist.name,
        **report,
    }
    candidate.mkdir()
    try:
        target = candidate / wheel.name
        shutil.copyfile(wheel, target)
        if _digest(target) != report["wheel_sha256"]:
            raise ValueError("Wheel changed during handoff")
        record = candidate / MANIFEST
        record.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return _digest(record)
    except BaseException:
        shutil.rmtree(candidate)
        raise


def _receive(
    root: Path,
    identity: DevelopmentBuild,
    candidate: Path,
    manifest_sha256: str,
) -> tuple[Path, str]:
    """Pin the manifest independently and verify a private copy before use."""
    name = _wheel_name(identity)
    if {path.name for path in candidate.iterdir()} != {MANIFEST, name}:
        raise ValueError("Expected only the planned wheel and manifest")
    data = (candidate / MANIFEST).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest_sha256:
        raise ValueError("Unexpected manifest digest")
    record = json.loads(data)
    if (
        record["build"] != asdict(identity)
        or record["version"] != identity.version
        or record["wheel"] != name
        or record["sdist"] != f"particula-{identity.version}.tar.gz"
        or record["offline_sdist_rebuild"] != "passed"
        or record.get("wheel_content_match") != "passed"
        or record["isolated_installations"] != "passed"
    ):
        raise ValueError("Manifest differs from requested build")
    wheel = root / name
    shutil.copyfile(candidate / name, wheel)
    if (
        wheel.stat().st_size != record["wheel_size_bytes"]
        or _digest(wheel) != record["wheel_sha256"]
    ):
        raise ValueError("Wheel differs from audited artifact")
    return wheel, record["wheel_sha256"]


@_preview_environment()
def _verify(root: Path, wheel: Path, identity: DevelopmentBuild) -> str:
    """Test the verified wheel and return the profile resolver's pip version."""
    scripts = root / "source/scripts"
    env = {
        **os.environ,
        "TMPDIR": str(root),
        "TMP": str(root),
        "TEMP": str(root),
    }
    profile_pip = _pip_version(root, env=env)

    def run(*args: str | Path) -> None:
        subprocess.run(args, cwd=root, env=env, check=True)  # noqa: S603

    environment = root / "venv"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = check_doc_bundle.environment_python(environment)
    run(python, "-I", "-m", "pip", "install", wheel, "pytest")
    run(
        python,
        "-I",
        Path(__file__).with_name("check_development_install.py"),
        wheel,
        identity.version,
    )
    run(
        python,
        "-I",
        scripts / "run_release_tests.py",
        "--installed",
        "--suite",
        "smoke",
    )
    run(sys.executable, "-I", scripts / "check_install_profiles.py", wheel)
    return profile_pip


def main() -> None:
    """Dispatch separate build and verification jobs without publishing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--utc-day", required=True)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--manifest-sha256", help="Required for verify")
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    if candidate.is_relative_to(release.ROOT):
        parser.error("Use a candidate directory outside the checkout")
    if (args.action == "verify") != bool(args.manifest_sha256):
        parser.error("Only verify requires --manifest-sha256")
    if args.action == "build" and candidate.exists():
        parser.error("Build requires a new candidate directory")
    with tempfile.TemporaryDirectory(prefix="particula-preview-") as temp:
        root = Path(temp).resolve()
        if root.is_relative_to(release.ROOT):
            raise ValueError("Use temporary storage outside the checkout")
        identity = _export(root, args.commit, args.utc_day)
        if args.action == "build":
            print(_build(root, identity, candidate))
        else:
            wheel, digest = _receive(
                root, identity, candidate, args.manifest_sha256
            )
            profile_pip = _verify(root, wheel, identity)
            if _digest(wheel) != digest:
                raise ValueError("Wheel changed during verification")
            print(
                json.dumps(
                    {
                        "build": asdict(identity),
                        "manifest_sha256": args.manifest_sha256,
                        "python": platform.python_version(),
                        "profile_pip": profile_pip,
                        "wheel_sha256": digest,
                        "smoke": "passed",
                        "citations": "passed",
                        "profiles": "passed",
                    }
                )
            )


if __name__ == "__main__":
    main()
