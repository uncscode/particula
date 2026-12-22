"""Build or verify a local development wheel for one trusted Git commit."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from dataclasses import asdict
from email.parser import BytesParser
from importlib.metadata import version
from pathlib import Path

from scripts import check_doc_bundle, release
from scripts.development_release import DevelopmentBuild, plan

MANIFEST = "manifest.json"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _export(root: Path, commit: str, utc_day: str) -> DevelopmentBuild:
    """Export only committed inputs and change the literal in that copy."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a full lowercase commit SHA")
    git = ("git", "--no-replace-objects")
    if release.command(*git, "cat-file", "-t", commit) != "commit":
        raise ValueError("Expected a commit object")
    archive = root / "export.tar"
    release.command(*git, "archive", f"--output={archive}", commit)
    with tarfile.open(archive) as files:
        files.extractall(root / "source", filter="data")
    archive.unlink()

    path = root / "source" / release.VERSION_PATH
    source = path.read_text(encoding="utf-8")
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
    )
    return identity


def _metadata(content: bytes, expected: str) -> None:
    metadata = BytesParser().parsebytes(content, headersonly=True)
    if metadata.get_all("Name") != ["particula"] or metadata.get_all(
        "Version"
    ) != [expected]:
        raise ValueError("Distribution metadata differs from planned build")


def _check_archive(
    source: Path, sdist: Path, expected: str, required: set[str]
) -> None:
    """Compare archive members in stream order before executing its backend."""
    prefix = f"particula-{expected}/"
    seen: set[str] = set()
    with tarfile.open(sdist) as archive:
        for member in archive:
            name = member.name.removeprefix(prefix)
            if (
                name == member.name
                or name in seen
                or not member.isfile()
                or Path(name).is_absolute()
                or ".." in Path(name).parts
            ):
                raise ValueError(f"Unexpected source member: {member.name}")
            seen.add(name)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Missing source file: {name}")
            if name == "PKG-INFO":
                _metadata(stream.read(), expected)
            elif stream.read() != (source / name).read_bytes():
                raise ValueError(f"Mixed archive sources at {name}")
    if not seen.issuperset(required | {"PKG-INFO"}):
        raise ValueError("Incomplete source archive")


def _audit(source: Path, wheel: Path, sdist: Path, expected: str) -> dict:
    """Check the staged package in both formats before the offline rebuild."""
    required = {
        path.relative_to(source).as_posix()
        for path in (source / "particula").rglob("*")
        if path.is_file()
    } | {"particula_docs.py"}
    _check_archive(source, sdist, expected, required)
    with zipfile.ZipFile(wheel) as package:
        prefix = f"particula-{expected}.dist-info/"
        _metadata(package.read(prefix + "METADATA"), expected)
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
    report = check_doc_bundle.check(wheel, sdist, source)
    if report["version"] != expected:
        raise ValueError("Bundled documentation version differs from plan")
    return report


def _wheel_name(identity: DevelopmentBuild) -> str:
    return f"particula-{identity.version}-py3-none-any.whl"


def _build(root: Path, identity: DevelopmentBuild, candidate: Path) -> str:
    """Build in private scratch. Hand off only the wheel and audit manifest."""
    import build

    source = root / "source"
    output = root / "dist"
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
            **{tool: version(tool) for tool in ("build", "flit_core", "pip")},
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


def _verify(root: Path, wheel: Path, identity: DevelopmentBuild) -> None:
    """Use the exported test harnesses against a single verified wheel."""
    scripts = root / "source/scripts"
    # Keep pytest retention and nested profile environments inside our lifetime.
    env = {
        **os.environ,
        "PYTHONPATH": "",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "TMPDIR": str(root),
        "TMP": str(root),
        "TEMP": str(root),
    }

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
            _verify(root, wheel, identity)
            if _digest(wheel) != digest:
                raise ValueError("Wheel changed during verification")
            print(
                json.dumps(
                    {
                        "build": asdict(identity),
                        "manifest_sha256": args.manifest_sha256,
                        "python": platform.python_version(),
                        "profile_pip": version("pip"),
                        "wheel_sha256": digest,
                        "smoke": "passed",
                        "citations": "passed",
                        "profiles": "passed",
                    }
                )
            )


if __name__ == "__main__":
    main()
