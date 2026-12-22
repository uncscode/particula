"""Verify built documentation and an offline sdist-to-wheel round trip.

Requires build and flit_core in this interpreter. Installs wheels without
runtime dependencies into disposable virtual environments to prove the locator
works without loading simulation code. Never downloads dependencies.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from pathlib import Path

DOC_PREFIX = "particula/docs/"
REPRESENTATIVES = (
    "guide/data-model/index.md",
    "theory/index.md",
    "contribute/CONTRIBUTING.md",
    "studies/tutorials/building-an-aerosol/native_aerosol.py",
    "data/gpu_benchmark_results.json",
    "images/icon_dark.svg",
)
# Independent inclusion policy: do not validate the backend using its selector.
SECTIONS = {"guide", "theory", "contribute", "studies", "data", "images"}
EXCLUDED = {
    "__pycache__",
    "API",
    "api",
    "node_modules",
    "build",
    "dist",
    "site",
}
OFFLINE_WRAPPER = """
import runpy, sys

def no_network_or_process(event, args):
    if event in {
        "socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"
    }:
        raise RuntimeError("Offline build attempted external access: " + event)

sys.addaudithook(no_network_or_process)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def hashes(source: Path) -> dict:
    """Compute source hashes independently of bundle metadata."""
    result = {}
    for path in sorted((source / "docs").rglob("*")):
        relative = path.relative_to(source / "docs")
        if (
            relative.parts[0] not in SECTIONS
            and relative.as_posix() != "index.md"
        ):
            continue
        if any(p.startswith(".") or p in EXCLUDED for p in relative.parts):
            continue
        if path.suffix in {".pyc", ".pyo", ".bak", ".tmp", ".log"}:
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected source symlink: {relative}")
        if path.is_file():
            data = path.read_bytes()
            result[relative.as_posix()] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
    if not result:
        raise ValueError("Empty documentation source inventory")
    return result


def study_archives(wheel: Path, source: Path) -> dict:
    """Verify every installed study ZIP against its registered input bytes."""
    registry = json.loads((source / "website/examples.json").read_text())
    result = {}
    with zipfile.ZipFile(wheel) as package:
        for key, config in registry.items():
            script = Path(config["source"])
            relative = script.relative_to("docs")
            if (source / script).read_bytes() != package.read(
                DOC_PREFIX + relative.as_posix()
            ):
                raise ValueError(f"Installed study source differs: {key}")
            if not config.get("inputs"):
                continue
            name = relative.with_suffix(".zip").as_posix()
            content = package.read(DOC_PREFIX + name)
            files = {"example.py": script}
            inputs = list(config["inputs"])
            if launcher := config.get("download_launcher"):
                files = {"example.py": Path(launcher), "study.py": script}
                inputs.extend(config["science_inputs"])
                inputs.extend(
                    (
                        "particula/plotting/__init__.py",
                        "particula/default.mplstyle",
                    )
                )
            for item in inputs:
                destination = config.get("input_destinations", {}).get(
                    item, item
                )
                files[destination] = Path(item)
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                members = archive.namelist()
                if len(members) != len(set(members)) or set(members) != {
                    "README.txt",
                    *files,
                }:
                    raise ValueError(
                        f"Study download has incorrect members: {key}"
                    )
                for member, path in files.items():
                    if archive.read(member) != (source / path).read_bytes():
                        raise ValueError(
                            f"Study download differs: {key}/{member}"
                        )
            result[name] = {
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            }
    return result


def verify_wheel(wheel: Path, expected: dict) -> dict:
    """Verify doc bytes, RECORD integrity and package-version match."""
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Wheel contains duplicate paths")
        actual = {
            name.removeprefix(DOC_PREFIX)
            for name in names
            if name.startswith(DOC_PREFIX)
        }
        if actual != {*expected, "bundle-manifest.json"}:
            raise ValueError(
                "Wheel documentation inventory differs from sources"
            )
        manifest = json.loads(archive.read(DOC_PREFIX + "bundle-manifest.json"))
        if manifest["files"] != expected:
            raise ValueError(
                "Documentation manifest differs from source hashes"
            )
        metadata_name = next(
            n for n in names if n.endswith(".dist-info/METADATA")
        )
        metadata = BytesParser().parsebytes(archive.read(metadata_name))
        if manifest["version"] != metadata["Version"]:
            raise ValueError("Documentation and package versions differ")
        if manifest["size_bytes"] != sum(
            r["size_bytes"] for r in expected.values()
        ):
            raise ValueError("Documentation byte count differs")
        verify_record(archive, expected)
        if "particula_docs.py" not in names:
            raise ValueError("Missing lightweight documentation locator")
    return manifest


def verify_record(archive: zipfile.ZipFile, expected_docs: dict) -> None:
    """Validate the full wheel RECORD including the added locator module."""
    names = archive.namelist()
    record_name = next(n for n in names if n.endswith(".dist-info/RECORD"))
    records = list(csv.reader(io.StringIO(archive.read(record_name).decode())))
    if {r[0] for r in records} != set(names) or len(records) != len(names):
        raise ValueError("Wheel RECORD inventory differs")
    for name, digest, size in records:
        if name == record_name:
            continue
        content = archive.read(name)
        checksum = hashlib.sha256(content)
        if name.startswith(DOC_PREFIX):
            relative = name.removeprefix(DOC_PREFIX)
            if relative in expected_docs:
                record = expected_docs[relative]
                if (
                    len(content) != record["size_bytes"]
                    or checksum.hexdigest() != record["sha256"]
                ):
                    raise ValueError(
                        f"Bundled documentation differs: {relative}"
                    )
        actual_digest = (
            base64.urlsafe_b64encode(checksum.digest()).rstrip(b"=").decode()
        )
        if digest != f"sha256={actual_digest}" or size != str(len(content)):
            raise ValueError(f"Invalid wheel RECORD: {name}")


def environment_python(environment: Path) -> Path:
    """Locate a virtual environment's interpreter on supported platforms."""
    return environment / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )


def install_isolated_wheel(wheel: Path, environment: Path) -> Path:
    """Install a local wheel into a fresh venv and return its interpreter."""
    venv.EnvBuilder().create(environment)
    python = environment_python(environment)
    # A recent outer pip can install into a pip-free target. The standalone
    # checker also works from build environments without that pip capability.
    installer = [sys.executable, "-I", "-m", "pip", "--python", str(python)]
    if subprocess.run(  # noqa: S603 -- probe the local installer
        [*installer, "--version"], capture_output=True, check=False
    ).returncode:
        subprocess.run(  # noqa: S603 -- seed from the target's stdlib
            [str(python), "-I", "-m", "ensurepip"],
            check=True,
            capture_output=True,
        )
        installer = [str(python), "-I", "-m", "pip"]
    subprocess.run(  # noqa: S603 -- local wheel in disposable environment
        [
            *installer,
            "install",
            "--no-index",
            "--no-deps",
            "--no-compile",
            str(wheel),
        ],
        check=True,
        cwd=environment.parent,
        capture_output=True,
    )
    return python


def install_and_check(wheel: Path, root: Path, expected: dict) -> dict:
    """Install without dependencies; check discovery and search."""
    environment = root / "venv"
    python = install_isolated_wheel(wheel, environment)
    command = environment / (
        "Scripts/particula-docs.exe"
        if os.name == "nt"
        else "bin/particula-docs"
    )
    result = subprocess.run(  # noqa: S603 -- installed console entry point
        [str(command), "--json"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(result.stdout)
    docs = Path(info["path"])
    if not docs.is_relative_to(environment) or info["mode"] != "bundled":
        raise ValueError("Locator resolved outside the installed wheel")
    for relative in REPRESENTATIVES:
        if not (docs / relative).is_file():
            raise ValueError(
                f"Missing representative documentation: {relative}"
            )
    # Search actual installed text and follow an unchanged relative guide link.
    if not any(
        "ParticleData" in p.read_text() for p in (docs / "guide").rglob("*.md")
    ):
        raise ValueError("Installed guides are not searchable")
    guide = docs / "guide/migration/v0.3.0/index.md"
    if (
        "../../data-model/ownership.md" not in guide.read_text()
        or not (guide.parent / "../../data-model/ownership.md")
        .resolve()
        .is_file()
    ):
        raise ValueError("Bundled relative guide link is broken")
    for relative, record in expected.items():
        if (
            hashlib.sha256((docs / relative).read_bytes()).hexdigest()
            != record["sha256"]
        ):
            raise ValueError(f"Installed documentation changed: {relative}")
    probe = subprocess.run(  # noqa: S603 -- isolated import probe
        [
            str(python),
            "-I",
            "-c",
            "import sys, particula_docs; particula_docs.documentation_info(); "
            "assert not {'particula', 'numpy', 'scipy', 'warp'} "
            "& sys.modules.keys()",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    module = subprocess.run(  # noqa: S603 -- alternative module entry point
        [str(python), "-I", "-m", "particula_docs"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    if module.stdout.strip() != str(docs) or probe.stderr:
        raise ValueError("Locator entry points disagree")
    return info


def offline_runner(command, cwd=None, extra_environ=None):
    """Run backend hooks without network access or subprocesses."""
    environment = {**os.environ, **(extra_environ or {})}
    environment.update(PATH="", PIP_NO_INDEX="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(  # noqa: S603 -- build frontend's Python hook, audit guarded
        [command[0], "-c", OFFLINE_WRAPPER, *command[1:]],
        cwd=cwd,
        env=environment,
        check=True,
    )


def rebuild_and_verify(
    sdist: Path,
    source: Path,
    root: Path,
    sources: dict,
    expected: dict,
    manifest: dict,
) -> Path:
    """Build from the offline source archive and verify the resulting wheel."""
    import build

    extracted = root / "source"
    extracted.mkdir()
    with tarfile.open(sdist) as archive:
        archive.extractall(extracted, filter="data")
    (project,) = extracted.iterdir()
    actual_docs = {
        p.relative_to(project / "docs").as_posix()
        for p in (project / "docs").rglob("*")
        if p.is_file()
    }
    if (
        (project / ".git").exists()
        or actual_docs != set(sources)
        or hashes(project) != sources
        or (project / "website/examples.json").read_bytes()
        != (source / "website/examples.json").read_bytes()
    ):
        raise ValueError("Source archive differs from documentation sources")
    for name in ("_particula_build.py", "particula_docs.py"):
        if not (project / name).is_file():
            raise ValueError(f"Source archive lacks build input: {name}")
    before = {
        str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in project.rglob("*")
        if p.is_file()
    }
    rebuilt = Path(
        build.ProjectBuilder(project, runner=offline_runner).build(
            "wheel", root / "rebuilt"
        )
    )
    after = {
        str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in project.rglob("*")
        if p.is_file()
    }
    if before != after:
        raise ValueError("Building a wheel changed the source archive tree")
    if verify_wheel(rebuilt, expected) != manifest:
        raise ValueError("Direct and sdist-built documentation differ")
    return rebuilt


def check(
    wheel: Path,
    sdist: Path,
    source: Path,
    *,
    check_rebuild: Callable[[Path, Path], None] | None = None,
) -> dict:
    """Verify docs and optionally compare wheels before removing the rebuild."""
    sources = hashes(source)
    archives = study_archives(wheel, source)
    expected = {**sources, **archives}
    manifest = verify_wheel(wheel, expected)
    with tempfile.TemporaryDirectory(prefix="particula-docs-check-") as temp:
        root = Path(temp)
        direct, from_sdist = root / "direct", root / "sdist"
        direct.mkdir()
        from_sdist.mkdir()
        with ThreadPoolExecutor(max_workers=1) as pool:
            direct_check = pool.submit(
                install_and_check, wheel, direct, expected
            )
            rebuilt = rebuild_and_verify(
                sdist, source, root, sources, expected, manifest
            )
            if check_rebuild is not None:
                check_rebuild(wheel, rebuilt)
            rebuilt_info = install_and_check(rebuilt, from_sdist, expected)
            direct_info = direct_check.result()
        for info in (direct_info, rebuilt_info):
            if info["version"] != manifest["version"]:
                raise ValueError("Installed locator version mismatch")
    return {
        "study_download_zips": len(archives),
        "version": manifest["version"],
        "file_count": len(expected),
        "documentation_size_bytes": manifest["size_bytes"],
        "wheel_size_bytes": wheel.stat().st_size,
        "sdist_size_bytes": sdist.stat().st_size,
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "sdist_sha256": hashlib.sha256(sdist.read_bytes()).hexdigest(),
        "offline_sdist_rebuild": "passed",
        "isolated_installations": "passed",
    }


def main() -> None:
    """Check release files before upload and optionally retain a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sdist", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = check(
        args.wheel.resolve(), args.sdist.resolve(), args.source.resolve()
    )
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)


if __name__ == "__main__":
    main()
