"""Build and install real documentation bundles outside the source checkout."""

from __future__ import annotations

import email
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build
import pytest
import yaml
from flit_core.sdist import SdistBuilder
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_doc_bundle", ROOT / "scripts/check_doc_bundle.py"
)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)
EXCLUDED = (
    "docs/API/generated.md",
    "docs/guide/api/generated.md",
    "docs/guide/build/generated.html",
    "docs/theory/site/index.html",
    "docs/studies/__pycache__/example.pyc",
    "docs/studies/backup.py.bak",
    "docs/data/cache.pyo",
    "docs/data/temporary.tmp",
    "docs/data/run.log",
    "docs/images/.cache/nested/sentinel.svg",
    "docs/.assets/temp/sentinel.md",
    "website/dist/index.html",
    ".trash/docs/retired.md",
)


def run(command, cwd):
    """Run an actual frontend or installed interpreter with isolated inputs."""
    return subprocess.run(  # noqa: S603 -- controlled local test commands
        [str(arg) for arg in command],
        cwd=cwd,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PIP_NO_INDEX": "1"},
        check=True,
        text=True,
        capture_output=True,
    )


def snapshot(root):
    """Record all source bytes, including sentinels and preexisting files."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Exercise real sources with excluded content and additional valid assets."""
    root = tmp_path_factory.mktemp("doc-bundle")
    # Stage Flit's inputs directly. The archive under test is built below,
    # after adding the inclusion and exclusion probes.
    source = root / "source"
    project = SdistBuilder.from_ini_path(ROOT / "pyproject.toml")
    for relative in project.apply_includes_excludes(project.select_files()):
        assert (
            not Path(relative).is_absolute()
            and ".." not in Path(relative).parts
        )
        path = ROOT / relative
        assert path.resolve().is_relative_to(ROOT)
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target, follow_symlinks=False)
    for relative in EXCLUDED:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("EXCLUDED-PACKAGING-SENTINEL")
    data = source / "docs/data/nested/bundle_probe.csv"
    data.parent.mkdir(parents=True)
    data.write_text("diameter_m,number_m3\n1e-7,1e6\n")
    guide = source / "docs/guide/bundle_probe.md"
    guide.write_text("[Example data](../data/nested/bundle_probe.csv)\n")
    before = snapshot(source)
    # Both frontends read the same staged source and write separate artifacts.
    builder = build.ProjectBuilder(source, runner=CHECK.offline_runner)
    with ThreadPoolExecutor(max_workers=1) as executor:
        archive_build = executor.submit(builder.build, "sdist", root / "sdist")
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-build-isolation",
                "--no-deps",
                "--no-cache-dir",
                "--wheel-dir",
                root / "wheels",
                source,
            ],
            cwd=root,
        )
        sdist = Path(archive_build.result())
    (wheel,) = (root / "wheels").glob("*.whl")
    assert snapshot(source) == before
    assert not (source / "particula/docs").exists()
    return root, source, wheel, sdist


@pytest.fixture(scope="module")
def source_members(artifacts):
    """Read the member order and citation bytes in one forward gzip pass."""
    _, _, _, sdist = artifacts
    names = []
    citations = {}
    with tarfile.open(sdist) as archive:
        for member in archive:
            names.append(member.name)
            if "/particula/citations/" in member.name and member.name.endswith(
                ".json"
            ):
                assert member.isfile()
                citations[member.name] = archive.extractfile(member).read()
    return tuple(names), citations


def test_citation_resources(artifacts, source_members):
    """Keep the entire catalog and schemas in both distribution formats."""
    _, _, wheel, _ = artifacts
    resources = ROOT / "particula/citations"
    expected = {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in resources.rglob("*.json")
    }
    assert expected
    names, citations = source_members
    prefix = names[0].split("/")[0]
    with zipfile.ZipFile(wheel) as package:
        for name, content in expected.items():
            assert package.read(name) == content
            assert citations[f"{prefix}/{name}"] == content


def test_soap_study_inputs(artifacts, source_members):
    """Ship only the SOAP study inputs, inside the study ZIP in wheels."""
    _, _, wheel, _ = artifacts
    inputs = {
        "chemistry_catalog/snapshots.json",
        "chemistry_catalog/pmcamx-soap.jsonl",
        "chemistry_catalog/pmcamx-soap-alt.jsonl",
    }
    names, _ = source_members
    assert {
        name.split("/", 1)[1] for name in names if "/chemistry_catalog/" in name
    } == inputs
    with zipfile.ZipFile(wheel) as package:
        assert not any(
            "chemistry_catalog" in Path(name).parts
            for name in package.namelist()
        )
        archive = package.read(
            "particula/docs/studies/examples/custom-processes/soap_yields.zip"
        )
    with zipfile.ZipFile(io.BytesIO(archive)) as study:
        assert set(study.namelist()) == {"example.py", "README.txt", *inputs}
        for name in inputs:
            assert study.read(name) == (ROOT / name).read_bytes()


def test_source_distribution_is_unambiguous_to_pip(artifacts, source_members):
    """A nested ZIP footer must not make pip ignore the source project."""
    _, _, _, sdist = artifacts
    assert not zipfile.is_zipfile(sdist)
    names, _ = source_members
    # A gzip block boundary can hide the failure on a particular build.
    # Check the ordering even when the compressed bytes happen to work.
    project = next(
        i for i, n in enumerate(names) if n.endswith("/pyproject.toml")
    )
    data = [i for i, n in enumerate(names) if n.endswith((".zip", ".npz"))]
    assert data and max(data) < project


def test_wheel_and_offline_sdist_installations(artifacts):
    """Verify all hashes, isolation, version, search, data, links and exclusions."""
    _, source, wheel, sdist = artifacts
    # Scan the original wheel independently while checking both installs.
    with ThreadPoolExecutor(max_workers=1) as executor:
        check = executor.submit(CHECK.check, wheel, sdist, source)
        expected = {
            **CHECK.hashes(source),
            **CHECK.study_archives(wheel, source),
        }
        _check_inclusions(wheel, source)
        report = check.result()
    assert report["offline_sdist_rebuild"] == "passed"
    assert report["isolated_installations"] == "passed"
    assert report["documentation_size_bytes"] > 0
    assert report["file_count"] == len(expected)


def _check_inclusions(wheel, source):
    """Check both probe files and scan every member for excluded content."""
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for relative in EXCLUDED:
            assert not any(name.endswith(relative) for name in names)
        assert not any(
            b"EXCLUDED-PACKAGING-SENTINEL" in archive.read(name)
            for name in names
        )
        assert (
            archive.read("particula/docs/data/nested/bundle_probe.csv")
            == (source / "docs/data/nested/bundle_probe.csv").read_bytes()
        )
        assert (
            archive.read("particula/docs/guide/bundle_probe.md")
            == (source / "docs/guide/bundle_probe.md").read_bytes()
        )


def test_editable_resolves_live_docs_without_simulation_imports(artifacts):
    """A real editable install sees maintained source edits immediately."""
    root, source, _, _ = artifacts
    before = snapshot(source)
    wheel = build.ProjectBuilder(source, runner=CHECK.offline_runner).build(
        "editable", root / "editable-wheel"
    )
    environment = root / "editable-env"
    python = CHECK.install_isolated_wheel(Path(wheel), environment)
    result = run([python, "-I", "-B", "-m", "particula_docs", "--json"], root)
    info = json.loads(result.stdout)
    assert info["mode"] == "editable"
    assert Path(info["path"]) == source / "docs"
    run(
        [
            python,
            "-I",
            "-B",
            "-c",
            "import sys, particula_docs; particula_docs.documentation_info(); "
            "assert not {'particula', 'numpy', 'scipy', 'warp'} & sys.modules.keys()",
        ],
        root,
    )
    assert snapshot(source) == before
    probe = source / "docs/guide/live-edit.md"
    try:
        probe.write_text("Live editable documentation")
        updated = json.loads(
            run(
                [python, "-I", "-B", "-m", "particula_docs", "--json"], root
            ).stdout
        )
        assert updated["file_count"] == info["file_count"] + 1
    finally:
        probe.unlink()


@pytest.mark.parametrize("target", ["guide/index.md", "bundle-manifest.json"])
def test_corrupt_bundles_fail_verification(artifacts, tmp_path, target):
    """Publication checks reject modified docs and mismatched version metadata."""
    _, source, wheel, _ = artifacts
    corrupted = tmp_path / wheel.name
    with (
        zipfile.ZipFile(wheel) as original,
        zipfile.ZipFile(corrupted, "w") as out,
    ):
        for entry in original.infolist():
            content = original.read(entry.filename)
            if entry.filename == CHECK.DOC_PREFIX + target:
                if target.endswith(".json"):
                    manifest = json.loads(content)
                    manifest["version"] = "0.0.0"
                    content = json.dumps(manifest).encode()
                else:
                    content += b"corrupted"
            # Keep every member and its stale RECORD. Compression of the
            # damaged copy is immaterial to the integrity check.
            out.writestr(entry, content, compress_type=zipfile.ZIP_STORED)
    with pytest.raises(ValueError, match="differs|versions differ"):
        CHECK.verify_wheel(
            corrupted,
            {**CHECK.hashes(source), **CHECK.study_archives(wheel, source)},
        )


def test_mismatched_registered_helper_fails_verification(artifacts, tmp_path):
    """A correctly packaged script cannot conceal a stale helper in its ZIP."""
    _, source, wheel, _ = artifacts
    registry = json.loads((source / "website/examples.json").read_text())
    config = next(item for item in registry.values() if item.get("inputs"))
    check_source = tmp_path / "source"
    (check_source / "website").mkdir(parents=True)
    (check_source / "website/examples.json").write_text(
        json.dumps({"probe": config})
    )
    for relative in (config["source"], *config["inputs"]):
        target = check_source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / relative).read_bytes())
    (check_source / config["inputs"][0]).write_bytes(b"Changed helper")
    with pytest.raises(ValueError, match="Study download differs"):
        CHECK.study_archives(wheel, check_source)


@pytest.mark.parametrize(
    "operation",
    [
        "import socket; socket.getaddrinfo('example.com', 443)",
        "import subprocess; subprocess.run(['git', '--version'])",
    ],
)
def test_offline_runner_blocks_external_access(tmp_path, operation):
    """The source-archive check really disallows network and Git invocations."""
    probe = tmp_path / "probe.py"
    probe.write_text(operation)
    with pytest.raises(subprocess.CalledProcessError):
        CHECK.offline_runner([sys.executable, str(probe)], cwd=tmp_path)


def test_publication_requires_bundle_verification():
    """Both integration tests and exact-artifact checks gate the upload step."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/pypi.yml").read_text())
    plan = workflow["jobs"]["release-plan"]
    steps = plan["steps"]
    upload = next(
        i
        for i, s in enumerate(steps)
        if s.get("with", {}).get("name", "").startswith("python-release-")
    )
    verify = next(
        s
        for s in steps[:upload]
        if "scripts/check_doc_bundle.py" in s.get("run", "")
    )
    assert not verify.get("continue-on-error")
    assert verify["if"] == (
        "steps.plan.outputs.build == 'true' || steps.backend.outputs.build == 'true'"
    )
    assert verify["id"] == "audit"
    assert steps[upload]["if"] == "steps.audit.outcome == 'success'"
    assert steps[upload]["id"] == "upload"
    assert plan["outputs"]["archives"] == "${{ steps.upload.outcome }}"
    publish = workflow["jobs"]["publish"]
    assert "release-plan" in publish["needs"]
    assert "needs.release-plan.result == 'success'" in publish["if"]
    assert not publish.get("continue-on-error")
    download = next(
        s for s in publish["steps"] if "download-artifact" in s.get("uses", "")
    )
    assert download["with"]["name"] == steps[upload]["with"]["name"]
    assert any("pypi-publish" in s.get("uses", "") for s in publish["steps"])


def test_wheel_dependency_profiles(artifacts):
    """Check emitted markers and historical extras on the shipped wheel."""
    _, _, wheel, _ = artifacts
    with zipfile.ZipFile(wheel) as archive:
        (path,) = [
            n for n in archive.namelist() if n.endswith(".dist-info/METADATA")
        ]
        metadata = email.message_from_bytes(archive.read(path))
    extras = set(metadata.get_all("Provides-Extra"))
    assert {
        "standard",
        "full",
        "gpu",
        "thermo",
        "extra",
        "all",
        "dev",
        "data",
        "plot",
        "aiomfac",
        "ebas",
        "hrrr",
        "terrain",
        "auth",
    } <= extras
    requirements = [
        Requirement(item) for item in metadata.get_all("Requires-Dist")
    ]
    assert {r.name.lower() for r in requirements if not r.marker} == {
        "numpy",
        "scipy",
        "typing_extensions",
        "pyyaml",
    }
    assert all(r.name.lower() != "pandas" for r in requirements)
    for name, extra in (("warp-lang", "gpu"), ("thermo", "thermo")):
        (req,) = [r for r in requirements if r.name.lower() == name]
        assert req.marker
        assert {
            key for key in extras if req.marker.evaluate({"extra": key})
        } == {extra}
    for req in requirements:
        if req.name == "particula":
            assert req.extras <= extras
