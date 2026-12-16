"""Build and test the current source with the mirrored conda-feedstock recipe.

Requires conda and conda-build. The default invocation builds a clean staging
tree and saves the literal build/test log and package under .artifacts/.
``--check-version BASE HEAD`` emits a GitHub Actions output after comparing
literal version assignments without importing either revision's package.
``--check-changes BASE HEAD`` selects contract checks and builds independently.
``--full`` runs the manual installed package and example regressions.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from run_release_tests import (
    CPU_EXAMPLE_TESTS,
    CPU_EXAMPLES,
    SMOKE_TEST,
)

ROOT = Path(__file__).resolve().parents[1]
VERSION_PATH = "particula/__init__.py"
BUILD_PATHS = {
    ".github/workflows/conda-feedstock.yml",
    "scripts/conda_feedstock.py",
    "scripts/study_downloads.py",
    "website/examples.json",
    "scripts/run_release_tests.py",
    "pyproject.toml",
    "_particula_build.py",
    "particula_docs.py",
    "license",
    "conftest.py",
    "particula/conftest.py",
    "particula/_pytest_support.py",
    "particula/recipes/conftest.py",
    "particula/recipes/tests/conftest.py",
    "particula/data/profiles/profile.schema.json",
    "particula/recipes/fixtures/isothermal.json",
    "particula/recipes/isothermal-v1.schema.json",
    SMOKE_TEST,
}
RELEASE_PATHS = BUILD_PATHS | {
    ".github/workflows/pypi.yml",
    "scripts/check_feedstock_contract.py",
    "scripts/release.py",
    *CPU_EXAMPLES,
    *CPU_EXAMPLE_TESTS,
}


def study_inputs(source: Path) -> set[str]:
    """Return registered helper and data paths needed by offline study ZIPs."""
    registry = json.loads((source / "website/examples.json").read_text())
    return {
        name
        for config in registry.values()
        for name in config.get("inputs", [])
    } | {
        config["download_launcher"]
        for config in registry.values()
        if "download_launcher" in config
    }


def change_gates(paths: list[str]) -> tuple[bool, bool]:
    """Return (contract, build) for non-version changes in a PR."""
    required = BUILD_PATHS | study_inputs(ROOT)
    build = any(
        path in required
        or path.startswith(
            (
                "conda/recipe/",
                "website/public/study-data/",
                "particula/flow/kinematic/data/",
            )
        )
        for path in paths
    )
    contract = build or any(
        path in RELEASE_PATHS
        or (
            path.startswith("particula/")
            and {"tests", "integration_tests"}.intersection(Path(path).parts)
        )
        or path.startswith(
            ("conda/", "scripts/tests/", "examples_tests/", "docs/")
        )
        for path in paths
    )
    return contract, build


def read_version(source: str) -> str:
    """Read the single literal version assignment without executing source."""
    values = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        )
    ]
    if len(values) != 1:
        raise ValueError("Expected exactly one __version__ assignment")
    value = ast.literal_eval(values[0])
    if not isinstance(value, str) or not value.strip():
        raise ValueError("__version__ must be a nonempty string literal")
    return value


def version_changed(base: str, head: str) -> bool:
    """Compare versions, ignoring other edits to the package initializer."""
    return read_version(base) != read_version(head)


def check_version(
    base: str, head: str, *, include_release_inputs: bool = False
) -> bool:
    """Emit the version flag or the contract and build decisions for a PR."""
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required for the PR version comparison")
    # Match GitHub's three-dot PR diff: unrelated version changes on the base
    # branch must not make an unchanged PR version look like a release change.
    ancestor = subprocess.run(  # noqa: S603 - fixed Git subcommand
        [git, "merge-base", base, head],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    sources = [
        subprocess.run(  # noqa: S603 - git show, no shell
            [git, "show", f"{revision}:{VERSION_PATH}"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for revision in (ancestor, head)
    ]
    changed = version_changed(*sources)
    build_changed = changed
    if include_release_inputs:
        paths = subprocess.run(  # noqa: S603 - fixed Git subcommand
            [git, "diff", "--name-only", "--no-renames", "-z", ancestor, head],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split("\0")
        if not changed:
            changed, build_changed = change_gates(paths)
    print(f"Version: {read_version(sources[0])} -> {read_version(sources[1])}")
    output = f"changed={str(changed).lower()}\n"
    if include_release_inputs:
        output += f"build={str(build_changed).lower()}\n"
    print(output, end="")
    if os.environ.get("GITHUB_OUTPUT"):
        output_path = Path(os.environ["GITHUB_OUTPUT"])
        with output_path.open("a", encoding="utf-8") as file:
            file.write(output)
    return changed


def stage_source(source: Path, destination: Path) -> None:
    """Stage build/test inputs and maintained documentation without Git."""
    shutil.copytree(
        source / "particula",
        destination / "particula",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    for relative in (
        "pyproject.toml",
        "_particula_build.py",
        "particula_docs.py",
        "readme.md",
        "license",
        "conftest.py",
        "scripts/run_release_tests.py",
        "scripts/study_downloads.py",
        "website/examples.json",
        *sorted(study_inputs(source)),
        *CPU_EXAMPLES,
        *CPU_EXAMPLE_TESTS,
    ):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    spec = importlib.util.spec_from_file_location(
        "particula_docs", ROOT / "particula_docs.py"
    )
    documentation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(documentation)
    for path in documentation.source_files(source / "docs"):
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def stage_recipe(destination: Path, *, full: bool) -> None:
    """Keep the release mirror literal and swap only manual test inputs."""
    shutil.copytree(ROOT / "conda/recipe", destination)
    if full:
        # conda-build's --clobber-file does not render python_min Jinja.
        recipe = destination / "meta.yaml"
        before, tail = recipe.read_text().split("\ntest:\n")
        _, after = tail.split("\nabout:\n")
        tests = (ROOT / "conda/full-test.yaml").read_text()
        recipe.write_text(f"{before}\n{tests}\nabout:\n{after}")


def build(*, full: bool = False) -> int:
    """Run the real conda package build/test and retain its output."""
    conda = shutil.which("conda")
    if conda is None:
        raise RuntimeError(
            "conda is unavailable; install conda-build in a conda environment "
            "or dispatch the conda-feedstock GitHub Actions workflow."
        )
    artifacts = ROOT / ".artifacts" / "conda-feedstock"
    artifacts.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PARTICULA_VERSION"] = read_version(
        (ROOT / VERSION_PATH).read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory(prefix="particula-conda-") as temp:
        start = time.monotonic()
        staging = Path(temp)
        stage_source(ROOT, staging / "source")
        stage_recipe(staging / "recipe", full=full)
        staged = time.monotonic()
        print(f"Source staging: {staged - start:.2f}s", flush=True)
        command = [
            conda,
            "build",
            str(staging / "recipe"),
            "--override-channels",
            "--channel",
            "conda-forge",
            "--output-folder",
            str(artifacts / "packages"),
        ]
        with (artifacts / "build.log").open("w", encoding="utf-8") as log:
            log.write(f"Version: {environment['PARTICULA_VERSION']}\n")
            log.write(f"Command: {command!r}\n")
            log.flush()
            with subprocess.Popen(  # noqa: S603 - fixed conda-build command
                command,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as process:
                if process.stdout is None:
                    raise RuntimeError("Conda output pipe unavailable")
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                status = process.wait()
            elapsed = time.monotonic() - staged
            print(f"Conda build and test: {elapsed:.2f}s", flush=True)
            return status


def main() -> int:
    """Select the cheap PR version gate or the actual conda build."""
    parser = argparse.ArgumentParser(description=__doc__)
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument(
        "--full",
        action="store_true",
        help="Run installed package and examples with Warp",
    )
    gate.add_argument("--check-version", nargs=2, metavar=("BASE", "HEAD"))
    gate.add_argument("--check-changes", nargs=2, metavar=("BASE", "HEAD"))
    args = parser.parse_args()
    if args.check_changes:
        check_version(*args.check_changes, include_release_inputs=True)
        return 0
    if args.check_version:
        check_version(*args.check_version)
        return 0
    return build(full=args.full)


if __name__ == "__main__":
    raise SystemExit(main())
