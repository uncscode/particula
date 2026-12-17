"""PEP 517/660 adapter: stage maintained docs, then let Flit build the package.

No Git, network, simulation imports or source-tree writes are required.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

from flit_core import buildapi as flit
from flit_core.sdist import SdistBuilder
from flit_core.wheel import WheelBuilder
from particula_docs import MANIFEST, source_files, source_version
from scripts.study_downloads import write_study_zip

get_requires_for_build_wheel = flit.get_requires_for_build_wheel
get_requires_for_build_sdist = flit.get_requires_for_build_sdist
get_requires_for_build_editable = flit.get_requires_for_build_editable
prepare_metadata_for_build_wheel = flit.prepare_metadata_for_build_wheel
prepare_metadata_for_build_editable = flit.prepare_metadata_for_build_editable
# Flit's editable .pth exposes the source root, including particula_docs.py.
build_editable = flit.build_editable


class DocumentationSdist(SdistBuilder):
    """Keep nested ZIP directories away from the end of the gzip stream."""

    def apply_includes_excludes(self, files):
        """Preserve Flit's selection and ordering within each group."""
        # pip can probe the last 64 KiB for a ZIP before trying tar. Gzip
        # may store already compressed data verbatim, including ZIP footers.
        paths = super().apply_includes_excludes(files)
        return sorted(paths, key=lambda p: not p.endswith((".zip", ".npz")))


def build_sdist(sdist_directory, config_settings=None):
    """Build the source distribution with ZIP-based data first."""
    builder = DocumentationSdist.from_ini_path(Path("pyproject.toml"))
    return builder.build(Path(sdist_directory)).name


@contextmanager
def staged_source(config_settings):
    """Stage the same complete sources available from an offline sdist."""
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="particula-docs-build-") as temp:
        root = Path(temp)
        project = DocumentationSdist.from_ini_path(original / "pyproject.toml")
        files = project.apply_includes_excludes(project.select_files())
        # Avoid a gzip round trip for ordinary files. Leave links, special
        # files and paths outside the source tree to Flit and tar's filter.
        if all(
            not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and (original / name).is_file()
            and (original / name).resolve() == original / name
            for name in files
        ):
            staging = root / "source"
            for name in files:
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original / name, target)
        else:
            archive = root / build_sdist(str(root), config_settings)
            with tarfile.open(archive) as source:
                source.extractall(root, filter="data")
            (staging,) = (p for p in root.iterdir() if p.is_dir())
        try:
            os.chdir(staging)
            yield staging
        finally:
            os.chdir(original)


def stage_docs(root: Path) -> None:
    """Copy sources unchanged and record version, size and hashes."""
    source = root / "docs"
    destination = root / "particula/docs"
    if destination.exists():
        raise ValueError("particula/docs must be generated, not maintained")
    for path in source_files(source):
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())

    registry = json.loads((root / "website/examples.json").read_text())
    for config in registry.values():
        if config.get("inputs"):
            script = root / config["source"]
            archive = destination / script.relative_to(source).with_suffix(
                ".zip"
            )
            if archive.exists():
                raise ValueError(
                    f"Study ZIP collides with a source file: {archive}"
                )
            write_study_zip(archive, root, config, script.read_bytes())

    files = {}
    for path in source_files(destination):
        content = path.read_bytes()
        files[path.relative_to(destination).as_posix()] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }
    manifest = {
        "schema_version": 1,
        "version": source_version(root / "particula"),
        "size_bytes": sum(record["size_bytes"] for record in files.values()),
        "files": files,
    }
    (destination / MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


class DocumentationWheel(WheelBuilder):
    """Include the standalone locator before Flit writes the wheel RECORD."""

    def copy_module(self):
        """Write the normal package and locator in a single compression pass."""
        super().copy_module()
        self._add_file(
            self.directory / "particula_docs.py", "particula_docs.py"
        )


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """Build an ordinary Flit wheel with the bundled docs and locator."""
    output = Path(wheel_directory).resolve()
    with staged_source(config_settings) as root:
        stage_docs(root)
        # Publish the finished archive atomically, as Flit's frontend does.
        with tempfile.TemporaryDirectory(dir=output) as temp:
            wheel = Path(temp) / "bundle.whl"
            with wheel.open("wb") as stream:
                builder = DocumentationWheel.from_ini_path(
                    root / "pyproject.toml", stream
                )
                builder.build()
            os.replace(wheel, output / builder.wheel_filename)
    return builder.wheel_filename
