"""Reject new pandas dependencies in source, saved examples and downloads."""

import ast
import io
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile

GIT = shutil.which("git") or "git"


def dependencies(source):
    """Identify imports, dynamic lookups and DataFrame conversions."""
    if b"pandas" not in source:
        return
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "pandas"
        ):
            yield ast.unparse(node)
        if isinstance(node, ast.Import) and any(
            name.name.split(".")[0] == "pandas" for name in node.names
        ):
            yield ast.unparse(node)
        if isinstance(node, ast.Attribute) and node.attr in {
            "to_pandas",
            "from_pandas",
            "to_pandas_df",
        }:
            yield ast.unparse(node)
        if isinstance(node, ast.Call) and node.args:
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            first = node.args[0]
            if (
                name in {"__import__", "import_module"}
                and isinstance(first, ast.Constant)
                and str(first.value).split(".")[0] == "pandas"
            ):
                yield ast.unparse(node)
    return


def previous(base, name):
    """Return the tracked version, or empty bytes for a new path."""
    result = subprocess.run(  # noqa: S603 -- git argv without a shell
        [GIT, "show", f"{base}:{name}"], capture_output=True
    )
    return result.stdout if not result.returncode else b""


def check_archive(base, path):
    """Only allow byte-identical archived code with legacy dependencies."""
    with ZipFile(path) as archive:
        offending = [
            m
            for m in archive.namelist()
            if m.endswith(".py") and any(dependencies(archive.read(m)))
        ]
        if not offending:
            return
        old = previous(base, path)
        if not old:
            yield str(path)
            return
        with ZipFile(io.BytesIO(old)) as prior:
            for member in offending:
                if member not in prior.namelist() or archive.read(
                    member
                ) != prior.read(member):
                    yield f"{path}/{member}"


def check(base):
    """Keep prior study code reproducible and block new dependencies."""
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    requirements = [
        *project["dependencies"],
        *Path("website/requirements.txt").read_text().splitlines(),
    ]
    for deps in project["optional-dependencies"].values():
        requirements.extend(deps)
    for req in requirements:
        if req.strip().lower().startswith("pandas"):
            yield req
    # The base commit bounds exceptions to pre-existing research scripts.
    # All gallery renderers are also executed in the clean study job.
    files = (
        subprocess.check_output(  # noqa: S603 -- git argv without a shell
            [GIT, "ls-files", "-z", "*.py", "website/public/study-data/*.zip"]
        )
        .decode()
        .split("\0")
    )
    for name in filter(None, files):
        path = Path(name)
        if not path.exists():
            continue
        if path.suffix == ".zip":
            yield from check_archive(base, path)
            continue
        uses = list(dependencies(path.read_bytes()))
        if uses and name.startswith("studies/"):
            if uses == list(dependencies(previous(base, name))):
                continue
        if uses:
            yield name


if __name__ == "__main__":
    if violations := list(check(sys.argv[1])):
        raise SystemExit(
            "Use Polars for study tables:\n" + "\n".join(violations)
        )
