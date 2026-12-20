"""Exercise installed resources without contributor or checkout dependencies."""

import subprocess
import sys
from importlib import resources

from particula.citations._catalog import load_catalog


def test_project_credit():
    """Load the packaged project credit, including the collective author."""
    catalog = load_catalog()
    project = catalog.works["Particula"]
    assert project["author"] == [{"literal": "Particula Developers"}]
    assert catalog.dois["10.5281/zenodo.6634653"] == "Particula"
    assert catalog.scopes["particula"]["kind"] == "project"
    assert any(
        (r["scope"], r["work"], r["priority"], r["category"])
        == ("particula", "Particula", "P1", "Software")
        for r in catalog.rules
    )
    schemas = resources.files("particula.citations") / "schemas"
    for name in ("works", "methods"):
        assert (schemas / f"{name}-v1.schema.json").is_file()


def test_import_does_not_scan_catalog():
    """Trip on any catalog traversal or read in a fresh interpreter."""
    subprocess.run(  # noqa: S603 -- current interpreter and literal code
        [
            sys.executable,
            "-c",
            """
import sys

def guard(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args:
        path = str(args[0]).replace(chr(92), "/")
        if "/citations/catalog" in path or "/citations/schemas" in path:
            raise AssertionError(path)

sys.addaudithook(guard)
import particula
assert "particula.citations._catalog" not in sys.modules
import particula.citations._catalog
assert "jsonschema" not in sys.modules
""",
        ],
        check=True,
    )
