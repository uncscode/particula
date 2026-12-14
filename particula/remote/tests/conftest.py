"""Declared local bundles for the two independent job kinds."""

import hashlib
import json
from pathlib import Path

import pytest

from particula.recipes import save_aerosol
from particula.recipes.tests.brownian_test import RECIPE, _initial
from particula.remote import ComputeClient

FIXTURES = Path(__file__).parent / "fixtures" / "v1"


def spec(path, kind):
    """Construct declarations independently of Compute."""
    data = path.read_bytes()
    return {
        "file": path.name,
        "type": kind,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


@pytest.fixture
def client(tmp_path):
    """Keep the store separate from the private bundle."""
    return ComputeClient(tmp_path / "runs")


@pytest.fixture
def script(tmp_path, client):
    """Declare one script with a separate text input."""
    files = tmp_path / "files"
    files.mkdir()
    source = files / "scale.py"
    source.write_bytes((FIXTURES / source.name).read_text().encode())
    value = files / "value.txt"
    value.write_bytes(b"4")
    job = {
        "schema_version": "1",
        "submission_id": "private-001",
        "kind": "script",
        "entry_point": spec(source, "python"),
        "arguments": ["2.5"],
        "environment": client.request("capabilities")["result"][
            "script_environment"
        ],
        "inputs": {"value": spec(value, "text")},
        "outputs": ["result.txt"],
        "resources": {
            "backend": "python",
            "cpus": 1,
            "memory_mib": 1024,
            "walltime_s": 60,
        },
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    return path


@pytest.fixture
def recipe(tmp_path):
    """Use P01's non-unit-volume acceptance case with its original JSON."""
    files = tmp_path / "files"
    files.mkdir()
    source = files / "simulation.json"
    source.write_bytes(RECIPE)
    aerosol = files / "initial.aerosol"
    save_aerosol(_initial(0.25), aerosol)
    job = {
        "schema_version": "1",
        "submission_id": "brownian-001",
        "kind": "recipe",
        "recipe": spec(source, "simulation"),
        "inputs": {"aerosol": spec(aerosol, "aerosol")},
        "outputs": ["history.analysis", "summary.json"],
        "resources": {
            "backend": "numpy",
            "cpus": 1,
            "memory_mib": 1024,
            "walltime_s": 60,
        },
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    return path
