"""Re-qualify locally rehashed archives against the approved scientific input."""

import json
from copy import deepcopy

import numpy as np
import pytest

from particula.execution.analysis_io import load_analysis
from particula.execution.archive import write_archive
from particula.remote import _evidence
from particula.remote._records import read, write
from particula.remote.tests.conftest import spec
from particula.remote.tests.local_test import _attempt, _ids, _submit


def _republish(client, ref):
    """Simulate a faulty runner publishing consistent hashes and receipt."""
    attempt = _attempt(client, ref)
    run = read(attempt.parents[1] / "compute-run.json")
    write(attempt / "outputs.json", _evidence.manifest(run, attempt / "work"))
    write(attempt / "receipt.json", _evidence.receipt(run, attempt))
    assert (
        client.request("outputs", **_ids(ref))["error"]["code"] == "integrity"
    )


def _edit(recipe, update):
    job = json.loads(recipe.read_bytes())
    source = recipe.parent / "files/simulation.json"
    config = json.loads(source.read_bytes())
    update(config)
    source.write_text(json.dumps(config))
    job["recipe"] = spec(source, "simulation")
    recipe.write_text(json.dumps(job))


def test_rehashed_provenance(client, recipe):
    """Valid archive structure and fresh hashes cannot override a plan."""
    ref = _submit(client, recipe)
    work = _attempt(client, ref) / "work"
    path = work / "history.analysis"
    original = load_analysis(path)
    for section, key, value in (
        ("source_identity", "aerosol_sha256", "0" * 64),
        ("source_identity", "extra", "unexpected"),
        ("numerical_settings", "algorithm_mode", "reference"),
        ("numerical_settings", "sub_steps", True),
        ("numerical_settings", "time_step_s", 1.0),
        ("numerical_settings", "root_seed", 1),
        ("science", "gas_names", ["other"]),
        ("science", "gas_molar_mass_kg_mol", [0.031]),
        ("science", "gas_partitioning", [True]),
        ("science", "material_density_kg_m3", [1500.0]),
        ("science", "distribution_type", "particle_resolved"),
        ("configuration", "steps", 100.0),
        (None, "package_version", "0.0.0"),
    ):
        meta = deepcopy(original.metadata)
        if section == "configuration":
            meta[section]["integration"][key] = value
        elif section:
            meta[section][key] = value
        else:
            meta[key] = value
        write_archive(
            path, kind="analysis", metadata=meta, arrays=original.arrays
        )
        load_analysis(path)
        _republish(client, ref)

    for fault in ("volume", "slots", "dtype", "initial"):
        meta = deepcopy(original.metadata)
        arrays = deepcopy(original.arrays)
        if fault == "volume":
            arrays["volume"][-1] = 1.0
        elif fault == "slots":
            meta["science"]["dimensions"]["slot"] = 4
            for name in ("particle_population", "particle_masses"):
                arrays[name] = arrays[name][:, :, :4]
        elif fault == "dtype":
            arrays["number_density"] = arrays["number_density"].astype(
                np.float32
            )
        else:
            arrays["particle_population"][0] += 1.0
        write_archive(path, kind="analysis", metadata=meta, arrays=arrays)
        load_analysis(path)
        _republish(client, ref)

    write_archive(
        path,
        kind="analysis",
        metadata=original.metadata,
        arrays=original.arrays,
    )
    summary = work / "summary.json"
    write(summary, {**read(summary), "observations": 11.0})
    _republish(client, ref)


@pytest.mark.parametrize(
    "fields", [["number_density"], ["particle_masses"], ["volume"]]
)
def test_subsets_and_staged_input(client, recipe, fields, monkeypatch):
    """Use only the approved staged input and recorded runtime for recovery."""

    def subset(config):
        config["observations"]["fields"] = fields
        config["processes"][0].update(algorithm_mode="reference", sub_steps=2)
        config["integration"]["steps"] = 3

    _edit(recipe, subset)
    ref = _submit(client, recipe)
    assert ref["state"] == "succeeded"
    (recipe.parent / "files/initial.aerosol").unlink()
    import particula

    monkeypatch.setattr(particula, "__version__", "later-runtime")
    assert client.request("fetch", **_ids(ref))["ok"]
    work = _attempt(client, ref) / "work"
    (work / "initial.aerosol").write_bytes(b"changed staged input")
    assert client.request("status", **_ids(ref))["error"]["code"] == "integrity"


def test_reject_upgraded_v1(client, recipe):
    """The legacy reader can upgrade unit volumes, but Compute requires v2."""
    from particula.recipes import save_aerosol
    from particula.recipes.tests.brownian_test import _initial

    _edit(recipe, lambda c: c["observations"].update(fields=["volume"]))
    aerosol = recipe.parent / "files/initial.aerosol"
    save_aerosol(_initial(1.0), aerosol)
    job = json.loads(recipe.read_bytes())
    job["inputs"]["aerosol"] = spec(aerosol, "aerosol")
    recipe.write_text(json.dumps(job))
    ref = _submit(client, recipe)
    path = _attempt(client, ref) / "work/history.analysis"
    history = load_analysis(path)
    metadata = {**history.metadata, "version": 1}
    write_archive(
        path, kind="analysis", metadata=metadata, arrays=history.arrays
    )
    assert load_analysis(path).metadata["source_analysis_version"] == 1
    _republish(client, ref)


@pytest.mark.parametrize(
    ("section", "field", "value", "code"),
    [
        (None, "execution_mode", "warp_prepared", "unsupported"),
        ("processes", "operation", "unregistered", "unsupported"),
        ("processes", "algorithm_mode", "experimental", "unsupported"),
        ("integration", "time_step_s", -1.0, "invalid"),
        ("integration", "steps", 0, "invalid"),
        ("observations", "fields", ["unknown"], "invalid"),
        ("processes", "sub_steps", 0, "invalid"),
        ("integration", "arbitrary-user-key", "/private/sensitive", "invalid"),
    ],
)
def test_safe_diagnostics(client, recipe, section, field, value, code):
    """Expose a known field without forwarding arbitrary keys or values."""

    def change(config):
        target = config[section] if section else config
        if section == "processes":
            target = target[0]
        target[field] = value

    _edit(recipe, change)
    error = client.request("plan", job=recipe)["error"]
    assert error["code"] == code
    expected = section if field == "arbitrary-user-key" else field
    assert expected in error["message"]
    for text in (
        "arbitrary-user-key",
        "/private/sensitive",
        "unregistered",
        str(recipe.parent),
    ):
        assert text not in error["message"]
    assert not client.root.exists()
