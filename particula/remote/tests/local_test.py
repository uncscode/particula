"""Admission, replay, recovery and verification at the public boundary."""

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import particula
from particula.execution.analysis_io import load_analysis
from particula.recipes.tests.brownian_test import _direct, _initial
from particula.remote import ComputeClient, _local
from particula.remote.tests.conftest import spec


def _cli(root, *args):
    """Launch another client process using the selected checkout or wheel."""
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "particula.remote", *args, "--root", str(root)],
        env={
            **os.environ,
            "PYTHONPATH": str(Path(particula.__file__).parents[1]),
        },
        cwd=root.parent,
        capture_output=True,
        check=False,
        text=True,
    )


def _plan(client, job):
    return client.request("plan", job=job)["result"]["plan_sha256"]


def _submit(client, job):
    return client.request(
        "submit", job=job, plan_sha256=_plan(client, job), trust_script=True
    )["result"]


def _ids(result):
    return {key: result[key] for key in ("run_id", "attempt")}


def _attempt(client, result):
    return client.root / result["run_id"] / "attempts" / result["attempt"]


def test_replay_lost_response(client, recipe):
    """Recover without the submit response and compare every recorded row."""
    plan = client.request("plan", job=recipe)["result"]
    assert not client.root.exists()
    assert plan["backend"] == "cpu_native"
    assert plan["estimates"]["slot_pair_steps"] == 2250000
    assert plan["transfer_bytes"] == 0
    submit = ("submit", str(recipe), "--plan-sha256", plan["plan_sha256"])
    assert _cli(client.root, *submit).returncode == 0
    lookup = _cli(
        client.root,
        "lookup",
        "--target",
        "local",
        "--submission-id",
        "brownian-001",
    )
    ref = json.loads(lookup.stdout)["result"]
    assert ref["scientific_sha256"] == plan["scientific_sha256"]
    assert client.request("runs")["result"]["runs"] == [ref]
    repeated = json.loads(_cli(client.root, *submit).stdout)["result"]
    assert _ids(repeated) == _ids(ref)
    status = client.request("status", **_ids(ref))["result"]
    assert status["state"] == "succeeded" and status["exit_status"] == 0
    assert status["device"] == "cpu"
    attempt = _attempt(client, ref)
    assert len(list(attempt.parent.iterdir())) == 1
    assert not (attempt.parents[1] / "run.json").exists()
    arrays = load_analysis(attempt / "work" / "history.analysis").arrays
    counts, masses = _direct(_initial(0.25))
    np.testing.assert_array_equal(arrays["time"], np.arange(11))
    np.testing.assert_array_equal(arrays["volume"], 0.25)
    np.testing.assert_array_equal(arrays["particle_population"], counts)
    np.testing.assert_array_equal(arrays["particle_masses"], masses)
    np.testing.assert_allclose(
        arrays["number_density"], counts.sum(-1) / 0.25, rtol=1e-14, atol=0
    )
    inventory = (counts * masses[..., 0]).sum(-1) / 0.25
    np.testing.assert_allclose(
        arrays["particle_mass_density"][..., 0], inventory, rtol=1e-14, atol=0
    )
    assert np.max(abs(inventory / inventory[0] - 1)) < 3.3e-6
    assert not client.request("fetch", run_id=ref["run_id"])["ok"]
    assert not client.request("status", run_id=ref["run_id"], attempt="wrong")[
        "ok"
    ]
    assert not ComputeClient(recipe.parent / "other").request(
        "submit", job=recipe, plan_sha256=plan["plan_sha256"]
    )["ok"]


def test_changed_terms_and_bytes(client, recipe):
    """Keep science separate from request identity and approval."""
    before = client.request("plan", job=recipe)["result"]
    ref = _submit(client, recipe)
    job = json.loads(recipe.read_bytes())
    job["resources"]["cpus"] += 1
    recipe.write_text(json.dumps(job))
    after = client.request("plan", job=recipe)["result"]
    assert before["scientific_sha256"] == after["scientific_sha256"]
    assert before["request_sha256"] != after["request_sha256"]
    for plan, error in ((before, "stale_plan"), (after, "conflict")):
        result = client.request(
            "submit", job=recipe, plan_sha256=plan["plan_sha256"]
        )
        assert result["error"]["code"] == error
    source = recipe.parent / "files/simulation.json"
    source.write_bytes(source.read_bytes().replace(b"0.1", b"0.2"))
    assert (
        client.request("plan", job=recipe)["error"]["code"] == "input_changed"
    )
    job["recipe"] = spec(source, "simulation")
    recipe.write_text(json.dumps(job))
    assert (
        client.request("plan", job=recipe)["result"]["scientific_sha256"]
        != ref["scientific_sha256"]
    )
    job["resources"]["backend"] = "cuda"
    recipe.write_text(json.dumps(job))
    assert client.request("plan", job=recipe)["error"]["code"] == "unsupported"
    job["resources"]["backend"] = "cpu_native"
    recipe.write_text(json.dumps(job))
    assert client.request("plan", job=recipe)["ok"]
    moved = client.root.rename(recipe.parent / "moved")
    assert (
        ComputeClient(moved).request(
            "lookup", submission_id=ref["submission_id"]
        )["error"]["code"]
        == "identity"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "escape",
        "absolute",
        "symlink",
        "extra",
        "secret",
        "output",
        "duplicate",
        "pin",
        "rate",
    ],
)
def test_reject_before_reservation(client, script, fault):
    """Refuse undeclared files, paths, credentials and unsupported terms."""
    job = json.loads(script.read_bytes())
    files = script.parent / "files"
    entry = files / "scale.py"
    if fault == "escape":
        job["entry_point"]["file"] = "../scale.py"
    elif fault == "absolute":
        job["entry_point"]["file"] = str(entry)
    elif fault == "symlink":
        outside = entry.rename(script.parent / "other")
        entry.symlink_to(outside)
    elif fault == "extra":
        (files / "extra").touch()
    elif fault == "secret":
        job["arguments"] = ["--api-key=private"]
    elif fault == "output":
        job["outputs"] = ["../escape.txt"]
    elif fault == "duplicate":
        job["outputs"] *= 2
    elif fault == "pin":
        job["environment"]["python"] = "0"
    else:
        job["resources"]["rate"] = 5
    script.write_text(json.dumps(job))
    assert not client.request("plan", job=script)["ok"]
    assert not client.root.exists()


def test_explicit_trust_concurrent_duplicate(client, script, monkeypatch):
    """Exactly one runner survives simultaneous claims of a submission ID."""
    approved = _plan(client, script)
    options = dict(job=script, plan_sha256=approved)
    assert (
        client.request("submit", **options)["error"]["code"] == "trust_required"
    )
    assert not client.root.exists()
    calls = []
    original = _local._launch

    def launch(*args):
        calls.append(args[0]["attempt"])
        return original(*args)

    monkeypatch.setattr(_local, "_launch", launch)
    with ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(
                lambda _: client.request(
                    "submit", **options, trust_script=True
                )["result"],
                range(2),
            )
        )
    first, second = results
    assert _ids(first) == _ids(second)
    assert calls == [first["attempt"]]
    assert (_attempt(client, first) / "work/result.txt").read_text() == "10.0"
    assert (
        client.request("logs", **_ids(first), limit=6)["result"]["tail"]
        == "value\n"
    )
    assert not client.request("logs", **_ids(first), limit=65537)["ok"]


def test_failed_dependency(client, script):
    """Keep a failed, non-retryable reference and a bounded diagnostic."""
    source = script.parent / "files/scale.py"
    source.write_bytes(b"import nonexistent_particula_test_dependency\n")
    job = json.loads(script.read_bytes())
    job["entry_point"] = spec(source, "python")
    script.write_text(json.dumps(job))
    response = _cli(
        client.root,
        "submit",
        str(script),
        "--plan-sha256",
        _plan(client, script),
        "--trust-script",
    )
    assert response.returncode != 0
    result = json.loads(response.stdout)
    assert result["error"]["code"] == "runner_failed"
    ids = _ids(result["result"])
    assert (
        "ModuleNotFoundError" in client.request("logs", **ids)["result"]["tail"]
    )
    assert client.request("status", **ids)["result"]["exit_status"] != 0
    assert not client.request("fetch", **ids)["ok"]
    assert _ids(_submit(client, script)) == ids


def test_missing_success_evidence(client, script, monkeypatch):
    """A zero exit without a runner receipt cannot qualify."""
    monkeypatch.setattr(_local, "_launch", lambda *args: 0)
    result = _submit(client, script)
    assert result["state"] == "failed" and result["error"] == "integrity"


def test_interrupted_supervisor(client, script, monkeypatch):
    """An unresolved launch must not trigger automatic resubmission."""

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(_local, "_launch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _submit(client, script)
    assert _submit(client, script)["state"] == "unknown"


def test_reject_corrupt_evidence_and_copies(client, recipe):
    """Bind every success and copy to complete current evidence."""
    ref = _submit(client, recipe)
    ids = _ids(ref)
    attempt = _attempt(client, ref)
    receipt = attempt / "receipt.json"
    original = receipt.read_bytes()
    receipt.unlink()
    assert not client.request("status", **ids)["ok"]
    for patch in (
        {"attempt": "old"},
        {"request_sha256": "old"},
        {"checks": {}},
        {"exit_status": False},
        {"device": "cuda"},
    ):
        receipt.write_text(json.dumps({**json.loads(original), **patch}))
        assert client.request("fetch", **ids)["error"]["code"] == "integrity"
    outputs = attempt / "outputs.json"
    complete = outputs.read_bytes()
    for files in (
        [],
        [{"path": "../escape"}],
        json.loads(complete)["files"][:1],
    ):
        outputs.write_text(json.dumps({**json.loads(complete), "files": files}))
        receipt.write_text(
            json.dumps(
                {
                    **json.loads(original),
                    "manifest_sha256": hashlib.sha256(
                        outputs.read_bytes()
                    ).hexdigest(),
                }
            )
        )
        assert not client.request("outputs", **ids)["ok"]
    outputs.write_bytes(complete)
    receipt.write_bytes(original)
    copies = client.request("fetch", **ids)["result"]["copies"]
    assert len(copies) == 4
    copy = attempt.parents[1] / copies[-1]["path"]
    copy.write_bytes(b"corrupt")
    assert not client.request("fetch", **ids)["ok"]
    (attempt / "work/history.analysis").write_bytes(b"corrupt")
    assert not client.request("status", **ids)["ok"]
