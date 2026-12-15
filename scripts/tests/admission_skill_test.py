"""Freeze shared-test responses for offline Helper consumers."""

import json
import sys
from pathlib import Path

import pytest
from particula.remote.__main__ import main
from particula.remote.tests.admission_client_test import child_job
from particula.remote.tests.conftest import recipe  # noqa: F401

PLUGIN = Path(__file__).resolve().parents[2] / "plugins/particula-helper"


def _snapshot(value, key=""):
    if key in {
        "endpoint",
        "versions",
        "code_sha256",
        "parent_sha256",
        "scientific_sha256",
        "case_id",
        "plan_sha256",
        "request_sha256",
        "attempt",
        "run_id",
        "manifest_sha256",
        "artifact_id",
        "sha256",
        "bindings",
    }:
        if key == "bindings":
            return {role: "<artifact_id>" for role in value}
        return "<" + key + ">"
    if isinstance(value, dict) and value.get("type") == "aerosol":
        value = {**value, "bytes": "<archive_bytes>"}
    if isinstance(value, dict):
        return {k: _snapshot(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_snapshot(item) for item in value]
    return value


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parser")
def test_shared_fixtures(tmp_path, recipe, monkeypatch, capsys):  # noqa: F811
    """Compare real CLI envelopes and ensure the skill keeps execution off."""
    snapshots = {}

    def call(operation, *args, error=None):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "particula-compute",
                operation,
                *args,
                "--target",
                "shared-test",
                "--root",
                str(tmp_path / "runs"),
                "--json",
            ],
        )
        assert main() == int(error is not None)
        response = json.loads(capsys.readouterr().out)
        if error:
            assert response["error"]["code"] == error
        snapshots.setdefault(error or operation, _snapshot(response))
        return response.get("result")

    caps = call("capabilities")
    assert not caps["execution"] and not caps["network_transfer"]
    call("serve", error="unsupported")
    call("status", "--run-id", "0" * 32, "--attempt", "0" * 32, error="denied")
    proposal = call("plan", str(recipe))
    call("validate", str(recipe))
    call("upload", str(recipe), "--plan-sha256", "0" * 64, error="stale_plan")
    args = (str(recipe), "--plan-sha256", proposal["plan_sha256"])
    call("upload", *args)
    (run,) = call("submit", *args)["runs"]
    call("lookup", "--submission-id", "brownian-001")
    ids = ("--run-id", run["run_id"], "--attempt", run["attempt"])
    call("status", *ids)
    call("logs", *ids, "--limit", "4097", error="invalid")
    call("logs", *ids, "--limit", "64")
    history = call("outputs", *ids)["files"][0]
    call("artifacts")
    call("runs")
    ref = {k: run[k] for k in ("run_id", "attempt")}
    child = str(child_job(recipe, ref, history))
    approval = call("plan", child)["plan_sha256"]
    call("upload", child, "--plan-sha256", approval)
    call("analyze", child, "--plan-sha256", approval)
    call("fetch", *ids, "--only", "summary.json")
    call("cancel", *ids)
    reference = PLUGIN / "references/shared-test-v1.json"
    assert snapshots == json.loads(reference.read_bytes())
    skill = (PLUGIN / "skills/particula-remote/SKILL.md").read_text()
    assert (
        "Shared execution is unavailable" in skill and reference.name in skill
    )
