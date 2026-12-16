"""Freeze v1 CLI discovery, admission, attempt and error envelopes."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from particula.remote import _local
from particula.remote.__main__ import main
from particula.remote.tests.conftest import FIXTURES
from particula.remote.tests.local_test import _cli, _plan


def _snapshot(value, key=""):
    """Replace installation identities and per-run fields, retaining shapes."""
    if isinstance(value, dict):
        return {k: _snapshot(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_snapshot(item, key) for item in value]
    if key in (
        "endpoint",
        "owner",
        "host",
        "architecture",
        "system",
        "python",
        "particula",
        "scipy",
        "numpy",
        "executable",
        "started_at",
        "finished_at",
        "elapsed_s",
        "attempt",
        "wheel_sha256",
        "code_sha256",
        "plan_sha256",
        "request_sha256",
        "scientific_sha256",
    ):
        if key == "numpy" and value == "cpu_native":
            return value
        return f"<{key}>"
    if key == "path" and "/" in value:
        return "/".join(
            "<attempt>" if len(p) == 32 else p for p in value.split("/")
        )
    return value


def test_cli_protocol(monkeypatch, capsys, client, script):
    """Exercise actual CLI parsing and compare with distribution fixtures."""
    responses = {}

    def call(operation, *args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "particula-compute",
                operation,
                *args,
                "--target",
                "local",
                "--root",
                str(client.root),
                "--json",
            ],
        )
        code = main()
        response = json.loads(capsys.readouterr().out)
        assert code == int(not response["ok"])
        responses[operation] = _snapshot(response)
        return response.get("result")

    capabilities = call("capabilities")
    assert call("operations")["catalog"][0]["execution_mode"] == "cpu_native"
    for op in capabilities["unsupported"]:
        assert call(op) is None
        assert responses[op]["error"]["code"] == "unsupported"
    assert not client.request("plan", target="elsewhere", job=script)["ok"]
    assert not client.request("lookup", submission_id="missing")["ok"]
    assert not client.root.exists()
    for op in ("analyze", "persist"):
        assert call(op) is None
        assert responses[op]["error"]["code"] == "invalid"
    plan = call("plan", str(script))
    assert call("estimate", str(script)) == plan
    submit = call(
        "submit",
        str(script),
        "--trust-script",
        "--plan-sha256",
        plan["plan_sha256"],
    )
    assert submit["state"] == "succeeded"
    ref = call("lookup", "--submission-id", "private-001")
    assert call("runs")["runs"] == [ref]
    ids = ("--run-id", ref["run_id"], "--attempt", ref["attempt"])
    for op in ("status", "outputs", "fetch"):
        call(op, *ids)
    call("logs", *ids, "--limit", "6")
    assert set(responses) == set(
        capabilities["supported"] + capabilities["unsupported"]
    )
    assert responses == json.loads((FIXTURES / "responses.json").read_bytes())


def test_retired_target_rejected_before_store_creation(client):
    """Discovery must reject the retired target without falling back locally."""
    reply = client.request("capabilities", target="shared-test")
    assert not reply["ok"] and reply["error"]["code"] == "unsupported"
    process = _cli(client.root, "capabilities", "--target", "shared-test")
    assert process.returncode == 1
    assert json.loads(process.stdout) == reply
    assert not client.root.exists()


def test_cli_error_protocol(client, script, monkeypatch):
    """Freeze error envelopes from real invocations, including a lost launch."""

    def reject(code, *args):
        process = _cli(client.root, *args, "--target", "local")
        assert process.returncode == 1 and not process.stderr
        reply = json.loads(process.stdout)
        assert not reply["ok"] and reply["error"]["code"] == code
        return reply

    approved = _plan(client, script)
    submit = ("submit", str(script), "--plan-sha256")
    assert not client.root.exists()
    # These independent preflight errors must leave the store absent.
    # Finish every subprocess before simulating the interrupted launch.
    with ThreadPoolExecutor(max_workers=2) as pool:
        missing = pool.submit(
            reject, "not_found", "lookup", "--submission-id", "private-001"
        )
        untrusted = pool.submit(reject, "trust_required", *submit, approved)
        stale = reject("stale_plan", *submit, "0" * 64, "--trust-script")
        responses = {
            "not_found": _snapshot(missing.result()),
            "trust_required": _snapshot(untrusted.result()),
            "stale_plan": _snapshot(stale),
        }
    assert not client.root.exists()

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(_local, "_launch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        client.request(
            "submit", job=script, plan_sha256=approved, trust_script=True
        )
    ref = client.request("lookup", submission_id="private-001")["result"]
    unknown = reject("unknown", *submit, approved, "--trust-script")
    assert unknown["result"] == {**ref, "state": "unknown", "error": "unknown"}

    changed = json.loads(script.read_bytes())
    changed["resources"]["memory_mib"] += 1
    script.write_text(json.dumps(changed))
    conflict = reject(
        "conflict", *submit, _plan(client, script), "--trust-script"
    )
    responses["unknown"] = _snapshot(unknown)
    responses["conflict"] = _snapshot(conflict)
    assert client.request("runs")["result"]["runs"] == [ref]
    assert responses == json.loads((FIXTURES / "errors.json").read_bytes())


@pytest.mark.parametrize("use_water", [True, False])
def test_offline_only_condensation(client, recipe, use_water):
    """Keep foreground discovery and plan admission on the same operation."""
    from particula.recipes import save_aerosol
    from particula.recipes.tests.isothermal_test import WATER, water_box
    from particula.remote.tests.conftest import spec

    operations = client.request("operations")["result"]
    assert "condensation" not in json.dumps(operations)
    job = json.loads(recipe.read_text())
    files = recipe.parent / "files"
    source = files / job["recipe"]["file"]
    source.write_bytes(WATER)
    job["recipe"] = spec(source, "simulation")
    aerosol = files / job["inputs"]["aerosol"]["file"]
    if use_water:
        save_aerosol(water_box(), aerosol)
        job["inputs"]["aerosol"] = spec(aerosol, "aerosol")
    recipe.write_text(json.dumps(job))
    assert client.request("plan", job=recipe)["error"]["code"] == "unsupported"
