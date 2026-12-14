"""Freeze v1 CLI discovery, admission, attempt and error envelopes."""

import json
import sys

from particula.remote.__main__ import main
from particula.remote.tests.conftest import FIXTURES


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
