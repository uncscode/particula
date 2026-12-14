"""Exercise a private Colab profile without Google software or credentials."""

import hashlib
import json
import os
import site
import sys
import time
import venv
from pathlib import Path

import pytest

import particula
from particula.remote import ComputeClient, _colab
from particula.remote.tests.conftest import FIXTURES, spec

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="POSIX provider fixture"
)


def _edit(path, **changes):
    data = json.loads(path.read_bytes())
    path.write_text(json.dumps({**data, **changes}))


@pytest.fixture
def provider(tmp_path, client, monkeypatch):
    """Put a subprocess double on PATH and isolate the child imports."""
    cli = tmp_path / "colab"
    cli.write_text(
        f"#!{sys.executable}\n" + (FIXTURES / "fake_colab.py").read_text()
    )
    cli.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("SCENARIO", raising=False)
    interpreter = tmp_path / "env"
    venv.EnvBuilder(symlinks=True).create(interpreter)
    packages = next((interpreter / "lib").glob("*/site-packages"))
    paths = [str(Path(particula.__file__).parents[1]), *site.getsitepackages()]
    (packages / "checkout.pth").write_text("\n".join(paths) + "\n")
    pins = client.request("capabilities")["result"]["script_environment"]
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    lock = {}
    for package, version in {
        **pins,
        "pyyaml": "6",
        "typing_extensions": "4",
        "warp_lang": "1",
        "matplotlib": "3",
    }.items():
        if package == "python":
            continue
        path = wheels / f"{package}-{version}-py3-none-any.whl"
        path.write_bytes(b"synthetic")
        item = spec(path, "wheel")
        lock[path.name] = {k: item[k] for k in ("bytes", "sha256")}
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            dict(
                schema_version="1",
                owner_sha256=hashlib.sha256(b"me@example.org").hexdigest(),
                paid_entitlement=True,
                versions=pins,
                device="CPU",
                wheels=lock,
                rate_per_hour=3,
                budget_units=5,
                duration_s=600,
                deadline_unix=int(time.time()) + 1200,
                export_s=90,
                cleanup_s=60,
                free_mib=256,
                attach=None,
            )
        )
    )
    return profile


def _call(client, op, **kwargs):
    response = client.request(op, target="colab", **kwargs)
    assert "unprintable" not in str(response) and "https://" not in str(
        response
    )
    return response


def _submit(client, job, profile, **kwargs):
    args = dict(job=job, profile=profile, **kwargs)
    plan = _call(client, "plan", **args)["result"]
    return _call(
        client,
        "submit",
        **args,
        plan_sha256=plan["plan_sha256"],
        trust_script=True,
    )


def _ids(result):
    return {key: result[key] for key in ("run_id", "attempt")}


def _events(path, op):
    return [
        line
        for line in (path.parent / "events").read_text().splitlines()
        if line.split()[0] == op
    ]


def test_offline(client, script, provider, monkeypatch):
    """Approval binds the provider terms independently of scientific identity."""
    monkeypatch.setenv("PATH", "")
    args = dict(job=script, profile=provider)
    local = client.request("plan", job=script)["result"]
    plan = _call(client, "plan", **args)["result"]
    assert local["scientific_sha256"] == plan["scientific_sha256"]
    assert local["request_sha256"] == plan["request_sha256"]
    assert local["plan_sha256"] != plan["plan_sha256"]
    assert not client.root.exists()
    assert _call(client, "validate", **args)["error"]["code"] == "missing_cli"
    assert (
        _call(client, "submit", **args, plan_sha256=plan["plan_sha256"])[
            "error"
        ]["code"]
        == "trust_required"
    )
    for changes in (dict(keep_session=True), dict()):
        if not changes:
            _edit(provider, rate_per_hour=4)
        assert (
            _call(
                client,
                "submit",
                **args,
                **changes,
                trust_script=True,
                plan_sha256=plan["plan_sha256"],
            )["error"]["code"]
            == "stale_plan"
        )
    next((provider.parent / "wheels").iterdir()).write_bytes(b"changed")
    assert _call(client, "plan", **args)["error"]["code"] == "input_changed"


@pytest.mark.parametrize(
    "mode,code",
    [("refused", "provider"), ("zero", "budget"), ("owner", "identity")],
)
def test_preflight(client, script, provider, monkeypatch, mode, code):
    """Do not allocate on account or eligibility failures."""
    monkeypatch.setenv("SCENARIO", mode)
    assert _submit(client, script, provider)["error"]["code"] == code
    assert not _events(provider, "new")


@pytest.mark.parametrize(
    "mode",
    ["wrong_gpu", "expensive", "upload", "lost_launch", "corrupt", "download"],
)
def test_failures(client, script, provider, monkeypatch, mode):
    """Owned teardown is independent of launch and export success."""
    monkeypatch.setenv("SCENARIO", mode)
    if mode == "wrong_gpu":
        _edit(provider, device="L4")
    reply = _submit(client, script, provider)
    assert not reply["ok"] and reply["result"]["cleanup"] == "released", reply
    assert reply["result"]["retention"] == "unverified"
    if mode == "wrong_gpu":
        assert reply["error"]["code"] == "device"
        assert not _events(provider, "upload")
    assert _events(provider, "stop") == ["stop -s original"]
    again = _submit(client, script, provider)
    assert again["result"]["attempt"] == reply["result"]["attempt"]
    assert len(_events(provider, "new")) == 1


def test_unknown_allocation(client, script, provider, monkeypatch):
    """An ambiguous assignment is never adopted, stopped or duplicated."""
    monkeypatch.setenv("SCENARIO", "lost_new")
    result = _submit(client, script, provider)["result"]
    assert result["endpoint"] is None and result["possible_charges"]
    assert not _call(client, "reconcile", **_ids(result), confirm_gone=True)[
        "ok"
    ]
    assert not _call(client, "release", **_ids(result))["ok"]
    _submit(client, script, provider)
    _edit(script, submission_id="second")
    assert _submit(client, script, provider)["error"]["code"] == "cleanup"
    assert not _events(provider, "stop") and len(_events(provider, "new")) == 1
    (provider.parent / "active").unlink()
    assert (
        _call(client, "reconcile", **_ids(result), confirm_gone=True)["result"][
            "cleanup"
        ]
        == "released"
    )


@pytest.mark.parametrize("mode", ["lost_reply", "stop", "attached", "retained"])
def test_script(client, script, provider, monkeypatch, mode):
    """Verify closed script outputs and target only the original runtime."""
    monkeypatch.setenv("SCENARIO", mode)
    if mode == "attached":
        (provider.parent / "active").write_text("existing")
        _edit(provider, attach=dict(name="existing", endpoint="original"))
    reply = _submit(client, script, provider, keep_session=mode == "retained")
    result = reply["result"]
    assert result["state"] == "succeeded", reply
    assert result["retention"] == "verified_local"
    ids = _ids(result)
    restarted = ComputeClient(client.root)
    assert (
        _call(restarted, "outputs", **ids)["result"]["files"][0]["sha256"]
        == hashlib.sha256(b"10.0").hexdigest()
    )
    if mode == "attached":
        assert not _call(client, "release", **ids)["ok"]
        assert not _events(provider, "new") and not _events(provider, "stop")
    elif mode == "stop":
        assert not reply["ok"] and result["possible_charges"]
        monkeypatch.setenv("SCENARIO", "owner")
        assert not _call(client, "release", **ids)["ok"]
        monkeypatch.setenv("SCENARIO", "reuse")
        assert (
            _call(client, "release", **ids)["result"]["cleanup"] == "released"
        )
        assert len(_events(provider, "stop")) == 1
    elif mode == "retained":
        assert result["cleanup"] == "kept"
        monkeypatch.setattr(_colab.time, "time", lambda: result["deadline"] + 1)
        assert _call(restarted, "lookup", submission_id="private-001")[
            "result"
        ]["expired"]
        assert (
            _call(restarted, "reconcile", **ids)["result"]["cleanup"]
            == "released"
        )
    else:
        assert result["transport_status"] == 255
        assert result["account_usage_delta"] == 2
        assert _submit(client, script, provider)["ok"]
        assert len(_events(provider, "new")) == 1


def test_recipe(client, recipe, provider):
    """Run the installed Brownian resolver and archive verifier on CPU."""
    _edit(provider, device="L4")
    assert (
        _call(client, "plan", job=recipe, profile=provider)["error"]["code"]
        == "unsupported"
    )
    _edit(provider, device="CPU")
    result = _submit(client, recipe, provider)["result"]
    assert result["state"] == "succeeded", result
    files = _call(client, "outputs", **_ids(result))["result"]["files"]
    assert [f["path"] for f in files] == ["history.analysis", "summary.json"]


@pytest.mark.parametrize("failure", ["runner_failed", "timeout"])
def test_study_failure(client, script, provider, failure):
    """A foreground error or timeout has a separate completion record."""
    entry = script.parent / "files/scale.py"
    entry.write_text(
        "raise SystemExit(17)"
        if failure == "runner_failed"
        else "import time\ntime.sleep(30)"
    )
    job = json.loads(script.read_bytes())
    job["resources"]["walltime_s"] = 2
    _edit(script, entry_point=spec(entry, "python"), resources=job["resources"])
    reply = _submit(client, script, provider)
    assert reply["error"]["code"] == failure, reply
    assert reply["result"]["state"] == "failed"
    assert reply["result"]["cleanup"] == "released"


def test_cli_fixtures(client, provider, script, monkeypatch, capsys):
    """Freeze CLI discovery and errors without any provider on PATH."""
    from particula.remote.__main__ import main

    monkeypatch.setenv("PATH", "")
    fixture = json.loads((FIXTURES / "colab.json").read_bytes())
    for key, argv in (
        ("capabilities", ["capabilities"]),
        ("unsupported", ["persist"]),
        ("missing_cli", ["validate", str(script), "--profile", str(provider)]),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "particula-compute",
                *argv,
                "--target",
                "colab",
                "--root",
                str(client.root),
            ],
        )
        assert main() == int(key != "capabilities")
        assert json.loads(capsys.readouterr().out) == fixture[key]


def test_client_loss(client, script, provider, monkeypatch):
    """Recover a launch after process death without replaying any command."""

    def crash(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(_colab, "_finish", crash)
        patch.setattr(_colab._colab_transfer, "export", crash)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider)
    restarted = ComputeClient(client.root)
    status = _call(restarted, "runs")["result"]["runs"][0]
    assert status["possible_charges"] and status["state"] == "unknown"
    assert status["phase"] == "running" and status["endpoint"] == "original"
    events = _events(provider, "ssh")
    assert (
        _call(restarted, "reconcile", **_ids(status))["result"]["state"]
        == "succeeded"
    )
    assert (
        _call(restarted, "release", **_ids(status))["result"]["cleanup"]
        == "released"
    )
    assert (
        _events(provider, "ssh") == events
        and len(_events(provider, "new")) == 1
    )
