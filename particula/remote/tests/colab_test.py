"""Exercise a private Colab profile without Google software or credentials."""

import hashlib
import json
import os
import site
import subprocess
import sys
import time
import venv
import zipfile
from pathlib import Path

import numpy as np
import pytest

import particula
from particula.execution.analysis_io import load_analysis
from particula.recipes.tests.brownian_test import _direct, _initial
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
    monkeypatch.setenv(
        "PARTICULA_COLAB_SSH_IDENTITY", str(tmp_path / "local-only")
    )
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
    ["wrong_gpu", "expensive", "upload", "corrupt", "download"],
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
    args = dict(job=recipe, profile=provider)
    plan = _call(client, "plan", **args)["result"]
    local = client.request("plan", job=recipe)["result"]
    assert plan["scientific_sha256"] == local["scientific_sha256"]
    assert plan["plan_sha256"] != local["plan_sha256"]
    result = _call(client, "submit", **args, plan_sha256=plan["plan_sha256"])[
        "result"
    ]
    assert result["state"] == "succeeded", result
    files = _call(client, "outputs", **_ids(result))["result"]["files"]
    assert [f["path"] for f in files] == ["history.analysis", "summary.json"]
    attempt = (
        client.root
        / "colab"
        / result["run_id"]
        / "attempts"
        / result["attempt"]
    )
    arrays = load_analysis(attempt / "work/history.analysis").arrays
    counts, masses = _direct(_initial(0.25))
    np.testing.assert_array_equal(arrays["time"], np.arange(11))
    np.testing.assert_array_equal(arrays["volume"], 0.25)
    np.testing.assert_array_equal(arrays["particle_population"], counts)
    np.testing.assert_array_equal(arrays["particle_masses"], masses)
    np.testing.assert_allclose(
        arrays["number_density"], counts.sum(-1) / 0.25, rtol=1e-14, atol=0
    )
    inventory = arrays["particle_mass_density"][..., 0]
    np.testing.assert_allclose(
        inventory, (counts * masses[..., 0]).sum(-1) / 0.25, rtol=1e-14, atol=0
    )
    assert np.max(abs(inventory / inventory[0] - 1)) < 3.3e-6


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


@pytest.mark.parametrize("mode", ["late", "lost_launch"])
def test_pending_launch(client, script, provider, monkeypatch, mode):
    """Protect uncertain work until evidence arrives or cleanup is due."""
    monkeypatch.setenv("SCENARIO", mode)
    result = _submit(client, script, provider)["result"]
    ids = _ids(result)
    assert result["state"] == "unknown" and result["possible_charges"]
    assert result["cleanup"] == "pending" and not _events(provider, "stop")
    assert _call(client, "release", **ids)["error"]["code"] == "busy"
    original = _events(provider, "ssh")
    assert _ids(_submit(client, script, provider)["result"]) == ids
    monkeypatch.delenv("SCENARIO")
    if mode == "lost_launch":
        monkeypatch.setattr(
            _colab.time, "time", lambda: result["deadline"] - 60
        )
    recovered = _call(ComputeClient(client.root), "reconcile", **ids)["result"]
    assert recovered["cleanup"] == "released"
    assert recovered["retention"] == (
        "verified_local" if mode == "late" else "unverified"
    )
    assert (
        _events(provider, "ssh") == original
        and len(_events(provider, "new")) == 1
    )
    assert _events(provider, "stop") == ["stop -s original"]


@pytest.mark.parametrize("point", ["reserve", "bind", "stage"])
def test_atomic_recovery(client, script, provider, monkeypatch, point):
    """Interrupt the status write on either side of actual allocation."""
    original = _colab.write

    def interrupt(path, record):
        if path.name == "status.json" and (
            (point == "reserve" and record["phase"] == "reserved")
            or (point == "bind" and record["endpoint"])
        ):
            raise KeyboardInterrupt
        original(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_colab, "write", interrupt)
        if point == "stage":

            def crash(*args):
                raise KeyboardInterrupt

            patch.setattr(_colab._colab_transfer, "stage", crash)
        patch.setattr(_colab, "_finish", lambda *args: None)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider)
    restarted = ComputeClient(client.root)
    runs = _call(restarted, "runs")["result"]["runs"]
    if point == "reserve":
        assert not runs and not _events(provider, "new")
        monkeypatch.setenv("SCENARIO", "upload")
        assert (
            _submit(client, script, provider)["result"]["cleanup"] == "released"
        )
    else:
        status = runs[0]
        assert status["endpoint"] == "original"
        assert (
            _submit(restarted, script, provider)["result"]["endpoint"]
            == "original"
        )
        recovered = _call(restarted, "reconcile", **_ids(status))["result"]
        assert recovered["cleanup"] == "released"
        assert recovered["state"] == "failed"
        assert recovered["error"] == "interrupted"
        assert not _events(provider, "ssh")
    assert len(_events(provider, "new")) == 1
    assert _events(provider, "stop") == ["stop -s original"]


@pytest.mark.parametrize("seconds", [5, 25])
def test_cleanup_reserve(monkeypatch, seconds):
    """Three slow calls cannot silently consume the entire stop window."""
    from particula.remote._records import ComputeError

    clock = [100.0]
    stopped = []
    cli = _colab.Colab(
        {
            "attach": None,
            "cleanup_s": 60,
            "owner_sha256": hashlib.sha256(b"me@example.org").hexdigest(),
        }
    )

    def slow(args, timeout, **kwargs):
        if "stop" in args:
            stopped.append(clock[0])
        if timeout < seconds:
            clock[0] += timeout
            raise subprocess.TimeoutExpired(args, timeout)
        clock[0] += seconds
        replies = {
            "version": "Version: 0.8.1",
            "whoami": "Auth provider: oauth2\nEmail: me@example.org",
            "sessions": (
                "[colab] No active sessions found on server."
                if stopped
                else "[chosen] original | Hardware: CPU | Shape: Standard | Variant: DEFAULT"
            ),
            "usage": "Current balance: 100.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0",
        }
        return subprocess.CompletedProcess(
            args, 0, replies.get(args[1], "").encode(), b""
        )

    monkeypatch.setattr(_colab.time, "time", lambda: clock[0])
    monkeypatch.setattr(subprocess, "run", slow)
    status = dict(
        cleanup="pending",
        deadline=160,
        owned=True,
        name="chosen",
        endpoint="original",
        before={"balance": 100},
    )
    if seconds == 25:
        with pytest.raises(ComputeError):
            _colab._release(cli, status)
        assert (
            not stopped and clock[0] <= 120 and status["cleanup"] == "pending"
        )
    else:
        _colab._release(cli, status)
        assert (
            stopped == [115]
            and clock[0] <= 160
            and status["cleanup"] == "released"
        )


def test_readback_damage(client, script, provider):
    """A historical success cannot certify missing evidence or changed data."""
    status = _submit(client, script, provider, keep_session=True)["result"]
    ids = _ids(status)
    attempt = (
        client.root / "colab" / ids["run_id"] / "attempts" / ids["attempt"]
    )
    restarted = ComputeClient(client.root)
    for item in (
        "start.json",
        "completion.json",
        "receipt.json",
        "work/result.txt",
    ):
        path = attempt / item
        data = path.read_bytes()
        path.unlink()
        if item.endswith(".txt"):
            path.write_text("changed")
        for reply in (
            _call(restarted, "status", **ids),
            _submit(restarted, script, provider, keep_session=True),
        ):
            assert reply["error"]["code"] == "integrity"
            ref = reply["result"]
            assert (
                ref["state"] == "succeeded" and ref["retention"] == "unverified"
            )
            assert (
                _ids(ref) == ids and ref["release"] and ref["possible_charges"]
            )
        path.write_bytes(data)
    (attempt / "start.json").unlink()
    result = _call(restarted, "release", **ids)["result"]
    assert (
        result["cleanup"] == "released" and result["retention"] == "unverified"
    )
    assert len(_events(provider, "new")) == 1


@pytest.mark.parametrize("missing", [True, False])
def test_private_diagnostics(client, script, provider, monkeypatch, missing):
    """Keep the last bytes of each stream private even on failed studies."""
    if missing:
        monkeypatch.setenv("SCENARIO", "missing_logs")
    source = script.parent / "files/scale.py"
    source.write_text(
        "import sys\nprint('a'*10000+'private-output')\n"
        "print('private-error',file=sys.stderr)\nraise SystemExit(7)"
    )
    _edit(script, entry_point=spec(source, "python"))
    reply = _submit(client, script, provider)
    status = reply["result"]
    assert status["cleanup"] == "released" and status["state"] == "failed"
    assert "private-output" not in str(reply) and "private-error" not in str(
        reply
    )
    assert status["diagnostics"] == ("unavailable" if missing else "saved")
    if not missing:
        attempt = (
            client.root
            / "colab"
            / status["run_id"]
            / "attempts"
            / status["attempt"]
        )
        logs = json.loads((attempt / "diagnostics.json").read_bytes())
        assert len(logs["stdout"]) <= 8192 and logs["stdout"].endswith(
            "private-output"
        )
        assert logs["stderr"] == "private-error"


@pytest.mark.parametrize("complete", [True, False])
def test_bootstrap_no_direct_dependency(tmp_path, complete):
    """A local direct dependency outside the lock must never be installed."""
    from particula.remote._colab_plan import BOOTSTRAP
    from particula.remote._records import fingerprint, write

    def wheel(package, dependency=""):
        path = tmp_path / f"{package}-1.0-py3-none-any.whl"
        meta = f"{package}-1.0.dist-info/"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                meta + "METADATA",
                f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.0\n{dependency}\n",
            )
            archive.writestr(
                meta + "WHEEL",
                "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            )
            archive.writestr(meta + "RECORD", "")
            archive.writestr(package + ".py", "")
        return path

    other = wheel("unlisted")
    locked = wheel("locked", f"Requires-Dist: unlisted @ {other.as_uri()}")
    request = tmp_path / "request.json"
    wheels = [locked, other] if complete else [locked]
    write(
        request,
        {"device": "CPU", "wheels": {p.name: fingerprint(p) for p in wheels}},
    )
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-I",
            "-c",
            BOOTSTRAP.read_text(),
            "install",
            str(tmp_path),
            fingerprint(request)["sha256"],
            str(time.time() + 90),
        ],
        capture_output=True,
        check=False,
    )
    assert (result.returncode == 0) is complete
    assert list((tmp_path / "env").rglob("locked.py"))
    assert bool(list((tmp_path / "env").rglob("unlisted.py"))) is complete


def test_expired_submit(client, script, provider):
    """Reject a stale time window without even contacting the CLI."""
    _edit(provider, deadline_unix=1)
    assert _submit(client, script, provider)["error"]["code"] == "deadline"
    assert not (provider.parent / "events").exists()


def test_recovery_export_failure(client, script, provider, monkeypatch):
    """Reconcile a completed job with corrupt data and release its runtime."""

    def crash(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(_colab, "_finish", crash)
        patch.setattr(_colab._colab_transfer, "export", crash)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider)
    ids = _ids(_call(client, "runs")["result"]["runs"][0])
    monkeypatch.setenv("SCENARIO", "corrupt")
    assert _call(client, "reconcile", **ids)["error"]["code"] == "integrity"
    result = _call(client, "status", **ids)["result"]
    assert (
        result["error"] == "integrity" and result["retention"] == "unverified"
    )
    assert result["exit_status"] == 0 and result["cleanup"] == "released"
    assert _events(provider, "stop") == ["stop -s original"]


@pytest.mark.parametrize("point", ["before", "after"])
def test_stop_interruption(client, script, provider, monkeypatch, point):
    """Never lose verified evidence during terminal cleanup publication."""
    original = _colab.write

    def crash(path, record):
        if record.get("cleanup") == "released":
            raise KeyboardInterrupt
        original(path, record)
        if point == "before" and record.get("phase") == "complete":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(_colab, "write", crash)
        if point == "before":
            patch.setattr(_colab, "_cleanup", lambda *args: None)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider)
    client = ComputeClient(client.root)
    ids = _ids(_call(client, "runs")["result"]["runs"][0])
    for _ in range(2):
        status = _call(client, "reconcile", **ids)["result"]
        assert (
            status["state"] == "succeeded"
            and status["retention"] == "verified_local"
        )
        assert status["cleanup"] == "released"
        assert _call(client, "outputs", **ids)["ok"]
    assert _events(provider, "stop") == ["stop -s original"]


def test_midrun_banner(client, script, provider, monkeypatch):
    """A new cached announcement must not strand a running assignment."""
    monkeypatch.setenv("SCENARIO", "banner")
    result = _submit(client, script, provider)["result"]
    assert result["cleanup"] == "released"
    assert result["account_usage_delta"] == 2
    assert result["state"] == "succeeded"
    assert _events(provider, "stop") == ["stop -s original"]
    monkeypatch.setenv("SCENARIO", "unknown_line")
    assert (
        _call(client, "sessions", profile=provider)["error"]["code"]
        == "identity"
    )


def test_daily_banner():
    """Accept only known command suggestions with the complete disable hint."""
    from particula.remote._colab_cli import _payload

    update = "[colab] A new version of Colab CLI is available: 1.0.0 (current: 0.8.1)\n"
    hint = '[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json\n\n'
    optional = (
        "[colab] You can run 'colab update --install' to upgrade in place.\n"
    )
    for command in ("pip install --upgrade", "uv tool install -U"):
        for line in ("", optional):
            banner = (
                update
                + line
                + f"[colab] Run '{command} google-colab-cli' to update.\n"
            )
            assert _payload(banner + hint + "data") == "data"
            assert _payload(banner + "data") != "data"
            assert _payload("other\n" + banner + hint + "data") != "data"
            assert _payload(banner + hint + "other\ndata") == "other\ndata"
