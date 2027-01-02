"""Exercise a private Colab profile without Google software or credentials."""

import hashlib
import json
import os
import py_compile
import shlex
import shutil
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


def _install_cli(tmp_path, monkeypatch):
    """Keep the selected interpreter out of the kernel's short shebang."""
    # Each poll starts a fresh interpreter. Compile the double once, next
    # to its private session files so __file__ still selects this test's VM.
    script = tmp_path / "fake_colab.pyc"
    py_compile.compile(FIXTURES / "fake_colab.py", cfile=script, doraise=True)
    # The CLI double uses only the standard library. Avoid loading site
    # packages on every poll. The supervisor still uses its own environment.
    command = shlex.join([sys.executable, "-I", "-S", str(script)])
    cli = tmp_path / "colab"
    cli.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
    cli.chmod(0o700)
    # A broken test launcher must never fall through to an installed CLI.
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("SCENARIO", raising=False)


@pytest.fixture
def provider(tmp_path, client, monkeypatch):
    """Put a subprocess double on PATH and isolate the child imports."""
    _install_cli(tmp_path, monkeypatch)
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
        "warp_lang": "1.11.0",
        "matplotlib": "3.8.0",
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


def test_cli_launcher(tmp_path, monkeypatch):
    """Long prefixes and spaces preserve argv and cannot select a host CLI."""
    from particula.remote._records import ComputeError

    prefix = tmp_path / ("conda prefix " + "a" * 125) / ("b" * 125)
    # A bare link to a copied venv interpreter loses its pyvenv.cfg and
    # may fail to locate the standard library before the CLI double runs.
    venv.EnvBuilder(symlinks=True, with_pip=False).create(prefix)
    interpreter = prefix / "bin/python"
    monkeypatch.setattr(sys, "executable", str(interpreter))
    fallback = tmp_path / "colab"
    fallback.write_text("#!/bin/sh\nexit 1\n")
    fallback.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    folder = tmp_path / "fixture's bin"
    folder.mkdir()
    _install_cli(folder, monkeypatch)
    cli = _colab.Colab({})
    assert cli.checked("--config", "a path", "version") == "Version: 0.8.1"
    assert (folder / "events").read_text() == "version\n"

    (folder / "colab").unlink()
    with pytest.raises(ComputeError) as error:
        cli.checked("version")
    assert error.value.code == "missing_cli"


def test_cli_invalid_owner_encoding_stops_before_listing(tmp_path, monkeypatch):
    """An unreadable account response cannot authorize session discovery."""
    from particula.remote._records import ComputeError

    _install_cli(tmp_path, monkeypatch)
    monkeypatch.setenv("SCENARIO", "malformed_owner")
    with pytest.raises(
        ComputeError, match="Invalid Colab response encoding"
    ) as error:
        _colab.Colab({}).assignments()
    assert error.value.code == "provider"
    assert (tmp_path / "events").read_text().splitlines() == [
        "version",
        "whoami",
    ]


def test_pruning_notice_requires_an_explicit_listing(monkeypatch):
    """Pruning stale local records alone cannot prove remote absence."""
    from particula.remote._records import ComputeError

    cli = _colab.Colab({})
    monkeypatch.setattr(cli, "owner", lambda: None)
    listing = "[colab] Pruned 2 stale local session(s)."
    monkeypatch.setattr(cli, "checked", lambda command: listing)
    with pytest.raises(ComputeError, match="Incomplete session listing"):
        cli.assignments()
    listing += "\n[colab] No active sessions found on server."
    assert cli.assignments() == []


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


@pytest.mark.remote_integration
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


def test_recipe_plan(client, recipe, provider):
    """Bind the same science to distinct targets without starting a job."""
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
    assert not (provider.parent / "events").exists()
    assert not client.root.exists()


def test_development_recipe_plan(client, recipe, provider, monkeypatch):
    """Bind the full build to the plan and require its exact locked wheel."""
    args = dict(job=recipe, profile=provider)
    original = _call(client, "plan", **args)["result"]
    version = "0.6.0.dev20261221"
    if version == particula.__version__:
        version = "0.6.0.dev20261220"
    monkeypatch.setattr(particula, "__version__", version)
    profile = json.loads(provider.read_bytes())
    profile["versions"]["particula"] = version
    _edit(provider, versions=profile["versions"])
    assert _call(client, "plan", **args)["error"]["code"] == "environment"

    wheels = profile["wheels"]
    old = next(name for name in wheels if name.startswith("particula-"))
    new = f"particula-{version}-py3-none-any.whl"
    root = provider.parent / "wheels"
    (root / old).rename(root / new)
    wheels[new] = wheels.pop(old)
    _edit(provider, wheels=wheels)
    plan = _call(client, "plan", **args)["result"]
    assert plan["environment"]["versions"]["particula"] == version
    assert plan["scientific_sha256"] == original["scientific_sha256"]
    assert plan["plan_sha256"] != original["plan_sha256"]
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261222")
    assert _call(client, "plan", **args)["error"]["code"] == "environment"
    assert not (provider.parent / "events").exists()
    assert not client.root.exists()


@pytest.mark.remote_integration
def test_recipe(client, recipe, provider):
    """Run the installed Brownian resolver and archive verifier on CPU."""
    args = dict(job=recipe, profile=provider)
    plan = _call(client, "plan", **args)["result"]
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
    assert np.max(abs(inventory / inventory[0] - 1)) < 5.1e-8


@pytest.mark.parametrize(
    "scenario,exit_status,walltime_s",
    [
        pytest.param("runner_failed", 17, 2, id="runner_failed"),
        pytest.param("missing_logs", 7, 60, id="missing_logs"),
        pytest.param("timeout", 124, 2, id="timeout", marks=pytest.mark.slow),
    ],
)
def test_study_failure(
    client, script, provider, monkeypatch, scenario, exit_status, walltime_s
):
    """Keep study failure and cleanup independent of private log delivery."""
    if scenario == "missing_logs":
        monkeypatch.setenv("SCENARIO", "missing_logs")
    entry = script.parent / "files/scale.py"
    entry.write_text(
        "import time\ntime.sleep(30)"
        if scenario == "timeout"
        else (
            "import sys\nprint('a'*10000+'private-output')\n"
            "print('private-error',file=sys.stderr)\n"
            f"raise SystemExit({exit_status})"
        )
    )
    job = json.loads(script.read_bytes())
    job["resources"]["walltime_s"] = walltime_s
    _edit(script, entry_point=spec(entry, "python"), resources=job["resources"])
    reply = _submit(client, script, provider)
    status = reply["result"]
    expected = "timeout" if scenario == "timeout" else "runner_failed"
    assert reply["error"]["code"] == expected, reply
    assert status["exit_status"] == exit_status
    assert status["state"] == "failed" and status["cleanup"] == "released"
    assert "private-output" not in str(reply) and "private-error" not in str(
        reply
    )
    attempt = (
        client.root
        / "colab"
        / status["run_id"]
        / "attempts"
        / status["attempt"]
    )
    path = attempt / "diagnostics.json"
    if scenario == "missing_logs":
        assert status["diagnostics"] == "unavailable"
        assert not path.exists()
        return

    assert status["diagnostics"] == "saved"
    assert path.stat().st_mode & 0o777 == 0o600
    logs = json.loads(path.read_bytes())
    if scenario == "timeout":
        assert logs["stdout"] == logs["stderr"] == ""
    else:
        # The final newline occupies one byte of the raw 8 KiB tail.
        assert logs["stdout"] == ("a" * 10000 + "private-output\n")[-8192:-1]
        assert logs["stderr"] == "private-error"


def test_cli_fixtures(client, provider, script, monkeypatch, capsys):
    """Freeze CLI discovery and errors without any provider on PATH."""
    from particula.remote.__main__ import main

    monkeypatch.setenv("PATH", "")
    fixture = json.loads((FIXTURES / "colab.json").read_bytes())
    for key, argv in (
        ("capabilities", ["capabilities"]),
        ("unsupported", ["retry"]),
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
@pytest.mark.parametrize("release_error", ["local_io", "integrity"])
def test_readback_damage(client, script, provider, monkeypatch, release_error):
    """A historical success cannot certify missing evidence or changed data."""
    status = _submit(client, script, provider, keep_session=True)["result"]
    ids = _ids(status)
    attempt = (
        client.root / "colab" / ids["run_id"] / "attempts" / ids["attempt"]
    )
    restarted = ComputeClient(client.root)

    def check_readback(error=None):
        for reply in (
            _call(restarted, "status", **ids),
            _call(restarted, "outputs", **ids),
            _submit(restarted, script, provider, keep_session=True),
        ):
            if error is None:
                assert reply["ok"]
                continue
            assert reply["error"]["code"] == error
            ref = reply["result"]
            assert (
                ref["state"] == "succeeded" and ref["retention"] == "unverified"
            )
            assert (
                _ids(ref) == ids and ref["release"] and ref["possible_charges"]
            )

    for item in (
        "start.json",
        "completion.json",
        "receipt.json",
        "work/result.txt",
    ):
        path = attempt / item
        data = path.read_bytes()
        path.unlink()
        check_readback("integrity")
        path.write_text("changed")
        check_readback("integrity")
        path.write_bytes(data)
    check_readback()
    original = Path.open

    def deny(path, *args, **kwargs):
        if path == attempt / "work/result.txt":
            raise PermissionError("unprintable")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", deny)
        check_readback("local_io")
    check_readback()
    if release_error == "local_io":
        monkeypatch.setattr(Path, "open", deny)
    else:
        (attempt / "start.json").unlink()
    result = _call(restarted, "release", **ids)["result"]
    assert result["evidence_error"] == release_error
    assert (
        result["cleanup"] == "released" and result["retention"] == "unverified"
    )
    assert len(_events(provider, "new")) == 1
    assert _events(provider, "stop") == ["stop -s original"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Colab probe")
def test_probe_target_filesystem(tmp_path, monkeypatch):
    """Use the deepest existing ancestor, even when SSH starts elsewhere."""
    from types import SimpleNamespace

    from particula.remote import _colab_bootstrap as bootstrap

    content = tmp_path / "content"
    content.mkdir()
    target = content / "particula/run/attempts/attempt"
    observed = []

    def usage(path):
        observed.append(path)
        return SimpleNamespace(free=27 * 1024**2)

    monkeypatch.setattr(bootstrap.shutil, "disk_usage", usage)
    assert bootstrap.probe("CPU", target)["free_mib"] == 27
    target.parent.mkdir(parents=True)
    bootstrap.probe("CPU", target)
    assert observed == [content, target.parent] and not target.exists()


@pytest.fixture
def wheel(tmp_path):
    """Build the same pure-Python wheels for pip and isolated version checks."""

    def build(package, dependency="", version="1.0", module=None):
        path = tmp_path / f"{package}-{version}-py3-none-any.whl"
        meta = f"{package}-{version}.dist-info/"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                meta + "METADATA",
                f"Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n{dependency}\n",
            )
            archive.writestr(
                meta + "WHEEL",
                "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            )
            archive.writestr(meta + "RECORD", "")
            archive.writestr((module or package) + ".py", "")
        return path

    return build


@pytest.mark.parametrize(
    "case, label",
    [
        ("complete", "ready"),
        ("omitted", "pip_check"),
        ("l4", "ready"),
        # Successful imports alone must not satisfy the installer.
        ("rc_warp", "extras"),
        ("missing_import", "extras"),
    ],
)
def test_bootstrap_no_direct_dependency(tmp_path, wheel, case, label):
    """Install only locked bytes and check L4 versions and imports offline."""
    from particula.remote._colab_plan import BOOTSTRAP
    from particula.remote._records import fingerprint, write

    folder = tmp_path / "attempt"
    create = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-I",
            str(BOOTSTRAP),
            "create",
            str(folder),
            "a" * 64,
            str(time.time() + 90),
        ],
        capture_output=True,
        check=True,
    )
    assert create.stdout == f"particula-create-v1 {'a' * 64} ready\n".encode()
    other = wheel("unlisted")
    locked = wheel("locked", f"Requires-Dist: unlisted @ {other.as_uri()}")
    request = folder / "request.json"
    wheels = [locked] if case == "omitted" else [locked, other]
    device = "CPU" if case in ("complete", "omitted") else "L4"
    if device == "L4":
        wheels += [
            wheel(
                "warp_lang",
                version="1.11.0rc1" if case == "rc_warp" else "1.11.0",
                module=None if case == "missing_import" else "warp",
            ),
            wheel("matplotlib", version="3.8.0"),
        ]
    if case == "complete":
        with zipfile.ZipFile(locked, "a") as archive:
            archive.writestr("padding.bin", bytes(8 * 1024**2))
    wheels = [p.rename(folder / p.name) for p in wheels]
    write(
        request,
        {
            "device": device,
            "wheels": {p.name: fingerprint(p) for p in wheels},
            "retain_environment": case == "complete",
        },
    )
    if case == "complete":
        wheel_path = folder / locked.name
        data = wheel_path.read_bytes()
        wheel_path.unlink()
        for offset in (0, 8388608):
            (folder / f"{locked.name}.part{offset}").write_bytes(
                data[offset : offset + 8388608]
            )
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-I",
            "-c",
            BOOTSTRAP.read_text(),
            "install",
            str(folder),
            fingerprint(request)["sha256"],
            str(time.time() + 90),
        ],
        capture_output=True,
        check=False,
    )
    if case == "complete":
        from particula.remote._colab_bootstrap import _environment_digest

        pin = _environment_digest(folder / "env")
        followup = tmp_path / "followup"
        output = subprocess.check_output(  # noqa: S603
            [
                sys.executable,
                "-I",
                str(BOOTSTRAP),
                "reuse",
                str(followup),
                "b" * 64,
                str(folder),
                pin,
            ]
        )
        assert output == f"particula-reuse-v1 {'b' * 64} ready\n".encode()
        assert (followup / "work").is_dir() and not (followup / "env").exists()
        assert _environment_digest(folder / "env") == pin
        assert result.stdout.endswith(f" ready {pin}\n".encode())
    suffix = f" {pin}" if case == "complete" else ""
    expected = (
        f"particula-setup-v1 {fingerprint(request)['sha256']} {label}{suffix}\n"
    )
    assert result.stdout == expected.encode() and not result.stderr
    assert (result.returncode == 0) == (label == "ready")
    assert not list(folder.glob("*.part*"))
    assert list((folder / "env").rglob("locked.py"))
    assert bool(list((folder / "env").rglob("unlisted.py"))) == (
        case != "omitted"
    )


@pytest.mark.parametrize(
    "warp, plot, error",
    [
        pytest.param("1.10.0", "3.8.0", "Unsupported", id="old_warp"),
        pytest.param("1.11.0", "3.7.0", "Unsupported", id="old_plot"),
        pytest.param("1.11.0", "3.8.0.dev1", "Expected stable", id="dev_plot"),
        pytest.param("1.11.0", "3.10.0", None, id="two_digit_minor"),
    ],
)
def test_bootstrap_extras(tmp_path, wheel, warp, plot, error):
    """Check installed versions independently of pip and import failures."""
    from particula.remote._colab_bootstrap import _VALIDATE_EXTRAS

    # These pure-Python wheels already have the installed layout. Keep real
    # imports and metadata discovery without bootstrapping pip for every pin.
    env = tmp_path / "env"
    venv.EnvBuilder(symlinks=True, with_pip=False).create(env)
    packages = next((env / "lib").glob("*/site-packages"))
    for path in (
        wheel("warp_lang", version=warp, module="warp"),
        wheel("matplotlib", version=plot),
    ):
        with zipfile.ZipFile(path) as archive:
            archive.extractall(packages)

    result = subprocess.run(  # noqa: S603
        [env / "bin/python", "-I", "-c", _VALIDATE_EXTRAS],
        capture_output=True,
        text=True,
        check=False,
    )
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1
        assert result.stderr.strip().endswith(
            f"ValueError: {error} optional dependency"
        )


def test_expired_submit(client, script, provider):
    """Reject a stale time window without even contacting the CLI."""
    _edit(provider, deadline_unix=1)
    assert _submit(client, script, provider)["error"]["code"] == "deadline"
    assert not (provider.parent / "events").exists()


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
@pytest.mark.parametrize("mode", ["attached", "lost_launch"])
def test_late_attached(client, script, provider, monkeypatch, mode):
    """After cutoff only bounded discovery can settle an external assignment."""
    active = provider.parent / "active"
    active.write_text("existing")
    _edit(provider, attach=dict(name="existing", endpoint="original"))
    monkeypatch.setenv("SCENARIO", mode)
    status = _submit(client, script, provider)["result"]
    assert status["state"] == ("succeeded" if mode == "attached" else "unknown")
    ids = _ids(status)
    events = provider.parent / "events"
    events.write_text("")
    restarted = ComputeClient(client.root)
    original = _colab.Colab.call

    def bounded(cli, *args, **kwargs):
        assert 0 < cli.until - time.time() <= 30
        assert args[0] in ("version", "whoami", "sessions", "usage")
        return original(cli, *args, **kwargs)

    monkeypatch.setattr(_colab.Colab, "call", bounded)
    for offset in (-60, 1):
        now = status["deadline"] + offset
        monkeypatch.setattr(_colab.time, "time", lambda now=now: now)
        current = _call(restarted, "reconcile", **ids)["result"]
        assert _ids(current) == ids and current["cleanup"] == "external"
        assert current["state"] == status["state"]
        assert current["deadline"] == status["deadline"]
        assert current["possible_charges"] and current["release"] is None
    active.unlink()
    for invalid in ("owner", "count"):
        monkeypatch.setenv("SCENARIO", invalid)
        assert (
            _call(restarted, "reconcile", **ids)["error"]["code"] == "identity"
        )
        assert (
            _call(restarted, "status", **ids)["result"]["cleanup"] == "external"
        )
    monkeypatch.delenv("SCENARIO")
    gone = _call(restarted, "reconcile", **ids)["result"]
    assert gone["cleanup"] == "released" and not gone["possible_charges"]
    assert gone["after"]["rate_per_hour"] == 0 and _ids(gone) == ids
    assert gone["state"] == status["state"] and gone["endpoint"] == "original"
    assert not gone["owned"] and gone["release"] is None
    assert len(_events(provider, "usage")) == 4


@pytest.mark.parametrize("mode", ["setup_failure", "install"])
def test_setup_failure(client, script, provider, monkeypatch, mode):
    """Keep recognized setup failures private and never dispatch the worker."""
    monkeypatch.setenv("SCENARIO", mode)
    reply = _submit(client, script, provider)
    assert reply["error"]["code"] == "provider"
    result = reply["result"]
    assert result["staging"] == {"step": "setup"}
    expected = "install" if mode == "setup_failure" else None
    assert result.get("setup_failure") == expected
    assert result["state"] == "failed" and result["cleanup"] == "released"
    restored = _call(ComputeClient(client.root), "status", **_ids(result))
    assert restored["result"].get("setup_failure") == expected
    assert len(_events(provider, "ssh")) == 3
    assert _events(provider, "stop") == ["stop -s original"]


@pytest.mark.remote_integration
@pytest.mark.parametrize("scenario", ["active", "gone", "damaged"])
def test_export_before_finish(client, script, provider, monkeypatch, scenario):
    """Recover a complete copy after client death, independent of teardown."""
    from particula.remote._colab_transfer import verify_local

    def crash(cli, run, status, attempt):
        assert verify_local(run, status, attempt)["files"]
        assert (attempt.parents[1] / "copies.json").is_file()
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(_colab, "_finish", crash)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider)
    client = ComputeClient(client.root)
    ref = _call(client, "runs")["result"]["runs"][0]
    ids = _ids(ref)
    run = client.root / "colab" / ids["run_id"]
    attempt = run / "attempts" / ids["attempt"]
    monkeypatch.setattr(_colab.time, "time", lambda: ref["deadline"] - 50)
    calls = {op: _events(provider, op) for op in ("new", "ssh", "download")}
    if scenario == "gone":
        (provider.parent / "active").unlink()
    if scenario == "damaged":
        # First prove cleanup can proceed without the last record. Then
        # challenge every other link after the original assignment is gone.
        for path, changes in (
            (run / "copies.json", None),
            (run / "copies.json", {"attempt": "other"}),
            (run / "copies.json", {"copies": []}),
            (attempt / "start.json", {"run_id": "other"}),
            (attempt / "completion.json", {"exit_status": 1}),
            (attempt / "completion.json", {"timeout": True}),
            (attempt / "completion.json", {"diagnostics_sha256": "0" * 64}),
            (attempt / "outputs.json", {"files": []}),
            (attempt / "receipt.json", {"exit_status": 1}),
            (attempt / "work/result.txt", None),
        ):
            old = path.read_bytes()
            if changes is None:
                path.unlink()
            else:
                _edit(path, **changes)
            reply = _call(client, "reconcile", **ids)
            assert reply["error"]["code"] == "integrity"
            status = reply["result"]
            assert status["cleanup"] == "released"
            assert (
                status["retention"] == "unverified"
                and status["state"] == "unknown"
            )
            assert not _call(client, "outputs", **ids)["ok"]
            path.write_bytes(old)

    for _ in range(2):
        recovery = _call(ComputeClient(client.root), "reconcile", **ids)
        assert recovery["ok"]
        status = recovery["result"]
        assert _ids(status) == ids and status["cleanup"] == "released"
        assert (
            status["state"] == "succeeded"
            and status["retention"] == "verified_local"
        )
        assert _call(client, "outputs", **ids)["ok"]
        assert (
            json.loads((attempt / "status.json").read_bytes())["state"]
            == "succeeded"
        )
    assert _events(provider, "stop") == (
        [] if scenario == "gone" else ["stop -s original"]
    )
    assert all(
        _events(provider, op) == previous for op, previous in calls.items()
    )


@pytest.mark.parametrize(
    "failure", ["request", "wheels", "install", "pip_check", "extras"]
)
def test_setup_stage(tmp_path, monkeypatch, capsys, failure):
    """A setup failure reports only its fixed stage and approved digest."""
    from particula.remote import _colab_bootstrap as bootstrap
    from particula.remote._records import fingerprint, write

    wheel = tmp_path / "locked.whl"
    wheel.write_text("synthetic")
    request = tmp_path / "request.json"
    write(request, {"device": "L4", "wheels": {wheel.name: fingerprint(wheel)}})
    expected = fingerprint(request)["sha256"]
    if failure == "request":
        request.write_text("changed")
    if failure == "wheels":
        wheel.write_text("changed")
    stages = iter(["install", "pip_check", "extras"])

    def run(command, **kwargs):
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        if next(stages) == failure:
            raise OSError("unprintable")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    with pytest.raises(SystemExit) as caught:
        bootstrap.install(tmp_path, expected, time.time() + 60)
    assert caught.value.code == 1
    output = capsys.readouterr()
    assert output.out == f"particula-setup-v1 {expected} {failure}\n"
    assert output.err == ""


@pytest.mark.parametrize(
    "code,marker",
    [
        (0, ""),
        (0, "venv"),
        (1, "ready"),
        (255, "install"),
        (1, "unprintable"),
        (0, "ready\nunprintable"),
        (0, "wrong_hash"),
    ],
)
def test_unconfirmed_setup(monkeypatch, code, marker):
    """Reject contradictory, stale and unrecognized setup replies."""
    from particula.remote._colab_plan import BOOTSTRAP
    from particula.remote._colab_transfer import _bootstrap
    from particula.remote._records import ComputeError, fingerprint

    digest = "a" * 64
    output = f"particula-setup-v1 {digest} {marker}\n".encode()
    if not marker:
        output = b""
    if marker == "wrong_hash":
        output = f"particula-setup-v1 {'b' * 64} ready\n".encode()
    cli = _colab.Colab({})
    monkeypatch.setattr(cli, "inspect", lambda status: None)
    monkeypatch.setattr(
        cli,
        "call",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, code, output, b"unprintable"
        ),
    )
    run = {
        "environment": {"bootstrap_sha256": fingerprint(BOOTSTRAP)["sha256"]}
    }
    status = {"name": "original", "remote": "/content/study"}
    with pytest.raises(ComputeError) as error:
        _bootstrap(cli, status, run, "install", digest, "60")
    assert error.value.code == ("transport" if code == 255 else "provider")
    assert (
        "unprintable" not in str(error.value) and "setup_failure" not in status
    )


@pytest.mark.remote_integration
@pytest.mark.parametrize("case", ["complete", "staging", "attached"])
def test_teardown_outcome(client, script, provider, monkeypatch, capsys, case):
    """A failed stop must be actionable without masking the study result."""
    from particula.remote.__main__ import main

    def crash(*args):
        raise KeyboardInterrupt

    if case == "complete":
        monkeypatch.setenv("SCENARIO", "stop")
        submission = _submit(client, script, provider)
        assert not submission["ok"] and submission["error"]["code"] == "cleanup"
    else:
        if case == "attached":
            (provider.parent / "active").write_text("existing")
            _edit(provider, attach=dict(name="existing", endpoint="original"))
        with monkeypatch.context() as patch:
            patch.setattr(_colab._colab_transfer, "stage", crash)
            patch.setattr(_colab, "_finish", lambda *args: None)
            with pytest.raises(KeyboardInterrupt):
                _submit(client, script, provider)
    restarted = ComputeClient(client.root)
    ref = _call(restarted, "runs")["result"]["runs"][0]
    ids = _ids(ref)
    if case == "attached":
        response = _call(restarted, "reconcile", **ids)
        status = response["result"]
        assert response["ok"] and status["state"] == "failed"
        assert (
            status["error"] == "interrupted" and status["cleanup"] == "external"
        )
        assert not status.get("cleanup_error") and status["release"] is None
        assert not _events(provider, "stop")
        return

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "particula-compute",
            "reconcile",
            "--target",
            "colab",
            "--root",
            str(client.root),
            "--run-id",
            ids["run_id"],
            "--attempt",
            ids["attempt"],
        ],
    )
    for mode, code in (("owner", "identity"), ("stop", "cleanup")):
        stops = len(_events(provider, "stop"))
        monkeypatch.setenv("SCENARIO", mode)
        assert main() == 1
        raw = capsys.readouterr().out
        assert "unprintable" not in raw and "https://" not in raw
        failed = json.loads(raw)
        assert not failed["ok"] and failed["error"]["code"] == code
        status = failed["result"]
        assert (
            status["cleanup"] == "pending" and status["cleanup_error"] == code
        )
        assert (
            status["possible_charges"]
            and status["release"]
            and status["recovery"]
        )
        assert _ids(status) == ids
        assert status["error"] == ("interrupted" if case == "staging" else None)
        assert status["state"] == (
            "failed" if case == "staging" else "succeeded"
        )
        assert len(_events(provider, "stop")) == stops + int(mode == "stop")
        stored = _call(restarted, "status", **ids)["result"]
        assert stored["cleanup_error"] == code

    monkeypatch.delenv("SCENARIO")
    assert main() == 0
    recovered = json.loads(capsys.readouterr().out)["result"]
    assert recovered["cleanup"] == "released" and not recovered.get(
        "cleanup_error"
    )
    assert (
        not recovered["possible_charges"]
        and recovered["state"] == status["state"]
    )
    assert recovered["error"] == status["error"] and _ids(recovered) == ids
    assert _events(provider, "stop")[-1] == "stop -s original"


@pytest.mark.parametrize(
    "package, version", [("warp_lang", "1.10.0"), ("matplotlib", "3.7.0")]
)
def test_l4_pins(client, script, provider, package, version):
    """Reject incompatible optional wheels before any provider command."""
    wheels = provider.parent / "wheels"
    old = next(wheels.glob(f"{package}-*.whl"))
    new = old.with_name(f"{package}-{version}-py3-none-any.whl")
    old.rename(new)
    lock = json.loads(provider.read_bytes())["wheels"]
    lock[new.name] = lock.pop(old.name)
    _edit(provider, device="L4", wheels=lock)
    for operation in ("plan", "validate"):
        reply = _call(client, operation, job=script, profile=provider)
        assert reply["error"]["code"] == "environment"
    assert not (provider.parent / "events").exists()


def test_high_ram_l4(client, script, provider, monkeypatch):
    """Simulate High-RAM L4 admission with a synthetic script, without CUDA."""
    monkeypatch.setenv("SCENARIO", "l4")
    _edit(provider, device="L4")
    response = _submit(client, script, provider)
    assert (
        response["ok"] and response["result"]["observed"]["gpu"] == "NVIDIA L4"
    )
    assert response["result"]["cleanup"] == "released"
    assert len(_events(provider, "new")) == 1


def _interrupt_publication(
    client, script, provider, monkeypatch, pending, keep
):
    """Simulate death at either edge of the final copy record publication."""

    def crash(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if pending:
            patch.setattr(_colab._colab_transfer, "_publish_copies", crash)
            patch.setattr(_colab, "_finish", lambda *args: None)
        else:
            patch.setattr(_colab, "_finish", crash)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider, keep_session=keep)
    (file,) = (client.root / "colab").glob("*/attempts/*/status.json")
    status = json.loads(file.read_bytes())
    assert status["phase"] == "publishing" and status["cleanup"] == "pending"
    assert (file.parent / "copies.pending.json").exists() == pending
    assert (file.parents[2] / "copies.json").exists() != pending
    return status, file.parent


@pytest.mark.remote_integration
@pytest.mark.parametrize("pending", [True, False], ids=["staged", "published"])
@pytest.mark.parametrize(
    "keep,at_cutoff",
    [
        # Without a keep request, release has the same full cleanup window
        # before and at the cutoff. Only a requested keep depends on it.
        pytest.param(False, False, id="release"),
        pytest.param(True, False, id="keep"),
        pytest.param(True, True, id="cutoff"),
    ],
)
def test_publication_recovery(
    client, script, provider, monkeypatch, pending, keep, at_cutoff
):
    """A verified export can justify a keep only inside the study window."""
    status, attempt = _interrupt_publication(
        client, script, provider, monkeypatch, pending, keep
    )
    ids = _ids(status)
    call_counts = {
        op: _events(provider, op) for op in ("new", "upload", "ssh", "download")
    }
    if at_cutoff:
        cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
        monkeypatch.setattr(
            _colab.time, "time", lambda: status["deadline"] - cleanup_s
        )
    client = ComputeClient(client.root)
    final = attempt.parents[1] / "copies.json"
    staged = attempt / "copies.pending.json"
    record_path = staged if pending else final
    record = record_path.read_bytes()
    assert hashlib.sha256(record).hexdigest() == status["copies_sha256"]
    for op in ("status", "outputs"):
        assert _call(client, op, **ids)["ok"] == (not pending)
    retry = _submit(client, script, provider, keep_session=keep)
    assert retry["ok"] == (not pending), retry
    if pending:
        assert retry["error"]["code"] == "integrity"
    assert _ids(retry["result"]) == ids
    assert retry["result"]["cleanup"] == "pending"
    assert not _events(provider, "stop")
    assert staged.exists() == pending and final.exists() != pending
    assert json.loads((attempt / "status.json").read_bytes()) == status
    assert record_path.read_bytes() == record

    # A successful final release can mask late cleanup or skipped verification.
    verify = _colab._colab_transfer.verify_local
    active_at_verification = set()

    def observe_verification(*args, **kwargs):
        active_at_verification.add((provider.parent / "active").exists())
        return verify(*args, **kwargs)

    monkeypatch.setattr(
        _colab._colab_transfer, "verify_local", observe_verification
    )
    kept = keep and not at_cutoff
    for _ in range(2):
        active_at_verification.clear()
        reply = _call(client, "reconcile", **ids)
        assert reply["ok"], reply
        assert active_at_verification == {kept}
        ref = reply["result"]
        assert _ids(ref) == ids and ref["retention"] == "verified_local"
        assert ref["cleanup"] == ("kept" if kept else "released")
        assert ref["state"] == "succeeded" and ref["possible_charges"] == kept
        assert _call(client, "outputs", **ids)["ok"]
        assert not staged.exists()
        assert final.read_bytes() == record
    if kept:
        assert not _events(provider, "stop")
        assert (
            _call(client, "release", **ids)["result"]["cleanup"] == "released"
        )
    assert _events(provider, "stop") == ["stop -s original"]
    assert all(
        _events(provider, op) == calls for op, calls in call_counts.items()
    )


def _check_staged_export(attempt, status):
    """A broken restore could otherwise satisfy every integrity assertion."""
    assert json.loads((attempt / "status.json").read_bytes()) == status
    assert status["phase"] == "publishing" and status["cleanup"] == "pending"
    assert not (attempt / "release.json").exists()
    assert not (attempt.parents[1] / "copies.json").exists()
    assert (attempt / "work/result.txt").read_bytes() == b"10.0"  # 4 × 2.5
    run = json.loads((attempt.parents[1] / "compute-run.json").read_bytes())
    _colab._colab_transfer._verify_completion(run, status, attempt)
    manifest = _colab._evidence.verify(run, attempt)
    record = (attempt / "copies.pending.json").read_bytes()
    assert hashlib.sha256(record).hexdigest() == status["copies_sha256"]
    assert json.loads(record) == _colab._colab_transfer._journal(
        run, status, manifest
    )


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "damage", ["missing", "staged", "existing", "output", "completion"]
)
def test_invalid_publication(
    release_session, script, provider, monkeypatch, damage
):
    """No keep, overwrite or reconstruction when any required proof is damaged."""
    root, status = release_session(script, provider, monkeypatch)
    client = ComputeClient(root)
    (attempt,) = (root / "colab").glob("*/attempts/*")
    _check_staged_export(attempt, status)
    active = provider.parent / "active"
    assert active.read_text() == status["name"]
    final = attempt.parents[1] / "copies.json"
    staged = attempt / "copies.pending.json"
    output = attempt / "work/result.txt"
    completion = attempt / "completion.json"
    if damage == "missing":
        staged.unlink()
    elif damage == "staged":
        _edit(staged, attempt="other")
    elif damage == "existing":
        final.write_text("existing")
    elif damage == "output":
        output.write_text("changed")
    else:
        _edit(completion, exit_status=1)

    def evidence():
        return (
            staged.read_bytes() if staged.exists() else None,
            output.read_bytes(),
            completion.read_bytes(),
        )

    assert staged.exists() == (damage != "missing")
    saved = evidence()
    (provider.parent / "events").touch()  # Restores have a fresh CLI.
    calls = {
        op: _events(provider, op) for op in ("new", "ssh", "upload", "download")
    }
    # An unconditional stop followed by a failed readback looks identical
    # in the reply. Check the keep decision while the session is still live.
    verify = _colab._colab_transfer.verify_local
    active_at_verification = set()

    def observe_verification(*args, **kwargs):
        if kwargs.get("recover"):
            active_at_verification.add(active.exists())
        return verify(*args, **kwargs)

    monkeypatch.setattr(
        _colab._colab_transfer, "verify_local", observe_verification
    )
    ids = _ids(status)
    file = attempt / "status.json"
    for expected in ({True, False}, {False}):
        active_at_verification.clear()
        reply = _call(client, "reconcile", **ids)
        assert active_at_verification == expected
        assert not reply["ok"] and reply["error"]["code"] == "integrity"
        result = reply["result"]
        assert _ids(result) == ids and not result["possible_charges"]
        assert result["cleanup"] == "released" and not active.exists()
        assert json.loads(file.read_bytes())["cleanup"] == "released"
        assert result["retention"] == "unverified"
        assert _events(provider, "stop") == ["stop -s original"]
        assert evidence() == saved
        if damage == "existing":
            assert final.read_text() == "existing"
        else:
            assert not final.exists()
    assert all(_events(provider, op) == log for op, log in calls.items())
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < status["deadline"] - cleanup_s


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "reason", ["release", "prior_failure", "reserve", "elapsed"]
)
def test_publication_teardown_priority(
    release_session, script, provider, monkeypatch, reason
):
    """Release has priority unless proof can still authorize a bounded keep."""
    root, status = release_session(script, provider, monkeypatch)
    client = ComputeClient(root)
    (attempt,) = (root / "colab").glob("*/attempts/*")
    _check_staged_export(attempt, status)
    staged = (attempt / "copies.pending.json").read_bytes()
    active = provider.parent / "active"
    assert active.read_text() == status["name"]
    (provider.parent / "events").touch()  # Restores have a fresh CLI.
    calls = {
        op: _events(provider, op) for op in ("new", "ssh", "upload", "download")
    }
    ids = _ids(status)
    cutoff = status["deadline"] - json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < cutoff
    if reason == "prior_failure":
        monkeypatch.setenv("SCENARIO", "stop")
        failed = _call(client, "release", **ids)
        assert failed["error"]["code"] == "cleanup"
        assert failed["result"]["possible_charges"] and active.exists()
        assert _events(provider, "stop") == ["stop -s original"]
        monkeypatch.delenv("SCENARIO")
    now = cutoff + 10 if reason == "reserve" else time.time()
    monkeypatch.setattr(_colab.time, "time", lambda: now)
    original = _colab._colab_transfer.verify_local
    active_at_verification = []

    def verify(*args, **kwargs):
        nonlocal now
        active_at_verification.append(active.exists())
        if reason == "elapsed":
            now = cutoff
        return original(*args, **kwargs)

    monkeypatch.setattr(_colab._colab_transfer, "verify_local", verify)
    op = "release" if reason == "release" else "reconcile"
    reply = _call(client, op, **ids)
    assert reply["ok"], reply
    result = reply["result"]
    if reason == "elapsed":
        assert active_at_verification[0]
    else:
        assert not any(active_at_verification)
    assert not active_at_verification[-1] and not active.exists()
    assert _ids(result) == ids and not result["possible_charges"]
    assert result["cleanup"] == "released" and result["state"] == "succeeded"
    assert result["retention"] == "verified_local"
    assert (attempt.parents[1] / "copies.json").read_bytes() == staged
    stops = 2 if reason == "prior_failure" else 1
    assert _events(provider, "stop") == ["stop -s original"] * stops
    assert all(_events(provider, op) == log for op, log in calls.items())


@pytest.mark.parametrize(
    "point", ["reserve", "bind", "launch", "finish", "stop", "cli"]
)
def test_reserved_write_failure(
    client, script, provider, monkeypatch, capsys, point
):
    """Expose the original reference when a post-reservation write fails."""
    from particula.remote.__main__ import main

    original = _colab.write

    def fail(path, record):
        phase = record.get("phase")
        if (
            (point == "reserve" and phase == "reserved")
            or (point == "bind" and path.name == "binding.json")
            or (point == "launch" and phase == "running")
            or (
                point in ("finish", "cli")
                and record.get("cleanup") == "released"
            )
            or (point == "stop" and record.get("cleanup_error"))
        ):
            raise PermissionError("unprintable")
        original(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_colab, "write", fail)
        if point == "launch":
            patch.setattr(_colab._colab_transfer, "write", fail)
        if point == "stop":
            patch.setenv("SCENARIO", "stop")
        if point == "cli":
            plan = _call(client, "plan", job=script, profile=provider)["result"]
            patch.setattr(
                sys,
                "argv",
                [
                    "particula-compute",
                    "submit",
                    str(script),
                    "--target",
                    "colab",
                    "--root",
                    str(client.root),
                    "--profile",
                    str(provider),
                    "--trust-script",
                    "--plan-sha256",
                    plan["plan_sha256"],
                ],
            )
            assert main() == 1
            reply = json.loads(capsys.readouterr().out)
        else:
            reply = _submit(client, script, provider)
    assert not reply["ok"] and reply["error"]["code"] == "local_io"
    assert "unprintable" not in str(reply)
    if point == "reserve":
        assert "result" not in reply and not _events(provider, "new")
        return
    ref = reply["result"]
    assert ref["state"] == "unknown" and ref["retention"] == "unverified"
    assert ref["owned"] and ref["recovery"] and ref["release"]
    assert ref["possible_charges"] == (point == "stop")
    assert ref["cleanup_error"] == ("cleanup" if point == "stop" else None)
    assert _events(provider, "stop") == ["stop -s original"]
    commands = _events(provider, "ssh")
    restarted = ComputeClient(client.root)
    current = _call(restarted, "reconcile", **_ids(ref))["result"]
    assert current["cleanup"] == "released"
    assert _ids(_submit(restarted, script, provider)["result"]) == _ids(ref)
    assert (
        len(_events(provider, "new")) == 1
        and _events(provider, "ssh") == commands
    )


def _journal_fault(case, provider, monkeypatch, status, attempt):
    if case == "gone":
        (provider.parent / "active").unlink()
    elif case == "reuse":
        monkeypatch.setenv("SCENARIO", "reuse")
    elif case == "reserve":
        monkeypatch.setattr(
            _colab.time, "time", lambda: status["deadline"] - 60
        )
    elif case == "output":
        (attempt / "work/result.txt").write_text("damaged")
    elif case == "completion":
        _edit(attempt / "completion.json", diagnostics_sha256="0" * 64)
    elif case == "journal":
        _edit(attempt / "copies.pending.json", copies=[])
    elif case == "missing":
        (attempt / "copies.pending.json").unlink()


def _interrupt_journal(client, script, provider, monkeypatch, *, before):
    """Simulate death on either side of the journal commit."""
    transfer = _colab._colab_transfer
    original = transfer.write

    def crash(path, record):
        if not before or path.name != "copies.pending.json":
            original(path, record)
        if path.name == "copies.pending.json":
            assert (path.parent / "receipt.json").is_file()
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if before:
            patch.setenv("SCENARIO", "lost_reply")
        patch.setattr(transfer, "write", crash)
        patch.setattr(_colab, "_finish", lambda *args: None)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider, keep_session=True)
    (file,) = (client.root / "colab").glob("*/attempts/*/status.json")
    status = json.loads(file.read_bytes())
    assert status["phase"] == "running"
    return file, status


@pytest.fixture(scope="module")
def journaled_session(tmp_path_factory):
    """Save the staged copy journal before publishing its status."""

    def launch(client, script, provider, monkeypatch):
        _, status = _interrupt_journal(
            client, script, provider, monkeypatch, before=False
        )
        # A fresh profile's deadline would make the retry a different plan.
        shutil.copyfile(provider, client.root.parent / "profile.json")
        return status

    return _session_snapshot(tmp_path_factory, launch)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "case",
    [
        "active",
        "gone",
        "reserve",
        "output",
        "completion",
        "journal",
        "missing",
        "reuse",
    ],
)
def test_journal_before_status(
    journaled_session, script, provider, monkeypatch, case
):
    """Interrupt after the atomic journal but before publishing status."""
    root, status = journaled_session(script, provider, monkeypatch)
    shutil.copyfile(root.parent / "profile.json", provider)
    (file,) = (root / "colab").glob("*/attempts/*/status.json")
    assert json.loads(file.read_bytes()) == status
    assert status["phase"] == "running" and status["transport_status"] == 0
    ids = _ids(status)
    attempt = file.parent
    staged = attempt / "copies.pending.json"
    final = attempt.parents[1] / "copies.json"
    output = attempt / "work/result.txt"
    assert (attempt / "receipt.json").is_file()
    assert staged.is_file() and not final.exists()
    assert output.read_bytes() == b"10.0"  # scale.py multiplies 4 by 2.5.
    _journal_fault(case, provider, monkeypatch, status, attempt)
    damaged = case in ("output", "completion", "journal", "missing")

    def snapshot():
        return (
            staged.read_bytes() if staged.exists() else None,
            output.read_bytes(),
        )

    saved = snapshot()
    events = provider.parent / "events"
    events.touch()  # A restored session starts with a fresh CLI.
    before = events.read_bytes()
    calls = {
        op: _events(provider, op) for op in ("new", "ssh", "upload", "download")
    }
    restarted = ComputeClient(root)
    for op in ("status", "outputs"):
        reply = _call(restarted, op, **ids)
        assert not reply["ok"] and reply["error"]["code"] == "integrity"
    retry = _submit(restarted, script, provider, keep_session=True)
    assert not retry["ok"] and retry["error"]["code"] == "integrity"
    assert _ids(retry["result"]) == ids
    assert retry["result"]["cleanup"] == "pending"
    assert events.read_bytes() == before and not _events(provider, "stop")
    assert json.loads(file.read_bytes()) == status and not final.exists()
    assert snapshot() == saved
    stops = [] if case in ("active", "gone", "reuse") else ["stop -s original"]
    for _ in range(2):
        reply = _call(restarted, "reconcile", **ids)
        result = reply["result"]
        assert _ids(result) == ids
        assert result["cleanup"] == ("kept" if case == "active" else "released")
        assert result["possible_charges"] == (case == "active")
        if damaged:
            assert not reply["ok"] and reply["error"]["code"] == "integrity"
            assert result["phase"] == (
                "unpublished"
                if case in ("completion", "missing")
                else "publishing"
            )
            assert result["retention"] == "unverified" and not final.exists()
            assert snapshot() == saved
        else:
            assert reply["ok"] and result["retention"] == "verified_local"
            assert result["state"] == "succeeded"
            assert _call(restarted, "outputs", **ids)["ok"]
            assert final.read_bytes() == saved[0] and not staged.exists()
            assert output.read_bytes() == saved[1]
        assert _events(provider, "stop") == stops
    if case != "reserve":
        cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
        assert time.time() < status["deadline"] - cleanup_s
    assert all(_events(provider, op) == log for op, log in calls.items())


@pytest.fixture(scope="module")
def release_session(tmp_path_factory):
    """Save the interrupted publication before any release attempt."""

    def launch(client, script, provider, monkeypatch):
        status, _ = _interrupt_publication(
            client, script, provider, monkeypatch, pending=True, keep=True
        )
        assert len(_events(provider, "new")) == 1
        assert _events(provider, "download")
        return status

    return _session_snapshot(tmp_path_factory, launch)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "failure",
    [
        "stopped",
        "stop",
        "all_writes",
        "marker",
        "read",
        "probe",
        "changed",
        "cutoff",
    ],
)
def test_release_intent(
    release_session, script, provider, monkeypatch, failure
):
    """Reconcile a release across final status loss without restoring a keep."""
    root, status = release_session(script, provider, monkeypatch)
    client = ComputeClient(root)
    (file,) = (root / "colab").glob("*/attempts/*/status.json")
    attempt = file.parent
    marker = attempt / "release.json"
    saved = file.read_bytes()
    assert json.loads(saved) == status and not marker.exists()
    assert (attempt / "copies.pending.json").is_file()
    assert not (attempt.parents[1] / "copies.json").exists()
    active = provider.parent / "active"
    assert active.read_text() == status["name"]
    (provider.parent / "events").touch()  # Restored sessions have a fresh CLI.
    calls = {
        op: _events(provider, op) for op in ("new", "ssh", "upload", "download")
    }
    ids = _ids(status)
    original = _colab.write

    def fail(path, record):
        if (
            failure == "all_writes"
            or (failure == "marker" and path.name == "release.json")
            or (
                path.name == "status.json"
                and (
                    record.get("cleanup_error")
                    or record["cleanup"] == "released"
                )
            )
        ):
            raise PermissionError("unprintable")
        original(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_colab, "write", fail)
        if failure != "stopped":
            patch.setenv("SCENARIO", "stop")
        reply = _call(client, "release", **ids)
        assert reply["error"]["code"] == "local_io"
        ref = reply["result"]
        assert _ids(ref) == ids and ref["release"]
        assert ref["possible_charges"] == (failure != "stopped")
        assert ref["release_intent_unconfirmed"] == (failure == "all_writes")
        if failure == "all_writes":
            assert (
                "repeat the returned release command"
                in reply["error"]["message"]
            )
        if failure != "stopped":
            assert ref["cleanup_error"] == "cleanup"
    assert _events(provider, "stop") == ["stop -s original"]
    assert active.exists() == (failure != "stopped")
    _assert_release_intent(file, saved, failure)
    restarted = ComputeClient(root)
    if failure == "all_writes":
        assert _call(restarted, "release", **ids)["ok"]
    if failure in ("read", "probe", "changed", "cutoff"):
        _release_with_bad_marker(
            restarted, ids, attempt, provider, monkeypatch, failure
        )
    for _ in range(2):
        reply = _call(restarted, "reconcile", **ids)
        assert reply["ok"], reply
        result = reply["result"]
        assert _ids(result) == ids
        assert (
            result["cleanup"] == "released" and not result["possible_charges"]
        )
        assert (
            result["state"] == "succeeded"
            and result["retention"] == "verified_local"
        )
    assert _events(provider, "stop") == ["stop -s original"] * (
        1 if failure == "stopped" else 2
    )
    assert not active.exists()
    assert json.loads(file.read_bytes())["cleanup"] == "released"
    assert (attempt / "work/result.txt").read_bytes() == b"10.0"
    assert all(_events(provider, op) == log for op, log in calls.items())
    if failure != "cutoff":
        # Expiry could release the session even if the intent was lost.
        cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
        assert time.time() < status["deadline"] - cleanup_s


def _assert_release_intent(file, saved, failure):
    """Check which record survived the failed status update."""
    marker = file.parent / "release.json"
    if failure == "all_writes":
        assert not marker.exists() and file.read_bytes() == saved
    elif failure == "marker":
        assert not marker.exists()
        fallback = json.loads(file.read_bytes())
        assert (
            fallback["release_requested"] and fallback["cleanup"] == "pending"
        )
    else:
        assert (
            marker.read_bytes() == (file.parent / "binding.json").read_bytes()
        )


def _release_with_bad_marker(
    client, ids, attempt, provider, monkeypatch, failure
):
    """A marker cannot replace a binding or block a new explicit release."""
    marker = attempt / "release.json"
    binding = attempt / "binding.json"
    events = provider.parent / "events"
    before = events.read_bytes()
    if failure == "changed":
        _edit(marker, endpoint="replacement")
    else:
        method = "open" if failure == "read" else "lstat"
        original = getattr(Path, method)

        def deny(path, *args, **kwargs):
            if path == marker:
                raise PermissionError("unprintable")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, method, deny)
    for op in ("status", "reconcile"):
        reply = _call(client, op, **ids)
        assert reply["error"]["code"] == (
            "identity" if failure == "changed" else "local_io"
        )
        ref = reply["result"]
        assert _ids(ref) == ids and ref["release"] and ref["recovery"]
        assert ref["owned"] and ref["possible_charges"]
        assert ref["release_intent_unconfirmed"] and ref["cleanup"] == "pending"
        assert "release command" in reply["error"]["message"]
        assert "endpoint" not in ref
    saved = binding.read_bytes()
    _edit(binding, endpoint="replacement")
    assert _call(client, "release", **ids)["error"]["code"] == "identity"
    binding.write_bytes(saved)
    wrong = {**ids, "attempt": "other"}
    assert _call(client, "release", **wrong)["error"]["code"] == "not_found"
    assert events.read_bytes() == before
    if failure == "changed":
        with monkeypatch.context() as patch:
            patch.setenv("SCENARIO", "owner")
            refused = _call(client, "release", **ids)
            assert refused["error"]["code"] == "identity"
            assert refused["result"]["possible_charges"]
    assert _events(provider, "stop") == ["stop -s original"]
    if failure == "cutoff":
        monkeypatch.setattr(_colab.time, "time", lambda: ref["deadline"] - 60)
        released = _call(client, "reconcile", **ids)
    else:
        released = _call(client, "release", **ids)
    assert released["ok"] and released["result"]["cleanup"] == "released"
    assert not released["result"]["possible_charges"]


@pytest.mark.remote_integration
@pytest.mark.parametrize("collision", [True, False])
def test_initial_copy_conflict(
    client, script, provider, monkeypatch, collision
):
    """Separate atomic publication conflicts from other filesystem errors."""
    link = Path.hardlink_to

    def conflict(destination, target):
        if destination.name == "copies.json":
            if not collision:
                raise PermissionError("unprintable")
            destination.write_text("existing")
        link(destination, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "hardlink_to", conflict)
        reply = _submit(client, script, provider, keep_session=True)
    code = "integrity" if collision else "local_io"
    assert reply["error"]["code"] == code
    ref = reply["result"]
    assert ref.get("status_error") == (None if collision else "local_io")
    assert ref["cleanup"] == "released" and ref["retention"] == "unverified"
    assert _events(provider, "stop") == ["stop -s original"]
    final = client.root / "colab" / ref["run_id"] / "copies.json"
    downloads = _events(provider, "download")
    recovered = _call(ComputeClient(client.root), "reconcile", **_ids(ref))
    if collision:
        assert recovered["error"]["code"] == code
        assert final.read_text() == "existing"
    else:
        assert recovered["ok"] and final.exists()
    assert _events(provider, "download") == downloads


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "action", ["reconcile", "submit", "attached", "status"]
)
def test_cutoff_during_readback(client, script, provider, monkeypatch, action):
    """Honor the cleanup reserve even if the last local verification is slow."""
    if action == "reconcile":
        status, _ = _interrupt_publication(
            client, script, provider, monkeypatch, True, True
        )
    elif action == "status":
        status = _submit(client, script, provider, keep_session=True)["result"]
    elif action == "attached":
        (provider.parent / "active").write_text("existing")
        _edit(provider, attach=dict(name="existing", endpoint="original"))
    verify = _colab._colab_transfer.verify_local
    clock = time.time()
    checked = []

    def slow_verify(run, current, attempt, **kwargs):
        nonlocal clock
        manifest = verify(run, current, attempt, **kwargs)
        checked.append(current["cleanup"])
        if current["cleanup"] in ("kept", "external"):
            clock = current["deadline"] - run["profile"]["cleanup_s"]
        return manifest

    monkeypatch.setattr(_colab.time, "time", lambda: clock)
    monkeypatch.setattr(_colab._colab_transfer, "verify_local", slow_verify)
    if action in ("reconcile", "status"):
        reply = _call(ComputeClient(client.root), action, **_ids(status))
    else:
        reply = _submit(
            client, script, provider, keep_session=action == "submit"
        )
    assert reply["ok"], reply
    result = reply["result"]
    expected = {"status": "kept", "attached": "external"}.get(
        action, "released"
    )
    assert result["cleanup"] == expected
    assert result["possible_charges"] == (expected != "released")
    assert result["retention"] == "verified_local"
    assert checked[-1] == ("external" if action == "attached" else "kept")
    assert _events(provider, "stop") == (
        ["stop -s original"] if expected == "released" else []
    )
    count = len(checked)
    again = _call(ComputeClient(client.root), "status", **_ids(result))
    assert again["result"]["cleanup"] == expected and len(checked) == count + 1


@pytest.fixture(scope="module")
def unjournaled_session(tmp_path_factory):
    """Save the lost reply after the receipt but before the copy journal."""

    def launch(client, script, provider, monkeypatch):
        _, status = _interrupt_journal(
            client, script, provider, monkeypatch, before=True
        )
        return status

    return _session_snapshot(tmp_path_factory, launch)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "case",
    [
        "reconcile",
        "release",
        "journal_io",
        "missing_start",
        "missing_completion",
        "invalid",
        "completion_io",
    ],
)
def test_lost_reply_before_journal(
    unjournaled_session, script, provider, monkeypatch, case
):
    """A bound completion can authorize cleanup without certifying a copy."""
    root, original = unjournaled_session(script, provider, monkeypatch)
    (file,) = (root / "colab").glob("*/attempts/*/status.json")
    status = json.loads(file.read_bytes())
    attempt = file.parent
    assert status == original and status["phase"] == "running"
    assert status["transport_status"] == 255
    assert (attempt / "start.json").is_file()
    completion = (attempt / "completion.json").read_bytes()
    receipt = (attempt / "receipt.json").read_bytes()
    assert not (attempt / "copies.pending.json").exists()
    assert not (attempt.parents[1] / "copies.json").exists()
    ids = _ids(status)
    if case.startswith("missing_"):
        (attempt / (case.removeprefix("missing_") + ".json")).unlink()
    elif case == "invalid":
        _edit(attempt / "completion.json", attempt="other")
    elif case.endswith("_io"):
        transfer = _colab._colab_transfer
        read = transfer.read
        denied = (
            "copies.pending.json" if case == "journal_io" else "completion.json"
        )

        def deny(path):
            if path == attempt / denied:
                raise PermissionError("unprintable")
            return read(path)

        monkeypatch.setattr(transfer, "read", deny)
    (provider.parent / "events").write_text("")
    restarted = ComputeClient(root)
    if case == "release":
        released = _call(restarted, "release", **ids)
        assert released["ok"] and released["result"]["cleanup"] == "released"
        assert _events(provider, "stop") == ["stop -s original"]
    reply = _call(restarted, "reconcile", **ids)
    assert not reply["ok"] and reply["error"]["code"] == (
        "local_io" if case.endswith("_io") else "integrity"
    )
    ref = reply["result"]
    assert ref["state"] == "unknown" and ref["retention"] == "unverified"
    assert _ids(ref) == ids and not _call(restarted, "outputs", **ids)["ok"]
    if case.startswith("missing_") or case in ("invalid", "completion_io"):
        assert ref["phase"] == "journaled"
        assert "exit_status" not in ref and "completion_sha256" not in ref
        assert ref["cleanup"] == "pending" and ref["possible_charges"]
        assert _call(restarted, "release", **ids)["error"]["code"] == "busy"
        assert not _events(provider, "stop")
    else:
        assert ref["phase"] == "unpublished"
        assert ref["cleanup"] == "released" and not ref["possible_charges"]
        assert ref["exit_status"] == 0
        assert (
            ref["completion_sha256"] == hashlib.sha256(completion).hexdigest()
        )
        assert _events(provider, "stop") == ["stop -s original"]
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < status["deadline"] - cleanup_s
    assert (attempt / "receipt.json").read_bytes() == receipt
    assert not (attempt / "copies.pending.json").exists()
    assert not (attempt.parents[1] / "copies.json").exists()
    for op in ("new", "ssh", "upload", "download"):
        assert not _events(provider, op)


def _session_snapshot(tmp_path_factory, launch):
    """Reuse one identical launch per worker at its original store path."""
    snapshot = None
    refresh_at = 0

    def restore(script, provider, *args):
        nonlocal snapshot, refresh_at
        active = provider.parent / "active"
        remote = provider.parent / "particula"
        if snapshot is None or time.time() >= refresh_at:
            folder = tmp_path_factory.mktemp("session")
            client = ComputeClient(folder / "runs")
            status = launch(client, script, provider, *args)
            (folder / "status.json").write_text(json.dumps(status))
            shutil.copyfile(active, folder / "active")
            shutil.copytree(remote, folder / "remote", symlinks=True)
            shutil.copytree(client.root, folder / "original", symlinks=True)
            # Leave a full cleanup window before the keep cutoff.
            cleanup = json.loads(provider.read_bytes())["cleanup_s"]
            refresh_at = status["deadline"] - 2 * cleanup
            snapshot = folder
        else:
            # The reservation binds the absolute store path. Replace the
            # whole store and restore the session in this case's fresh CLI.
            root = snapshot / "runs"
            shutil.rmtree(root)
            shutil.copytree(snapshot / "original", root, symlinks=True)
            shutil.copyfile(snapshot / "active", active)
            shutil.copytree(snapshot / "remote", remote, symlinks=True)
        status = json.loads((snapshot / "status.json").read_bytes())
        return snapshot / "runs", status

    return restore


@pytest.fixture(scope="module")
def kept_session(tmp_path_factory):
    """Save a successful owned launch before changing terms."""

    def launch(client, script, provider):
        reply = _submit(client, script, provider, keep_session=True)
        assert reply["ok"], reply
        status = reply["result"]
        assert status["cleanup"] == "kept"
        return status

    return _session_snapshot(tmp_path_factory, launch)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "mode, cleanup, error",
    [
        ("valid", "kept", None),
        ("expensive", "released", None),
        ("zero", "released", None),
        ("l4", "released", None),
        ("reuse", "released", None),
        ("owner", "pending", "identity"),
        ("malformed_active_usage", "released", None),
        ("malformed_usage", "pending", "provider"),
        ("malformed_owner", "pending", "provider"),
        ("expensive_stop", "pending", "cleanup"),
        ("attached", "external", None),
    ],
)
def test_recheck_kept_session(
    client, script, provider, kept_session, monkeypatch, mode, cleanup, error
):
    """Every continued keep requires the original assignment and current terms."""
    active = provider.parent / "active"
    if mode == "attached":
        active.write_text("existing")
        _edit(provider, attach=dict(name="existing", endpoint="original"))
        root = client.root
        status = _submit(client, script, provider, keep_session=False)["result"]
    else:
        root, status = kept_session(script, provider)
    assert status["cleanup"] == ("external" if mode == "attached" else "kept")
    ids = _ids(status)
    events = provider.parent / "events"
    events.write_text("")
    monkeypatch.setenv("SCENARIO", "expensive" if mode == "attached" else mode)
    restarted = ComputeClient(root)
    assert (
        _call(restarted, "status", **ids)["result"]["cleanup"]
        == status["cleanup"]
    )
    outputs = _call(restarted, "outputs", **ids)
    assert outputs["ok"]
    assert (
        outputs["result"]["files"][0]["sha256"]
        == hashlib.sha256(b"10.0").hexdigest()
    )
    assert not events.read_bytes()
    reply = _call(restarted, "reconcile", **ids)
    # A cached keep or external status alone cannot prove fresh discovery.
    discovery = ["version", "whoami"]
    if mode not in ("owner", "malformed_owner"):
        discovery.extend(["sessions", "usage"])
    assert events.read_text().splitlines()[: len(discovery)] == discovery
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < status["deadline"] - cleanup_s
    assert reply["ok"] == (error is None), reply
    ref = reply["result"]
    assert ref["cleanup"] == cleanup and ref.get("cleanup_error") == error
    assert ref["possible_charges"] == (cleanup != "released")
    assert _ids(ref) == ids and ref["deadline"] == status["deadline"]
    assert ref["state"] == "succeeded" and ref["retention"] == "verified_local"
    assert _call(restarted, "outputs", **ids)["ok"]
    stop = mode in (
        "expensive",
        "zero",
        "l4",
        "expensive_stop",
        "malformed_active_usage",
        "malformed_usage",
    )
    assert _events(provider, "stop") == (["stop -s original"] if stop else [])
    assert active.exists() == (not stop or mode == "expensive_stop")
    if error:
        assert reply["error"]["code"] == error
        assert ref["release"] and ref["recovery"]
        monkeypatch.delenv("SCENARIO")
        settled = _call(restarted, "reconcile", **ids)
        assert settled["ok"] and settled["result"]["cleanup"] == "released"
        stops = 2 if mode == "expensive_stop" else 1
        assert _events(provider, "stop") == ["stop -s original"] * stops
        assert not active.exists()
    for op in ("new", "ssh", "upload", "download"):
        assert not _events(provider, op)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "mode", ["expensive", "zero", "expensive_stop", "valid", "attached"]
)
def test_initial_keep_after_launch(client, script, provider, monkeypatch, mode):
    """Recheck spending after worker exit, independently of file transfers."""
    transfer = _colab._colab_transfer
    launch = transfer.launch
    if mode == "attached":
        (provider.parent / "active").write_text("existing")
        _edit(provider, attach=dict(name="existing", endpoint="original"))

    def changed(*args):
        launch(*args)
        monkeypatch.setenv(
            "SCENARIO", "expensive" if mode == "attached" else mode
        )

    monkeypatch.setattr(transfer, "launch", changed)
    reply = _submit(client, script, provider, keep_session=mode != "attached")
    expected = {
        "valid": "kept",
        "attached": "external",
        "expensive_stop": "pending",
    }.get(mode, "released")
    ref = reply["result"]
    assert ref["cleanup"] == expected and ref["possible_charges"] == (
        expected != "released"
    )
    assert ref["state"] == "succeeded" and ref["retention"] == "verified_local"
    assert _call(client, "outputs", **_ids(ref))["ok"]
    assert reply["ok"] == (mode != "expensive_stop")
    if mode == "expensive_stop":
        assert ref["cleanup_error"] == reply["error"]["code"] == "cleanup"
    assert _events(provider, "stop") == (
        [] if mode in ("attached", "valid") else ["stop -s original"]
    )


def _interrupt_completion(
    client, script, provider, monkeypatch, *, lost_reply=True, keep=True
):
    """Kill the workstation just after saving the worker's terminal record."""
    replace = Path.replace

    def crash(path, target):
        result = replace(path, target)
        if target.name == "completion.json":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch.setenv("SCENARIO", "lost_reply" if lost_reply else "valid")
        patch.setattr(Path, "replace", crash)
        patch.setattr(_colab, "_finish", lambda *args: None)
        with pytest.raises(KeyboardInterrupt):
            _submit(client, script, provider, keep_session=keep)
    attempt, status = _interrupted_status(client.root, lost_reply)
    (provider.parent / "events").write_text("")
    return attempt, _ids(status)


def _interrupted_status(root, lost_reply):
    (record,) = (root / "colab").glob("*/attempts/*/status.json")
    status = json.loads(record.read_bytes())
    assert status["phase"] == "running"
    assert status["transport_status"] == (255 if lost_reply else 0)
    assert (record.parent / "start.json").is_file()
    assert not (record.parent / "receipt.json").exists()
    return record.parent, status


@pytest.fixture(scope="module")
def interrupted_session(tmp_path_factory):
    """Save the lost-reply crash before any case changes the local product."""

    def launch(client, script, provider, monkeypatch):
        attempt, _ = _interrupt_completion(
            client, script, provider, monkeypatch
        )
        return json.loads((attempt / "status.json").read_bytes())

    return _session_snapshot(tmp_path_factory, launch)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "mode",
    [
        "download",
        "release",
        "valid",
        "expensive",
        "partial",
        "malformed_active_usage",
    ],
)
def test_saved_completion(
    interrupted_session, script, provider, monkeypatch, mode
):
    """Recover only missing products and release completed work on export loss."""
    root, original = interrupted_session(script, provider, monkeypatch)
    attempt, status = _interrupted_status(root, lost_reply=True)
    assert status == original
    ids = _ids(status)
    (provider.parent / "events").write_text("")
    output = attempt / "work/result.txt"
    assert not output.exists()
    if mode in ("valid", "partial"):
        output.write_text("10.0" if mode == "valid" else "damaged")
        partial = output.stat().st_ino, output.read_bytes()
    terminal = attempt / "completion.json"
    saved = terminal.stat().st_ino, terminal.read_bytes()
    monkeypatch.setenv("SCENARIO", mode)
    restarted = ComputeClient(root)
    op = "release" if mode == "release" else "reconcile"
    reply = _call(restarted, op, **ids)
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < status["deadline"] - cleanup_s
    ref = _call(restarted, "status", **ids)["result"]
    assert ref["cleanup"] == ("kept" if mode == "valid" else "released")
    assert _events(provider, "stop") == (
        [] if mode == "valid" else ["stop -s original"]
    )
    assert ref["exit_status"] == 0
    assert ref["completion_sha256"] == hashlib.sha256(saved[1]).hexdigest()
    assert (terminal.stat().st_ino, terminal.read_bytes()) == saved
    recovered = mode in ("valid", "expensive")
    assert ref["retention"] == ("verified_local" if recovered else "unverified")
    assert _call(restarted, "outputs", **ids)["ok"] == recovered
    if recovered:
        assert output.read_bytes() == b"10.0"
    if mode in ("download", "partial", "malformed_active_usage"):
        assert reply["error"]["code"] == (
            "integrity" if mode == "partial" else "provider"
        )
        assert (
            _ids(reply["result"]) == ids
            and not reply["result"]["possible_charges"]
        )
    else:
        assert reply["ok"]
    if mode in ("valid", "partial"):
        assert (output.stat().st_ino, output.read_bytes()) == partial
    # An existing product needs only the manifest, receipt and diagnostics.
    # Bad active usage blocks transfer before the first download.
    downloads = _events(provider, "download")
    if mode in ("release", "malformed_active_usage"):
        assert not downloads
    elif mode == "download":
        assert downloads
    else:
        assert len(downloads) == (4 if mode == "expensive" else 3)
    for action in ("new", "upload", "ssh"):
        assert not _events(provider, action)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    ("damage", "code", "phase"),
    [
        pytest.param("missing", "provider", "running", id="missing"),
        pytest.param("changed", "integrity", "journaled", id="changed"),
        pytest.param(
            "inaccessible", "local_io", "export_blocked", id="inaccessible"
        ),
    ],
)
def test_uncertain_completion(
    interrupted_session, script, provider, monkeypatch, damage, code, phase
):
    """Never infer a terminal worker from invalid or unavailable local proof."""
    root, original = interrupted_session(script, provider, monkeypatch)
    attempt, status = _interrupted_status(root, lost_reply=True)
    assert status == original
    ids = _ids(status)
    (provider.parent / "events").write_text("")
    terminal = attempt / "completion.json"
    assert json.loads(terminal.read_bytes())["attempt"] == ids["attempt"]
    if damage == "missing":
        terminal.unlink()
    elif damage == "changed":
        _edit(terminal, attempt="other")
    else:
        monkeypatch.setattr(
            _colab._colab_transfer, "read", _deny_completion(attempt)
        )
    saved = None if damage == "missing" else terminal.read_bytes()
    monkeypatch.setenv("SCENARIO", "download")
    restarted = ComputeClient(root)
    assert _call(restarted, "release", **ids)["error"]["code"] == "busy"
    reply = _call(restarted, "reconcile", **ids)
    assert not reply["ok"] and reply["error"]["code"] == code
    assert _call(restarted, "release", **ids)["error"]["code"] == "busy"
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < status["deadline"] - cleanup_s
    ref = _call(restarted, "status", **ids)["result"]
    assert _ids(ref) == ids and ref["state"] == "unknown"
    assert ref["phase"] == phase
    assert "exit_status" not in ref and "completion_sha256" not in ref
    assert ref["cleanup"] == "pending" and ref["possible_charges"]
    assert ref["retention"] == "unverified" and not _events(provider, "stop")
    assert not (attempt / "receipt.json").exists()
    if saved is None:
        assert not terminal.exists()
    else:
        assert terminal.read_bytes() == saved
    # Only absent proof allows another transfer attempt.
    assert len(_events(provider, "download")) == (
        1 if damage == "missing" else 0
    )
    for op in ("new", "ssh", "upload"):
        assert not _events(provider, op)


def _existing_diagnostics(attempt, provider):
    """Copy the synthetic worker's original diagnostic as prior local evidence."""
    status = attempt / "status.json"
    remote = Path(json.loads(status.read_bytes())["remote"]).relative_to(
        "/content"
    )
    path = attempt / "diagnostics.json"
    path.write_bytes((provider.parent / remote / path.name).read_bytes())
    return path


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "case", ["valid", "damaged", "wrong_id", "wrong_type", "oversized"]
)
def test_resume_existing_diagnostics(
    interrupted_session, script, provider, monkeypatch, case
):
    """Leave private diagnostics in place and qualify them independently."""
    root, original = interrupted_session(script, provider, monkeypatch)
    attempt, record = _interrupted_status(root, lost_reply=True)
    assert record == original
    ids = _ids(record)
    (provider.parent / "events").write_text("")
    status = attempt / "status.json"
    assert not (attempt / "diagnostics.json").exists()
    path = _existing_diagnostics(attempt, provider)
    path.chmod(0o600)
    assert json.loads(path.read_bytes())["stdout"] == "Scaled one value"
    if case == "damaged":
        _edit(path, stdout="unprintable")
    elif case != "valid":
        changes = {
            "wrong_id": {"attempt": "other"},
            "wrong_type": {"stderr": []},
            "oversized": {"stdout": "x" * 8193},
        }
        _edit(path, **changes[case])
        _edit(
            attempt / "completion.json",
            diagnostics_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    _edit(status, diagnostics="unavailable" if case == "valid" else "saved")
    saved = path.stat().st_ino, path.read_bytes()
    monkeypatch.setenv("SCENARIO", "expensive")
    restarted = ComputeClient(root)
    reply = _call(restarted, "reconcile", **ids)
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < record["deadline"] - cleanup_s
    assert (path.stat().st_ino, path.read_bytes()) == saved
    assert path.stat().st_mode & 0o777 == 0o600
    assert reply["ok"] and reply["result"]["cleanup"] == "released"
    assert reply["result"]["retention"] == "verified_local"
    expected = "saved" if case == "valid" else "unavailable"
    assert reply["result"]["diagnostics"] == expected
    current = _call(restarted, "status", **ids)
    assert current["result"]["diagnostics"] == expected
    outputs = _call(restarted, "outputs", **ids)
    assert outputs["ok"]
    assert "Scaled one value" not in str((reply, current, outputs))
    assert (attempt / "work/result.txt").read_bytes() == b"10.0"
    # Only the manifest, receipt and declared product are missing.
    assert len(_events(provider, "download")) == 3
    assert _events(provider, "stop") == ["stop -s original"]
    for op in ("new", "ssh", "upload"):
        assert not _events(provider, op)


def _assert_product_unchanged(attempt, case, saved):
    """Check both the directory entry and any data behind it."""
    output = attempt / "work/result.txt"
    current = output.lstat()
    assert current.st_mode == saved.st_mode
    assert current.st_ino == saved.st_ino
    assert current.st_nlink == saved.st_nlink
    if case == "dangling":
        assert os.readlink(output) == "missing" and not output.exists()
    elif case == "directory":
        assert not any(output.iterdir())
    else:
        assert output.read_bytes() == b"10.0"
        if case == "hardlink":
            assert (attempt / "other").samefile(output)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "case", ["dangling", "directory", "hardlink", "denied", "valid"]
)
def test_resume_local_product(
    interrupted_session, script, provider, monkeypatch, case
):
    """Refuse linked or non-file evidence without replacing any local entry."""
    root, original = interrupted_session(script, provider, monkeypatch)
    attempt, status = _interrupted_status(root, lost_reply=True)
    assert status == original
    ids = _ids(status)
    (provider.parent / "events").write_text("")
    output = attempt / "work/result.txt"
    assert not os.path.lexists(output)
    if case == "dangling":
        output.symlink_to("missing")
    elif case == "directory":
        output.mkdir()
    else:
        output.write_bytes(b"10.0")
        if case == "hardlink":
            (attempt / "other").hardlink_to(output)
    saved = output.lstat()
    monkeypatch.setenv("SCENARIO", "expensive")
    with monkeypatch.context() as patch:
        if case == "denied":
            copyfile = _colab._colab_transfer.shutil.copyfile

            def deny(src, dst, **kwargs):
                if src == output:
                    raise PermissionError("unprintable")
                return copyfile(src, dst, **kwargs)

            patch.setattr(_colab._colab_transfer.shutil, "copyfile", deny)
        reply = _call(ComputeClient(root), "reconcile", **ids)
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < status["deadline"] - cleanup_s
    _assert_product_unchanged(attempt, case, saved)
    ref = reply["result"]
    assert _ids(ref) == ids and ref["cleanup"] == "released"
    assert not ref["possible_charges"]
    if case == "valid":
        assert reply["ok"] and ref["retention"] == "verified_local"
    else:
        assert reply["error"]["code"] == (
            "local_io" if case == "denied" else "integrity"
        )
        assert ref["retention"] == "unverified"
    assert _call(ComputeClient(root), "outputs", **ids)["ok"] == (
        case == "valid"
    )
    # Only the manifest, receipt and diagnostics need downloading.
    assert len(_events(provider, "download")) == 3
    assert _events(provider, "stop") == ["stop -s original"]
    for op in ("new", "ssh", "upload"):
        assert not _events(provider, op)


def _deny_completion(attempt):
    read = _colab._colab_transfer.read

    def deny(path):
        if path == attempt / "completion.json":
            raise PermissionError("unprintable")
        return read(path)

    return deny


def _deny_completion_access(client, script, provider, monkeypatch, case):
    """Persist two denied reads from separate clients before restoring access."""
    if case == "post_receipt":
        file, status = _interrupt_journal(
            client, script, provider, monkeypatch, before=True
        )
        attempt, ids = file.parent, _ids(status)
        (provider.parent / "events").write_text("")
    else:
        attempt, ids = _interrupt_completion(
            client, script, provider, monkeypatch
        )
    transfer = _colab._colab_transfer
    deny = _deny_completion(attempt)

    with monkeypatch.context() as patch:
        patch.setattr(transfer, "read", deny)
        for _ in range(2):
            denied = _call(ComputeClient(client.root), "reconcile", **ids)
            assert denied["error"]["code"] == "local_io"
            ref = denied["result"]
            assert ref["cleanup"] == "pending" and ref["possible_charges"]
            assert ref["retention"] == "unverified"
        assert _call(client, "release", **ids)["error"]["code"] == "busy"
        assert not _events(provider, "stop") and not _events(
            provider, "download"
        )
    if case in ("cutoff", "still_denied"):
        monkeypatch.setattr(_colab.time, "time", lambda: ref["deadline"] - 60)
    if case == "still_denied":
        monkeypatch.setattr(transfer, "read", deny)
    if case == "invalid":
        _edit(attempt / "completion.json", attempt="other")
    return ids


@pytest.mark.parametrize(
    "case",
    [
        "resume",
        pytest.param("release", marks=pytest.mark.remote_integration),
        pytest.param("cutoff", marks=pytest.mark.remote_integration),
        pytest.param("still_denied", marks=pytest.mark.remote_integration),
        pytest.param("post_receipt", marks=pytest.mark.remote_integration),
        pytest.param("invalid", marks=pytest.mark.remote_integration),
    ],
)
def test_transient_completion_access(
    client, script, provider, monkeypatch, case
):
    """A temporary read failure must not advance the publication phase."""
    ids = _deny_completion_access(client, script, provider, monkeypatch, case)
    fresh = ComputeClient(client.root)
    op = "release" if case == "release" else "reconcile"
    reply = _call(fresh, op, **ids)
    current = reply["result"]
    assert _ids(current) == ids
    if case == "resume":
        assert reply["ok"] and current["retention"] == "verified_local"
        assert current["cleanup"] == "kept" and current["state"] == "succeeded"
        assert _call(fresh, "outputs", **ids)["ok"] and _events(
            provider, "download"
        )
        assert _call(fresh, "release", **ids)["result"]["cleanup"] == "released"
    else:
        assert not _events(provider, "download")
        assert current["retention"] == "unverified"
        assert current["cleanup"] == (
            "pending" if case == "invalid" else "released"
        )
    if case in ("invalid", "post_receipt"):
        assert reply["error"]["code"] == "integrity"
    assert _events(provider, "stop") == (
        [] if case == "invalid" else ["stop -s original"]
    )
    for op in ("new", "ssh", "upload"):
        assert not _events(provider, op)


@pytest.mark.remote_integration
@pytest.mark.parametrize("scenario", ["valid", "download"])
def test_blocked_export_after_ssh_success(
    ssh_completion_session, script, provider, monkeypatch, scenario
):
    """Resume a blocked export under the original keep without replay."""
    root, original = ssh_completion_session(script, provider, monkeypatch)
    attempt, status = _interrupted_status(root, lost_reply=False)
    assert status == original
    ids = _ids(status)
    (provider.parent / "events").touch()  # Restores have a fresh CLI.
    record = attempt / "status.json"
    output = attempt / "work/result.txt"
    remote = provider.parent / Path(status["remote"]).relative_to("/content")
    assert (remote / "work/result.txt").read_bytes() == b"10.0"
    assert not output.exists()
    with monkeypatch.context() as patch:
        patch.setattr(_colab._colab_transfer, "read", _deny_completion(attempt))
        denied = _call(ComputeClient(root), "reconcile", **ids)
        ref = denied["result"]
        assert denied["error"]["code"] == "local_io"
        assert _ids(ref) == ids and ref["phase"] == "export_blocked"
        assert ref["deadline"] == original["deadline"]
        assert ref["cleanup"] == "pending" and ref["possible_charges"]
        assert ref["retention"] == "unverified" and _events(provider, "usage")
        assert not _events(provider, "stop") and not _events(
            provider, "download"
        )
        blocked = json.loads(record.read_bytes())
        assert blocked["phase"] == "export_blocked"
        assert blocked["evidence_error"] == "local_io"
        assert blocked["cleanup"] == "pending"
        assert (provider.parent / "active").read_text() == status["name"]

    monkeypatch.setenv("SCENARIO", scenario)
    fresh = ComputeClient(root)
    restored = _call(fresh, "reconcile", **ids)
    current = restored["result"]
    assert _ids(current) == ids and current["deadline"] == ref["deadline"]
    assert _events(provider, "download")
    if scenario == "valid":
        assert restored["ok"] and current["retention"] == "verified_local"
        assert current["cleanup"] == "kept" and current["possible_charges"]
        assert _call(fresh, "outputs", **ids)["ok"]
        assert output.read_bytes() == b"10.0"
        assert not _events(provider, "stop")
        assert _call(fresh, "release", **ids)["result"]["cleanup"] == "released"
    else:
        assert restored["error"]["code"] == "provider"
        assert current["retention"] == "unverified"
        assert (
            current["cleanup"] == "released" and not current["possible_charges"]
        )
        assert not output.exists() and not (attempt / "receipt.json").exists()
    persisted = json.loads(record.read_bytes())
    assert persisted["cleanup"] == "released"
    assert persisted.get("evidence_error") == (
        None if scenario == "valid" else "provider"
    )
    assert _events(provider, "stop") == ["stop -s original"]
    for op in ("new", "ssh", "upload"):
        assert not _events(provider, op)


@pytest.fixture(scope="module")
def ssh_completion_session(tmp_path_factory):
    """Save a successful SSH exit before reading the local completion."""

    def launch(client, script, provider, monkeypatch):
        attempt, _ = _interrupt_completion(
            client, script, provider, monkeypatch, lost_reply=False
        )
        return json.loads((attempt / "status.json").read_bytes())

    return _session_snapshot(tmp_path_factory, launch)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "case", ["default", "release", "cutoff", "expensive_stop", "owner"]
)
def test_blocked_export_cleanup(
    client, ssh_completion_session, script, provider, monkeypatch, case
):
    """A blocked local read cannot override release or spending limits."""
    if case == "default":
        # The keep decision is part of the approved plan.
        root = client.root
        _interrupt_completion(
            client, script, provider, monkeypatch, lost_reply=False, keep=False
        )
    else:
        root, _ = ssh_completion_session(script, provider, monkeypatch)
    attempt, status = _interrupted_status(root, lost_reply=False)
    run = json.loads((attempt.parents[1] / "compute-run.json").read_bytes())
    assert run["keep_session"] is (case != "default")
    ids = _ids(status)
    active = provider.parent / "active"
    assert active.read_text() == status["name"]
    (provider.parent / "events").touch()  # Restores have a fresh CLI.
    completion = attempt / "completion.json"
    saved = completion.read_bytes()
    remote = provider.parent / Path(status["remote"]).relative_to("/content")
    assert (remote / "work/result.txt").read_bytes() == b"10.0"
    cutoff = status["deadline"] - run["profile"]["cleanup_s"]
    monkeypatch.setattr(
        _colab._colab_transfer, "read", _deny_completion(attempt)
    )
    monkeypatch.setenv(
        "SCENARIO", case if case in ("expensive_stop", "owner") else "valid"
    )
    first = _call(ComputeClient(root), "reconcile", **ids)
    ref = first["result"]
    assert time.time() < cutoff
    assert _ids(ref) == ids and ref["deadline"] == status["deadline"]
    assert ref["phase"] == "export_blocked" and ref["retention"] == "unverified"
    error = {"expensive_stop": "cleanup", "owner": "identity"}.get(case)
    assert first["error"]["code"] == (error or "local_io")
    assert ref.get("cleanup_error") == error
    if case == "default":
        assert ref["cleanup"] == "released" and not ref["possible_charges"]
    else:
        assert ref["cleanup"] == "pending" and ref["possible_charges"]
        assert active.read_text() == status["name"]
        assert _events(provider, "stop") == (
            ["stop -s original"] if case == "expensive_stop" else []
        )
        if case in ("release", "cutoff"):
            assert _events(provider, "usage")
        if error:
            monkeypatch.delenv("SCENARIO")
        if case == "cutoff":
            monkeypatch.setattr(_colab.time, "time", lambda: cutoff)
        op = "release" if case == "release" else "reconcile"
        settled = _call(ComputeClient(root), op, **ids)["result"]
        assert (
            settled["cleanup"] == "released" and not settled["possible_charges"]
        )
    assert not active.exists()
    persisted = json.loads((attempt / "status.json").read_bytes())
    assert persisted["cleanup"] == "released"
    assert persisted["phase"] == "export_blocked"
    assert persisted["retention"] == "unverified"
    assert completion.read_bytes() == saved
    assert not (attempt / "receipt.json").exists()
    assert not (attempt / "copies.pending.json").exists()
    assert not (attempt.parents[1] / "copies.json").exists()
    assert _events(provider, "stop") == ["stop -s original"] * (
        2 if case == "expensive_stop" else 1
    )
    for op in ("new", "ssh", "upload", "download"):
        assert not _events(provider, op)


def test_worker_tail_limits(tmp_path):
    """Validate bounded raw tails after split UTF-8 and whole-line redaction."""
    from io import BytesIO

    from particula.remote._colab_transfer import _valid_diagnostics
    from particula.remote._colab_worker import _tail
    from particula.remote._records import fingerprint, write

    run = dict(
        run_id="run",
        attempt="one",
        request_sha256="a" * 64,
        plan_sha256="b" * 64,
    )
    path = tmp_path / "diagnostics.json"
    assert _tail(BytesIO(b"")) == ""
    split = _tail(BytesIO(("€" + "a" * 8191).encode("utf-8")))
    redacted = _tail(BytesIO(b"://\n" * 2048))
    trailing = _tail(BytesIO(b"://\n" * 2047 + b"\n" * 4))
    assert split == "\ufffd" + "a" * 8191
    assert redacted.split("\n") == ["[redacted]"] * 2048
    assert trailing == "[redacted]\n" * 2047 + "\n" * 3
    for stream, valid in (
        (split, True),
        (redacted, True),
        (trailing, True),
        ("[redacted]\n" * 2048, False),
        ("a" * 8193, False),
        ("[redacted]" * 820, False),
        (redacted + "\n[redacted]", False),
    ):
        write(path, {**run, "stdout": stream, "stderr": ""})
        assert (
            _valid_diagnostics(path, run, fingerprint(path)["sha256"]) == valid
        )
    write(path, {**run, "stdout": "", "stderr": split})
    path.write_bytes(path.read_bytes() + b" " * 131072)
    assert not _valid_diagnostics(path, run, fingerprint(path)["sha256"])


@pytest.mark.remote_integration
@pytest.mark.parametrize("location", ["work", "leaf"])
def test_existing_diagnostics_with_invalid_work(
    interrupted_session, script, provider, monkeypatch, location
):
    """Recheck diagnostics even when the output directory or product is linked."""
    root, original = interrupted_session(script, provider, monkeypatch)
    attempt, status = _interrupted_status(root, lost_reply=True)
    assert status == original
    ids = _ids(status)
    (provider.parent / "events").touch()  # Restores have a fresh CLI.
    assert not (attempt / "diagnostics.json").exists()
    logs = _existing_diagnostics(attempt, provider)
    saved = logs.stat().st_ino, logs.read_bytes()
    work = attempt / "work"
    output = work / "result.txt"
    assert not work.is_symlink() and not os.path.lexists(output)
    if location == "work":
        work.rename(attempt / "original-work")
        link, target = work, "original-work"
    else:
        link, target = output, "missing"
    link.symlink_to(target, target_is_directory=location == "work")
    inode = link.lstat().st_ino

    reply = _call(ComputeClient(root), "reconcile", **ids)
    cleanup_s = json.loads(provider.read_bytes())["cleanup_s"]
    assert time.time() < status["deadline"] - cleanup_s
    assert reply["error"]["code"] == "integrity"
    ref = reply["result"]
    assert _ids(ref) == ids
    assert ref["diagnostics"] == "saved" and ref["retention"] == "unverified"
    assert ref["cleanup"] == "released" and not ref["possible_charges"]
    assert (logs.stat().st_ino, logs.read_bytes()) == saved
    assert link.lstat().st_ino == inode and os.readlink(link) == target
    assert work.is_dir() and not output.exists()
    assert not (attempt / "receipt.json").exists()
    persisted = json.loads((attempt / "status.json").read_bytes())
    assert persisted["diagnostics"] == "saved"
    assert persisted["evidence_error"] == "integrity"
    assert persisted["cleanup"] == "released"
    assert persisted["retention"] == "unverified"
    assert not _call(ComputeClient(root), "outputs", **ids)["ok"]
    assert _events(provider, "stop") == ["stop -s original"]
    assert len(_events(provider, "download")) == (
        0 if location == "work" else 2
    )
    for op in ("new", "ssh", "upload"):
        assert not _events(provider, op)


@pytest.mark.parametrize(
    "mode", ["ok", "lost_setup", "corrupt_chunk", "chunk_failure"]
)
def test_large_wheel_transfer(client, script, provider, monkeypatch, mode):
    """A rejected single PUT must never be needed for a large binary wheel."""
    from particula.remote._records import fingerprint

    wheel = next((provider.parent / "wheels").glob("numpy-*.whl"))
    wheel.write_bytes(bytes(range(256)) * 32768 + b"\xff")
    lock = json.loads(provider.read_bytes())["wheels"]
    lock[wheel.name] = fingerprint(wheel)
    _edit(provider, wheels=lock)
    monkeypatch.setenv("SCENARIO", mode)
    reply = _submit(client, script, provider)
    result = reply["result"]
    assert result["cleanup"] == "released"
    assert _events(provider, "stop") == ["stop -s original"]
    if mode == "ok":
        assert reply["ok"] and result["retention"] == "verified_local"
        remote = provider.parent / Path(result["remote"]).relative_to(
            "/content"
        )
        parts = [remote / f"{wheel.name}.part{n}" for n in (0, 8388608)]
        assert b"".join(p.read_bytes() for p in parts) == wheel.read_bytes()
        assert "staging" not in result
        # Probe, isolated environment, setup and worker. No extra SSH per wheel.
        assert len(_events(provider, "ssh")) == 4
    else:
        expected = "transport" if mode == "lost_setup" else "provider"
        assert reply["error"]["code"] == expected
        assert result["phase"] == "staging" and result["state"] == "failed"
        if mode == "chunk_failure":
            assert result["staging"] == {
                "step": "upload_chunk",
                "offset": 8388608,
                "index": list(lock).index(wheel.name) + 1,
                "bytes": wheel.stat().st_size,
            }
        else:
            assert result["staging"] == {"step": "setup"}
        assert not _events(provider, "download")
        assert len(_events(provider, "ssh")) == (
            2 if mode == "chunk_failure" else 3
        )
        assert result.get("setup_failure") == (
            "chunks" if mode == "corrupt_chunk" else None
        )
        assert (
            _call(client, "status", **_ids(result))["result"]["staging"]
            == result["staging"]
        )


@pytest.mark.parametrize("data", [b"lo", b"lock!", b"lost"])
def test_wheel_requires_exact_bytes(tmp_path, data, monkeypatch, capsys):
    """Reject truncated, extended and equal-length changed chunks before pip."""
    from particula.remote import _colab_bootstrap as bootstrap
    from particula.remote._records import fingerprint, write

    request = tmp_path / "request.json"
    lock = {"bytes": 4, "sha256": hashlib.sha256(b"lock").hexdigest()}
    write(request, {"device": "CPU", "wheels": {"test.whl": lock}})
    (tmp_path / "test.whl.part0").write_bytes(data[:3])
    (tmp_path / "test.whl.part3").write_bytes(data[3:])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bootstrap, "WHEEL_CHUNK_BYTES", 3)
    monkeypatch.setattr(bootstrap, "_run", lambda *_: pytest.fail("pip ran"))
    with pytest.raises(SystemExit):
        bootstrap.install(
            tmp_path, fingerprint(request)["sha256"], time.time() + 60
        )
    failure = "wheels" if len(data) == 4 else "chunks"
    assert capsys.readouterr().out.endswith(f" {failure}\n")


def test_usage_window(client, script, provider, monkeypatch):
    """A later account reading cannot rewrite release or establish job cost."""
    monkeypatch.setenv("SCENARIO", "delayed")
    result = _submit(client, script, provider)["result"]
    assert result["account_usage_delta"] == 0
    assert result["after"]["active_assignments"] == 0
    assert result["usage_window"]["settlement"] == "unknown"
    ids = _ids(result)
    original = _call(client, "status", **ids)["result"]
    readings = _events(provider, "usage")
    args = dict(profile=provider, **ids)
    for changes in ({"attempt": "different"}, {"run_id": "invalid"}):
        assert not _call(client, "sessions", **{**args, **changes})["ok"]
    assert not _call(
        client, "sessions", profile=provider, attempt=ids["attempt"]
    )["ok"]
    _edit(provider, rate_per_hour=4)
    assert _call(client, "sessions", **args)["error"]["code"] == "identity"
    _edit(provider, rate_per_hour=3)
    assert _events(provider, "usage") == readings
    monkeypatch.setenv("SCENARIO", "owner")
    assert _call(client, "sessions", **args)["error"]["code"] == "identity"
    assert _events(provider, "usage") == readings
    monkeypatch.setenv("SCENARIO", "delayed")
    (provider.parent / "posted").touch()
    later = _call(client, "sessions", **args)["result"]
    assert not later["sessions"]
    assert later["usage_window"] == {
        "scope": "account",
        "unit": "compute_units",
        "start_unix": result["before"]["measured_at"],
        "end_unix": later["usage"]["measured_at"],
        "balance_decrease": 0.22,
        "settlement": "unknown",
    }
    assert later["usage"]["measured_at"] > result["after"]["measured_at"]
    assert _call(client, "status", **ids)["result"] == original
    assert len(_events(provider, "usage")) == len(readings) + 1
    assert len(_events(provider, "stop")) == 1


def test_lost_probe(client, script, provider, monkeypatch):
    """A lost initial SSH connection must release without upload or retry."""
    monkeypatch.setenv("SCENARIO", "lost_probe")
    reply = _submit(client, script, provider)
    assert reply["error"]["code"] == "transport"
    result = reply["result"]
    assert result["staging"] == {"step": "probe"}
    assert result["state"] == "failed" and result["cleanup"] == "released"
    assert "unprintable" not in str(reply) and "setup_failure" not in result
    assert len(_events(provider, "ssh")) == 1
    assert not _events(provider, "upload")
    assert _events(provider, "stop") == ["stop -s original"]


def test_no_venv_stops_before_upload(client, script, provider, monkeypatch):
    """A host setup failure must not spend time transferring wheels."""
    monkeypatch.setenv("SCENARIO", "no_venv")
    result = _submit(client, script, provider)["result"]
    assert result["state"] == "failed" and result["cleanup"] == "released"
    assert (
        result["setup_failure"] == "venv"
        and result["staging"]["step"] == "create"
    )
    assert not _events(provider, "upload")
    assert _events(provider, "stop") == ["stop -s original"]


@pytest.mark.parametrize("stage", ["venv", "pip"])
def test_unseeded_environment(tmp_path, monkeypatch, capsys, stage):
    """A host pip targets only the new environment, with no ensurepip call."""
    from particula.remote import _colab_bootstrap as bootstrap

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        assert "PYTHONPATH" not in kwargs["env"]
        if len(commands) == (1 if stage == "venv" else 2):
            raise OSError("unprintable")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        bootstrap.importlib.util, "find_spec", lambda _: object()
    )
    monkeypatch.setattr(bootstrap.subprocess, "run", run)
    with pytest.raises(SystemExit):
        bootstrap.create(tmp_path / "fresh", "a" * 64, time.time() + 60)
    assert commands[0][-3:] == ["venv", "--without-pip", "env"]
    if stage == "pip":
        assert commands[1][-5:] == [
            "--python",
            "env/bin/python",
            "--isolated",
            "--require-virtualenv",
            "check",
        ]
    output = capsys.readouterr()
    assert output.out == f"particula-create-v1 {'a' * 64} {stage}\n"
    assert not output.err
