"""Admission, replay, recovery and verification at the public boundary."""

import errno
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import numpy as np
import pytest

import particula
from particula.execution.analysis_io import load_analysis
from particula.recipes.tests.brownian_test import _direct, _initial
from particula.remote import ComputeClient, _local
from particula.remote.tests.conftest import spec


def _cli(root, *args, cwd=None):
    """Launch another client process using the selected checkout or wheel."""
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "particula.remote", *args, "--root", str(root)],
        env={
            **os.environ,
            "PYTHONPATH": str(Path(particula.__file__).parents[1]),
        },
        cwd=root.parent if cwd is None else cwd,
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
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


@pytest.mark.parametrize("changed", [False, True])
def test_explicit_trust_concurrent_duplicate(
    client, script, monkeypatch, changed
):
    """Force two new claims and inspect the loser while the winner runs."""
    approved = _plan(client, script)
    options = dict(job=script, plan_sha256=approved)
    assert (
        client.request("submit", **options)["error"]["code"] == "trust_required"
    )
    assert not client.root.exists()
    second = script.with_name("second.json")
    job = json.loads(script.read_bytes())
    if changed:
        job["resources"]["memory_mib"] += 1
    second.write_text(json.dumps(job))
    other = dict(job=second, plan_sha256=_plan(client, second))
    calls = []
    original = _local._launch
    reserve = _local._reserve
    ready = Barrier(2)
    loser_returned = Event()

    def claim(*args):
        ready.wait(timeout=20)
        return reserve(*args)

    def launch(*args):
        calls.append(args[0]["attempt"])
        assert loser_returned.wait(timeout=20)
        return original(*args)

    def submit(request):
        reply = client.request("submit", **request, trust_script=True)
        loser_returned.set()
        return reply

    monkeypatch.setattr(_local, "_reserve", claim)
    monkeypatch.setattr(_local, "_launch", launch)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(submit, [options, other]))
    winner, loser = sorted(results, key=lambda reply: not reply["ok"])
    assert winner["ok"] and not loser["ok"]
    first = winner["result"]
    assert first["state"] == "succeeded"
    assert calls == [first["attempt"]]
    if changed:
        assert loser["error"]["code"] == "conflict" and "result" not in loser
    else:
        assert loser["error"]["code"] == "unknown"
        assert _ids(loser["result"]) == _ids(first)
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
    finalize = _local._finalize_script

    def lose_receipt(run, attempt):
        finalize(run, attempt)
        (attempt / "receipt.json").unlink()

    monkeypatch.setattr(_local, "_finalize_script", lose_receipt)
    result = _submit(client, script)
    assert result["state"] == "failed" and result["error"] == "integrity"


def test_interrupted_supervisor(client, script, monkeypatch):
    """An unresolved launch must not trigger automatic resubmission."""

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(_local, "_launch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _submit(client, script)
    ref = client.request("lookup", submission_id="private-001")["result"]
    result = _cli(
        client.root,
        "submit",
        str(script),
        "--plan-sha256",
        ref["plan_sha256"],
        "--trust-script",
    )
    reply = json.loads(result.stdout)
    assert result.returncode != 0 and not reply["ok"]
    assert reply["error"]["code"] == "unknown"
    assert _ids(reply["result"]) == _ids(ref)
    assert reply["result"]["state"] == "unknown"
    assert client.request("status", **_ids(ref))["result"]["state"] == "unknown"


@pytest.mark.remote_integration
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


@pytest.mark.parametrize("code", ["0.0", "0", "None", "False"])
def test_script_system_exit(client, script, code):
    """Match Python's exit semantics even after a declared output is ready."""
    source = script.parent / "files/scale.py"
    source.write_text(source.read_text() + f"\nsys.exit({code})\n")
    job = json.loads(script.read_bytes())
    job["entry_point"] = spec(source, "python")
    script.write_text(json.dumps(job))
    direct = subprocess.run(  # noqa: S603
        [sys.executable, "-I", str(source), *job["arguments"]],
        cwd=source.parent,
        capture_output=True,
        check=False,
    )
    output = source.parent / "result.txt"
    assert output.read_text() == "10.0"
    output.unlink()
    reply = client.request(
        "submit",
        job=script,
        plan_sha256=_plan(client, script),
        trust_script=True,
    )
    ref = reply["result"]
    attempt = _attempt(client, ref)
    assert (attempt / "work/result.txt").read_text() == "10.0"
    assert direct.returncode == (1 if code == "0.0" else 0)
    assert reply["ok"] == (direct.returncode == 0)
    assert (attempt / "receipt.json").exists() == reply["ok"]
    status = client.request("status", **_ids(ref))["result"]
    assert status["exit_status"] == direct.returncode
    if code == "0.0":
        assert reply["error"]["code"] == "runner_failed"
        assert status["state"] == "failed"
        assert not client.request("outputs", **_ids(ref))["ok"]


def _shutdown_job(script, source, *, walltime=60):
    entry = script.parent / "files/scale.py"
    entry.write_text(
        "import atexit, os, sys, threading\n"
        "from pathlib import Path\n"
        "def finish():\n"
        "    Path('result.txt').write_text('closed')\n"
        "    print('wrote final output')\n" + source
    )
    job = json.loads(script.read_bytes())
    job["entry_point"] = spec(entry, "python")
    job["resources"]["walltime_s"] = walltime
    script.write_text(json.dumps(job))


@pytest.mark.parametrize(
    "source",
    [
        "atexit.register(finish)\n",
        pytest.param(
            "threading.Timer(0.2, finish).start()\n", marks=pytest.mark.slow
        ),
        "Path('result.txt').write_text('initial')\natexit.register(finish)\n",
    ],
)
def test_script_shutdown_outputs(client, script, source):
    """Only the final bytes after interpreter shutdown qualify for fetch."""
    _shutdown_job(script, source)
    ref = _submit(client, script)
    attempt = _attempt(client, ref)
    assert (attempt / "work/result.txt").read_text() == "closed"
    assert ref["state"] == "succeeded"
    assert "wrote final output" in (attempt / "log.txt").read_text()
    assert (attempt / "receipt.json").is_file()
    assert client.request("fetch", **_ids(ref))["ok"]


@pytest.mark.parametrize(
    ("source", "exit_code", "error"),
    [
        ("atexit.register(finish)\nsys.exit(7)", 7, "runner_failed"),
        ("finish()\nsys.exit(74)", 74, "runner_failed"),
        ("finish()\natexit.register(Path('scratch').touch)", 0, "integrity"),
    ],
)
def test_script_shutdown_rejections(client, script, source, exit_code, error):
    """A final file alone cannot qualify a bad exit or changed workspace."""
    _shutdown_job(script, source)
    ref = _submit(client, script)
    attempt = _attempt(client, ref)
    assert (attempt / "work/result.txt").read_text() == "closed"
    assert ref["state"] == "failed" and ref["error"] == error
    status = client.request("status", **_ids(ref))["result"]
    assert status["exit_status"] == exit_code
    assert not (attempt / "receipt.json").exists()
    assert not client.request("outputs", **_ids(ref))["ok"]


def test_nonzero_exit_workspace_io(client, script, monkeypatch):
    """A blocked failure publication must leave the pending status intact."""
    _shutdown_job(script, "raise SystemExit(7)")
    launch = _local._launch
    check = _local.check_workspace

    def fail_once(*args):
        monkeypatch.setattr(_local, "check_workspace", check)
        raise OSError(errno.EIO, "transient workspace failure")

    def after_launch(*args):
        code = launch(*args)
        assert code == 7
        monkeypatch.setattr(_local, "check_workspace", fail_once)
        return code

    monkeypatch.setattr(_local, "_launch", after_launch)
    ref = _submit(client, script)
    ids = _ids(ref)
    status = client.request("status", **ids)
    assert status["ok"] and status["result"]["state"] == "unknown"
    assert status["result"]["exit_status"] is None
    assert ref["state"] == "unknown" and ref["error"] == "local_io"
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    assert _submit(client, script) == {**ref, "error": "unknown"}


def test_timeout_status(client, script, monkeypatch):
    """A launcher timeout survives a fresh client's status read."""

    def expire(*_):
        raise subprocess.TimeoutExpired("script", 60)

    monkeypatch.setattr(_local, "_launch", expire)
    ref = _submit(client, script)
    assert ref["error"] == "timeout"
    status = ComputeClient(client.root).request("status", **_ids(ref))["result"]
    assert status["state"] == "failed" and status["error"] == "timeout"
    assert status["exit_status"] is None
    assert not (_attempt(client, ref) / "receipt.json").exists()


@pytest.mark.slow
def test_script_shutdown_timeout(client, script, monkeypatch):
    """The timed process is the script itself, even while awaiting threads."""
    _shutdown_job(
        script,
        "print(os.getpid(), flush=True)\nthreading.Timer(30, finish).start()",
        walltime=5,
    )
    children = []
    popen = subprocess.Popen

    def capture(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", capture)
    ref = _submit(client, script)
    attempt = _attempt(client, ref)
    assert ref["state"] == "failed" and ref["error"] == "timeout"
    status = client.request("status", **_ids(ref))["result"]
    assert status["exit_status"] is None
    assert not (attempt / "receipt.json").exists()
    assert not (attempt / "work/result.txt").exists()
    if os.name == "posix":
        pid = int((attempt / "log.txt").read_text().splitlines()[0])
        assert children[-1].pid == pid and children[-1].returncode < 0


@pytest.mark.parametrize(
    "schedule",
    [
        "atexit.register(finish)",
        pytest.param(
            "threading.Timer(0.2, finish).start()", marks=pytest.mark.slow
        ),
    ],
)
def test_script_shutdown_main(client, script, schedule):
    """Late writers must see the script's main module and original arguments."""
    source = script.parent / "files/scale.py"
    source.write_text(
        """import atexit, pickle, sys, threading
from pathlib import Path

class Result:
    pass

entry = __file__
output = Path("result.txt")
output.write_text("stale")

def finish():
    text = pickle.dumps(Result()).hex()
    assert sys.argv == [entry, "2.5"]
    assert sys.modules["__main__"].__dict__ is globals()
    assert __spec__ is None and __package__ is None
    assert sys.flags.isolated and str(Path.cwd()) not in sys.path
    output.write_text(text)

"""
        + schedule
        + "\n"
    )
    job = json.loads(script.read_bytes())
    job["entry_point"] = spec(source, "python")
    script.write_text(json.dumps(job))

    direct = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-B", str(source), *job["arguments"]],
        cwd=script.parent,
        capture_output=True,
        check=True,
    )
    expected = (script.parent / "result.txt").read_bytes()
    assert not direct.stderr and expected != b"stale"

    ref = _submit(client, script)
    assert ref["state"] == "succeeded"
    log = (_attempt(client, ref) / "log.txt").read_text()
    assert "PicklingError" not in log and "Traceback" not in log
    fetched = client.request("fetch", **_ids(ref))
    assert fetched["ok"], fetched
    copy = fetched["result"]["copies"][-1]["path"]
    assert (client.root / ref["run_id"] / copy).read_bytes() == expected
