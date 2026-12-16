"""Exercise personal ensembles with real CPU science and synthetic devices."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from particula.execution.analysis_io import load_analysis
from particula.recipes import run_simulation, save_aerosol
from particula.recipes.tests.isothermal_test import WATER, water_box
from particula.recipes.tests.sweep_test import MATRIX
from particula.remote import _supervisor
from particula.remote import _worker_plan as plans
from particula.remote._records import read, write
from particula.remote.tests.conftest import spec
from particula.remote.tests.worker_queue_test import GPU
from particula.remote.tests.worker_test import (  # noqa: F401
    change,
    ids,
    request_worker,
    submit,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux worker")


def _matrix(tmp_path, count=2):
    files = tmp_path / "study" / "files"
    files.mkdir(parents=True)
    aerosol = files / "initial.aerosol"
    save_aerosol(water_box(), aerosol)
    matrix = files / "sweep.json"
    data = json.loads(MATRIX)
    if count > 2:
        data["rows"] = [
            {**data["rows"][0], "steps": 1, "time_step": (i + 1) * 1e-7}
            for i in range(count)
        ]
    write(matrix, data)
    job = {
        "sweep_id": "water",
        "matrix": spec(matrix, "simulation"),
        "aerosol": spec(aerosol, "aerosol"),
        "resources": {
            "cpus": 1,
            "memory_mib": 1024,
            "walltime_s": 30,
            "backend": "numpy",
        },
        "limits": {
            "max_cases": count,
            "max_output_bytes": 560 * (count + 1),
            "max_cpu_seconds": 30 * (count + 1),
            "max_retries": 1,
        },
    }
    path = files.parent / "ensemble.json"
    write(path, job)
    return path


def _queue_pilot(api, path):
    preview = api("plan-sweep", job=path)
    approval = preview["plan_sha256"]
    api("pilot", job=path, plan_sha256="stale", error="stale_plan")
    result = api("pilot", job=path, plan_sha256=approval)
    pilot = result["cases"][0]
    assert pilot["state"] == "queued"
    assert all(row["state"] == "outstanding" for row in result["cases"][1:])
    extend = dict(
        sweep_id="water", attempt=pilot["attempt"], plan_sha256=approval
    )
    api("extend", **extend, error="unavailable")
    return pilot, extend


def test_sweep_submission(request_worker, tmp_path):  # noqa: F811
    """Only the approved pilot can enter the queue before verification."""
    pilot, _ = _queue_pilot(request_worker, _matrix(tmp_path, 3))
    queued = request_worker("queue")["attempts"]
    assert [ids(row) for row in queued] == [ids(pilot)]


def _pilot(api, path):
    pilot, extend = _queue_pilot(api, path)
    api("drain")
    assert api("status", **ids(pilot))["state"] == "succeeded"
    return pilot, extend


def _histogram_job(api, tmp_path, parent, key, edges, time_row=4):
    history = api("outputs", **ids(parent))["files"][0]
    path = tmp_path / (key + ".json")
    request = {
        "schema_version": "1",
        "kind": "analysis",
        "operation": "size.histogram",
        "version": "1",
        "parent_sha256": history["sha256"],
        "time_row": time_row,
        "radius_edges": edges,
        "radius_units": "m",
    }
    write(
        path,
        {
            "kind": "analysis",
            "submission_id": key,
            "analysis": request,
            "outputs": ["histogram.json"],
            "resources": {
                "backend": "cpu_native",
                "memory_mib": 1024,
                "walltime_s": 30,
                "cpus": 1,
            },
        },
    )
    return path


def _analysis_request(api, tmp_path, parent, key, edges):
    path = _histogram_job(api, tmp_path, parent, key, edges)
    plan = api("plan", job=path, **ids(parent))
    assert plan["parent"]["attempt"] == parent["attempt"]
    return dict(job=path, **ids(parent), plan_sha256=plan["plan_sha256"])


def _analysis(api, tmp_path, parent, key, edges):
    return api(
        "analyze", **_analysis_request(api, tmp_path, parent, key, edges)
    )


@pytest.mark.remote_integration
def test_water(request_worker, tmp_path, client):  # noqa: F811
    """Compare independent phase changes and a finer timestep before extending."""
    api = request_worker
    path = _matrix(tmp_path)
    job = read(path)
    write(path, {**job, "limits": {**job["limits"], "max_cpu_seconds": 60}})
    api("plan-sweep", job=path, error="budget")
    write(path, job)
    pilot, extend = _pilot(api, path)
    root = client.root / "worker"
    attempt = plans.folder(root, pilot)
    history = attempt / "work" / "history.analysis"
    a = load_analysis(history).arrays
    liquid = (
        a["particle_masses"][:, 0, :, 0] * a["particle_population"][:, 0]
    ).sum(axis=1)
    gas = a["gas_concentration"][:, 0, 1] * a["volume"][:, 0]
    np.testing.assert_allclose(
        liquid - liquid[0], gas[0] - gas, rtol=1e-11, atol=0
    )
    refined = json.loads(WATER)
    refined["integration"].update(time_step_s=5e-5, steps=40)
    b = run_simulation(
        json.dumps(refined),
        aerosol=path.parent / "files" / "initial.aerosol",
        output=tmp_path / "fine.analysis",
    ).arrays
    np.testing.assert_array_equal(a["time"], b["time"][::2])
    for field, tol in (("particle_masses", 5e-4), ("gas_concentration", 9e-8)):
        change = np.max(abs(a[field] / b[field][::2] - 1))
        assert 0 < change < tol
    assert api("outputs", **ids(pilot))["receipt"]["checks"]["water_inventory"]
    shutil.rmtree(path.parent)
    assert api("extend", **extend)["cases"][1]["state"] == "queued"
    api("drain")
    children = [
        _analysis(api, tmp_path, pilot, f"bins-{n}", edges)
        for n, edges in enumerate(([0, 1.5e-6, 5e-6], [0, 1e-6, 3e-6, 5e-6]))
    ]
    api("drain")
    for row in children:
        api("fetch", **ids(row), only=["histogram.json"])
        data = read(
            root / row["run_id"] / "copies" / row["attempt"] / "histogram.json"
        )
        assert sum(data["number_density_m3"]) == 1e10
    assert not (root / pilot["run_id"] / "copies").exists()
    history.write_bytes(b"changed")
    api("plan", job=tmp_path / "bins-0.json", **ids(pilot), error="integrity")


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "source,damage",
    [
        ("history", "changed"),
        ("history", "missing"),
        ("receipt", "missing"),
        ("plan", "truncated"),
    ],
)
def test_queued_parent_integrity(
    request_worker,  # noqa: F811
    tmp_path,
    client,
    source,
    damage,
):
    """Verify the complete pinned parent before launching a queued histogram."""
    api = request_worker
    pilot, _ = _pilot(api, _matrix(tmp_path))
    root = client.root / "worker"
    child = _analysis(api, tmp_path, pilot, "bins", [0, 5e-6])
    parent = plans.folder(root, pilot)
    evidence = {
        "history": parent / "work" / "history.analysis",
        "receipt": parent / "receipt.json",
        "plan": plans._plan_path(root, pilot["plan_sha256"]),
    }[source]
    original = evidence.read_bytes()
    if damage == "missing":
        evidence.unlink()
    else:
        evidence.write_bytes(b"{" if damage == "truncated" else b"changed")
    api("drain")
    row = api("status", **ids(child))
    assert row["state"] == "failed" and row["failure"] == "integrity"
    assert row["pgid"] is None and row["exit_status"] is None
    assert not (plans.folder(root, child) / "launch.json").exists()
    api("outputs", **ids(pilot), error="integrity")
    retry = dict(
        **ids(child), plan_sha256=child["plan_sha256"], submission_id="repair"
    )
    api("retry", **retry, error="integrity")
    assert len(api("runs")["attempts"]) == 2
    evidence.write_bytes(original)
    accepted = api("retry", **retry)
    assert accepted["run_id"] == child["run_id"]
    api("drain")
    assert api("outputs", **ids(accepted))["receipt"]["checks"][
        "pinned_histogram"
    ]
    assert len(api("runs")["attempts"]) == 3


@pytest.mark.remote_integration
def test_pinned_records(request_worker, client, tmp_path, monkeypatch):  # noqa: F811
    """Distinguish structural damage from a transient read failure."""
    api = request_worker
    pilot, _ = _pilot(api, _matrix(tmp_path))
    root = client.root / "worker"
    original_open = Path.open
    for record in (
        plans._plan_path(root, pilot["plan_sha256"]),
        plans.folder(root, pilot) / "receipt.json",
    ):
        original = record.read_bytes()
        record.unlink()
        record.mkdir()
        api("outputs", **ids(pilot), error="integrity")
        record.rmdir()
        write(record, {})
        api("outputs", **ids(pilot), error="integrity")
        record.write_bytes(original)
        for fault in (PermissionError(), OSError(5, "read failure")):

            def deny(self, *args, target=record, error=fault, **kwargs):
                if self == target:
                    raise error
                return original_open(self, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(Path, "open", deny)
                api("outputs", **ids(pilot), error="local_io")
        assert api("outputs", **ids(pilot))["receipt"]["exit_status"] == 0


def _cli(client, tmp_path, *args):
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "particula.remote",
            *args,
            "--root",
            str(client.root),
            "--target",
            "worker",
            "--profile",
            str(tmp_path / "worker.json"),
        ],
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)["result"]


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "count", [3, pytest.param(100, marks=pytest.mark.slow)]
)
def test_sweep_recovery(request_worker, tmp_path, client, count):  # noqa: F811
    """Keep a pilot, a successful extension and one failed case to retry."""
    api = request_worker
    path = _matrix(tmp_path, count)
    pilot, extend = _pilot(api, path)
    root = client.root / "worker"
    mapping = root / "sweeps" / "water" / "cases.json"
    original = mapping.read_bytes()
    # Discard the submitting process and its response.
    _cli(
        client,
        tmp_path,
        "extend",
        "--sweep-id",
        "water",
        "--attempt",
        pilot["attempt"],
        "--plan-sha256",
        extend["plan_sha256"],
    )
    cases = _cli(client, tmp_path, "sweep", "--sweep-id", "water")["cases"]
    assert len({c["case_id"] for c in cases}) == count
    assert cases == api("extend", **extend)["cases"]
    # Lose one generated recipe before its launch. Restore only for the
    # approved retry. The input shared by every case remains staged.
    last = cases[-1]
    run = plans.stored(root, api("status", **ids(last)))
    source = root / "inputs" / run["job"]["recipe"]["sha256"]
    saved = source.read_bytes()
    source.unlink()
    api("drain")
    recovered = _cli(client, tmp_path, "sweep", "--sweep-id", "water")["cases"]
    assert [c["state"] for c in recovered] == ["succeeded"] * (count - 1) + [
        "failed"
    ]
    assert api("extend", **extend)["cases"] == recovered
    source.write_bytes(saved)
    retry = dict(
        **ids(last), plan_sha256=last["plan_sha256"], submission_id="retry-one"
    )
    row = api("retry", **retry)
    assert row == api("retry", **retry)
    assert row["run_id"] == last["run_id"] and row["attempt"] != last["attempt"]
    api("retry", **{**retry, "submission_id": "another"}, error="conflict")
    api("drain")
    final = api("sweep", sweep_id="water")["cases"]
    assert final[:-1] == recovered[:-1]
    assert final[-1]["state"] == "succeeded" and len(final[-1]["attempts"]) == 2
    assert mapping.read_bytes() == original
    assert len(api("runs")["attempts"]) == count + 1


@pytest.mark.slow
def test_managed_gpu(request_worker, client, tmp_path, script, monkeypatch):  # noqa: F811
    """A fake ordinal lets real children exercise CPU overlap and GPU exclusivity."""
    api = request_worker
    path = tmp_path / "worker.json"
    write(path, {**read(path), "gpus": [GPU]})
    pilot, _ = _pilot(api, _matrix(tmp_path))
    change(
        script,
        """import os,time
from pathlib import Path
time.sleep(2)
Path("result.txt").write_text(os.environ["CUDA_VISIBLE_DEVICES"])""",
    )
    job = read(script)
    job["resources"]["backend"] = "cuda"
    for key in ("gpu-first", "gpu-next"):
        write(script, {**job, "submission_id": key})
        submit(api, script)
    cpu = _analysis(api, tmp_path, pilot, "cpu", [0, 5e-6])
    original = _supervisor.command

    def command(action, *args):
        cmd = original(action, *args)
        # Only the test interpreter substitutes a fake driver. Production
        # always checks physical UUID against the actual local ordinal.
        injection = f"""
_original=_supervisor.command
def fake(action,*args):
    cmd=_original(action,*args)
    cmd[4]=cmd[4].replace('_supervisor.execute(', '''_supervisor.ctypes.CDLL=lambda _: None
_supervisor._cuda_uuid=lambda _: "{GPU}"
_supervisor.execute(''')
    return cmd
_supervisor.command=fake
"""
        cmd[4] = cmd[4].replace(
            "_supervisor.supervise(", injection + "_supervisor.supervise("
        )
        return cmd

    monkeypatch.setattr(_supervisor, "command", command)
    api("drain")
    rows = api("runs")["attempts"]
    first, second, analysis = rows[-3:]
    assert all(r["state"] == "succeeded" for r in rows), rows
    assert first["finished"] <= second["claimed"]
    assert first["claimed"] <= analysis["claimed"] < first["finished"]
    assert analysis["attempt"] == cpu["attempt"] and analysis["device"] == "cpu"
    for row in (first, second):
        assert row["gpu"] == GPU and row["device"] == "cuda:0"
        work = plans.folder(client.root / "worker", row) / "work"
        assert (work / "result.txt").read_text() == GPU


@pytest.mark.remote_integration
def test_depletion(request_worker, tmp_path, client):  # noqa: F811
    """Conserving total water cannot excuse a dry populated interior row."""
    from particula.execution.archive import read_archive, write_archive
    from particula.remote import _evidence
    from particula.remote._records import ComputeError

    pilot, _ = _pilot(request_worker, _matrix(tmp_path))
    root = client.root / "worker"
    row = request_worker("status", **ids(pilot))
    run = {**plans.stored(root, row), "device": row["device"]}
    attempt = plans.folder(root, row)
    work = attempt / "work"
    history = work / "history.analysis"
    original = history.read_bytes()
    for i in (-1, 1):
        meta, arrays, _ = read_archive(history, kind="analysis")
        mass = arrays["particle_masses"][i, 0, 0, 0]
        count = arrays["particle_population"][i, 0, 0]
        assert count > 0 and mass > 0
        arrays["gas_concentration"][i, 0, 1] += (
            mass * count / arrays["volume"][i, 0]
        )
        arrays["particle_masses"][i, 0, 0, 0] = 0
        write_archive(history, kind="analysis", metadata=meta, arrays=arrays)
        if i == -1:
            assert _evidence.summary(run, work)["final_water_kg"] > 0
            history.write_bytes(original)
    with pytest.raises(ComputeError, match="depleted"):
        _evidence.summary(run, work)
    (attempt / "receipt.json").unlink()
    with pytest.raises(ComputeError, match="depleted"):
        _supervisor.prepare_success(run, attempt)
    assert not (attempt / "receipt.json").exists()
    # An empty bin contributes no water, even at zero per-particle mass.
    arrays["particle_population"][:] = 0
    arrays["particle_masses"][:] = 0
    arrays["gas_concentration"][:, 0, 1] = 1e-6
    result = _evidence._water_inventory(run, arrays)
    assert result["initial_water_kg"] == result["final_water_kg"] > 0


@pytest.mark.remote_integration
@pytest.mark.parametrize("operation", ["analyze", "extend"])
def test_partial_sweep_or_analysis(
    request_worker,  # noqa: F811
    tmp_path,
    client,
    monkeypatch,
    operation,
):
    """Return a committed child key even when sweep extension stops midway."""
    api = request_worker
    pilot, extend = _pilot(
        api, _matrix(tmp_path, 3 if operation == "extend" else 2)
    )
    args = (
        extend
        if operation == "extend"
        else _analysis_request(api, tmp_path, pilot, "bins", [0, 5e-6])
    )

    def full(*args):
        raise OSError(28, "private path")

    with monkeypatch.context() as patch:
        patch.setattr(plans, "publish_run", full)
        reply = client.request(
            operation, target="worker", profile=tmp_path / "worker.json", **args
        )
    assert not reply["ok"] and reply["error"]["code"] == "local_io"
    assert "lookup" in reply["error"]["message"] and "private path" not in str(
        reply
    )
    ref = reply["result"]
    assert ids(api("lookup", submission_id=ref["submission_id"])) == ids(ref)
    assert len(api("runs")["attempts"]) == 2
    if operation == "extend":
        cases = api("sweep", sweep_id=ref["sweep_id"])["cases"]
        assert ids(cases[1]) == ids(ref) and cases[2]["state"] == "outstanding"
        resumed = api("extend", **extend)["cases"]
        assert resumed[:2] == cases[:2] and resumed[2]["state"] == "queued"
    api("drain")
    rows = api("runs")["attempts"]
    assert len(rows) == (3 if operation == "extend" else 2)
    assert all(row["state"] == "succeeded" for row in rows)


@pytest.mark.remote_integration
@pytest.mark.parametrize("totals_only", [True, False])
def test_impossible_analysis(request_worker, tmp_path, recipe, totals_only):  # noqa: F811
    """Reject incomplete or out-of-range parent measurements before admission."""
    from particula.remote.tests.evidence_test import _edit

    api = request_worker
    if totals_only:
        _edit(
            recipe,
            lambda config: config["observations"].update(
                fields=["number_density", "volume"]
            ),
        )
    parent = submit(api, recipe)
    api("drain")
    before = api("runs")
    assert before["attempts"][0]["state"] == "succeeded"
    job = _histogram_job(
        api,
        tmp_path,
        parent,
        "invalid-bins",
        [0, 5e-6],
        0 if totals_only else 99,
    )
    api("plan", job=job, **ids(parent), error="invalid")
    api(
        "analyze",
        job=job,
        **ids(parent),
        plan_sha256="unapproved",
        error="invalid",
    )
    assert api("runs") == before


def test_zero_retries(request_worker, client, tmp_path):  # noqa: F811
    """A failed pilot has no implicit retry allowance."""
    api = request_worker
    job = _matrix(tmp_path)
    data = read(job)
    data["limits"]["max_retries"] = 0
    write(job, data)
    preview = api("plan-sweep", job=job)
    pilot = api("pilot", job=job, plan_sha256=preview["plan_sha256"])["cases"][
        0
    ]
    root = client.root / "worker"
    run = plans.stored(root, api("status", **ids(pilot)))
    (root / "inputs" / run["job"]["recipe"]["sha256"]).unlink()
    api("drain")
    before = api("runs")
    assert before["attempts"][0]["state"] == "failed"
    api(
        "retry",
        **ids(pilot),
        plan_sha256=pilot["plan_sha256"],
        submission_id="retry",
        error="budget",
    )
    assert api("runs") == before


@pytest.mark.remote_integration
def test_repair_before_retry(request_worker, client, tmp_path):  # noqa: F811
    """Missing and changed inputs must not burn the last approved retry."""
    api = request_worker
    job = _matrix(tmp_path)
    plan = api("plan-sweep", job=job)
    result = api("pilot", job=job, plan_sha256=plan["plan_sha256"])
    pilot = result["cases"][0]
    root = client.root / "worker"
    run = plans.stored(root, api("status", **ids(pilot)))
    staged = root / "inputs" / run["job"]["recipe"]["sha256"]
    original = staged.read_bytes()
    staged.unlink()
    api("drain")
    before = api("runs")
    assert before["attempts"][0]["state"] == "failed"
    retry = dict(
        **ids(pilot), plan_sha256=pilot["plan_sha256"], submission_id="retry"
    )
    api("retry", **retry, error="integrity")
    staged.write_bytes(b"x" * len(original))
    api("retry", **retry, error="integrity")
    assert api("runs") == before
    staged.write_bytes(original)
    accepted = api("retry", **retry)
    staged.unlink()
    assert api("retry", **retry) == accepted
    staged.write_bytes(original)
    api("drain")
    assert api("status", **ids(accepted))["state"] == "succeeded"
    assert len(api("runs")["attempts"]) == 2


@pytest.mark.remote_integration
def test_evaporated_parent(request_worker, tmp_path, client, recipe):  # noqa: F811
    """Terminal depletion leaves the earlier wet histogram usable."""
    api = request_worker
    files = recipe.parent / "files"
    aerosol = files / "initial.aerosol"
    save_aerosol(water_box(ratio=0), aerosol)
    source = files / "simulation.json"
    water = json.loads(WATER)
    water["integration"].update(steps=1, time_step_s=0.01)
    water["observations"]["every_steps"] = 1
    write(source, water)
    write(
        recipe,
        {
            **read(recipe),
            "recipe": spec(source, "simulation"),
            "inputs": {"aerosol": spec(aerosol, "aerosol")},
        },
    )
    pilot = submit(api, recipe)
    api("drain")
    assert api("status", **ids(pilot))["state"] == "succeeded"
    path = plans.folder(client.root / "worker", pilot)
    history = load_analysis(path / "work" / "history.analysis")
    assert np.all(history.arrays["particle_masses"][1] == 0)
    before = api("runs")
    dry = _histogram_job(api, tmp_path, pilot, "dry", [0, 5e-6], 1)
    api("plan", job=dry, **ids(pilot), error="invalid")
    api("analyze", job=dry, **ids(pilot), plan_sha256="stale", error="invalid")
    assert api("runs") == before
    wet = _histogram_job(api, tmp_path, pilot, "wet", [0, 5e-6], 0)
    plan = api("plan", job=wet, **ids(pilot))
    row = api("analyze", job=wet, **ids(pilot), plan_sha256=plan["plan_sha256"])
    api("drain")
    assert api("status", **ids(row))["state"] == "succeeded"
