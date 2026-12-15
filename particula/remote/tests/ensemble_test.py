"""Exercise personal ensembles with real CPU science and synthetic devices."""

import json
import shutil
import subprocess
import sys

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


def _pilot(api, path):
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
    api("drain")
    assert api("status", **ids(pilot))["state"] == "succeeded"
    return pilot, extend


def _analysis(api, tmp_path, parent, key, edges):
    history = api("outputs", **ids(parent))["files"][0]
    path = tmp_path / (key + ".json")
    request = {
        "schema_version": "1",
        "kind": "analysis",
        "operation": "size.histogram",
        "version": "1",
        "parent_sha256": history["sha256"],
        "time_row": 4,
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
    plan = api("plan", job=path, **ids(parent))
    assert plan["parent"]["attempt"] == parent["attempt"]
    return api(
        "analyze", job=path, **ids(parent), plan_sha256=plan["plan_sha256"]
    )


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


def test_hundred_cases(request_worker, tmp_path, client):  # noqa: F811
    """Recover from a lost response and retry one of 100 synthetic cases."""
    api = request_worker
    path = _matrix(tmp_path, 100)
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
    assert len({c["case_id"] for c in cases}) == 100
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
    assert [c["state"] for c in recovered] == ["succeeded"] * 99 + ["failed"]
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
    assert len(api("runs")["attempts"]) == 101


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
