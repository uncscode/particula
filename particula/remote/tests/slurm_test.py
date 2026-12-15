"""Replay a private cluster using isolated executable and transport fixtures."""

import json
import os
import platform
import shlex
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from particula.remote import ComputeClient, _slurm_site, _ssh
from particula.remote._records import (
    ComputeError,
    digest,
    fingerprint,
    read,
    write,
)
from particula.remote.tests.conftest import FIXTURES
from particula.remote.tests.results_test import _analysis, _simulation

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Linux batch fixture"
)


def ids(status):
    """Address an exact Compute reservation."""
    return {key: status[key] for key in ("run_id", "attempt")}


class Cluster:
    """Reopen the local store on every operation."""

    def __init__(self, tmp_path, monkeypatch):
        """Build a synthetic login host and its installed configuration."""
        import pwd

        self.root = tmp_path
        self.site = tmp_path / "site"
        self.site.mkdir()
        self.profile = tmp_path / "profile.json"
        tools = tmp_path / "tools"
        tools.mkdir()
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("PATH", str(tools))
        monkeypatch.setattr(
            pwd, "getpwuid", lambda _: SimpleNamespace(pw_name="fixture")
        )
        self.transport = _ssh._call
        monkeypatch.setattr(_ssh, "_call", self.call)
        fixture = FIXTURES / "fake_slurm.py"
        for tool in ("sbatch", "squeue", "sacct", "scancel", "rsync", "ssh"):
            path = tools / tool
            command = shlex.join([sys.executable, "-I", str(fixture), tool])
            path.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
            path.chmod(0o700)
        template = self.site / "batch.sh"
        template.write_text("#!/bin/sh\nset -eu\n")
        self.configure(
            site="lab",
            alias="fixture",
            uid=os.geteuid(),
            host=platform.node(),
            directory=str(self.site),
            cluster="example",
            user="fixture",
            account="science",
            partition="standard",
            cpus=4,
            memory_mib=8192,
            walltime_s=3600,
            accounting_grace_s=90,
            max_tasks=8,
            device="CPU",
            gres=None,
            template_sha256=fingerprint(template)["sha256"],
            versions=ComputeClient().request("capabilities")["result"][
                "script_environment"
            ],
        )
        self.calls = []

    def configure(self, **fields):
        """Publish matching operator and workstation copies."""
        data = read(self.profile) if self.profile.exists() else {}
        write(self.profile, {**data, **fields})
        shutil.copyfile(self.profile, self.site / "site.json")

    def call(self, argv, data=b"", timeout=0):
        """Keep SSH and rsync inside the temporary directory."""
        self.calls.append(argv)
        if argv[0] == "rsync":
            paths = [Path(p.removeprefix("fixture:")) for p in argv[-2:]]
            assert all(p.is_relative_to(self.root) for p in paths)
            shutil.copyfile(*paths)
            return b""
        assert argv[-2:] == [
            "fixture",
            "python3 -I -B -m particula.remote._slurm_site",
        ]
        msg = json.loads(data)
        try:
            result = _slurm_site.dispatch(msg)
        except ComputeError as error:
            return json.dumps({"error": error.code}).encode()
        return json.dumps(
            {"result": result, "request_sha256": digest(msg)}
        ).encode()

    def api(self, op, error=None, **kwargs):
        """Check v1 envelopes independently of scheduler outcome."""
        client = ComputeClient(self.root / "store")
        response = client.request(
            op, target="slurm", profile=self.profile, **kwargs
        )
        assert response["ok"] == (error is None), response
        if error:
            assert response["error"]["code"] == error, response
        return response.get("result")

    def submit(self, job, error=None, **parent):
        """Approve the current bytes once."""
        args = dict(job=job, **parent)
        plan = self.api("plan", **args)
        return self.api(
            "analyze" if parent else "submit",
            **args,
            error=error,
            trust_script=True,
            plan_sha256=plan["plan_sha256"],
        )

    def commands(self, tool):
        """Read actual command arguments from the fake executables."""
        return [
            json.loads(line)
            for line in (self.root / "calls").read_text().splitlines()
            if json.loads(line)[0] == tool
        ]

    def rows(self, status, queue="", history="", job="410", **changes):
        """Provide explicit task rows, including accounting delays."""
        label = status["name"]
        start = read(self.site / label / "window.json")["start"] + 5
        stamp = datetime.fromtimestamp(start, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        for tool, state in (("squeue", queue), ("sacct", history)):
            values = dict(
                job=job,
                user="fixture",
                account="science",
                label=label,
                stamp=stamp,
                state=state,
                partition="standard",
            )
            values.update(changes)
            prefix = "example|" if tool == "sacct" else ""
            (self.root / (tool + ".txt")).write_text(
                prefix + "|".join(values.values()) if state else ""
            )

    def execute(self, status, code=0):
        """Run the fixed batch entry with synthetic allocation metadata."""
        path = self.site / status["name"]
        command = (path / "script").read_text().splitlines()[-1]
        assert command.startswith(
            "exec python3 -I -B -m particula.remote._slurm_site "
        )
        folder, checksum = command.split()[-2:]
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(path)
            for k, v in {
                "JOB_ID": "410",
                "CLUSTER_NAME": "example",
                "JOB_ACCOUNT": "science",
                "JOB_PARTITION": "standard",
                "JOB_NAME": status["name"],
            }.items():
                patch.setenv("SLURM_" + k, v)
            if status["task_id"] is not None:
                patch.setenv("SLURM_ARRAY_JOB_ID", "410")
                patch.setenv("SLURM_ARRAY_TASK_ID", str(status["task_id"]))
            assert _slurm_site.execute(Path(folder), checksum) == code


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """Use only a private HOME and the fake scheduler tools."""
    return Cluster(tmp_path, monkeypatch)


def test_reconnect(cluster, recipe):
    """Recover one lost reply, then wait for both accounting and science."""
    api = cluster.api
    api("submit", job=recipe, plan_sha256="stale", error="stale_plan")
    assert not cluster.calls
    assert api("validate", job=recipe)["allocation_verified"] is False
    (cluster.root / "lost").touch()
    run = cluster.submit(recipe, error="unknown")
    assert cluster.submit(recipe, error="unknown") == run
    assert len(cluster.commands("sbatch")) == 1
    assert api("lookup", submission_id="brownian-001") == run
    key = ids(run)
    assert api("reconcile", **key)["phase"] == "accounting_pending"
    cluster.rows(run, "PENDING")
    assert api("reconcile", **key)["scheduler_id"] == "410"
    cluster.rows(run, "RUNNING")
    assert api("reconcile", **key)["state"] == "running"
    cluster.execute(run)
    cluster.rows(run)
    assert api("reconcile", **key)["state"] == "unknown"
    api("outputs", **key, error="unavailable")
    cluster.rows(run, history="COMPLETED")
    done = api("reconcile", **key)
    assert done["execution"]["observed"]["gpu"] is None
    assert done["state"] == "succeeded"
    assert api("runs")["runs"] == [done]
    api("fetch", **key, only=["summary.json"])
    history, summary = api("outputs", **key)["locations"]
    assert history["downloaded"] is None and summary["downloaded"]
    with pytest.raises(FileExistsError):
        cluster.execute(run)


def test_cancel(cluster, recipe):
    """No cancellation on ambiguous, stale, changed or disappeared jobs."""
    run = cluster.submit(recipe)
    key = ids(run)
    api = cluster.api
    cluster.rows(run, "PENDING")
    api("cancel", **key, job_id="411", error="identity")
    for override in (
        dict(account="other"),
        dict(user="other"),
        dict(label="wrong"),
        dict(stamp="2001-01-01T00:00:00"),
    ):
        cluster.rows(run, "RUNNING", **override)
        api("cancel", **key, job_id="410", error="unknown")
    cluster.rows(run, "RUNNING", job="411")
    api("cancel", **key, job_id="410", error="identity")
    cluster.rows(run, "RUNNING")
    rows = cluster.root / "squeue.txt"
    rows.write_text(
        rows.read_text() + "\n" + rows.read_text().replace("410|", "411|")
    )
    assert api("reconcile", **key)["state"] == "unknown"
    api("cancel", **key, job_id="410", error="unknown")
    assert not cluster.commands("scancel")
    cluster.rows(run, "PENDING")
    assert api("cancel", **key, job_id="410")["state"] == "queued"
    assert cluster.commands("scancel")[0][-1] == "410"
    cluster.rows(run, history="CANCELLED by 123")
    assert api("reconcile", **key)["state"] == "cancelled"
    api("cancel", **key, job_id="410", error="unavailable")


def test_identity(cluster, recipe):
    """Require installed site settings and the same reviewed account."""
    run = cluster.submit(recipe)
    profile = read(cluster.profile)
    write(cluster.site / "site.json", {**profile, "account": "other"})
    cluster.api("reconcile", **ids(run), error="identity")
    write(cluster.profile, {**profile, "account": "other"})
    cluster.api("status", **ids(run), error="identity")
    cluster.configure(partition="other\n#SBATCH --time=100")
    cluster.api("plan", job=recipe, error="invalid")


def test_gpu(cluster, script, monkeypatch):
    """A wrong synthetic accelerator cannot start a private script."""
    cluster.configure(device="NVIDIA A100", gres="gpu:a100:1")
    monkeypatch.setattr(_slurm_site, "_device", lambda _: "NVIDIA H200")
    plan = cluster.api("plan", job=script)
    cluster.api(
        "submit",
        job=script,
        plan_sha256=plan["plan_sha256"],
        error="trust_required",
    )
    run = cluster.submit(script)
    assert "--gres=gpu:a100:1" in cluster.commands("sbatch")[0]
    cluster.execute(run, 1)
    cluster.rows(run, history="FAILED")
    result = cluster.api("reconcile", **ids(run))
    assert result["error"] == "device" and result["started"] is False
    assert not (Path(run["remote"]) / "started").exists()


def test_script(cluster, script):
    """Bind verified parent results to a new allocation and final copy."""
    _simulation(script)
    run = cluster.submit(script)
    cluster.execute(run)
    cluster.rows(run, history="COMPLETED")
    assert cluster.api("reconcile", **ids(run))["state"] == "succeeded"
    assert "sample" in cluster.api("logs", **ids(run))["stdout"]
    child = cluster.submit(_analysis(script, 2), **ids(run))
    cluster.execute(child)
    cluster.rows(child, history="COMPLETED")
    assert cluster.api("reconcile", **ids(child))["state"] == "succeeded"
    cluster.api("fetch", **ids(child), only=["bins.json"])
    assert cluster.api("outputs", **ids(child))["locations"][0]["downloaded"]


def test_lag(cluster, recipe, monkeypatch):
    """Expiry and even a COMPLETED row cannot manufacture a receipt."""
    run = cluster.submit(recipe)
    key = ids(run)
    pending = cluster.api("reconcile", **key)
    with monkeypatch.context() as patch:
        patch.setattr("time.time", lambda: pending["missing_since"] + 91)
        assert cluster.api("reconcile", **key)["phase"] == "unknown"
    cluster.rows(run, history="COMPLETED")
    unverified = cluster.api("reconcile", **key)
    assert unverified["state"] == "unknown"
    assert unverified["scheduler_state"] == "COMPLETED"
    cluster.execute(run)
    path = Path(run["remote"]) / "receipt.json"
    write(path, {**read(path), "manifest_sha256": "0" * 64})
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    cluster.api("fetch", **key, error="unavailable")


def test_missing_tool(cluster, recipe):
    """Refuse missing binaries and template drift before sbatch."""
    (cluster.root / "tools" / "sbatch").unlink()
    cluster.api("validate", job=recipe, error="missing_cli")
    (cluster.root / "tools" / "sbatch").symlink_to("squeue")
    (cluster.site / "batch.sh").write_text("#!/bin/sh\nexit 1\n")
    cluster.api("validate", job=recipe, error="identity")
    assert not (cluster.root / "calls").exists()


def test_array(cluster, tmp_path):
    """Review the pilot, recover a lost array ID and keep partial receipts."""
    from particula.remote.tests.ensemble_test import _matrix

    api = cluster.api
    job = _matrix(tmp_path, 4)
    request = read(job)
    api("plan-sweep", job=job, error="budget")
    request["limits"].update(max_cpu_seconds=240, max_retries=0)
    write(job, request)
    preview = api("plan-sweep", job=job)
    sha = preview["plan_sha256"]
    assert [c["task_id"] for c in preview["cases"]] == [None, 0, 1, 2]
    api("pilot", job=job, plan_sha256="wrong", error="stale_plan")
    pilot = api("pilot", job=job, plan_sha256=sha)["cases"][0]
    approval = dict(sweep_id="water", plan_sha256=sha, attempt=pilot["attempt"])
    api("extend", **approval, error="unavailable")
    cluster.execute(pilot)
    cluster.rows(pilot, history="COMPLETED")
    assert api("reconcile", **ids(pilot))["state"] == "succeeded"
    api("extend", **{**approval, "attempt": "wrong"}, error="unavailable")
    (cluster.root / "lost").touch()
    result = api("extend", **approval)
    assert api("extend", **approval) == result
    assert len(cluster.commands("sbatch")) == 2
    assert "--array=0-2" in cluster.commands("sbatch")[-1]
    _, first, second, third = result["cases"]
    assert first["name"] == second["name"] == third["name"]
    assert first["attempt"] != second["attempt"]
    cluster.execute(first)
    cluster.rows(first, history="COMPLETED", job="410_0")
    assert api("reconcile", **ids(first))["state"] == "succeeded"
    api("fetch", **ids(first), only=["summary.json"])
    assert api("reconcile", **ids(second))["state"] == "unknown"
    api("fetch", **ids(second), error="unavailable")
    cluster.rows(second, history="TIMEOUT", job="410_1")
    assert api("reconcile", **ids(second))["state"] == "failed"
    cluster.rows(third, "RUNNING", job="410_2")
    assert api("reconcile", **ids(third))["state"] == "running"
    api("cancel", **ids(third), job_id="410", error="identity")
    api("cancel", **ids(third), job_id="410_2")
    assert cluster.commands("scancel")[-1][-1] == "410_2"
    cluster.rows(third, history="CANCELLED", job="410_2")
    api("reconcile", **ids(third))
    cases = api("sweep", sweep_id="water")["cases"]
    assert [c["state"] for c in cases] == [
        "succeeded",
        "succeeded",
        "failed",
        "cancelled",
    ]
    assert cases[0]["manifest_sha256"] != cases[1]["manifest_sha256"]
    assert [c["case_id"] for c in cases] == [
        c["case_id"] for c in preview["cases"]
    ]


def test_detached_reply(cluster, recipe, monkeypatch):
    """Losing SSH after sbatch returned must retain the original binding."""

    def lost(argv, data=b"", timeout=0):
        reply = cluster.call(argv, data, timeout)
        if data and json.loads(data)["action"] == "submit":
            raise ComputeError("transport", "lost")
        return reply

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_call", lost)
        run = cluster.submit(recipe, error="unknown")
    assert run["job_id"] is None
    api = cluster.api
    key = ids(run)
    assert api("reconcile", **key)["job_id"] == "410"
    cluster.rows(run, "PENDING", job="411")
    api("cancel", **key, job_id="410", error="identity")
    cluster.rows(run, "RUNNING")
    api(
        "cancel",
        run_id=run["run_id"],
        attempt=None,
        job_id="410",
        error="invalid",
    )
    assert not cluster.commands("scancel")
    assert len(cluster.commands("sbatch")) == 1


def test_download_retry(cluster, recipe, monkeypatch):
    """An interrupted transfer is recoverable without contacting sbatch."""
    run = cluster.submit(recipe)
    cluster.execute(run)
    cluster.rows(run, history="COMPLETED")
    key = ids(run)
    api = cluster.api
    assert api("reconcile", **key)["state"] == "succeeded"

    def fail(run, filename, dest, *, upload):
        assert filename == "summary.json" and not upload
        dest.write_bytes(b"partial")
        raise ComputeError("transport", "interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_rsync", fail)
        assert not api(
            "fetch", **key, only=["summary.json"], error="transport"
        )["verified"]
    store = cluster.root / "durable"
    store.mkdir()
    api("persist", **key, to=store, only=["summary.json"])
    calls = len(cluster.calls)
    result = api("fetch", **key, from_store=store, only=["summary.json"])
    assert (
        result["verified"] == ["summary.json"] and len(cluster.calls) == calls
    )
    assert len(cluster.commands("sbatch")) == 1


def test_late_failure(cluster, recipe):
    """A queue success without accounting and a later failure stay distinct."""
    run = cluster.submit(recipe)
    cluster.execute(run)
    key = ids(run)
    cluster.rows(run, "COMPLETED")
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    cluster.rows(run, history="FAILED")
    result = cluster.api("reconcile", **key)
    assert (
        result["state"] == "unknown" and result["scheduler_state"] == "FAILED"
    )
    cluster.api("outputs", **key, error="unavailable")


def test_transport(cluster, recipe, monkeypatch):
    """Use separate SSH endpoint processes with no real programs on PATH."""
    monkeypatch.setattr(_ssh, "_call", cluster.transport)
    run = cluster.submit(recipe)
    cluster.execute(run)
    cluster.rows(run, history="COMPLETED")
    key = ids(run)
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert cluster.api("fetch", **key, only=["summary.json"])["verified"] == [
        "summary.json"
    ]
