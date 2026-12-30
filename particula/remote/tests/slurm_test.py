"""Replay a private cluster using isolated executable and transport fixtures."""

import errno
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

import particula
from particula.remote import ComputeClient, _slurm, _slurm_site, _ssh
from particula.remote._records import (
    ComputeError,
    digest,
    fingerprint,
    read,
    write,
)
from particula.remote.tests.conftest import FIXTURES, script_execution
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
            # Only the SSH endpoint imports the installed worker. Scheduler
            # polls and file copies need a fresh interpreter but no site hooks.
            flags = ["-I"] if tool == "ssh" else ["-I", "-S"]
            command = shlex.join([sys.executable, *flags, str(fixture), tool])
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

    def failed_cli(self, monkeypatch, capsys, error, *args):
        """Exercise both the process exit code and the preserved report."""
        from particula.remote.__main__ import main

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "particula-compute",
                *map(str, args),
                "--target",
                "slurm",
                "--profile",
                str(self.profile),
                "--root",
                str(self.root / "store"),
            ],
        )
        assert main() == 1
        response = json.loads(capsys.readouterr().out)
        assert response["ok"] is False and response["error"]["code"] == error
        if error in ("stale_plan", "invalid", "identity", "conflict"):
            assert "Inspect sweep" in response["error"]["message"]
            assert "approved" in response["error"]["message"]
            assert "reconcile" not in response["error"]["message"]
        return response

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
        if not (self.root / "calls").exists():
            return []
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

    def execute(self, status, code=0, **resources):
        """Run the fixed batch entry with synthetic allocation metadata."""
        path = self.site / status["name"]
        command = (path / "script").read_text().splitlines()[-1]
        assert command.startswith(
            "exec python3 -I -B -m particula.remote._slurm_site "
        )
        folder, checksum = command.split()[-2:]
        limits = read(path / "batch.json")["resources"]
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(path)
            # The real CPU launcher clears the mask in its own process.
            mask = "CUDA_VISIBLE_DEVICES"
            previous = os.environ.get(mask)
            patch.setenv(mask, previous or "")
            if previous is None:
                del os.environ[mask]
            for k, v in {
                "JOB_ID": "410",
                "CLUSTER_NAME": "example",
                "JOB_ACCOUNT": "science",
                "JOB_PARTITION": "standard",
                "JOB_NAME": status["name"],
                "JOB_NUM_NODES": "1",
                "NTASKS": "1",
                "CPUS_ON_NODE": str(limits["cpus"]),
                "CPUS_PER_TASK": str(limits["cpus"]),
                "MEM_PER_NODE": str(limits["memory_mib"]),
                **resources,
            }.items():
                if v is None:
                    patch.delenv("SLURM_" + k, raising=False)
                else:
                    patch.setenv("SLURM_" + k, v)
            if status["task_id"] is not None:
                patch.setenv("SLURM_ARRAY_JOB_ID", "410")
                patch.setenv("SLURM_ARRAY_TASK_ID", str(status["task_id"]))
            assert _slurm_site.execute(Path(folder), checksum) == code


@pytest.fixture
def cluster(tmp_path, monkeypatch, request):
    """Keep HOME, scheduler tools and in-process source files private."""
    # Exercise the real hash at every approval check. A separate worker
    # reconstructs its own plan, so integrations need the full installation.
    if request.node.get_closest_marker("remote_integration") is None:
        package = tmp_path / "package"
        package.mkdir()
        (package / "__init__.py").write_bytes(b"build = 1\n")
        monkeypatch.setattr(_slurm._plan, "PACKAGE", package)
    return Cluster(tmp_path, monkeypatch)


@pytest.mark.remote_integration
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
    ambiguous = api("reconcile", **key)
    assert ambiguous["phase"] == ambiguous["state"] == "unknown"
    assert ambiguous["detail"] == "ambiguous"
    api("cancel", **key, job_id="410", error="unknown")
    assert not cluster.commands("scancel")
    cluster.rows(run, "PENDING")
    assert api("cancel", **key, job_id="410")["state"] == "queued"
    assert cluster.commands("scancel") == [
        [
            "scancel",
            "--clusters=example",
            "-J",
            run["name"],
            "--account=science",
            "--user=fixture",
            "410",
        ]
    ]
    cluster.rows(run, history="CANCELLED by 123")
    assert api("reconcile", **key)["state"] == "cancelled"
    api("cancel", **key, job_id="410", error="unavailable")
    assert len(cluster.commands("scancel")) == 1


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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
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


def _pilot(cluster, tmp_path):
    from particula.remote.tests.ensemble_test import _matrix

    api = cluster.api
    job = _matrix(tmp_path, 4)
    request = read(job)
    request["limits"]["max_retries"] = 0
    write(job, request)
    api("plan-sweep", job=job, error="budget")
    request["limits"]["max_cpu_seconds"] = 480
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
    return preview, approval


@pytest.mark.remote_integration
def test_array(cluster, tmp_path, monkeypatch, capsys):
    """Review the pilot, recover a lost array ID and keep partial receipts."""
    preview, approval = _pilot(cluster, tmp_path)
    api = cluster.api
    (cluster.root / "lost").touch()
    response = cluster.failed_cli(
        monkeypatch,
        capsys,
        "unknown",
        "extend",
        "--sweep-id",
        "water",
        "--attempt",
        approval["attempt"],
        "--plan-sha256",
        approval["plan_sha256"],
    )
    assert "reconcile" in response["error"]["message"]
    result = response["result"]
    assert api("extend", **approval, error="unknown") == result
    assert api("sweep", sweep_id="water") == result
    assert len(cluster.commands("sbatch")) == 2
    assert "--array=0-2" in cluster.commands("sbatch")[-1]
    assert "--time=2" in cluster.commands("sbatch")[-1]
    assert "--export=NIL" in cluster.commands("sbatch")[-1]
    _, first, second, third = result["cases"]
    assert first["name"] == second["name"] == third["name"]
    assert first["attempt"] != second["attempt"]
    assert "--job-name=" + first["name"] in cluster.commands("sbatch")[-1]
    cluster.rows(first, "PENDING", job="410_0")
    queue = cluster.root / "squeue.txt"
    queue.write_text("CLUSTER: example\n" + queue.read_text())
    assert api("reconcile", **ids(first))["state"] == "unknown"
    cluster.rows(first, "PENDING", job="410_[0-2]")
    assert api("reconcile", **ids(first))["state"] == "unknown"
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
    assert api("status", **ids(third))["state"] == "running"
    cluster.rows(third, "RUNNING", job="411_2")
    api("reconcile", **ids(third), error="identity")
    case = api("sweep", sweep_id="water")["cases"][-1]
    assert case["state"] == "unknown" and case["scheduler_id"] == "410_2"
    api("cancel", **ids(third), job_id="410_2", error="identity")
    assert not cluster.commands("scancel")
    cluster.rows(third, "RUNNING", job="410_2")
    assert api("reconcile", **ids(third))["state"] == "running"
    api("cancel", **ids(third), job_id="410_2")
    for tool in ("squeue", "sacct", "scancel"):
        command = cluster.commands(tool)[-1]
        assert command[command.index("-J") + 1] == third["name"]
        if tool == "scancel":
            assert command[-1] == "410_2"
        else:
            assert "--array" in command and "--noheader" in command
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


def _disconnect(cluster, monkeypatch):
    def lost(argv, data=b"", timeout=0):
        reply = cluster.call(argv, data, timeout)
        if data and json.loads(data)["action"] == "submit":
            raise ComputeError("transport", "lost")
        return reply

    monkeypatch.setattr(_ssh, "_call", lost)


def test_detached_reply(cluster, recipe, monkeypatch):
    """Losing SSH after sbatch returned must retain the original binding."""
    with monkeypatch.context() as patch:
        _disconnect(cluster, patch)
        run = cluster.submit(recipe, error="unknown")
    assert run["job_id"] is None
    api = cluster.api
    key = ids(run)
    cluster.rows(run, "RUNNING")
    tool = cluster.root / "tools/sacct"
    original = tool.read_bytes()
    tool.write_text("#!/bin/sh\nexit 1\n")
    recovered = api("reconcile", **key)
    assert recovered["state"] == "unknown" and recovered["job_id"] == "410"
    assert api("status", **key) == recovered
    api("cancel", **key, job_id="410", error="unknown")
    tool.write_bytes(original)
    assert api("reconcile", **key)["state"] == "running"
    cluster.rows(run, "PENDING", job="411")
    api("cancel", **key, job_id="410", error="identity")
    conflict = api("status", **key)
    assert conflict["state"] == "unknown" and conflict["job_id"] == "410"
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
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


@pytest.mark.remote_integration
@pytest.mark.parametrize("cut", [1, 3])
def test_resume_reservations(cluster, tmp_path, monkeypatch, cut):
    """Only approved, exclusively local publication can be continued."""
    _, approval = _pilot(cluster, tmp_path)
    copy = shutil.copyfile
    children = set()

    def interrupt(source, dest):
        if dest.parent.name == "work":
            children.add(dest.parent)
            if len(children) == 2:
                raise OSError
        return copy(source, dest)

    def before_stage(*args):
        raise OSError

    api = cluster.api
    calls = len(cluster.calls)
    with monkeypatch.context() as patch:
        if cut == 1:
            patch.setattr(shutil, "copyfile", interrupt)
        else:
            patch.setattr(_slurm, "_stage", before_stage)
        interrupted = api("extend", **approval, error="local_io")
    assert interrupted == api("sweep", sweep_id="water")
    partial = interrupted["cases"][1:]
    assert [c["state"] for c in partial] == ["unknown"] * cut + [
        "outstanding"
    ] * (3 - cut)
    api("extend", **{**approval, "plan_sha256": "wrong"}, error="stale_plan")
    store = tmp_path / "store/slurm"
    batch = read(store / "batches" / (partial[0]["name"] + ".json"))
    assert api("reconcile", **ids(partial[0]))["phase"] == "reserved"
    if cut == 1:
        pending = store / "sweeps/water/array.pending.json"
        proof = read(pending)
        pending.unlink()
        api("extend", **approval, error="conflict")
        write(pending, {**proof, "batch_sha256": "0" * 64})
        api("extend", **approval, error="identity")
        write(pending, proof)
    assert len(cluster.calls) == calls
    result = api("extend", **approval)
    assert len(cluster.commands("sbatch")) == 2
    for task, after in zip(batch["tasks"], result["cases"][1:], strict=True):
        assert after["state"] == "queued"
        assert ids(after) == ids(task)
        assert after["batch_sha256"] == digest(batch)
    assert api("extend", **approval) == result
    assert len(cluster.commands("sbatch")) == 2


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "changes,code",
    [
        ({"partition": "changed"}, "stale_plan"),
        ({"schema_version": "0"}, "invalid"),
        (None, "invalid"),
    ],
)
def test_recheck_report(cluster, tmp_path, monkeypatch, capsys, changes, code):
    """Retain the approved cases when the profile changes before staging."""
    _, approval = _pilot(cluster, tmp_path)
    calls = len(cluster.calls)
    profile = read(cluster.profile)
    reserve = _slurm._reserve

    def change_profile(*args):
        result = reserve(*args)
        if changes is None:
            cluster.profile.write_text("{")
        else:
            write(cluster.profile, {**profile, **changes})
        return result

    api = cluster.api
    assert (
        api(
            "extend", **{**approval, "plan_sha256": "stale"}, error="stale_plan"
        )
        is None
    )
    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "_reserve", change_profile)
        response = cluster.failed_cli(
            monkeypatch,
            capsys,
            code,
            "extend",
            "--sweep-id",
            "water",
            "--attempt",
            approval["attempt"],
            "--plan-sha256",
            approval["plan_sha256"],
        )
    assert "new sweep ID" not in response["error"]["message"]
    interrupted = response["result"]
    write(cluster.profile, profile)
    assert interrupted == api("sweep", sweep_id="water")
    assert all(c["phase"] == "reserved" for c in interrupted["cases"][1:])
    assert len(cluster.calls) == calls
    resumed = api("extend", **approval)
    assert [ids(c) for c in interrupted["cases"]] == [
        ids(c) for c in resumed["cases"]
    ]
    assert api("extend", **approval) == resumed
    assert len(cluster.commands("sbatch")) == 2


@pytest.mark.remote_integration
@pytest.mark.parametrize("code", ["transport", "stale_plan"])
def test_terminal_extension(cluster, tmp_path, monkeypatch, capsys, code):
    """Staging failures cannot resume, even after restoring the profile."""
    _, approval = _pilot(cluster, tmp_path)
    original = cluster.profile.read_bytes()
    stage = _slurm._stage

    def drift(*args):
        stage(*args)
        write(cluster.profile, {**read(cluster.profile), "partition": "new"})

    def drop(argv, *args, **kwargs):
        if argv[0] == "rsync":
            raise ComputeError("transport", "interrupted")
        return cluster.call(argv, *args, **kwargs)

    def extend():
        return cluster.failed_cli(
            monkeypatch,
            capsys,
            code,
            "extend",
            "--sweep-id",
            "water",
            "--attempt",
            approval["attempt"],
            "--plan-sha256",
            approval["plan_sha256"],
        )

    with monkeypatch.context() as patch:
        if code == "transport":
            patch.setattr(_ssh, "_call", drop)
        else:
            patch.setattr(_slurm, "_stage", drift)
        reply = extend()
    cluster.profile.write_bytes(original)
    calls = len(cluster.calls)
    assert extend() == reply
    assert reply["result"] == cluster.api("sweep", sweep_id="water")
    pilot, *tasks = reply["result"]["cases"]
    assert pilot["state"] == "succeeded" and len(tasks) == 3
    for task in tasks:
        assert ids(task) and task["state"] == "failed"
        assert task["started"] is False and task["job_id"] is None
    assert len(cluster.calls) == calls and len(cluster.commands("sbatch")) == 1
    message = reply["error"]["message"]
    for phrase in (
        "cannot resume",
        "fresh approval",
        "new sweep ID",
        "Run and verify a new pilot",
        "separate approval to extend",
    ):
        assert phrase in message
    assert "reconcile" not in message and "continuing" not in message


@pytest.mark.parametrize(
    "tasks",
    [
        [],
        [{"state": "unknown"}],
        [{"state": "failed", "started": False, "job_id": "410"}],
        [{"state": "failed", "job_id": None}],
        [
            {"state": "failed", "started": False, "job_id": None},
            {"state": "outstanding"},
        ],
    ],
)
def test_unconfirmed_extension(tasks):
    """Only a complete set of definite pre-submission failures can be replaced."""
    from particula.remote.client import _slurm_response

    cases = [{"state": "succeeded"}, *tasks]
    reply = _slurm_response(
        "extend", {"cases": cases, "submission_error": "local_io"}
    )
    assert reply["error"]["code"] == "local_io"
    assert "new sweep ID" not in reply["error"]["message"]
    assert "cannot resume" not in reply["error"]["message"]


@pytest.mark.remote_integration
def test_no_restage(cluster, tmp_path, monkeypatch):
    """A crash after first remote contact leaves reserved tasks one-shot."""
    _, approval = _pilot(cluster, tmp_path)
    send = _slurm._send

    def interrupt(profile, action, **fields):
        assert action == "prepare"
        send(profile, action, **fields)
        raise SystemExit

    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "_send", interrupt)
        with pytest.raises(SystemExit):
            cluster.api("extend", **approval)
    calls = len(cluster.calls)
    result = cluster.api("extend", **approval, error="unknown")
    assert all(c["phase"] == "reserved" for c in result["cases"][1:])
    claimed = tmp_path / "store/slurm/sweeps/water/array.claimed.json"
    write(claimed.with_name("array.pending.json"), read(claimed))
    cluster.api("extend", **approval, error="identity")
    assert len(cluster.calls) == calls
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.remote_integration
def test_array_acknowledgement(cluster, tmp_path, monkeypatch):
    """Recover the exact task ID while queue queries are unavailable."""
    _, approval = _pilot(cluster, tmp_path)
    with monkeypatch.context() as patch:
        _disconnect(cluster, patch)
        result = cluster.api("extend", **approval, error="unknown")
    task = result["cases"][2]
    assert task["job_id"] is None
    (cluster.root / "tools/squeue").write_text("#!/bin/sh\nexit 1\n")
    status = cluster.api("reconcile", **ids(task))
    assert status["state"] == "unknown" and status["scheduler_id"] == "410_1"
    cluster.api("cancel", **ids(task), job_id="410_1", error="unknown")
    assert not cluster.commands("scancel")


def _folder(cluster, run):
    return (
        cluster.root
        / "store/slurm"
        / run["run_id"]
        / "attempts"
        / run["attempt"]
    )


def _run_script(cluster, script, failed):
    """Exercise the batch protocol with a fixed script outcome."""
    run = cluster.submit(script)
    code = 2 if failed else 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            _slurm_site._colab_worker, "_execute", script_execution(code)
        )
        cluster.execute(run, code)
    cluster.rows(run, history="FAILED" if failed else "COMPLETED")
    return run


def _interrupted_outcome(cluster, script, monkeypatch, failed=False):
    """Stop publication after pinning the records, before terminal status."""
    run = _run_script(cluster, script, failed)
    _interrupt_publication(cluster, run, monkeypatch, failed)
    return run


def _interrupt_publication(cluster, run, monkeypatch, failed):
    terminal = "failed" if failed else "succeeded"
    folder = _folder(cluster, run)
    status = folder / "status.json"
    key = ids(run)
    api = cluster.api

    def stop(path, record):
        if path == status and record.get("state") == terminal:
            raise OSError
        write(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "write", stop)
        api("reconcile", **key, error="local_io")


@pytest.mark.parametrize("failed", [False, True])
def test_interrupted_terminal(cluster, script, monkeypatch, failed):
    """Recover pinned science or a nonzero exit without fresh accounting."""
    run = _interrupted_outcome(cluster, script, monkeypatch, failed)
    terminal = "failed" if failed else "succeeded"
    folder = _folder(cluster, run)
    status = folder / "status.json"
    key = ids(run)
    api = cluster.api
    pinned = read(status)
    assert pinned["state"] != terminal
    cluster.rows(run)
    calls = len(cluster.calls)
    for changes in (
        {"execution_sha256": "0" * 64},
        {"completion_sha256": "0" * 64},
        {"scheduler_state": "RUNNING"},
        {"accounting_state": "CANCELLED"},
    ):
        write(status, {**pinned, **changes})
        assert api("status", **key)["state"] == "unknown"
        api("outputs", **key, error="unavailable")
    write(status, pinned)
    if not failed:
        receipt = folder / "receipt.json"
        record = read(receipt)
        receipt.unlink()
        assert api("status", **key)["state"] == "unknown"
        write(receipt, {**record, "manifest_sha256": "0" * 64})
        assert api("status", **key)["state"] == "unknown"
        write(receipt, record)
    (folder / "diagnostics.json").unlink(missing_ok=True)
    cached = api("status", **key)
    assert cached["state"] == terminal
    assert read(status) == pinned
    assert len(cluster.calls) == calls

    def denied(*args):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", denied)
        assert api("reconcile", **key)["state"] == "unknown"
        api("outputs", **key, error="unavailable")
    tool = cluster.root / "tools/sacct"
    original = tool.read_bytes()
    tool.write_text("#!/bin/sh\nexit 1\n")
    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", denied)
        fault = api("reconcile", **key)
        assert fault["state"] == "unknown"
    tool.write_bytes(original)
    assert api("status", **key) == cached
    assert fault["detail"] == "local_io"
    cluster.rows(run, history="FAILED" if failed else "COMPLETED")
    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", denied)
        patch.setattr(_slurm_site, "_records", denied)
        assert api("reconcile", **key)["state"] == "unknown"
    cluster.rows(run)
    calls = len(cluster.calls)
    assert api("status", **key) == cached
    assert api("reconcile", **key) == cached == read(status)
    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", denied)
        api("status", **key, error="local_io")
    if not failed:
        assert api("outputs", **key)["locations"]
    assert len(cluster.calls) == calls


@pytest.mark.remote_integration
def test_invalid_allocation(cluster, recipe):
    """Require usable allocation observations before publishing results."""
    run = cluster.submit(recipe)
    cluster.execute(run, CPUS_ON_NODE="8")
    cluster.rows(run, history="COMPLETED")
    path = Path(run["remote"]) / "allocation.json"
    record = read(path)
    assert record["slurm"] == {
        "SLURM_JOB_NUM_NODES": 1,
        "SLURM_NTASKS": 1,
        "SLURM_CPUS_ON_NODE": 8,
        "SLURM_CPUS_PER_TASK": 1,
        "SLURM_MEM_PER_NODE": 1024,
    }
    key = ids(run)
    for field, value in (
        ("slurm", {"SLURM_CPUS_ON_NODE": 0}),
        ("slurm", {"SLURM_JOB_NUM_NODES": True}),
        ("slurm", {"SLURM_MEM_PER_NODE": 2048}),
        ("slurm", {"SLURM_CPUS_PER_TASK": 2}),
        ("slurm", None),
        ("node", " "),
        ("observed", {"cpus": 0}),
        ("observed", {"cpus": True}),
        ("observed", {"memory_mib": 1}),
        ("observed", {"gpu": ""}),
        ("observed", {"gpu": "NVIDIA H200"}),
        ("environment", {"executable": ""}),
        ("environment", {"versions": {}}),
    ):
        bad = {**record[field], **value} if isinstance(value, dict) else value
        write(path, {**record, field: bad})
        assert cluster.api("reconcile", **key)["state"] == "unknown"
        cluster.api("outputs", **key, error="unavailable")
    write(path, record)
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    status = _folder(cluster, run) / "status.json"
    original = read(status)
    for section, name in (
        ("observed", "cpus"),
        ("slurm", "SLURM_MEM_PER_NODE"),
        ("slurm", "SLURM_CPUS_ON_NODE"),
    ):
        stored = read(status)
        stored["execution"][section][name] = 0
        stored["execution_sha256"] = digest(stored["execution"])
        write(status, stored)
        cluster.api("outputs", **key, error="integrity")
        write(status, original)


def _pilot_args(cluster, tmp_path):
    from particula.remote.tests.ensemble_test import _matrix

    job = _matrix(tmp_path)
    request = read(job)
    request["limits"].update(max_cpu_seconds=240, max_retries=0)
    write(job, request)
    sha = cluster.api("plan-sweep", job=job)["plan_sha256"]
    return {"job": job, "plan_sha256": sha}


def test_saved_sweep_after_upgrade(cluster, tmp_path, monkeypatch):
    """An old profile permits offline sweep inspection only."""
    args = _pilot_args(cluster, tmp_path)
    pilot = cluster.api("pilot", **args)
    calls = len(cluster.calls)
    other = "1.1.0" if particula.__version__ == "1.0.0" else "1.0.0"
    monkeypatch.setattr(particula, "__version__", other)
    assert cluster.api("sweep", sweep_id="water") == pilot
    cluster.api("pilot", **args, error="environment")
    cluster.api(
        "extend",
        sweep_id="water",
        attempt=pilot["cases"][0]["attempt"],
        plan_sha256=args["plan_sha256"],
        error="environment",
    )
    assert len(cluster.calls) == calls


def test_failed_pilot(cluster, tmp_path, monkeypatch, capsys):
    """A refused pilot returns its original attempt on every replay."""
    args = _pilot_args(cluster, tmp_path)
    job, sha = args["job"], args["plan_sha256"]
    (tmp_path / "tools/sbatch").unlink()
    response = cluster.failed_cli(
        monkeypatch, capsys, "missing_cli", "pilot", job, "--plan-sha256", sha
    )
    result = response["result"]
    pilot, remaining = result["cases"]
    assert pilot["state"] == "failed" and ids(pilot)
    assert remaining["state"] == "outstanding"
    calls = len(cluster.calls)
    assert (
        cluster.api("pilot", job=job, plan_sha256=sha, error="missing_cli")
        == result
    )
    assert cluster.api("sweep", sweep_id="water") == result
    assert len(cluster.calls) == calls


def test_sweep_retries(cluster, tmp_path):
    """Reject retry budgets even when there is room for another case."""
    from particula.remote.tests.ensemble_test import _matrix

    job = _matrix(tmp_path)
    request = read(job)
    request["limits"]["max_cpu_seconds"] = 480
    write(job, request)
    cluster.api("plan-sweep", job=job, error="unsupported")
    assert not cluster.calls


def test_mixed_build_store(cluster, recipe, monkeypatch):
    """Filter a shared store by the saved profile and refuse stale controls."""
    api = cluster.api
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261221")
    cluster.configure(versions=_slurm._plan.pins())
    first = cluster.submit(recipe)
    key = ids(first)
    calls = len(cluster.calls)
    monkeypatch.setattr(particula, "__version__", "0.6.0.dev20261222")
    for op, fields in [
        ("plan", dict(job=recipe)),
        ("validate", dict(job=recipe)),
        ("submit", dict(job=recipe, plan_sha256=first["plan_sha256"])),
        ("reconcile", key),
        ("cancel", dict(key, job_id="410")),
        ("fetch", key),
        ("persist", dict(key, to=cluster.root)),
    ]:
        api(op, **fields, error="environment")
    assert len(cluster.calls) == calls

    cluster.configure(versions=_slurm._plan.pins())
    write(recipe, {**read(recipe), "submission_id": "other-001"})
    second = cluster.submit(recipe)
    calls = len(cluster.calls)
    assert api("runs")["runs"] == [second]
    api("status", **key, error="identity")
    write(cluster.profile, first["profile"])
    assert api("runs")["runs"] == [first]
    assert api("status", **key) == first
    assert api("lookup", submission_id="brownian-001") == first
    api("lookup", submission_id="other-001", error="identity")
    write(cluster.profile, second["profile"])
    write(
        _folder(cluster, first) / "status.json",
        {**first, "profile": second["profile"]},
    )
    api("runs", error="identity")
    assert len(cluster.calls) == calls


def test_profile_runs(cluster, recipe):
    """List each profile independently and reject damaged run bindings."""
    first = cluster.submit(recipe)
    cluster.configure(account="another")
    write(recipe, {**read(recipe), "submission_id": "other-001"})
    second = cluster.submit(recipe)
    assert cluster.api("runs")["runs"] == [second]
    cluster.api("status", **ids(first), error="identity")
    cluster.configure(account="science")
    assert cluster.api("runs")["runs"] == [first]
    cluster.api("lookup", submission_id="other-001", error="identity")
    path = _folder(cluster, first) / "status.json"
    write(path, {**first, "profile": second["profile"]})
    cluster.api("runs", error="identity")


@pytest.mark.parametrize(
    "field,value",
    [
        ("JOB_NUM_NODES", "2"),
        ("NTASKS", "2"),
        ("CPUS_PER_TASK", "1"),
        ("CPUS_ON_NODE", "1"),
        ("MEM_PER_NODE", "512"),
        ("MEM_PER_NODE", None),
        ("CPUS_ON_NODE", "2.0"),
    ],
)
def test_scheduler_capacity(cluster, recipe, monkeypatch, field, value):
    """A large host cannot compensate for an incompatible Slurm allocation."""
    job = read(recipe)
    job["resources"]["cpus"] = 2
    write(recipe, job)
    run = cluster.submit(recipe)
    probe = _slurm_site._colab_bootstrap.probe
    monkeypatch.setattr(
        _slurm_site._colab_bootstrap,
        "probe",
        lambda *args: {**probe(*args), "cpus": 32, "memory_mib": 65536},
    )
    cluster.execute(run, 1, **{field: value})
    cluster.rows(run, history="FAILED")
    rejected = cluster.api("reconcile", **ids(run))
    assert rejected["error"] == "capacity" and rejected["started"] is False
    observed = rejected["execution"]
    assert observed["observed"]["cpus"] == 32
    assert observed["slurm"]["SLURM_" + field] == (
        int(value) if value and value.isdecimal() else None
    )
    assert not (Path(run["remote"]) / "started").exists()


@pytest.mark.remote_integration
@pytest.mark.parametrize("queue,history", [("", "FAILED"), ("RUNNING", "")])
def test_partial_completion_repair(cluster, recipe, queue, history):
    """A fresh conflict blocks the cache until matching evidence returns."""
    run = cluster.submit(recipe)
    cluster.execute(run)
    key = ids(run)
    cluster.rows(run, history="COMPLETED")
    complete = cluster.api("reconcile", **key)
    folder = _folder(cluster, run)
    status = folder / "status.json"
    write(status, {**complete, "state": "queued", "phase": "submitted"})
    receipt = folder / "receipt.json"
    original = read(receipt)
    receipt.unlink()
    cluster.rows(run, queue, history)
    cluster.api("cancel", **key, job_id="411", error="identity")
    refusal = ComputeClient(cluster.root / "store").request(
        "cancel", target="slurm", profile=cluster.profile, **key, job_id="410"
    )
    assert refusal["error"]["code"] == "unavailable"
    assert "completion" in refusal["error"]["message"]
    assert not cluster.commands("scancel")
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    write(receipt, original)
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    receipt.unlink()
    cluster.rows(run, history="COMPLETED")
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert read(receipt) == original


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "history,error", [("COMPLETED", "unavailable"), ("", "unknown")]
)
@pytest.mark.parametrize("array", [False, True])
def test_cancel_finished(cluster, recipe, tmp_path, history, error, array):
    """Keep the original identity when a job finishes before cancellation."""
    if array:
        _, approval = _pilot(cluster, tmp_path)
        run = cluster.api("extend", **approval)["cases"][2]
    else:
        run = cluster.submit(recipe)
    job = run["scheduler_id"]
    cluster.execute(run)
    key = ids(run)
    cluster.rows(
        run, queue="" if history else "COMPLETED", history=history, job=job
    )
    cluster.api("cancel", **key, job_id=job, error=error)
    status = cluster.api("status", **key)
    assert status["error"] != "identity" and status["job_id"] == "410"
    assert not cluster.commands("scancel")
    cluster.rows(run, history="COMPLETED", job=job)
    assert cluster.api("reconcile", **key)["state"] == "succeeded"


def _submission(cluster, tmp_path, script, op):
    if op == "pilot":
        return _pilot_args(cluster, tmp_path)
    if op == "extend":
        return _pilot(cluster, tmp_path)[1]
    parent = {}
    if op == "analyze":
        _simulation(script)
        run = cluster.submit(script)
        cluster.execute(run)
        cluster.rows(run, history="COMPLETED")
        parent = ids(run)
        assert cluster.api("reconcile", **parent)["state"] == "succeeded"
        script = _analysis(script, 2)
    preview = cluster.api("plan", job=script, **parent)
    return dict(
        job=script,
        trust_script=True,
        plan_sha256=preview["plan_sha256"],
        **parent,
    )


_SUBMISSIONS = [
    "submit",
    pytest.param("analyze", marks=pytest.mark.remote_integration),
    "pilot",
    pytest.param("extend", marks=pytest.mark.remote_integration),
]


@pytest.mark.parametrize("op", _SUBMISSIONS)
@pytest.mark.parametrize("when", ["lock", "reserved"])
def test_approval_drift(cluster, tmp_path, script, monkeypatch, op, when):
    """Never stage after approval changes while waiting or reserving."""
    from particula.remote import _slurm_sweep

    args = _submission(cluster, tmp_path, script, op)
    calls = len(cluster.calls)
    before = cluster.api("runs")
    owner = _slurm_sweep if op in ("pilot", "extend") else _slurm
    lock, reserve = owner._exclusive, _slurm._reserve
    original = read(cluster.profile)

    def drift(*args):
        result = (lock if when == "lock" else reserve)(*args)
        write(cluster.profile, {**original, "partition": "changed"})
        return result

    with monkeypatch.context() as patch:
        if when == "lock":
            patch.setattr(owner, "_exclusive", drift)
        else:
            patch.setattr(_slurm, "_reserve", drift)
        result = cluster.api(op, **args, error="stale_plan")
    write(cluster.profile, original)
    assert len(cluster.calls) == calls
    if when == "lock":
        assert result is None
        assert cluster.api("runs") == before
        if op == "pilot":
            assert not (tmp_path / "store/slurm/sweeps/water").exists()
    else:
        row = (
            result["cases"][int(op == "extend")]
            if "cases" in result
            else result
        )
        assert ids(row) and row["job_id"] is None


@pytest.mark.parametrize("op", _SUBMISSIONS)
@pytest.mark.parametrize("persistent", [True, False])
def test_ack_write_failure(
    cluster, tmp_path, script, monkeypatch, op, persistent
):
    """Return the original acknowledgement even when its local write fails."""
    args = _submission(cluster, tmp_path, script, op)
    index = int(op == "extend")
    faults = []

    def interrupt(path, record):
        if (
            path.name == "status.json"
            and record.get("job_id") == "410"
            and record["index"] == index
            and (persistent or not faults)
        ):
            faults.append(path)
            raise OSError(errno.EIO, "write failed")
        write(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "write", interrupt)
        report = cluster.api(op, **args, error="local_io")
    if op == "extend":
        _, first, row, last = report["cases"]
        for other in (first, last):
            assert cluster.api("status", **ids(other))["state"] == "queued"
    elif op == "pilot":
        row = report["cases"][0]
    else:
        row = report
    assert faults and row["job_id"] == "410"
    assert row["scheduler_id"] == ("410_1" if op == "extend" else "410")
    assert row["state"] == "queued" and row["status_error"] == "local_io"
    saved = cluster.api("status", **ids(row))
    assert saved["state"] == ("unknown" if persistent else "queued")
    calls = len(cluster.commands("sbatch"))
    cluster.rows(row, queue="RUNNING", job=row["scheduler_id"])
    recovered = cluster.api("reconcile", **ids(row))
    assert recovered["state"] == "running"
    assert recovered["scheduler_id"] == row["scheduler_id"]
    cluster.api(op, **args)
    assert len(cluster.commands("sbatch")) == calls


@pytest.mark.parametrize(
    "op",
    ["pilot", pytest.param("extend", marks=pytest.mark.remote_integration)],
)
def test_presubmit_write_failure(cluster, tmp_path, script, monkeypatch, op):
    """An unsaved refusal must never advise replacing the sweep."""
    args = _submission(cluster, tmp_path, script, op)
    before = cluster.commands("sbatch")
    faults = []

    def interrupt(profile, action, **kwargs):
        assert action == "prepare"
        raise OSError(errno.EIO, "staging interrupted")

    def deny(path, record):
        if path.name == "status.json" and record.get("state") == "failed":
            faults.append(path)
            raise OSError(errno.EIO, "status unavailable")
        write(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "_send", interrupt)
        patch.setattr(_slurm, "write", deny)
        reply = ComputeClient(tmp_path / "store").request(
            op, target="slurm", profile=cluster.profile, **args
        )
    assert not reply["ok"] and reply["error"]["code"] == "local_io"
    cases = reply["result"]["cases"]
    affected = cases[:1] if op == "pilot" else cases[1:]
    assert len(faults) == 2 * len(affected)
    for row in affected:
        assert row["status_error"] == "local_io" and row["state"] == "failed"
        assert row["started"] is False and row["job_id"] is None
        assert cluster.api("status", **ids(row))["state"] == "unknown"
    calls = len(cluster.calls)
    replay = cluster.api(op, **args, error="unknown")
    assert replay == cluster.api("sweep", sweep_id="water")
    saved = replay["cases"][:1] if op == "pilot" else replay["cases"][1:]
    assert [ids(row) for row in affected] == [ids(row) for row in saved]
    assert cluster.commands("sbatch") == before and len(cluster.calls) == calls
    message = reply["error"]["message"]
    assert "new sweep ID" not in message and "cannot resume" not in message
    assert (
        "IDs" in message
        and "restore" in message.lower()
        and "reconcile" in message
    )
    for row in affected:
        assert not (cluster.site / row["name"] / "window.json").exists()
        assert cluster.api("reconcile", **ids(row))["state"] == "unknown"
    assert cluster.commands("sbatch") == before


@pytest.mark.remote_integration
def test_lost_write_failure(cluster, tmp_path, monkeypatch):
    """Continue recording siblings when even the unknown result cannot save."""
    _, approval = _pilot(cluster, tmp_path)
    (cluster.root / "lost").touch()

    def interrupt(path, record):
        if record.get("detail") == "unknown" and record.get("index") == 1:
            raise OSError
        write(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "write", interrupt)
        result = cluster.api("extend", **approval, error="local_io")
    _, first, middle, last = result["cases"]
    assert middle["status_error"] == "local_io"
    assert all(
        c["state"] == "unknown" and c["job_id"] is None
        for c in (first, middle, last)
    )
    assert cluster.api("status", **ids(last))["detail"] == "unknown"
    cluster.api("extend", **approval, error="unknown")
    assert len(cluster.commands("sbatch")) == 2


def _site_fault(cluster, run, patch, fault):
    """Change only the site side of an interrupted observation."""
    remote = Path(run["remote"])

    def site_denied(*args):
        raise PermissionError

    if fault == "purged":
        remote.rename(cluster.root / "purged")
    elif fault == "site_read":
        patch.setattr(_slurm_site, "_records", site_denied)
    elif fault == "missing_receipt":
        (remote / "receipt.json").unlink()
    elif fault == "ambiguous":
        rows = cluster.root / "sacct.txt"
        rows.write_text(
            rows.read_text() + "\n" + rows.read_text().replace("|410|", "|411|")
        )
    elif fault == "changed_job":
        cluster.rows(run, history="COMPLETED", job="411")
        return "identity"
    elif fault == "changed_proof":
        proof = remote / "receipt.json"
        write(proof, {**read(proof), "manifest_sha256": "0" * 64})
    else:
        cluster.rows(run, queue="RUNNING")
        (cluster.root / "tools/sacct").write_text("#!/bin/sh\nexit 1\n")
    return None


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "fault",
    [
        "purged",
        "site_read",
        "missing_receipt",
        "ambiguous",
        "changed_job",
        "changed_proof",
        "partial_query",
    ],
)
def test_pinned_evidence(cluster, recipe, monkeypatch, fault):
    """Only absence can be ignored when a fresh query cannot repair a pin."""
    run = cluster.submit(recipe)
    key = ids(run)
    api = cluster.api
    cluster.execute(run)
    cluster.rows(run, history="COMPLETED")
    complete = api("reconcile", **key)
    folder = _folder(cluster, run)
    status = folder / "status.json"
    write(status, {**complete, "state": "queued", "phase": "submitted"})
    local_read = _ssh._terminal

    def denied(run, status, path):
        if path == folder:
            raise OSError(errno.EIO, "unreadable")
        return local_read(run, status, path)

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", denied)
        assert api("status", **key)["detail"] == "local_io"
        error = _site_fault(cluster, run, patch, fault)
        reply = api("reconcile", **key, error=error)
        assert reply is None or reply["state"] == "unknown"
    cluster.rows(run)
    if fault in ("purged", "site_read", "missing_receipt"):
        assert reply["detail"] == "local_io"
        assert api("status", **key) == complete
    else:
        assert api("status", **key)["state"] == "unknown"
        api("outputs", **key, error="unavailable")


def test_source_change_after_staging(cluster, script, monkeypatch):
    """A same-size code edit must invalidate approval before sbatch."""
    stage = _slurm._stage
    source = cluster.root / "package/__init__.py"

    def drift(*args):
        stage(*args)
        source.write_bytes(b"build = 2\n")

    monkeypatch.setattr(_slurm, "_stage", drift)
    refused = cluster.submit(script, error="stale_plan")
    assert source.read_bytes() == b"build = 2\n"
    assert refused["started"] is False and refused["state"] == "failed"
    assert not cluster.commands("sbatch")


def test_final_approval(cluster, script, monkeypatch):
    """Check approval again after staging, before the scheduler can charge."""
    stage = _slurm._stage
    original = read(cluster.profile)

    def drift(*args):
        stage(*args)
        write(cluster.profile, {**original, "partition": "changed"})

    monkeypatch.setattr(_slurm, "_stage", drift)
    refused = cluster.submit(script, error="stale_plan")
    assert refused["started"] is False and refused["state"] == "failed"
    assert not (cluster.root / "calls").exists()
    write(cluster.profile, original)
    assert cluster.submit(script, error="stale_plan") == refused


@pytest.mark.parametrize("failed", [True, False])
def test_contradictory_completion(cluster, script, monkeypatch, failed):
    """Contradictions in fresh worker records must outlive a local read fault."""
    run = _interrupted_outcome(cluster, script, monkeypatch, failed)
    key = ids(run)
    api = cluster.api
    terminal = "failed" if failed else "succeeded"
    original = _slurm_site._records

    def conflict(*args):
        result = original(*args)
        if failed:
            result["records"] = {
                "rejected.json": {"schema_version": "1", "error": "capacity"}
            }
        else:
            result["records"]["completion.json"]["timeout"] = True
        return result

    def denied(*args):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", denied)
        patch.setattr(_slurm_site, "_records", conflict)
        assert api("reconcile", **key)["state"] == "unknown"
    assert api("status", **key)["state"] == "unknown"
    api("outputs", **key, error="unavailable")
    assert api("reconcile", **key)["state"] == terminal


@pytest.mark.parametrize("field", ["account", "cluster"])
def test_noncanonical_profile(cluster, script, field):
    """Reject noncanonical database names before any transfer."""
    cluster.configure(**{field: "Upper"})
    cluster.api("plan", job=script, error="invalid")
    assert not cluster.calls


def test_site_spelling(cluster, script):
    """User and partition keep the exact case supplied by the operator."""
    cluster.configure(user="UserName", partition="CPU")
    profile = cluster.api("plan", job=script)["profile"]
    assert profile["user"] == "UserName" and profile["partition"] == "CPU"
    assert not cluster.calls


@pytest.mark.remote_integration
def test_allocated_time(cluster, script, monkeypatch):
    """Allow the full child timeout and still publish the final evidence."""
    cluster.configure(walltime_s=119)
    cluster.api("plan", job=script, error="capacity")
    cluster.configure(walltime_s=120)
    job = read(script)
    job["resources"]["walltime_s"] = 61
    write(script, job)
    cluster.api("plan", job=script, error="capacity")
    job["resources"]["walltime_s"] = 60
    write(script, job)
    plan = cluster.api("plan", job=script)
    assert plan["allocation_minutes"] == 2
    assert plan["startup_finalization_s"] == 60
    run = cluster.submit(script)
    assert "--time=2" in cluster.commands("sbatch")[0]
    batch = read(cluster.site / run["name"] / "batch.json")
    batch["profile"]["walltime_s"] = 119
    with pytest.raises(ComputeError) as rejected:
        _slurm_site._prepare(cluster.site, batch, [])
    assert rejected.value.code == "capacity"
    clock = [1000]

    def now():
        clock[0] += 1
        return clock[0]

    def timeout(attempt, expected, limit):
        assert limit == 60
        clock[0] += limit + 10
        return 124, True, None

    with monkeypatch.context() as patch:
        worker = _slurm_site._colab_worker
        patch.setattr(_slurm_site, "time", SimpleNamespace(time=now))
        patch.setattr(worker, "time", SimpleNamespace(time=now))
        patch.setattr(worker, "_execute", timeout)
        cluster.execute(run, 124)
    cluster.rows(run, history="FAILED")
    result = cluster.api("reconcile", **ids(run))
    assert result["error"] == "timeout"
    assert 60 < result["finished_at"] - result["started_at"] < 120


def test_rounded_budget(cluster, tmp_path):
    """The approved CPU budget covers each full rounded allocation."""
    from particula.remote.tests.ensemble_test import _matrix

    job = _matrix(tmp_path)
    request = read(job)
    request["limits"].update(max_retries=0, max_cpu_seconds=239)
    write(job, request)
    cluster.api("plan-sweep", job=job, error="budget")
    request["limits"]["max_cpu_seconds"] = 240
    write(job, request)
    plan = cluster.api("plan-sweep", job=job)
    assert plan["totals"]["allocation_cpu_seconds"] == 240
    assert plan["totals"]["allocation_minutes_per_case"] == 2
    assert plan["totals"]["cpu_seconds"] == 60


def _read_fault(*args):
    raise OSError(errno.EIO, "unreadable")


@pytest.mark.parametrize(
    "fault",
    [
        "purged_failed",
        "timeout",
        "finished",
        "exit",
        "allocation",
        "start",
        "outputs",
        "receipt",
        "matching",
        "outage",
    ],
)
def test_partial_site(cluster, script, monkeypatch, fault):
    """Keep independent scheduler and worker conflicts despite missing files."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    cached = cluster.api("status", **ids(run))
    assert cached["state"] == "succeeded"
    api = cluster.api
    key = ids(run)
    remote = Path(run["remote"])
    original = {f: f.read_bytes() for f in remote.glob("*.json")}
    count = len(cluster.commands("sacct"))
    if fault == "purged_failed":
        remote.rename(cluster.root / "purged")
        cluster.rows(run, history="FAILED")
    else:
        missing = "receipt" if fault not in ("receipt", "exit") else "start"
        (remote / f"{missing}.json").unlink()
        changes = {
            "timeout": ("completion", "timeout", True),
            "finished": ("completion", "finished_at", 0),
            "exit": ("completion", "exit_status", 1),
            "allocation": ("allocation", "node", "other"),
            "start": ("start", "started_at", 0),
            "outputs": ("outputs", "files", []),
            "receipt": ("receipt", "exit_status", 1),
        }
        if fault in changes:
            filename, field, value = changes[fault]
            file = remote / f"{filename}.json"
            write(file, {**read(file), field: value})
        if fault == "outage":
            cluster.rows(run)

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", _read_fault)
        assert api("reconcile", **key)["state"] == "unknown"
    cluster.rows(run)
    if fault in ("matching", "outage"):
        assert api("status", **key) == cached
        return
    assert api("status", **key)["state"] == "unknown"
    assert len(cluster.commands("sacct")) == count + 1
    api("outputs", **key, error="unavailable")
    if fault == "purged_failed":
        (cluster.root / "purged").rename(remote)
    for path, data in original.items():
        path.write_bytes(data)
    cluster.rows(run, history="COMPLETED")
    receipt = remote / "receipt.json"
    receipt.unlink()
    assert api("reconcile", **key)["state"] == "unknown"
    assert api("status", **key)["state"] == "unknown"
    receipt.write_bytes(original[receipt])
    assert api("reconcile", **key)["state"] == "succeeded"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("mapping", marks=pytest.mark.remote_integration),
        "pilot",
        pytest.param("receipt", marks=pytest.mark.remote_integration),
    ],
)
@pytest.mark.parametrize("when", ["lock", "reserved", "staged"])
def test_sweep_drift(cluster, tmp_path, script, monkeypatch, fault, when):
    """Recheck the saved matrix and verified pilot at each launch boundary."""
    from particula.remote import _slurm_sweep

    op = "pilot" if fault == "pilot" else "extend"
    args = _submission(cluster, tmp_path, script, op)
    path = tmp_path / "store/slurm/sweeps/water/cases.json"
    api = cluster.api
    if fault == "receipt":
        pilot = api("sweep", sweep_id="water")["cases"][0]
        path = _folder(cluster, pilot) / "receipt.json"
    owner, attr = {
        "lock": (_slurm_sweep, "_save" if op == "pilot" else "_exclusive"),
        "reserved": (_slurm, "_reserve"),
        "staged": (_slurm, "_stage"),
    }[when]
    original = getattr(owner, attr)
    saved = []

    def drift(*values):
        result = original(*values)
        if not saved:
            saved.append(path.read_bytes())
            if fault == "receipt":
                path.unlink()
            else:
                mapping = read(path)
                mapping["cases"][0]["seed"] += 1
                write(path, mapping)
        return result

    calls = len(cluster.calls)
    before = cluster.commands("sbatch")
    with monkeypatch.context() as patch:
        patch.setattr(owner, attr, drift)
        report = api(
            op, **args, error="integrity" if fault == "receipt" else "identity"
        )
    path.write_bytes(saved[0])
    assert cluster.commands("sbatch") == before
    if when != "staged":
        assert len(cluster.calls) == calls
    start = int(op == "extend")
    if when == "lock":
        assert report is None
        assert all(
            c["state"] == "outstanding"
            for c in api("sweep", sweep_id="water")["cases"][start:]
        )
        return
    rows = report["cases"]
    if fault == "receipt":
        assert rows[0]["state"] == "unknown"
        assert ids(rows[0]) == ids(pilot)
    affected = rows[start:] if start else rows[:1]
    assert all(ids(c) and c["job_id"] is None for c in affected)
    if when == "reserved" and op == "extend":
        resumed = api(op, **args)
        assert [ids(c) for c in resumed["cases"]] == [ids(c) for c in rows]
        assert len(cluster.commands("sbatch")) == 2
    else:
        api(op, **args, error="integrity" if fault == "receipt" else "identity")
        assert cluster.commands("sbatch") == before


@pytest.mark.remote_integration
def test_unreadable_ack(cluster, tmp_path, monkeypatch):
    """Keep each acknowledgement when its status cannot be read or written."""
    _, approval = _pilot(cluster, tmp_path)
    broken = []

    def interrupt(path, record):
        if path.name == "status.json" and record.get("scheduler_id") == "410_1":
            broken.append(path)
            raise OSError(errno.EIO, "write")
        write(path, record)

    def unreadable(path):
        if path in broken:
            raise OSError(errno.EIO, "read")
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "write", interrupt)
        patch.setattr(_ssh, "read", unreadable)
        report = cluster.api("extend", **approval, error="local_io")
    assert len(broken) == 2
    _, first, middle, last = report["cases"]
    assert middle["status_error"] == "local_io"
    assert [c["scheduler_id"] for c in (first, middle, last)] == [
        "410_0",
        "410_1",
        "410_2",
    ]
    disk = cluster.api("sweep", sweep_id="water")["cases"]
    assert [c["state"] for c in disk[1:]] == ["queued", "unknown", "queued"]
    assert [ids(c) for c in report["cases"]] == [ids(c) for c in disk]
    cluster.rows(middle, "RUNNING", job="410_1")
    assert cluster.api("reconcile", **ids(middle))["scheduler_id"] == "410_1"
    cluster.api("extend", **approval)
    assert len(cluster.commands("sbatch")) == 2


@pytest.mark.parametrize("conflict", ["identity", "ambiguous", "invalid"])
def test_unreadable_task_conflict(cluster, script, monkeypatch, conflict):
    """Keep decisive scheduler results when the task directory is inaccessible."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    cluster.rows(run, history="COMPLETED", job="411")
    rows = cluster.root / "sacct.txt"
    if conflict == "invalid":
        rows.write_text("invalid")
    elif conflict == "ambiguous":
        rows.write_text(
            rows.read_text() + "\n" + rows.read_text().replace("|411|", "|410|")
        )
    present = _slurm_site.present

    def inaccessible(path):
        if path == Path(run["remote"]).parents[1]:
            raise PermissionError
        return present(path)

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", _read_fault)
        patch.setattr(_slurm_site, "present", inaccessible)
        error = "identity" if conflict == "identity" else None
        cluster.api("reconcile", **ids(run), error=error)
    cluster.rows(run)
    assert cluster.api("status", **ids(run))["state"] == "unknown"
    cluster.api("outputs", **ids(run), error="unavailable")


@pytest.mark.parametrize("outage", [False, True])
def test_changed_request(cluster, script, monkeypatch, outage):
    """A changed task request invalidates cached proof without scheduler rows."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    cluster.rows(run)
    if outage:
        (cluster.root / "tools/sacct").write_text("#!/bin/sh\nexit 1\n")
    request = Path(run["remote"]) / "request.json"
    write(request, {**read(request), "attempt": "changed"})
    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", _read_fault)
        reply = ComputeClient(cluster.root / "store").request(
            "reconcile", target="slurm", profile=cluster.profile, **ids(run)
        )
        assert reply["error"]["code"] == "identity"
        assert "scheduler IDs" not in reply["error"]["message"]
    assert cluster.api("status", **ids(run))["state"] == "unknown"
    cluster.api("outputs", **ids(run), error="unavailable")


def test_cancel_purged(cluster, script):
    """No cancellation without the verified task request and directory."""
    run = cluster.submit(script)
    cluster.rows(run, queue="RUNNING")
    Path(run["remote"]).rename(cluster.root / "purged")
    cluster.api("cancel", **ids(run), job_id="410", error="invalid")
    assert not cluster.commands("scancel")


@pytest.mark.parametrize("mask", [None, "2,4"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_cpu_mask(cluster, script, monkeypatch, mask, interrupted):
    """The in-process CPU launcher must not change the caller's device mask."""
    run = cluster.submit(script)
    key = "CUDA_VISIBLE_DEVICES"
    if mask is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, mask)

    device = _slurm_site._device

    def select(profile):
        assert os.environ.get(key) == mask
        return device(profile)

    monkeypatch.setattr(_slurm_site, "_device", select)

    def launch(*args):
        assert os.environ[key] == ""
        if interrupted:
            raise RuntimeError("interrupted launch")
        return 0

    monkeypatch.setattr(_slurm_site._colab_worker, "_run_resolved", launch)
    if interrupted:
        with pytest.raises(RuntimeError, match="interrupted launch"):
            cluster.execute(run)
    else:
        cluster.execute(run)
    assert os.environ.get(key) == mask


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "exit_code,missing",
    [
        (0, "receipt"),
        (0, "outputs"),
        (2, "start"),
        (2, "allocation"),
        (1, "allocation"),
    ],
)
def test_partial_failure(cluster, script, exit_code, missing):
    """A scheduler failure cannot settle incomplete worker evidence."""
    if exit_code == 2:
        run = _run_script(cluster, script, failed=True)
    else:
        run = cluster.submit(script)
        if exit_code:
            cluster.execute(run, 1, CPUS_ON_NODE="0")
        else:
            cluster.execute(run)
        cluster.rows(run, history="FAILED")
    path = Path(run["remote"]) / f"{missing}.json"
    original = path.read_bytes()
    path.unlink()
    key = ids(run)
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    path.write_bytes(original)
    if not exit_code:
        assert cluster.api("reconcile", **key)["state"] == "unknown"
        cluster.rows(run, history="COMPLETED")
    repaired = cluster.api("reconcile", **key)
    assert repaired["state"] == ("failed" if exit_code else "succeeded")
    assert repaired["error"] != "scheduler"


@pytest.mark.parametrize("history", ["TIMEOUT", "FAILED", "COMPLETED"])
def test_final_accounting(cluster, script, history):
    """Missing worker evidence after final accounting is not scheduler lag."""
    run = _run_script(cluster, script, failed=False)
    key = ids(run)
    (Path(run["remote"]) / "completion.json").unlink()
    cluster.rows(run, queue="COMPLETED")
    assert cluster.api("reconcile", **key)["phase"] == "accounting_pending"
    cluster.rows(run, history=history)
    for _ in range(2):
        result = cluster.api("reconcile", **key)
        assert result["state"] == result["phase"] == "unknown"
        assert result["detail"] == "evidence_unavailable"
        assert result["accounting_state"] == history
        assert ids(result) == key and result["job_id"] == run["job_id"]
        assert cluster.api("status", **key) == result
        cluster.api("outputs", **key, error="unavailable")
        cluster.api("fetch", **key, error="unavailable")
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize("queue", ["COMPLETING", "RUNNING", None])
def test_queue_grace(cluster, script, queue):
    """Final accounting can precede a consistent, available queue reply."""
    run = _run_script(cluster, script, failed=False)
    key = ids(run)
    cluster.rows(run, queue=queue, history="COMPLETED")
    tool = cluster.root / "tools/squeue"
    original = tool.read_bytes()
    if queue is None:
        tool.write_text("#!/bin/sh\nexit 1\n")
    pending = cluster.api("reconcile", **key)
    assert pending["state"] == "unknown"
    assert pending["accounting_state"] == "COMPLETED"
    assert pending["phase"] == "accounting_pending"
    cluster.api("outputs", **key, error="unavailable")
    tool.write_bytes(original)
    cluster.rows(run, history="COMPLETED")
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert len(cluster.commands("sbatch")) == 1


def test_scheduler_only_failure(cluster, script):
    """The scheduler can fail a job before the worker ever starts."""
    run = cluster.submit(script)
    cluster.rows(run, history="FAILED")
    failed = cluster.api("reconcile", **ids(run))
    assert failed["state"] == "failed" and failed["error"] == "scheduler"


@pytest.mark.parametrize("changed", [True, False])
def test_pinned_failure_partial(cluster, script, monkeypatch, changed):
    """An altered exit contradicts a pinned failure even without a start file."""
    run = _interrupted_outcome(cluster, script, monkeypatch, failed=True)
    key = ids(run)
    assert cluster.api("status", **key)["exit_status"] == 2
    remote = Path(run["remote"])
    (remote / "start.json").unlink()
    if changed:
        completion = remote / "completion.json"
        write(completion, {**read(completion), "exit_status": 3})
    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "_terminal", _read_fault)
        assert cluster.api("reconcile", **key)["state"] == "unknown"
    cluster.rows(run)
    assert cluster.api("status", **key)["state"] == (
        "unknown" if changed else "failed"
    )


def test_integer_allocation(cluster, script):
    """A numerically equal float is not an approved integer duration."""
    from particula.remote import _slurm_scheduler

    run = cluster.submit(script)
    batch = read(cluster.site / run["name"] / "batch.json")
    assert batch["allocation_minutes"] == 2
    with pytest.raises(ComputeError, match="Changed allocation time"):
        _slurm_scheduler.batch_minutes({**batch, "allocation_minutes": 2.0})


def test_terminal_pilot(cluster, tmp_path, monkeypatch):
    """A pre-submission pilot failure remains terminal after approval repair."""
    args = _pilot_args(cluster, tmp_path)
    reserve = _slurm._reserve
    original = read(cluster.profile)

    def drift(*values):
        result = reserve(*values)
        write(cluster.profile, {**original, "partition": "changed"})
        return result

    def submit():
        return ComputeClient(tmp_path / "store").request(
            "pilot", target="slurm", profile=cluster.profile, **args
        )

    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "_reserve", drift)
        reply = submit()
    write(cluster.profile, original)
    assert reply == submit()
    assert not cluster.calls
    assert not reply["ok"] and reply["error"]["code"] == "stale_plan"
    pilot = reply["result"]["cases"][0]
    assert pilot["state"] == "failed" and pilot["started"] is False
    assert pilot["job_id"] is None and ids(pilot)
    for phrase in ("cannot resume", "new sweep ID", "fresh approval"):
        assert phrase in reply["error"]["message"]


@pytest.mark.remote_integration
@pytest.mark.parametrize("missing", [None, "outputs.json", "receipt.json"])
def test_orphan_products(cluster, recipe, missing):
    """A surviving product record precludes a scheduler-only failure."""
    run = cluster.submit(recipe)
    cluster.execute(run)
    remote = Path(run["remote"])
    removed = [remote / "completion.json"]
    if missing:
        removed.append(remote / missing)
    saved = {path: path.read_bytes() for path in removed}
    for path in removed:
        path.unlink()
    key = ids(run)
    cluster.rows(run, history="FAILED")
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    cluster.api("fetch", **key, error="unavailable")
    for path, data in saved.items():
        path.write_bytes(data)
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    cluster.rows(run, history="COMPLETED")
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert cluster.api("outputs", **key)["locations"]
    assert len(cluster.commands("sbatch")) == 1


def _deny_cached_terminal(patch, folder):
    """Fail the local read while allowing validation in the staging folder."""
    terminal = _ssh._terminal

    def denied(run, status, path):
        if path == folder:
            raise OSError(errno.EIO, "unreadable")
        return terminal(run, status, path)

    patch.setattr(_ssh, "_terminal", denied)


@pytest.mark.remote_integration
@pytest.mark.parametrize(
    "conflict",
    [
        None,
        "malformed",
        "completion",
        "start",
        "allocation",
        "rejected",
        "accounting",
    ],
)
def test_preliminary_products(cluster, recipe, monkeypatch, conflict):
    """Final verification failure takes precedence over a child receipt."""
    run = cluster.submit(recipe)
    key = ids(run)
    folder = _folder(cluster, run)
    remote = Path(run["remote"])

    def fail_verify(_, path):
        assert read(path / "receipt.json")["exit_status"] == 0
        assert read(path / "outputs.json")["files"]
        if conflict == "malformed":
            (path / "receipt.json").write_bytes(b"{")
        raise OSError(errno.EIO, "postcheck")

    with monkeypatch.context() as patch:
        patch.setattr(_slurm_site._colab_worker, "verify", fail_verify)
        cluster.execute(run, 74)
    cluster.rows(run, history="FAILED")
    _interrupt_publication(cluster, run, monkeypatch, failed=True)
    cached = cluster.api("status", **key)
    assert cached["state"] == "failed" and cached["exit_status"] == 74
    assert "manifest_sha256" not in cached
    assert not (folder / "receipt.json").exists()
    cluster.api("outputs", **key, error="unavailable")

    contradictory = conflict not in (None, "malformed")
    if conflict == "accounting":
        cluster.rows(run, history="COMPLETED")
    elif contradictory:
        path = remote / f"{conflict}.json"
        if conflict == "rejected":
            write(path, {"error": "capacity"})
        else:
            original = read(path)
            write(path, {**original, "changed": True})

    with monkeypatch.context() as patch:
        _deny_cached_terminal(patch, folder)
        result = cluster.api("reconcile", **key)
    if contradictory:
        assert result["state"] == "unknown"
        assert cluster.api("status", **key)["state"] == "unknown"
        if conflict == "rejected":
            path.unlink()
        elif conflict != "accounting":
            write(path, original)
        cluster.rows(run, history="FAILED")
    else:
        assert result == cached == cluster.api("status", **key)
    assert cluster.api("reconcile", **key) == cached
    cluster.api("outputs", **key, error="unavailable")
    cluster.api("fetch", **key, error="unavailable")
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize("fault", [None, "changed", "partial"])
def test_legacy_start(cluster, script, monkeypatch, fault):
    """Backfill an earlier v1 start pin only after full worker verification."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    key = ids(run)
    folder = _folder(cluster, run)
    path = folder / "status.json"
    legacy = read(path)
    start_hash = legacy.pop("start_sha256")
    write(path, legacy)
    assert cluster.api("status", **key)["state"] == "succeeded"
    remote = Path(run["remote"])
    start = remote / "start.json"
    original = read(start)
    if fault == "changed":
        write(start, {**original, "started_at": 0})
    if fault == "partial":
        receipt = remote / "receipt.json"
        saved = receipt.read_bytes()
        receipt.unlink()
    with monkeypatch.context() as patch:
        _deny_cached_terminal(patch, folder)
        result = cluster.api("reconcile", **key)
    if fault:
        assert result["state"] == "unknown"
        assert "start_sha256" not in read(path)
        if fault == "changed":
            assert cluster.api("status", **key)["state"] == "unknown"
            write(start, original)
        else:
            assert cluster.api("status", **key)["state"] == "succeeded"
            receipt.write_bytes(saved)
            (folder / "receipt.json").unlink()
        result = cluster.api("reconcile", **key)
    assert result["state"] == "succeeded"
    assert read(path)["start_sha256"] == start_hash
    assert cluster.api("outputs", **key)["locations"]


def test_unversioned_start(cluster, script, monkeypatch):
    """Never backfill a legacy failure with a start altered by publication."""
    run = _interrupted_outcome(cluster, script, monkeypatch, failed=True)
    key = ids(run)
    folder = _folder(cluster, run)
    path = folder / "status.json"
    legacy = read(path)
    start_hash = legacy.pop("start_sha256")
    write(path, legacy)
    contact = _slurm._contact

    def unversioned(*args):
        reply = contact(*args)
        del reply["records"]["start.json"]["schema_version"]
        return reply

    with monkeypatch.context() as patch:
        _deny_cached_terminal(patch, folder)
        patch.setattr(_slurm, "_contact", unversioned)
        result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    assert "start_sha256" not in read(path)
    assert cluster.api("status", **key)["state"] == "unknown"
    repaired = cluster.api("reconcile", **key)
    assert repaired["state"] == "failed" and repaired["exit_status"] == 2
    assert read(path)["start_sha256"] == start_hash
    assert cluster.api("status", **key) == repaired


@pytest.mark.parametrize("changed", [False, True])
def test_missing_manifest_pin(cluster, script, monkeypatch, changed):
    """A pinned zero exit cannot adopt a fresh inventory after losing its hash."""
    run = _run_script(cluster, script, failed=False)
    key = ids(run)
    folder = _folder(cluster, run)
    path = folder / "status.json"

    def stop_after_pins(dest, record):
        write(dest, record)
        if dest == path and "completion_sha256" in record:
            raise OSError

    with monkeypatch.context() as patch:
        patch.setattr(_ssh, "write", stop_after_pins)
        cluster.api("reconcile", **key, error="local_io")
    assert not (folder / "outputs.json").exists()
    pinned = read(path)
    damaged = pinned.copy()
    del damaged["manifest_sha256"]
    write(path, damaged)
    remote = Path(run["remote"])
    output = remote / "work/result.txt"
    manifest = remote / "outputs.json"
    receipt = remote / "receipt.json"
    saved = {f: f.read_bytes() for f in (output, manifest, receipt)}
    if changed:
        output.write_bytes(b"99.0")
        inventory = read(manifest)
        inventory["files"][0].update(fingerprint(output))
        write(manifest, inventory)
        write(receipt, {**read(receipt), "manifest_sha256": digest(inventory)})
        assert digest(inventory) != pinned["manifest_sha256"]
    result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    assert "manifest_sha256" not in read(path)
    assert not (folder / "outputs.json").exists()
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    cluster.api("fetch", **key, error="unavailable")
    write(path, pinned)
    if changed:
        assert cluster.api("reconcile", **key)["state"] == "unknown"
        for f, data in saved.items():
            f.write_bytes(data)
    repaired = cluster.api("reconcile", **key)
    assert repaired["state"] == "succeeded"
    assert repaired["manifest_sha256"] == pinned["manifest_sha256"]
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "null",
        "schema_version",
        "failed_schema_version",
        "exit_status",
        "timeout",
        "bool_exit",
        "int_timeout",
    ],
)
def test_malformed_first_completion(cluster, script, monkeypatch, fault):
    """An incomplete first worker reply cannot leave stale active state."""
    failed = fault == "failed_schema_version"
    run = _run_script(cluster, script, failed=failed)
    key = ids(run)
    contact = _slurm._contact

    def malformed(*args):
        reply = contact(*args)
        records = reply["records"]
        completion = records["completion.json"]
        if fault == "missing":
            del records["completion.json"]
        elif fault == "null":
            records["completion.json"] = None
        elif fault == "bool_exit":
            completion["exit_status"] = False
        elif fault == "int_timeout":
            completion["timeout"] = 0
        else:
            del completion["schema_version" if failed else fault]
        return reply

    with monkeypatch.context() as patch:
        patch.setattr(_slurm, "_contact", malformed)
        result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    assert result["phase"] == "unknown"
    assert result["accounting_state"] == ("FAILED" if failed else "COMPLETED")
    assert "completion_sha256" not in result and "execution" not in result
    assert cluster.api("status", **key) == result
    cluster.api("outputs", **key, error="unavailable")
    repaired = cluster.api("reconcile", **key)
    assert repaired["state"] == ("failed" if failed else "succeeded")
    if failed:
        assert repaired["exit_status"] == 2
        cluster.api("outputs", **key, error="unavailable")
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize(
    "pinned,product,fault",
    [
        (False, "receipt.json", "null"),
        (True, "receipt.json", "null"),
        (False, "outputs.json", "list"),
        (False, "outputs.json", "missing"),
        (True, "receipt.json", "missing"),
        (False, "outputs.json", "unversioned"),
        (True, "receipt.json", "unversioned"),
        (False, "outputs.json", "failed"),
        (True, "receipt.json", "failed"),
    ],
)
def test_wire_products(cluster, script, monkeypatch, pinned, product, fault):
    """Only successful worker replies may carry a complete pair of products."""
    failed = fault == "failed"
    run = _run_script(cluster, script, failed)
    key = ids(run)
    if pinned:
        _interrupt_publication(cluster, run, monkeypatch, failed)
    contact = _slurm._contact

    def malformed(*args):
        reply = contact(*args)
        records = reply["records"]
        if fault == "missing":
            del records[product]
        elif fault == "unversioned":
            del records[product]["schema_version"]
        else:
            records[product] = {
                "null": None,
                "list": [],
                "failed": {"schema_version": "1"},
            }[fault]
        return reply

    with monkeypatch.context() as patch:
        if pinned:
            _deny_cached_terminal(patch, _folder(cluster, run))
        patch.setattr(_slurm, "_contact", malformed)
        result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    cluster.api("fetch", **key, error="unavailable")
    repaired = cluster.api("reconcile", **key)
    assert repaired["state"] == ("failed" if failed else "succeeded")
    if failed:
        cluster.api("outputs", **key, error="unavailable")
    else:
        assert cluster.api("outputs", **key)["locations"]
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize("refusal", [False, True])
def test_unverified_start(cluster, script, monkeypatch, refusal):
    """An invalid first outcome cannot pin an allocation or reset grace."""
    run = _run_script(cluster, script, failed=False)
    key = ids(run)
    cluster.rows(run)
    since = cluster.api("reconcile", **key)["missing_since"]
    remote = Path(run["remote"])
    start = remote / "start.json"
    allocation = remote / "allocation.json"
    original = {f: f.read_bytes() for f in (start, allocation)}
    execution = read(allocation)

    def invalid_refusal(*args, **kwargs):
        return {"rejected.json": {"schema_version": "1", "error": "capacity"}}

    with monkeypatch.context() as patch:
        if refusal:
            cluster.rows(run, history="FAILED")
            write(allocation, {"allocation": execution["allocation"]})
            patch.setattr(_slurm_site._ssh_worker, "_evidence", invalid_refusal)
        else:
            cluster.rows(run, history="COMPLETED")
            write(allocation, {**execution, "node": "other-node"})
            write(start, {**read(start), "started_at": 0})
        pending = cluster.api("reconcile", **key)
    assert pending["state"] == "unknown"
    assert (
        not {"execution", "execution_sha256", "start_sha256"} & pending.keys()
    )
    assert pending["missing_since"] == since
    assert cluster.api("status", **key) == pending
    for f, data in original.items():
        f.write_bytes(data)
    cluster.rows(run, history="COMPLETED")
    repaired = cluster.api("reconcile", **key)
    assert repaired["state"] == "succeeded" and "missing_since" not in repaired
    assert repaired["execution_sha256"] == digest(execution)


def test_publication_conflict(cluster, script):
    """A local copy conflict after verification must retain the verified hashes."""
    run = _run_script(cluster, script, failed=False)
    key = ids(run)
    folder = _folder(cluster, run)
    receipt = folder / "receipt.json"
    write(receipt, {"damaged": True})
    result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    saved = read(folder / "status.json")
    for field in ("execution", "completion", "start", "manifest"):
        assert saved[field + "_sha256"] == result[field + "_sha256"]
    receipt.unlink()
    repaired = cluster.api("reconcile", **key)
    assert repaired["state"] == "succeeded"
    assert repaired["manifest_sha256"] == saved["manifest_sha256"]


@pytest.mark.parametrize(
    "fault",
    [
        "malformed",
        "empty",
        "extra",
        "run_id",
        "attempt",
        "request_sha256",
        "plan_sha256",
        "timestamp_type",
        "timestamp",
        "absent",
        "inaccessible",
        "missing_completion",
        "unreadable_completion",
    ],
)
def test_legacy_partial_start(cluster, script, monkeypatch, fault):
    """An explicitly invalid start contradicts even a legacy partial record."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    key = ids(run)
    folder = _folder(cluster, run)
    path = folder / "status.json"
    legacy = read(path)
    start_hash = legacy.pop("start_sha256")
    write(path, legacy)
    remote = Path(run["remote"])
    start = remote / "start.json"
    completion = remote / "completion.json"
    receipt = remote / "receipt.json"
    original = {f: f.read_bytes() for f in (start, completion, receipt)}
    receipt.unlink()

    def inaccessible(f):
        if f == (start if fault == "inaccessible" else completion):
            raise PermissionError
        return read(f)

    with monkeypatch.context() as patch:
        _deny_cached_terminal(patch, folder)
        if fault == "malformed":
            start.write_bytes(b"{")
        elif fault == "empty":
            write(start, {})
        elif fault in ("absent", "missing_completion"):
            unavailable = start if fault == "absent" else completion
            unavailable.unlink()
        elif fault in ("inaccessible", "unreadable_completion"):
            patch.setattr(_slurm_site, "read", inaccessible)
        elif fault == "timestamp":
            record = read(start)
            write(start, {**record, "started_at": record["started_at"] + 1})
        else:
            # Require independent validation even without a completion.
            if fault != "attempt":
                completion.unlink()
            change = (
                {"started_at": True}
                if fault == "timestamp_type"
                else {fault: "a" * (32 if fault == "attempt" else 64)}
            )
            write(start, {**read(start), **change})
        result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown"
    if fault in (
        "absent",
        "inaccessible",
        "missing_completion",
        "unreadable_completion",
    ):
        assert result["detail"] == "local_io"
        assert cluster.api("status", **key)["state"] == "succeeded"
        return
    assert result["detail"] == "integrity"
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    cluster.api("fetch", **key, error="unavailable")
    start.write_bytes(original[start])
    completion.write_bytes(original[completion])
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    assert cluster.api("status", **key)["state"] == "unknown"
    receipt.write_bytes(original[receipt])
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert read(path)["start_sha256"] == start_hash
    assert cluster.api("outputs", **key)["locations"]
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize("source", ["first", "pinned", "legacy"])
def test_inconsistent_start(cluster, script, monkeypatch, source):
    """A matching numeric value cannot change the completion's time type."""
    monkeypatch.setattr(
        _slurm_site._colab_worker,
        "time",
        SimpleNamespace(time=lambda: 1700000000.0),
    )
    run = _run_script(cluster, script, failed=False)
    key = ids(run)
    folder = _folder(cluster, run)
    status = folder / "status.json"
    first = source == "first"
    if not first:
        _interrupt_publication(cluster, run, monkeypatch, failed=False)
    directory = Path(run["remote"]) if first else folder
    start = directory / "start.json"
    original = read(start)
    saved = read(status)
    assert type(read(directory / "completion.json")["started_at"]) is float
    changed = {**original, "started_at": 1700000000}
    write(start, changed)
    if first:
        result = cluster.api("reconcile", **key)
        assert (
            not {
                "execution",
                "execution_sha256",
                "start_sha256",
                "completion_sha256",
                "manifest_sha256",
            }
            & read(status).keys()
        )
    else:
        # Simulate an interrupted publication by an earlier workstation.
        prior = saved.copy()
        if source == "legacy":
            del prior["start_sha256"]
        else:
            prior["start_sha256"] = digest(changed)
        write(status, prior)
        result = cluster.api("status", **key)
        assert read(status) == prior
        assert result["state"] == "unknown" and result["detail"] == "integrity"
        # A full reply must reject the same pair independently of partial
        # evidence, even when the saved start hash matches the bad start.
        remote = Path(run["remote"]) / "start.json"
        write(remote, changed)
        with monkeypatch.context() as patch:
            patch.setattr(_slurm_site, "_available", lambda *_: {})
            result = cluster.api("reconcile", **key)
        write(remote, original)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    cluster.api("outputs", **key, error="unavailable")
    cluster.api("fetch", **key, error="unavailable")
    write(start, original)
    if not first:
        write(status, saved)
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert cluster.api("outputs", **key)["locations"]
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize(
    "recorded,changed",
    [(1700000000.0, 1700000000), (0.0, -0.0)],
    ids=["integer", "signed_zero"],
)
def test_legacy_integral_timestamp(
    cluster, script, monkeypatch, recorded, changed
):
    """The site checks exact encoding without a readable local completion."""
    monkeypatch.setattr(
        _slurm_site._colab_worker,
        "time",
        SimpleNamespace(time=lambda: recorded),
    )
    run = _interrupted_outcome(cluster, script, monkeypatch)
    key = ids(run)
    folder = _folder(cluster, run)
    path = folder / "status.json"
    legacy = read(path)
    start_hash = legacy.pop("start_sha256")
    write(path, legacy)
    remote = Path(run["remote"])
    start = remote / "start.json"
    receipt = remote / "receipt.json"
    cached = folder / "completion.json"
    original = {p: p.read_bytes() for p in (start, receipt, cached)}
    receipt.unlink()
    cached.unlink()
    assert type(read(remote / "completion.json")["started_at"]) is float
    write(start, {**read(start), "started_at": changed})
    with monkeypatch.context() as patch:
        _deny_cached_terminal(patch, folder)
        result = cluster.api("reconcile", **key)
    cached.write_bytes(original[cached])
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    start.write_bytes(original[start])
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    assert "start_sha256" not in read(path)
    receipt.write_bytes(original[receipt])
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert read(path)["start_sha256"] == start_hash
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize(
    "field,local",
    [
        ("request_sha256", "present"),
        ("plan_sha256", "present"),
        ("started_at", "present"),
        ("started_at", "changed"),
        (None, "present"),
        ("request_sha256", "missing"),
        ("plan_sha256", "denied"),
        (None, "missing"),
        (None, "denied"),
    ],
)
def test_legacy_isolated_start(cluster, script, monkeypatch, field, local):
    """Check a lone start against the workstation without creating a pin."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    key = ids(run)
    folder = _folder(cluster, run)
    path = folder / "status.json"
    legacy = read(path)
    start_hash = legacy.pop("start_sha256")
    write(path, legacy)
    remote = Path(run["remote"])
    start = remote / "start.json"
    request = remote / "request.json"
    completion = remote / "completion.json"
    cached = folder / "completion.json"
    original = {p: p.read_bytes() for p in (request, completion, start, cached)}
    request.unlink()
    completion.unlink()
    if field:
        record = read(start)
        record[field] = record[field] + 1 if field == "started_at" else "a" * 64
        write(start, record)

    def denied(p):
        if p == cached:
            raise PermissionError
        return read(p)

    with monkeypatch.context() as patch:
        _deny_cached_terminal(patch, folder)
        if local == "missing":
            cached.unlink()
        elif local == "changed":
            # A local timestamp agreeing with the altered remote start
            # cannot override the original completion digest.
            write(
                cached,
                {**read(cached), "started_at": read(start)["started_at"]},
            )
        elif local == "denied":
            patch.setattr(_slurm, "read", denied)
        result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown"
    assert "start_sha256" not in read(path)
    if local in ("missing", "changed"):
        cached.write_bytes(original[cached])
    if not field:
        assert result["detail"] == "local_io"
        assert cluster.api("status", **key)["state"] == "succeeded"
        return
    assert result["detail"] == "integrity"
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
    cluster.api("fetch", **key, error="unavailable")
    start.write_bytes(original[start])
    assert cluster.api("reconcile", **key)["state"] == "unknown"
    assert "start_sha256" not in read(path)
    request.write_bytes(original[request])
    completion.write_bytes(original[completion])
    assert cluster.api("reconcile", **key)["state"] == "succeeded"
    assert read(path)["start_sha256"] == start_hash
    assert cluster.api("outputs", **key)["locations"]
    assert len(cluster.commands("sbatch")) == 1


@pytest.mark.parametrize("field", ["start", "completion", "manifest"])
@pytest.mark.parametrize("value", [None, "bad"])
def test_invalid_pins(cluster, script, monkeypatch, field, value):
    """Malformed local hashes never match even identical malformed evidence."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    key = ids(run)
    path = _folder(cluster, run) / "status.json"
    pinned = read(path)
    write(path, {**pinned, field + "_sha256": value})
    file = "outputs" if field == "manifest" else field
    cluster.rows(run)
    with monkeypatch.context() as patch:
        patch.setattr(
            _slurm_site, "_available", lambda *_: {file + ".json": value}
        )
        result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    assert read(path)["scheduler_state"] is None
    cluster.api("outputs", **key, error="unavailable")


@pytest.mark.parametrize(
    "fault",
    [
        "null_hashes",
        "list_hashes",
        "missing_pin",
        "invalid_pin",
        "missing_start",
        "invalid_start",
        "changed_start",
    ],
)
def test_malformed_proof(cluster, script, monkeypatch, fault):
    """Fail closed on malformed pins or a conflicting full worker reply."""
    run = _interrupted_outcome(cluster, script, monkeypatch)
    key = ids(run)
    folder = _folder(cluster, run)
    path = folder / "status.json"
    pinned = read(path)
    if fault == "missing_pin":
        del pinned["execution_sha256"]
    if fault == "invalid_pin":
        pinned["execution_sha256"] = "invalid"
    if fault == "invalid_start":
        del pinned["start_sha256"]
    write(path, pinned)
    contact = _slurm._contact

    def malformed(*args):
        reply = contact(*args)
        hashes = {"null_hashes": None, "list_hashes": []}
        reply["available"] = hashes.get(fault, {})
        if fault in ("missing_pin", "invalid_pin"):
            del reply["records"]
            reply.update(state="unknown", detail="evidence_unavailable")
        elif fault == "missing_start":
            del reply["records"]["start.json"]
        elif fault == "invalid_start":
            reply["records"]["start.json"] = None
        elif fault == "changed_start":
            reply["records"]["start.json"]["changed"] = True
        return reply

    with monkeypatch.context() as patch:
        _deny_cached_terminal(patch, folder)
        patch.setattr(_slurm, "_contact", malformed)
        result = cluster.api("reconcile", **key)
    assert result["state"] == "unknown" and result["detail"] == "integrity"
    assert read(path)["scheduler_state"] is None
    assert cluster.api("status", **key)["state"] == "unknown"
    cluster.api("outputs", **key, error="unavailable")
