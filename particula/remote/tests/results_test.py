"""Private foreground analysis, portable receipts and selective copies."""

import hashlib
import json
import os
import platform
import shlex
import sys
from pathlib import Path

import pytest

from particula.remote import ComputeClient, _colab
from particula.remote.tests.colab_test import (  # noqa: F401
    _edit,
    _events,
    _ids,
    provider,
)
from particula.remote.tests.conftest import FIXTURES, spec
from particula.remote.tests.local_test import _cli


def _job(client, job, target="local", profile=None, parent=None, **options):
    args = dict(job=job, target=target, **options)
    if profile:
        args["profile"] = profile
    if parent:
        args.update(_ids(parent))
    preview = client.request("plan", **args)
    assert preview["ok"], preview
    reply = client.request(
        "analyze" if parent else "submit",
        **args,
        plan_sha256=preview["result"]["plan_sha256"],
        trust_script=True,
    )
    assert reply["ok"], reply
    return reply["result"]


def _analysis(script, bins):
    folder = script.parent / f"analysis-{bins}"
    files = folder / "files"
    files.mkdir(parents=True)
    source = files / "analysis.py"
    source.write_text(
        "from pathlib import Path\nimport sys, json\n"
        'samples = json.loads(Path("../parent/result.txt").read_text())\n'
        "n = int(sys.argv[1])\n"
        "counts = [0] * n\n"
        "for value in samples: counts[int(value*n)] += 1\n"
        'Path("bins.json").write_text(json.dumps(counts))\n'
        'Path("other.txt").write_text("unselected")\n'
    )
    path = folder / "job.json"
    path.write_bytes(script.read_bytes())
    _edit(
        path,
        entry_point=spec(source, "python"),
        inputs={},
        arguments=[str(bins)],
        submission_id=f"bins-{bins}",
        outputs=["bins.json", "other.txt"],
    )
    return path


def _simulation(script):
    entry = script.parent / "files" / "scale.py"
    entry.write_text(
        'from pathlib import Path\nimport sys\nprint("sample")\nprint("note",file=sys.stderr)\n'
        'Path("result.txt").write_text("[0.1,0.3,0.8,0.9]")\n'
    )
    _edit(script, entry_point=spec(entry, "python"))


@pytest.mark.remote_integration
def test_analyses(client, script):
    """Bind both resolutions to a single attempt. Detect snapshot mutation."""
    _simulation(script)
    parent = _job(client, script)
    for bins, expected in [(2, [2, 2]), (4, [1, 1, 0, 2])]:
        child = _analysis(script, bins)
        result = _job(client, child, parent=parent)
        assert result["parent"]["attempt"] == parent["attempt"]
        assert _job(client, child, parent=parent) == result
        ids = _ids(result)
        output = client.request("fetch", **ids, only=["bins.json"])
        assert output["ok"], output
        copies = client.root / result["run_id"] / "copies" / result["attempt"]
        assert json.loads((copies / "bins.json").read_bytes()) == expected
        assert not (copies / "other.txt").exists()
        assert client.request("fetch", **ids)["ok"]
        assert (copies / "other.txt").read_bytes() == b"unselected"
    child = _analysis(script, 5)
    source = child.parent / "files" / "analysis.py"
    source.write_text(
        source.read_text()
        + 'Path("../parent/result.txt").write_text("changed")\n'
    )
    _edit(child, entry_point=spec(source, "python"))
    args = dict(job=child, **_ids(parent))
    plan = client.request("plan", **args)["result"]
    assert (
        client.request("analyze", **args, plan_sha256=plan["plan_sha256"])[
            "error"
        ]["code"]
        == "trust_required"
    )
    assert (
        client.request(
            "analyze",
            **args,
            trust_script=True,
            plan_sha256=parent["plan_sha256"],
        )["error"]["code"]
        == "stale_plan"
    )
    assert not client.request(
        "plan", job=child, run_id=parent["run_id"], attempt="wrong"
    )["ok"]
    response = client.request(
        "analyze", **args, trust_script=True, plan_sha256=plan["plan_sha256"]
    )
    assert response["error"]["code"] == "integrity"
    assert (
        client.request("status", **_ids(parent))["result"]["state"]
        == "succeeded"
    )
    path = (
        client.root
        / parent["run_id"]
        / "attempts"
        / parent["attempt"]
        / "work"
        / "result.txt"
    )
    path.write_bytes(b"tamper")
    assert client.request("plan", **args)["error"]["code"] == "integrity"


@pytest.fixture
def ssh_profile(provider, monkeypatch):  # noqa: F811
    """Use the same disposable isolated interpreter as the Colab fixture."""
    root = provider.parent
    (root / "host").mkdir()
    fixture = root / "fake_ssh.py"
    fixture.write_bytes((FIXTURES / fixture.name).read_bytes())
    for tool in ("ssh", "rsync"):
        command = shlex.join([sys.executable, str(fixture), tool])
        path = root / tool
        path.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
        path.chmod(0o700)
    monkeypatch.delenv("SSH_SCENARIO", raising=False)
    profile = root / "ssh.json"
    profile.write_text(
        json.dumps(
            dict(
                schema_version="1",
                alias="private",
                host=platform.node(),
                uid=os.geteuid(),
                directory=str(root / "host"),
                device="CPU",
                versions=json.loads(provider.read_bytes())["versions"],
            )
        )
    )
    return profile


@pytest.mark.remote_integration
@pytest.mark.skipif(sys.platform != "linux", reason="Linux foreground worker")
def test_foreground(client, script, ssh_profile, monkeypatch):
    """Recover only by evidence. Never rerun or terminate on disconnect."""
    _simulation(script)
    args = dict(target="ssh", profile=ssh_profile, job=script)
    plan = client.request("plan", **args)
    assert plan["ok"], plan
    events = script.parent / "ssh-events"
    assert not events.exists()
    monkeypatch.setenv("SSH_SCENARIO", "lost")
    reply = client.request(
        "submit",
        **args,
        trust_script=True,
        plan_sha256=plan["result"]["plan_sha256"],
    )
    assert reply["error"]["code"] == "unknown", reply
    client = ComputeClient(client.root)
    repeated = client.request(
        "submit",
        **args,
        trust_script=True,
        plan_sha256=plan["result"]["plan_sha256"],
    )
    assert repeated == reply
    ids = dict(target="ssh", **_ids(reply["result"]))
    result = client.request("reconcile", **ids)
    assert result["ok"], result
    parent = result["result"]
    assert (
        parent["state"] == "succeeded"
        and parent["possible_charges"]
        and not parent["owned"]
    )
    assert client.request("logs", **ids)["result"]["stderr"] == "note"
    monkeypatch.delenv("SSH_SCENARIO")
    child = _job(client, _analysis(script, 2), "ssh", ssh_profile, parent)
    record = Path(parent["remote"]).parents[1] / "compute-run.json"
    assert (
        child["parent"]["reservation_sha256"]
        == hashlib.sha256(record.read_bytes()).hexdigest()
    )
    ids = dict(target="ssh", **_ids(child))
    assert "download" not in events.read_text()
    monkeypatch.setenv("SSH_SCENARIO", "interrupt")
    args = dict(**ids, only=["bins.json"])
    failed = client.request("fetch", **args)
    assert failed["error"]["code"] == "transport", failed
    assert not failed["result"]["locations"][0]["downloaded"]
    monkeypatch.delenv("SSH_SCENARIO")
    assert client.request("fetch", **args)["ok"]
    assert client.request("fetch", **args)["ok"]
    history = events.read_text().splitlines()
    assert history.count("launch") == 2
    assert [v for v in history if v.startswith("download")] == [
        "download bins.json"
    ] * 2
    assert [v for v in history if v.startswith("upload")] == [
        "upload scale.py",
        "upload value.txt",
        "upload analysis.py",
    ]
    assert client.request("release", **ids)["error"]["code"] == "unsupported"
    assert Path(parent["remote"]).is_dir()


@pytest.mark.remote_integration
@pytest.mark.skipif(os.name != "posix", reason="Private Colab test double")
def test_colab_selective(client, script, provider, monkeypatch):  # noqa: F811
    """Borrow one kept VM and fetch previously unselected bytes after release."""
    _simulation(script)
    parent = _job(
        client, script, "colab", provider, keep_session=True, selective=True
    )
    assert parent["cleanup"] == "kept" and parent["retention"] == "remote"
    with monkeypatch.context() as patch:
        patch.setattr(_colab, "_finish", lambda *_: None)
        child = _job(client, _analysis(script, 4), "colab", provider, parent)
    assert child["endpoint"] == parent["endpoint"] and not child["owned"]
    ids = dict(target="colab", **_ids(child))
    client = ComputeClient(client.root)
    _check_child_proof(client, parent, ids)
    store = provider.parent / "archive"
    store.mkdir()
    assert client.request("persist", **ids, to=store, only=["bins.json"])["ok"]
    assert client.request("fetch", **ids, only=["other.txt"])["ok"]
    copies = (
        client.root / "colab" / child["run_id"] / "copies" / child["attempt"]
    )
    assert not (copies / "bins.json").exists()
    assert client.request("release", target="colab", **_ids(parent))["ok"]
    recovered = ComputeClient(client.root).request("reconcile", **ids)
    assert recovered["ok"] and recovered["result"]["state"] == "succeeded", (
        recovered
    )
    assert recovered["result"]["retention"] == "released"
    events = (provider.parent / "events").read_bytes()
    fresh = ComputeClient(client.root)
    assert (
        fresh.request("fetch", **ids, only=["bins.json"])["error"]["code"]
        == "unavailable"
    )
    process = _cli(
        client.root,
        "fetch",
        "--target",
        "colab",
        "--run-id",
        child["run_id"],
        "--attempt",
        child["attempt"],
        "--only",
        "bins.json",
        "--from-store",
        str(store),
    )
    assert process.returncode == 0, process.stdout
    result = json.loads(process.stdout)
    assert result["ok"], result
    assert result["result"]["locations"][0]["source"] == "released"
    assert json.loads((copies / "bins.json").read_bytes()) == [1, 1, 0, 2]
    assert events == (provider.parent / "events").read_bytes()
    assert events.count(b"new ") == 1


def _check_child_proof(client, parent, ids):
    """Protect the parent until the child's closed proof is intact."""
    attempt = (
        client.root / "colab" / ids["run_id"] / "attempts" / ids["attempt"]
    )
    original = (attempt / "status.json").read_bytes()
    assert json.loads(original)["state"] == "unknown"
    for filename, damage in (
        ("start.json", dict(attempt="another")),
        ("completion.json", dict(run_id="other")),
        ("completion.json", dict(finished_at=10**10)),
        ("outputs.json", dict(files=[])),
        ("receipt.json", dict(manifest_sha256="0" * 64)),
        ("receipt.json", None),
    ):
        path = attempt / filename
        saved = path.read_bytes()
        if damage:
            _edit(path, **damage)
        else:
            path.unlink()
        assert not client.request("outputs", **ids)["ok"]
        assert client.request("status", **ids)["result"]["state"] == "unknown"
        refusal = client.request("release", target="colab", **_ids(parent))
        assert refusal["error"]["code"] == "busy", refusal
        path.write_bytes(saved)
    status = client.request("status", **ids)["result"]
    assert status["state"] == "succeeded" and status["retention"] == "remote"
    locations = client.request("outputs", **ids)["result"]["locations"]
    assert all(item["downloaded"] is None for item in locations)
    assert (attempt / "status.json").read_bytes() == original


@pytest.mark.skipif(os.name != "posix", reason="Private Colab test double")
def test_selective_endpoint_lost(client, script, provider, monkeypatch):  # noqa: F811
    """Recover a finished attempt after losing the VM before status commit."""
    with monkeypatch.context() as patch:
        patch.setattr(_colab, "_finish", lambda *_: None)
        parent = _job(
            client, script, "colab", provider, keep_session=True, selective=True
        )
    ids = dict(target="colab", **_ids(parent))
    attempt = (
        client.root
        / "colab"
        / parent["run_id"]
        / "attempts"
        / parent["attempt"]
    )
    assert (
        json.loads((attempt / "status.json").read_bytes())["state"] == "unknown"
    )
    # Also recover the original running intent from clients that saved
    # only the four evidence records before interruption.
    path = attempt / "status.json"
    intent = json.loads(path.read_bytes())
    for field in (
        "completion_sha256",
        "manifest_sha256",
        "started_at",
        "finished_at",
        "exit_status",
    ):
        intent.pop(field, None)
    path.write_text(json.dumps({**intent, "phase": "running"}))
    (provider.parent / "active").unlink()
    events = {
        key: _events(provider, key)
        for key in ("new", "ssh", "upload", "download", "stop")
    }
    fresh = ComputeClient(client.root)
    recovered = fresh.request("reconcile", **ids)
    result = recovered["result"]
    assert recovered["ok"] and result["state"] == "succeeded", recovered
    assert result["cleanup"] == result["retention"] == "released"
    assert result["manifest_sha256"] == parent["manifest_sha256"]
    assert not (attempt / "work" / "result.txt").exists()
    fresh = ComputeClient(client.root)
    proof = fresh.request("outputs", **ids)["result"]
    (location,) = proof["locations"]
    assert location["source"] == "released"
    assert location["durable"] is None and location["downloaded"] is None
    assert fresh.request("fetch", **ids)["error"]["code"] == "unavailable"
    assert all(_events(provider, key) == calls for key, calls in events.items())


def _crash_fetch(root, ids, point):
    """Exit at the actual publication boundary without Python cleanup."""
    import subprocess

    import particula

    code = """
import json, os, shutil, sys
from pathlib import Path
from particula.remote import ComputeClient

root, ids, point = sys.argv[1:]
link, unlink = Path.hardlink_to, Path.unlink

def stop(here):
    if point == here:
        os._exit(72)

def publish(dest, src):
    stop("before-link")
    if point == "competing":
        dest.write_bytes(src.read_bytes())
        assert not dest.samefile(src)
    link(dest, src)
    stop("after-link")

def remove(path, *args, **kwargs):
    unlink(path, *args, **kwargs)
    if path.name == "bins.json":
        stop("after-stage")
        stop("competing")
    if path.name.startswith("publish-"):
        stop("after-marker")

def partial(src, dest):
    dest.write_bytes(b"[")
    stop("during-receive")

if point == "during-receive":
    shutil.copyfile = partial
Path.hardlink_to = publish
Path.unlink = remove
ComputeClient(root).request("fetch", **json.loads(ids), only=["bins.json"])
"""
    process = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, str(root), json.dumps(ids), point],
        cwd=root.parent,
        env={
            **os.environ,
            "HOME": str(root.parent),
            "PATH": str(root.parent),
            "PYTHONPATH": str(Path(particula.__file__).parents[1]),
        },
        check=False,
    )
    assert process.returncode == 72


@pytest.mark.remote_integration
def test_selective_then_full_after_exit(client, script, monkeypatch):
    """Retry one analysis at each exit point without repeating its work."""
    from particula.remote import _local, _results

    _simulation(script)
    parent = _job(client, script)
    child = _job(client, _analysis(script, 4), parent=parent)
    ids = _ids(child)
    run = client.root / ids["run_id"]
    copies = run / "copies" / ids["attempt"]
    attempt = run / "attempts" / ids["attempt"]
    original = _results.shutil.copyfile
    transfers = []

    def transfer(src, dest):
        transfers.append(src.name)
        return original(src, dest)

    monkeypatch.setattr(_results.shutil, "copyfile", transfer)
    monkeypatch.setattr(_local, "_launch", lambda *_: pytest.fail("relaunch"))
    for point in (
        "during-receive",
        "before-link",
        "after-link",
        "after-stage",
        "competing",
        "after-marker",
    ):
        transfers.clear()
        _crash_fetch(client.root, ids, point)
        sibling = copies.parent / "particula-unrelated"
        sibling.mkdir()
        fresh = ComputeClient(client.root)
        incumbent = (
            (copies / "bins.json").stat().st_ino
            if point == "competing"
            else None
        )
        selective = fresh.request("fetch", **ids, only=["bins.json"])
        assert selective["ok"] and selective["result"]["verified"] == [
            "bins.json"
        ]
        full = ComputeClient(client.root).request("fetch", **ids)
        assert full["ok"], (point, full)
        assert _ids(full["result"]) == ids
        if incumbent is not None:
            assert (copies / "bins.json").stat().st_ino == incumbent
        for key in ("plan_sha256", "request_sha256"):
            assert full["result"][key] == child[key]
        assert transfers == (
            ["bins.json", "other.txt"]
            if point == "during-receive"
            else ["other.txt"]
        )
        assert {p.name: p.read_bytes() for p in copies.iterdir()} == {
            "bins.json": b"[1, 1, 0, 2]",
            "other.txt": b"unselected",
        }
        assert not list(attempt.glob("publish-*.json"))
        (copies / "unrelated").mkdir()
        assert fresh.request("fetch", **ids)["error"]["code"] == "integrity"
        assert sibling.is_dir() and (copies / "unrelated").is_dir()
        copies.parent.rename(run / point)


@pytest.mark.remote_integration
def test_parent_metadata_change(client, script):
    """A child must never succeed after modifying only the parent job."""
    _simulation(script)
    parent = _job(client, script)
    child = _analysis(script, 4)
    source = child.parent / "files/analysis.py"
    record = client.root / parent["run_id"] / "compute-run.json"
    source.write_text(
        source.read_text()
        + f"""
record = Path({str(record)!r})
run = json.loads(record.read_bytes())
run["job"]["resources"]["walltime_s"] += 1
record.write_text(json.dumps(run))
"""
    )
    _edit(child, entry_point=spec(source, "python"))
    args = dict(job=child, **_ids(parent))
    plan = client.request("plan", **args)["result"]
    reply = client.request(
        "analyze", **args, trust_script=True, plan_sha256=plan["plan_sha256"]
    )
    assert reply["result"]["state"] == "failed", reply
    assert reply["error"]["code"] == "integrity"
    assert (
        json.loads(record.read_bytes())["job"]["resources"]["walltime_s"] == 61
    )
    assert (
        client.request("status", **_ids(parent))["error"]["code"] == "integrity"
    )


@pytest.mark.skipif(os.name != "posix", reason="Private Colab test double")
def test_absent_parent_unknown_child(client, script, provider, monkeypatch):  # noqa: F811
    """Confirm absence independently without stopping or repeating work."""
    _simulation(script)
    parent = _job(
        client, script, "colab", provider, keep_session=True, selective=True
    )
    ids = dict(target="colab", **_ids(parent))
    args = dict(job=_analysis(script, 4), profile=provider, **ids)
    plan = client.request("plan", **args)["result"]
    monkeypatch.setenv("SCENARIO", "lost_launch")
    reply = client.request(
        "analyze", **args, plan_sha256=plan["plan_sha256"], trust_script=True
    )
    child = dict(target="colab", **_ids(reply["result"]))
    assert reply["result"]["state"] == "unknown"
    active = provider.parent / "active"
    label = active.read_bytes()
    active.unlink()
    monkeypatch.delenv("SCENARIO")
    fresh = ComputeClient(client.root)
    outcome = fresh.request("reconcile", **child)["result"]
    assert outcome["cleanup"] == "released" and outcome["state"] == "unknown"
    events = {
        op: _events(provider, op)
        for op in ("new", "stop", "ssh", "upload", "download")
    }
    active.write_bytes(label)
    for op in ("release", "reconcile"):
        assert fresh.request(op, **ids)["error"]["code"] == "busy"
    other = {**args, "job": _analysis(script, 2)}
    approved = fresh.request("plan", **other)["result"]["plan_sha256"]
    assert (
        fresh.request(
            "analyze", **other, trust_script=True, plan_sha256=approved
        )["error"]["code"]
        == "busy"
    )
    active.unlink()
    monkeypatch.setenv("SCENARIO", "count")
    assert not fresh.request("release", **ids)["ok"]
    assert fresh.request("status", **ids)["result"]["cleanup"] == "kept"
    monkeypatch.delenv("SCENARIO")
    status = (
        client.root
        / "colab"
        / ids["run_id"]
        / "attempts"
        / ids["attempt"]
        / "status.json"
    )
    kept = status.read_bytes()
    for op in ("reconcile", "release"):
        if op == "release":
            # Exercise release independently, with the name now reused.
            status.write_bytes(kept)
            active.write_bytes(label)
            monkeypatch.setenv("SCENARIO", "reuse")
        settled = ComputeClient(client.root).request(op, **ids)
        assert settled["ok"] and settled["result"]["cleanup"] == "released", (
            settled
        )
    assert active.read_bytes() == label
    assert fresh.request("status", **child)["result"]["state"] == "unknown"
    assert all(_events(provider, op) == rows for op, rows in events.items())


def _reject_invalid_store_proof(client, args, attempt, store):
    """A valid archive cannot authorize a different or incomplete reservation."""
    run = attempt.parents[1]
    product = store / run.name / attempt.name / "result.txt"
    saved = product.read_bytes()
    for damaged in (b"11.0", b"1"):
        product.write_bytes(damaged)
        assert client.request("fetch", **args)["error"]["code"] == "integrity"
    product.write_bytes(saved)
    marker = next(attempt.glob("store-*.json"))
    for path, changes in (
        (run / "compute-run.json", {"plan_sha256": "x"}),
        (attempt / "status.json", {"state": "failed"}),
        (attempt / "outputs.json", {"attempt": "another"}),
        (attempt / "receipt.json", {"exit_status": 1}),
        (marker, {"manifest_sha256": "other"}),
        (marker, {"store": str(run)}),
        (marker, {"expires_unix": 1}),
    ):
        before = path.read_bytes()
        _edit(path, **changes)
        assert not client.request("fetch", **args)["ok"], path
        path.write_bytes(before)
    assert not client.request("fetch", **{**args, "attempt": "other"})["ok"]
    assert not (run / "copies" / attempt.name / "result.txt").exists()


@pytest.mark.remote_integration
@pytest.mark.parametrize("target", ["local", "colab"])
def test_persisted_after_output_loss(client, script, target, request):
    """Retrieve from a verified store without certifying or repairing work."""
    if target == "colab" and os.name != "posix":
        pytest.skip("Private Colab test double")
    profile = request.getfixturevalue("provider") if target == "colab" else None
    entry = script.parent / "files/scale.py"
    entry.write_text(
        entry.read_text() + '\nPath("other.txt").write_bytes(b"second")\n'
    )
    _edit(
        script,
        entry_point=spec(entry, "python"),
        outputs=["result.txt", "other.txt"],
    )
    result = _job(client, script, target, profile)
    ids = dict(target=target, **_ids(result))
    root = client.root / "colab" if profile else client.root
    run = root / result["run_id"]
    attempt = run / "attempts" / result["attempt"]
    copies = run / "copies" / result["attempt"]
    store = script.parent / "archive"
    store.mkdir()
    only = ["result.txt"]
    assert client.request("persist", **ids, only=only, to=store)["ok"]
    args = dict(**ids, only=only, from_store=store)
    work = attempt / "work/result.txt"
    original = work.read_bytes()
    work.unlink()
    fresh = ComputeClient(client.root)
    missing = fresh.request("fetch", **args)
    assert missing["ok"], missing
    assert missing["result"]["verified"] == only
    location = missing["result"]["locations"][0]
    assert location["source"] == (
        "local_export_unverified" if profile else "local_unverified"
    )
    assert location["downloaded"] and location["durable"]["store"] == str(store)
    assert (copies / "result.txt").read_bytes() == original
    assert not work.exists() and not (copies / "other.txt").exists()
    archive = store / run.name / attempt.name / "result.txt"
    archive.write_bytes(b"fake")
    assert fresh.request("fetch", **args)["error"]["code"] == "integrity"
    assert (copies / "result.txt").read_bytes() == original
    archive.write_bytes(original)
    (copies / "result.txt").unlink()
    _reject_invalid_store_proof(fresh, args, attempt, store)
    work.write_bytes(b"bad")
    assert fresh.request("fetch", **args)["ok"]
    assert (copies / "result.txt").read_bytes() == original
    assert work.read_bytes() == b"bad"
    for operation in ("outputs", "status", "fetch"):
        assert not fresh.request(operation, **ids)["ok"]
    work.write_bytes(original)
    assert fresh.request("fetch", **ids)["ok"]
    assert (copies / "other.txt").read_bytes() == b"second"


@pytest.mark.remote_integration
def test_pending_archive_recheck(client, script, monkeypatch):
    """Verify the explicit archive before reusing a staged download."""
    from particula.remote import _results

    source = script.parent / "files/scale.py"
    source.write_text(
        'from pathlib import Path\nPath("bins.json").write_bytes(b"[1]")\n'
    )
    _edit(script, entry_point=spec(source, "python"), outputs=["bins.json"])
    ids = _ids(_job(client, script))
    store = script.parent / "archive"
    store.mkdir()
    assert client.request("persist", **ids, to=store)["ok"]
    args = {**ids, "from_store": str(store)}
    _crash_fetch(client.root, args, "before-link")
    archive = store / ids["run_id"] / ids["attempt"] / "bins.json"
    dest = client.root / ids["run_id"] / "copies" / ids["attempt"] / "bins.json"
    archive.write_bytes(b"[2]")
    monkeypatch.setattr(
        _results.shutil,
        "copyfile",
        lambda *_: pytest.fail("unexpected re-transfer"),
    )
    fresh = ComputeClient(client.root)
    denied = fresh.request("fetch", **args)
    assert not denied["ok"] and denied["error"]["code"] == "integrity", denied
    assert not dest.exists()
    archive.write_bytes(b"[1]")
    assert fresh.request("fetch", **args)["ok"]
    assert dest.read_bytes() == b"[1]"


@pytest.mark.remote_integration
@pytest.mark.skipif(os.name != "posix", reason="Private Colab test double")
def test_colab_followups_share_environment(client, script, provider):  # noqa: F811
    """Two calculations use one install and separate, independently verified files."""
    _simulation(script)
    parent = _job(client, script, "colab", provider, keep_session=True)
    pin = parent["installed_environment_sha256"]
    uploads = len(_events(provider, "upload"))
    paths = []
    for bins, expected in [(2, [2, 2]), (4, [1, 1, 0, 2])]:
        job = _analysis(script, bins)
        args = dict(target="colab", profile=provider, job=job, **_ids(parent))
        plan = client.request("plan", **args)["result"]
        assert plan["reuse_environment_sha256"] == pin
        assert (
            plan["staged_bytes"]
            == (job.parent / "files/analysis.py").stat().st_size
        )
        result = _job(client, job, "colab", provider, parent)
        assert result["state"] == "succeeded"
        assert result["deadline"] == parent["deadline"]
        assert client.request(
            "fetch", target="colab", **_ids(result), only=["bins.json"]
        )["ok"]
        path = (
            client.root
            / "colab"
            / result["run_id"]
            / "copies"
            / result["attempt"]
            / "bins.json"
        )
        assert json.loads(path.read_bytes()) == expected
        paths.append(path)
        # Only the request and calculation script cross the simulated link.
        uploads += 2
        assert len(_events(provider, "upload")) == uploads
    assert paths[0] != paths[1]
    assert len(_events(provider, "new")) == 1
    assert not _events(provider, "stop")

    folder = provider.parent / Path(parent["remote"]).relative_to("/content")
    (folder / "env" / "unexpected.py").write_bytes(b"changed")
    job = _analysis(script, 8)
    args = dict(target="colab", profile=provider, job=job, **_ids(parent))
    plan = client.request("plan", **args)["result"]
    reply = client.request(
        "analyze", **args, plan_sha256=plan["plan_sha256"], trust_script=True
    )
    assert not reply["ok"]
    assert reply["result"]["setup_failure"] == "environment"
    assert reply["result"]["staging"]["step"] == "reuse"
    assert len(_events(provider, "upload")) == uploads
    assert not _events(provider, "stop")
    assert client.request("release", target="colab", **_ids(parent))["ok"]
    assert len(_events(provider, "stop")) == 1
