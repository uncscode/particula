"""Private foreground analysis, portable receipts and selective copies."""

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
