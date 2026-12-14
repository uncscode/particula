"""Guard isolated launch, durable recovery and concurrent local copies."""

import errno
import json
import os
import subprocess
import sys
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

import particula
from particula.remote import _local, _plan
from particula.remote.tests.conftest import spec
from particula.remote.tests.local_test import (
    _attempt,
    _ids,
    _submit,
)
from particula.remote.tests.local_test import (
    _plan as approval,
)


def test_parent_relative_interpreter(client, recipe):
    """A real ../venv/bin/python invocation must agree with the CLI path."""
    executable = os.path.relpath(sys.executable, recipe.parent)
    assert ".." in Path(executable).parts
    code = """
import json, sys
sys.path.insert(0, sys.argv[1])
from particula.remote import ComputeClient
client = ComputeClient("runs")
plan = client.request("plan", job="job.json")["result"]
reply = client.request("submit", job="job.json", plan_sha256=plan["plan_sha256"])
print(json.dumps([plan["environment"]["executable"], plan["plan_sha256"], reply]))
"""
    child = subprocess.run(  # noqa: S603
        [
            executable,
            "-I",
            "-c",
            code,
            str(Path(particula.__file__).parents[1]),
        ],
        cwd=recipe.parent,
        text=True,
        capture_output=True,
        check=True,
    )
    recorded, digest, reply = json.loads(child.stdout)
    assert recorded == os.path.abspath(sys.executable)
    assert digest == approval(client, recipe)
    assert reply["ok"] and reply["result"]["state"] == "succeeded"


def test_isolated_runtime_missing(client, recipe, monkeypatch):
    """Client imports do not establish that the isolated runner has NumPy."""
    empty = recipe.parent / "empty"
    venv.EnvBuilder(with_pip=False).create(empty)
    binary = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    monkeypatch.setattr(sys, "executable", str(empty / binary))
    result = client.request(
        "submit", job=recipe, plan_sha256=approval(client, recipe)
    )
    assert result["error"]["code"] == "environment"
    assert "result" not in result
    assert not client.root.exists()


def test_status_binding(client, recipe):
    """Reject altered success status on every path that relies on it."""
    ref = _submit(client, recipe)
    status = _attempt(client, ref) / "status.json"
    original = json.loads(status.read_bytes())
    for patch in (
        {"state": "typo"},
        {"state": "unknown"},
        {"state": "failed"},
        {"environment": {}},
        {"backend": "warp_prepared"},
        {"device": "cuda:0"},
        {"identity": {}},
        {"resource": "attached"},
        {"provider_handle": "job"},
        {"cleanup": "done"},
        {"exit_status": False},
        {"error": "timeout"},
        {"started_at": None},
        {"finished_at": "1999-01-01T00:00:00+00:00"},
        {"finished_at": "yesterday"},
        {"elapsed_s": True},
        {"elapsed_s": -1},
    ):
        status.write_text(json.dumps({**original, **patch}))
        for operation in ("status", "outputs", "fetch"):
            reply = client.request(operation, **_ids(ref))
            assert reply["error"]["code"] == "integrity", (patch, reply)
        reply = client.request(
            "submit", job=recipe, plan_sha256=ref["plan_sha256"]
        )
        assert reply["error"]["code"] == "integrity"
    assert not (status.parents[2] / "copies").exists()


def test_failed_status(client, script, monkeypatch):
    """Only a genuine runner failure can carry a nonzero return code."""
    monkeypatch.setattr(_local, "_launch", lambda *_: 2)
    ref = _submit(client, script)
    status = _attempt(client, ref) / "status.json"
    original = client.request("status", **_ids(ref))["result"]
    assert original["error"] == "runner_failed"
    for patch in (
        {"error": "invented"},
        {"error": "timeout"},
        {"exit_status": 0},
        {"exit_status": True},
        {"finished_at": None},
        {"elapsed_s": "1"},
    ):
        status.write_text(json.dumps({**original, **patch}))
        assert (
            client.request("status", **_ids(ref))["error"]["code"]
            == "integrity"
        )


def test_retained_submission(client, script, monkeypatch):
    """Recovery checks bytes and approval independently of the live runtime."""
    ref = _submit(client, script)
    original = ref["plan_sha256"]
    current = _plan.environment()
    monkeypatch.setattr(
        _plan, "environment", lambda: {**current, "code_sha256": "a" * 64}
    )
    monkeypatch.setattr(_local, "_reserve", lambda *_: pytest.fail("relaunch"))
    new = approval(client, script)
    assert new != original

    def repeat(digest, trust=True):
        return client.request(
            "submit", job=script, plan_sha256=digest, trust_script=trust
        )

    assert repeat(original)["result"] == repeat(new)["result"] == ref
    assert repeat(original, False)["error"]["code"] == "trust_required"
    assert repeat("unapproved")["error"]["code"] == "stale_plan"
    monkeypatch.setattr(_plan, "pins", lambda: {"python": "other"})
    assert repeat(original)["result"] == ref
    (script.parent / "files/value.txt").write_bytes(b"5")
    assert repeat(original)["error"]["code"] == "input_changed"


def test_concurrent_first_fetch(client, script, monkeypatch):
    """Synchronize the rename so both callers observe an absent copy."""
    ref = _submit(client, script)
    publish = Path.rename
    barrier = Barrier(2)

    def race(path, target):
        barrier.wait(timeout=10)
        return publish(path, target)

    monkeypatch.setattr(Path, "rename", race)
    with ThreadPoolExecutor(2) as pool:
        replies = list(
            pool.map(lambda _: client.request("fetch", **_ids(ref)), range(2))
        )
    assert replies[0]["ok"] and replies[0] == replies[1]


@pytest.mark.parametrize("fault", [errno.ENOTEMPTY, errno.EACCES])
def test_fetch_rename_error(client, script, monkeypatch, fault):
    """A competing copy must be verified. Other I/O errors must propagate."""
    ref = _submit(client, script)

    def race(path, target):
        target.mkdir()
        value = b"corrupt" if fault == errno.ENOTEMPTY else b"10.0"
        (target / "result.txt").write_bytes(value)
        raise OSError(fault, "rename failed")

    monkeypatch.setattr(Path, "rename", race)
    result = client.request("fetch", **_ids(ref))
    expected = "integrity" if fault == errno.ENOTEMPTY else "local_io"
    assert result["error"]["code"] == expected


@pytest.mark.parametrize("suffix", [b"\xff", b"\xe2\x82", "€".encode()])
def test_script_text_encoding(client, script, suffix):
    """Reject invalid and truncated sequences while accepting split UTF-8."""
    entry = script.parent / "files/scale.py"
    entry.write_text(
        "from pathlib import Path\n"
        f"Path('result.txt').write_bytes(b'a' * 65535 + {suffix!r})\n"
    )
    job = json.loads(script.read_bytes())
    job["entry_point"] = spec(entry, "python")
    script.write_text(json.dumps(job))
    ref = _submit(client, script)
    valid = suffix == "€".encode()
    assert ref["state"] == ("succeeded" if valid else "failed")
    assert client.request("fetch", **_ids(ref))["ok"] == valid
