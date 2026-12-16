"""Verify the offline client, CLI and recovery ledger across process loss."""

import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from particula.recipes import save_aerosol
from particula.recipes.tests.brownian_test import _initial
from particula.recipes.tests.sweep_test import brownian
from particula.remote import ComputeClient
from particula.remote._admission import client as fixture
from particula.remote.tests.conftest import spec
from particula.remote.tests.local_test import _cli

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux parser")


def _job(client, recipe):
    proposal = client.request("plan", target="shared-test", job=recipe)[
        "result"
    ]
    return {
        "target": "shared-test",
        "job": recipe,
        "plan_sha256": proposal["plan_sha256"],
    }


def child_job(recipe, ref, history):
    """Describe a registered child of the exact synthetic history."""
    folder = recipe.parent / "analysis"
    (folder / "files").mkdir(parents=True)
    source = folder / "files" / "histogram.json"
    source.write_text(
        json.dumps(
            {
                "kind": "analysis",
                "schema_version": "1",
                "operation": "size.histogram",
                "version": "1",
                "time_row": 0,
                "radius_edges": [0, 1e-6],
                "radius_units": "m",
                "parent_sha256": history["sha256"],
            }
        )
    )
    child = folder / "job.json"
    child.write_text(
        json.dumps(
            {
                **json.loads(recipe.read_text()),
                "kind": "analysis",
                "inputs": {},
                "recipe": spec(source, "analysis"),
                "outputs": ["histogram.json"],
                "parent": {**ref, "sha256": history["sha256"]},
                "submission_id": "child",
            }
        )
    )
    return child


def _changed_plan(client, recipe):
    job = json.loads(recipe.read_text())
    job["resources"]["walltime_s"] += 1
    alternate = recipe.with_name("alternate.json")
    alternate.write_text(json.dumps(job))
    return _job(client, alternate)


def _usage(client):
    with closing(
        sqlite3.connect(client.root / "shared-test/service.sqlite")
    ) as db:
        return db.execute("SELECT count(*),sum(size) FROM uploads").fetchone()


@pytest.mark.parametrize("finished", [1, 2])
def test_interrupted_upload(client, recipe, monkeypatch, finished):
    """Keep the original plan across a lost finish reply and a fresh client."""
    args = _job(client, recipe)
    request = fixture._request
    first = []

    def lose_finish(command, op, **options):
        result = request(command, op, **options)
        if op == "finish":
            first.append(result["artifact_id"])
            if len(first) == finished:
                raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch.setattr(fixture, "_request", lose_finish)
        with pytest.raises(KeyboardInterrupt):
            client.request("upload", **args)

    fresh = ComputeClient(client.root)
    changed = _changed_plan(fresh, recipe)
    usage = _usage(fresh)
    assert usage[0] == finished
    calls = []

    def record(command, op, **options):
        calls.append(op)
        return request(command, op, **options)

    with monkeypatch.context() as patch:
        patch.setattr(fixture, "_request", record)
        assert fresh.request("submit", **args)["error"]["code"] == "not_found"
        refused = fresh.request("upload", **changed)
    assert _usage(fresh) == usage
    assert refused["error"]["code"] == "conflict"
    assert not calls
    assert (
        fresh.request(
            "lookup", target="shared-test", submission_id="brownian-001"
        )["error"]["code"]
        == "not_found"
    )
    saved = fresh.request("upload", **args)["result"]
    assert (
        first
        == [saved["bindings"][role] for role in ("recipe", "aerosol")][
            :finished
        ]
    )
    assert _usage(fresh)[0] == 2
    # A later interrupted retry cannot demote the complete record.
    first.clear()
    with monkeypatch.context() as patch:
        patch.setattr(fixture, "_request", lose_finish)
        with pytest.raises(KeyboardInterrupt):
            fresh.request("upload", **args)
    (run,) = fresh.request("submit", **args)["result"]["runs"]
    assert run["request_sha256"] == saved["request_sha256"]
    assert run["submission_id"] == "brownian-001"


def test_overlapping_uploads(client, recipe, monkeypatch):
    """Pause before the first begin. Only the reserved plan may send bytes."""
    args = _job(client, recipe)
    changed = _changed_plan(client, recipe)
    entered, resume = Event(), Event()
    request = fixture._request
    starts = []

    def pause(command, op, **options):
        if op == "begin":
            starts.append(options["plan_sha256"])
            if not entered.is_set():
                entered.set()
                assert resume.wait(20)
        return request(command, op, **options)

    monkeypatch.setattr(fixture, "_request", pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(client.request, "upload", **args)
        try:
            assert entered.wait(10)
            # The client must release its write lock before any transfer.
            with closing(
                sqlite3.connect(
                    client.root / "shared-test/client.sqlite", timeout=0
                )
            ) as db:
                db.execute("BEGIN IMMEDIATE")
            other = ComputeClient(client.root).request("upload", **changed)
        finally:
            resume.set()
        original = first.result()
    assert [original["ok"], other["ok"]] == [True, False]
    assert other["error"]["code"] == "conflict"
    assert starts == [args["plan_sha256"]] * 2
    assert _usage(client)[0] == 2
    assert client.request("upload", **args) == original
    assert client.request("submit", **args)["ok"]


def test_recover_and_analyze(client, recipe, monkeypatch):
    """Lose a committed response, reconnect, fetch and pin the same parent."""
    args = _job(client, recipe)
    assert not client.root.exists()
    assert (
        client.request("upload", **{**args, "plan_sha256": "0" * 64})["error"][
            "code"
        ]
        == "stale_plan"
    )
    other = ComputeClient(client.root.parent / "other")
    assert other.request("upload", **args)["error"]["code"] == "stale_plan"
    saved = client.request("upload", **args)["result"]
    assert client.request("upload", **args)["result"] == saved
    request = fixture._request

    def interrupt(command, operation, **options):
        with closing(
            fixture.sqlite3.connect(client.root / "shared-test/client.sqlite")
        ) as db:
            body = db.execute("SELECT body FROM requests").fetchone()[0]
            assert json.loads(body) == saved
        request(command, operation, **options)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(fixture, "_request", interrupt)
        with pytest.raises(KeyboardInterrupt):
            client.request("submit", **args)
    recovered = _cli(
        client.root,
        "lookup",
        "--target",
        "shared-test",
        "--submission-id",
        "brownian-001",
    )
    assert recovered.returncode == 0
    (run,) = json.loads(recovered.stdout)["result"]["runs"]
    assert run["request_sha256"] == saved["request_sha256"]
    assert client.request("submit", **args)["result"]["runs"] == [run]
    ref = {k: run[k] for k in ("run_id", "attempt")}
    target = {"target": "shared-test", **ref}
    assert not client.request("fetch", only=["../other"], **target)["ok"]
    only = ["history.analysis"]

    def corrupt(command, operation, **options):
        result = request(command, operation, **options)
        if operation == "fetch":
            result["data"] = "eA=="
        return result

    with monkeypatch.context() as patch:
        patch.setattr(fixture, "_request", corrupt)
        assert (
            client.request("fetch", only=only, **target)["error"]["code"]
            == "input_changed"
        )
    (marker,) = client.request("fetch", only=only, **target)["result"][
        "verified"
    ]
    assert marker["synthetic"] and marker["name"] == "history.analysis"
    history = client.request("outputs", **target)["result"]["files"][0]
    child = child_job(recipe, ref, history)
    job = json.loads(child.read_text())
    job["resources"]["memory_mib"] = 336
    child.write_text(json.dumps(job))
    assert (
        client.request("plan", target="shared-test", job=child)["error"]["code"]
        == "quota"
    )
    job["resources"]["memory_mib"] = 337
    child.write_text(json.dumps(job))
    child_args = _job(client, child)
    child_upload = client.request("upload", **child_args)["result"]
    assert not client.request("submit", **child_args)["ok"]
    (child_run,) = client.request("analyze", **child_args)["result"]["runs"]
    assert child_run["case"]["parent_sha256"] == history["sha256"]
    assert child_run["case"]["memory_bytes"] == 337 * 1024**2
    assert child_run["execution"] is False
    assert client.request("cancel", **target)["ok"]
    usage = _usage(client)
    assert client.request("upload", **child_args)["result"] == child_upload
    assert _usage(client) == usage
    assert client.request("analyze", **child_args)["result"]["runs"] == [
        child_run
    ]
    assert (
        len(client.request("runs", target="shared-test")["result"]["runs"]) == 2
    )


@pytest.mark.parametrize("submitted", [False, True])
def test_upload_conflict(client, recipe, submitted, monkeypatch):
    """Detect a changed plan locally without staging another pair of files."""
    args = _job(client, recipe)
    saved = client.request("upload", **args)["result"]
    if submitted:
        assert client.request("submit", **args)["ok"]
    target = {"target": "shared-test"}
    original = client.request("artifacts", **target)["result"]["artifacts"]
    assert len(original) == 2
    changed = _changed_plan(client, recipe)
    assert changed["plan_sha256"] != args["plan_sha256"]
    transfers = []
    request = fixture._request

    def record(command, op, **options):
        transfers.append(op)
        return request(command, op, **options)

    with monkeypatch.context() as patch:
        patch.setattr(fixture, "_request", record)
        assert (
            client.request("upload", **changed)["error"]["code"] == "conflict"
        )
    assert (
        client.request("artifacts", **target)["result"]["artifacts"] == original
    )
    assert not transfers
    # Even an identical plan cannot overwrite a completed set of bindings.
    with monkeypatch.context() as patch:
        patch.setattr(fixture, "_upload", lambda *args: "0" * 32)
        assert client.request("upload", **args)["error"]["code"] == "conflict"
    assert client.request("upload", **args)["result"] == saved


@pytest.mark.parametrize("kind", ["recipe", "sweep"])
@pytest.mark.parametrize("error", ["invalid", "quota"])
def test_upload_preflight(client, recipe, kind, error, monkeypatch):
    """Metadata approval cannot stage over-budget or non-public inputs."""
    job = json.loads(recipe.read_text())
    folder = recipe.parent / "files"
    aerosol = folder / "initial.aerosol"
    state = _initial(0.25, 800 if error == "quota" else 150)
    if error == "quota":
        job["resources"]["memory_mib"] = 64
    else:
        state.gas.name[0] = "token_carrier"
    aerosol.unlink()
    save_aerosol(state, aerosol)
    job["inputs"]["aerosol"] = spec(aerosol, "aerosol")
    if kind == "sweep":
        source = folder / "simulation.json"
        source.write_text(json.dumps(brownian()))
        job.update(kind=kind, recipe=spec(source, kind))
    recipe.write_text(json.dumps(job))
    options = {"target": "shared-test", "job": recipe}
    for op in ("plan", "estimate"):
        assert client.request(op, **options)["error"]["code"] == error
    assert not client.root.exists()
    proposal = client.request("validate", **options)["result"]
    calls = []
    request = fixture._request

    def record(command, op, **args):
        calls.append(op)
        return request(command, op, **args)

    monkeypatch.setattr(fixture, "_request", record)
    result = client.request(
        "upload", **options, plan_sha256=proposal["plan_sha256"]
    )
    assert _usage(client) == (0, None)
    assert not (client.root / "shared-test/client.sqlite").exists()
    assert not calls
    assert result["error"]["code"] == error


def test_analysis_digest_preflight(client, recipe):
    """Metadata can pass while the histogram names a different history."""
    args = _job(client, recipe)
    assert client.request("upload", **args)["ok"]
    (run,) = client.request("submit", **args)["result"]["runs"]
    ref = {k: run[k] for k in ("run_id", "attempt")}
    target = {"target": "shared-test"}
    history = client.request("outputs", **target, **ref)["result"]["files"][0]
    child = child_job(recipe, ref, history)
    source = child.parent / "files" / "histogram.json"
    source.write_text(
        json.dumps(
            {**json.loads(source.read_text()), "parent_sha256": "0" * 64}
        )
    )
    job = json.loads(child.read_text())
    job["recipe"] = spec(source, "analysis")
    child.write_text(json.dumps(job))
    proposal = client.request("validate", **target, job=child)["result"]
    replies = [
        client.request("plan", **target, job=child),
        client.request("estimate", **target, job=child),
        client.request(
            "upload", **target, job=child, plan_sha256=proposal["plan_sha256"]
        ),
    ]
    products = client.request("artifacts", **target)["result"]["artifacts"]
    assert ([r["ok"] for r in replies], len(products)) == ([False] * 3, 2)
    assert all(r["error"]["code"] == "invalid" for r in replies)
    with closing(
        sqlite3.connect(client.root / "shared-test/client.sqlite")
    ) as db:
        assert db.execute("SELECT submission FROM requests").fetchall() == [
            ("brownian-001",)
        ]


def test_no_personal_options(client, script):
    """Keep even explicitly trusted scripts and private profiles unavailable."""
    for options in ({}, {"trust_script": True}, {"profile": script}):
        assert not client.request(
            "plan", target="shared-test", job=script, **options
        )["ok"]
    assert not client.root.exists()
    assert not client.request("capabilities", target="shared")["ok"]
    for operation in (
        "serve",
        "drain",
        "retry",
        "release",
        "sessions",
        "persist",
    ):
        assert (
            client.request(operation, target="shared-test")["error"]["code"]
            == "unsupported"
        )


def test_revalidate_local_sources(client, recipe):
    """An approval cannot follow changed bytes, a new binding or an alias."""
    args = _job(client, recipe)
    source = recipe.parent / "files" / "simulation.json"
    source.write_bytes(b"{}")
    assert not client.request("upload", **args)["ok"]
    source.unlink()
    source.symlink_to(recipe)
    assert not client.request("upload", **args)["ok"]


def test_multiframe_retrieval(client, recipe, monkeypatch):
    """Deliver ordered frames and reject an unverified manifest."""
    monkeypatch.setitem(fixture.LIMITS, "chunk_bytes", 128)
    args = _job(client, recipe)
    assert client.request("upload", **args)["ok"]
    (run,) = client.request("submit", **args)["result"]["runs"]
    calls = []
    request = fixture._request

    def record(command, op, **args):
        if op == "fetch":
            calls.append(args["offset"])
        return request(command, op, **args)

    monkeypatch.setattr(fixture, "_request", record)
    options = dict(
        target="shared-test",
        run_id=run["run_id"],
        attempt=run["attempt"],
        only=["summary.json"],
    )
    assert client.request("fetch", **options)["ok"]
    assert calls == [0, 128]

    def corrupt(command, op, **args):
        value = record(command, op, **args)
        if op == "outputs":
            value["files"][0]["name"] = "../foreign"
        return value

    monkeypatch.setattr(fixture, "_request", corrupt)
    assert (
        client.request("fetch", **options)["error"]["code"] == "input_changed"
    )
    assert calls == [0, 128]


@pytest.mark.parametrize("kind", ["simulation", "sweep"])
def test_water_preflight(client, recipe, kind, target="shared-test"):
    """Check resolved recording fields before reserving or uploading any input."""
    from particula.remote.tests.admission_test import MATRIX, WATER, water_box

    job = json.loads(recipe.read_text())
    doc = json.loads(WATER if kind == "simulation" else MATRIX)
    source = recipe.parent / "files" / job["recipe"]["file"]
    aerosol = recipe.parent / "files" / job["inputs"]["aerosol"]["file"]
    aerosol.unlink()
    save_aerosol(water_box(), aerosol)
    job["inputs"]["aerosol"] = spec(aerosol, "aerosol")
    if kind == "sweep":
        job["kind"] = "sweep"
    opts = {"target": target, "job": recipe}

    def write(fields):
        doc.get("base", doc)["observations"]["fields"] = fields
        source.write_text(json.dumps(doc))
        job["recipe"] = spec(source, kind)
        recipe.write_text(json.dumps(job))

    write(["number_density"])
    proposal = client.request("validate", **opts)["result"]
    assert client.request("plan", **opts)["error"]["code"] == "invalid"
    result = client.request(
        "upload", **opts, plan_sha256=proposal["plan_sha256"]
    )
    assert result["error"]["code"] == "invalid"
    assert not (client.root / target / "client.sqlite").exists()
    with closing(
        sqlite3.connect(client.root / target / "service.sqlite")
    ) as db:
        for table in ("uploads", "submissions", "runs"):
            assert not db.execute("SELECT 1 FROM " + table).fetchone()  # noqa: S608
    write(["gas_concentration", "particle_population", "particle_masses"])
    cases = client.request("plan", **opts)["result"]["cases"]
    assert len(cases) == (1 if kind == "simulation" else 2)
    assert all("volume" in case["fields"] for case in cases)
