"""Qualify the installed local queue through the restricted streams."""

import base64
import io
import json
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np
import pytest

from particula.execution.analysis_io import load_analysis
from particula.recipes import run_simulation
from particula.recipes.tests.brownian_test import _direct, _initial
from particula.remote import _queue
from particula.remote._admission import isolation, scheduler, storage
from particula.remote._admission.service import RestrictedCommand, Scope
from particula.remote._records import ComputeError
from particula.remote.tests import admission_test as raw
from particula.remote.tests.admission_test import (
    approval,
    bound,
    call,
    declaration,
    encode,
    sha,
    stage,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("PARTICULA_SHARED_QUALIFY") != "1",
    reason="Opt in from the dedicated installed Linux CPU environment",
)
bundle = raw.bundle


@pytest.fixture
def command(tmp_path):
    """Use two synthetic transport mappings and a fresh local service."""
    folder = tmp_path / "isolated"
    folder.mkdir(mode=0o700)
    return RestrictedCommand(
        folder / "service.sqlite",
        "lab",
        {
            "one": Scope("alice"),
            "two": Scope("bob"),
            "reader": Scope("alice", frozenset({"capabilities", "status"})),
        },
        isolated=True,
    )


def _ref(run):
    return {k: run[k] for k in ("run_id", "attempt")}


def _download(command, ref, file, user):
    data = bytearray()
    while len(data) < file["bytes"]:
        frame = call(
            command,
            "fetch",
            user,
            **ref,
            artifact_id=file["artifact_id"],
            sha256=file["sha256"],
            offset=len(data),
        )
        assert frame["offset"] == len(data)
        block = base64.b64decode(frame["data"], validate=True)
        assert 0 < len(block) <= 16384
        data.extend(block)
    assert len(data) == file["bytes"] and sha(data) == file["sha256"]
    return bytes(data)


def test_independent_enclosure(monkeypatch):
    """Probe fresh caches, disk, time, memory, environment and device policy."""
    monkeypatch.setenv("PARTICULA_TEST_SENTINEL", "not-in-runner")
    assert isolation.qualify()["device"] == "cpu"
    for memory, seconds in ((32, 15), (512, 0.1)):
        token = uuid4().hex
        with pytest.raises(ComputeError) as caught:
            isolation.invoke(
                token, "probe", {"control": b"hello"}, memory, seconds
            )
        assert caught.value.code in {"timeout", "unavailable"}
        assert isolation.vacant(token)
    assert isolation.qualify()["tasks"] == 16


def check_histogram(report, counts, masses):
    """Integrate the direct final counts using spherical radii and box volume."""
    assert report["time_row"] == 10 and report["time_s"] == 10
    assert report["radius_edges_m"] == [0, 1e-7, 2e-5]
    radii = np.cbrt(3 * masses[-1, 0, :, 0] / (4 * np.pi * 1000))
    final = counts[-1, 0] / 0.25
    expected = [
        final[(radii >= 0) & (radii < 1e-7)].sum(),
        final[(radii >= 1e-7) & (radii <= 2e-5)].sum(),
    ]
    np.testing.assert_allclose(
        report["number_density_m3"], expected, rtol=1e-14, atol=0
    )


def test_science_and_grants(command, bundle):
    """Reopen the isolated archive and compare a granted histogram to counts."""
    request = stage(command, bundle)
    before = call(command, "submit", **request)
    assert call(command, "submit", **request) == before
    (run,) = before["runs"]
    assert run["state"] == "queued"
    ref = _ref(run)
    call(command, "lookup", "two", "not_found", submission_id="first")
    assert scheduler.drain(command) == {"processed": 1, "uncertain": 0}
    status = call(command, "status", **ref)
    assert status["state"] == "succeeded", status
    assert status["receipt"]["checks"] == {
        "observations": True,
        "provenance": True,
        "declared_outputs": True,
    }
    outputs = call(command, "outputs", **ref)
    assert sha(encode(outputs["files"])) == status["receipt"]["manifest_sha256"]
    history = outputs["files"][0]
    for op, opts in (
        ("status", {}),
        ("outputs", {}),
        ("cancel", {}),
        ("logs", {"limit": 16}),
        (
            "fetch",
            {
                "artifact_id": history["artifact_id"],
                "sha256": history["sha256"],
                "offset": 0,
            },
        ),
    ):
        call(command, op, "two", "denied", **ref, **opts)
    result = load_analysis(io.BytesIO(_download(command, ref, history, "one")))
    arrays = result.arrays
    counts, masses = _direct(_initial(0.25))
    np.testing.assert_array_equal(arrays["particle_population"], counts)
    np.testing.assert_array_equal(arrays["particle_masses"], masses)
    np.testing.assert_array_equal(arrays["time"], np.arange(11))
    np.testing.assert_array_equal(arrays["volume"], 0.25)
    density = counts.sum(axis=-1) / 0.25
    mass = (counts * masses[..., 0]).sum(axis=-1) / 0.25
    assert np.max(abs(mass / mass[0] - 1)) < 3.3e-6
    assert 7e-5 < 1 - density[-1, 0] / density[0, 0] < 7.3e-5
    recipe = {
        "schema_version": "1",
        "kind": "analysis",
        "version": "1",
        "operation": "size.histogram",
        "time_row": 10,
        "radius_edges": [0, 1e-7, 2e-5],
        "radius_units": "m",
        "parent_sha256": history["sha256"],
    }
    data = encode(recipe)
    child = {
        **bundle[0],
        "kind": "analysis",
        "inputs": {},
        "recipe": declaration(data, "analysis"),
        "parent": {**ref, "sha256": history["sha256"]},
        "outputs": ["histogram.json"],
    }
    call(command, "validate", "two", "denied", job=child)
    command.principals["two"] = Scope(
        "bob", grants=frozenset({("parent", ref["run_id"])})
    )
    call(command, "outputs", "two", "denied", **ref)
    bad = encode({**recipe, "operation": "custom.histogram"})
    raw.send(
        command,
        approval(
            command, {**child, "recipe": declaration(bad, "analysis")}, "two"
        ),
        "recipe",
        bad,
        "two",
        error="invalid",
    )
    child_request = stage(command, (child, {"recipe": data}), "two")
    (analysis,) = call(command, "analyze", "two", **child_request)["runs"]
    assert scheduler.drain(command)["processed"] == 1
    target = _ref(analysis)
    assert call(command, "status", "two", **target)["receipt"]["checks"] == {
        "declared_outputs": True,
        "pinned_histogram": True,
    }
    (item,) = call(command, "outputs", "two", **target)["files"]
    report = json.loads(_download(command, target, item, "two"))
    check_histogram(report, counts, masses)
    assert (
        report["time_s"] == 10 and report["parent_sha256"] == history["sha256"]
    )
    np.testing.assert_allclose(
        sum(report["number_density_m3"]), density[-1, 0], rtol=1e-14, atol=0
    )
    with storage.connect(command.database) as db, db:
        db.execute(
            "DELETE FROM products WHERE attempt=? AND name='history.analysis'",
            (run["attempt"],),
        )
    call(command, "validate", "two", "input_changed", job=child)
    call(command, "outputs", error="input_changed", **ref)


def test_launch_revalidation(command, bundle):
    """Refuse revoked bindings and changed bytes even after durable admission."""
    request = stage(command, bundle)
    command.principals["two"] = Scope(
        "bob",
        grants=frozenset(("bind", v) for v in request["bindings"].values()),
    )
    other = bound(approval(command, bundle[0], "two"), request["bindings"])
    (alice,) = call(command, "submit", **request)["runs"]
    (bob,) = call(command, "submit", "two", **other)["runs"]
    command.principals["two"] = Scope("bob")
    with storage.connect(command.database) as db, db:
        db.execute(
            "UPDATE uploads SET data=? WHERE role='recipe'", (b"changed",)
        )
    assert scheduler.drain(command)["processed"] == 2
    for run, user, reason in (
        (alice, "one", "input_changed"),
        (bob, "two", "denied"),
    ):
        state = call(command, "status", user, **_ref(run))
        assert (
            state["state"] == "failed"
            and state["failure"] == reason
            and state["device"] is None
        )


def test_stop_and_continue(command, bundle):
    """Cancel the exact live attempt and let the second owner finish."""
    (alice,) = call(command, "submit", **stage(command, bundle))["runs"]
    (bob,) = call(command, "submit", "two", **stage(command, bundle, "two"))[
        "runs"
    ]
    with ThreadPoolExecutor(max_workers=1) as pool:
        drained = pool.submit(scheduler.drain, command)
        until = time.monotonic() + 40
        while call(command, "status", **_ref(alice))["state"] != "running":
            assert time.monotonic() < until and not drained.done()
            time.sleep(0.02)
        call(command, "cancel", "two", "denied", **_ref(alice))
        assert call(command, "cancel", **_ref(alice))["cancel_requested"]
        assert drained.result() == {"processed": 2, "uncertain": 0}
    assert call(command, "status", **_ref(alice))["state"] == "cancelled"
    assert call(command, "status", "two", **_ref(bob))["state"] == "succeeded"


def test_lost_dispatcher(command, bundle, monkeypatch):
    """Keep unconfirmed stops unknown and never replay an interrupted claim."""
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    with storage.connect(command.database) as db:
        row = _queue.claim(db, scheduler._POOL)
    call(command, "cancel", **_ref(run))
    real = isolation.vacant
    with monkeypatch.context() as patch:
        patch.setattr(
            isolation, "vacant", lambda t: t != row["supervisor"] and real(t)
        )
        assert scheduler.drain(command) == {"processed": 0, "uncertain": 1}
    fresh = RestrictedCommand(
        command.database, "lab", command.principals, isolated=True
    )
    status = call(fresh, "status", **_ref(run))
    assert status["state"] == "unknown" and status["cancel_requested"]
    assert scheduler.drain(fresh) == {"processed": 0, "uncertain": 0}
    assert call(fresh, "status", **_ref(run))["state"] == "cancelled"


class TestRefusals:
    """Replay P09's wire refusals on the real deployment without enqueuing."""

    @pytest.fixture(autouse=True)
    def no_jobs(self, command, monkeypatch):
        """Make even a rolled-back enqueue observable."""

        def forbidden(*args):
            pytest.fail("Rejected work reached the worker")

        monkeypatch.setattr(_queue, "enqueue", forbidden)
        yield
        with storage.connect(command.database) as db:
            assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
            assert not db.execute("SELECT 1 FROM channels").fetchone()

    test_channel_and_wire = staticmethod(raw.test_channel_and_wire)
    test_partial_transfer = staticmethod(raw.test_partial_transfer)
    test_reject_nested_documents = staticmethod(
        raw.test_reject_nested_documents
    )
    test_archive_limits = staticmethod(raw.test_archive_limits)
    test_isothermal_gas_labels = staticmethod(raw.test_isothermal_gas_labels)
    test_incomplete_water = staticmethod(raw.test_incomplete_water)
    test_pair_memory = staticmethod(raw.test_pair_memory)
    test_quota = staticmethod(raw.test_quota)
    test_bypass_preflight_and_change_policy = staticmethod(
        raw.test_bypass_preflight_and_change_policy
    )


def test_water_matrix(command, bundle, tmp_path):
    """Check both independently pinned isothermal rows and water inventories."""
    job, data = bundle
    source = tmp_path / "water"
    raw.save_aerosol(raw.water_box(), source)
    data.update(recipe=raw.MATRIX, aerosol=source.read_bytes())
    job.update(kind="sweep", recipe=declaration(data["recipe"], "sweep"))
    job["inputs"]["aerosol"] = declaration(data["aerosol"], "aerosol")
    runs = call(command, "submit", **stage(command, bundle))["runs"]
    assert len({r["case"]["case_id"] for r in runs}) == 2
    assert scheduler.drain(command) == {"processed": 2, "uncertain": 0}
    gains = []
    for run, diffusion in zip(runs, (2.5e-5, 2e-5), strict=True):
        standalone = json.loads(raw.WATER)
        standalone["processes"][0]["parameters"]["diffusion_coefficient"] = (
            diffusion
        )
        recipe = json.dumps(standalone)
        resolved = raw.resolve_simulation(recipe, aerosol=source)
        assert run["case"]["scientific_sha256"] == resolved.sha256
        expected = run_simulation(
            recipe, aerosol=source, output=tmp_path / run["attempt"]
        )
        ref = _ref(run)
        assert (
            call(command, "status", **ref)["receipt"]["checks"][
                "water_inventory"
            ]
            is True
        )
        files = call(command, "outputs", **ref)["files"]
        history = load_analysis(
            io.BytesIO(_download(command, ref, files[0], "one"))
        )
        assert history.metadata == expected.metadata
        arrays = history.arrays
        for key, values in expected.arrays.items():
            np.testing.assert_array_equal(arrays[key], values)
        np.testing.assert_array_equal(arrays["time"], np.arange(5) * 0.0005)
        np.testing.assert_array_equal(arrays["volume"], 0.25)
        liquid = np.sum(
            arrays["particle_population"][:, 0]
            * arrays["particle_masses"][:, 0, :, 0],
            axis=1,
        )
        vapor = arrays["gas_concentration"][:, 0, 1] * 0.25
        gains.append(liquid[-1] - liquid[0])
        assert np.all(np.diff(liquid) > 0) and np.all(np.diff(vapor) < 0)
        np.testing.assert_allclose(
            liquid - liquid[0], vapor[0] - vapor, rtol=1e-11, atol=0
        )
        total = liquid + vapor
        np.testing.assert_allclose(total, total[0], rtol=1e-12, atol=0)
        summary = json.loads(_download(command, ref, files[1], "one"))
        assert summary["scientific_sha256"] == resolved.sha256
        assert summary["observations"] == 5 and summary["final_time_s"] == 0.002
        np.testing.assert_allclose(
            [summary["initial_water_kg"], summary["final_water_kg"]],
            total[[0, -1]],
            rtol=1e-12,
            atol=0,
        )
        np.testing.assert_allclose(
            summary["final_water_kg"],
            summary["initial_water_kg"],
            rtol=1e-12,
            atol=0,
        )
    assert gains[0] > gains[1] > 0


def test_deadline_and_following_case(command, bundle, tmp_path, monkeypatch):
    """Exhaust a one-second attempt without losing the following reservation."""
    collect = isolation._collect
    failures = []

    def observe(child, deadline, cancel, release):
        try:
            return collect(child, deadline, cancel, release)
        except ComputeError as exc:
            if release is not None:
                failures.append((exc.code, time.monotonic() >= deadline))
            raise

    monkeypatch.setattr(isolation, "_collect", observe)
    job, data = bundle
    source = tmp_path / "large"
    raw.save_aerosol(_initial(0.25, 990), source)
    aerosol = source.read_bytes()
    timed = {
        **job,
        "resources": {**job["resources"], "walltime_s": 1},
        "inputs": {"aerosol": declaration(aerosol, "aerosol")},
    }
    request = stage(command, (timed, {**data, "aerosol": aerosol}))
    (first,) = call(command, "submit", **request)["runs"]
    (second,) = call(command, "submit", "two", **stage(command, bundle, "two"))[
        "runs"
    ]
    assert scheduler.drain(command) == {"processed": 2, "uncertain": 0}
    status = call(command, "status", **_ref(first))
    assert status["state"] == "failed"
    assert failures == [(status["failure"], True)]
    assert isinstance(status["exit_status"], int)
    assert status["exit_status"] != 0
    # A launcher already terminated at the deadline retains its own status.
    # The signal alone establishes neither a timeout nor memory exhaustion.
    if status["failure"] == "runner_exit":
        assert status["exit_status"] == -signal.SIGTERM
    else:
        assert status["failure"] in {"timeout", "unavailable"}
    log = call(command, "logs", **_ref(first), limit=128)["text"]
    assert str(status["exit_status"]) in log and status["failure"] in log
    call(command, "outputs", error="unavailable", **_ref(first))
    assert (
        call(command, "status", "two", **_ref(second))["state"] == "succeeded"
    )


def test_binding_refusals(command, bundle, monkeypatch):
    """A foreign, changed or missing binding never reaches C5."""

    def forbidden(*args):
        pytest.fail("Unexpected queue call")

    monkeypatch.setattr(_queue, "enqueue", forbidden)
    request = stage(command, bundle)
    other = bound(approval(command, bundle[0], "two"), request["bindings"])
    call(command, "submit", "two", "denied", **other)
    with storage.connect(command.database) as db, db:
        db.execute(
            "UPDATE uploads SET data=? WHERE role='recipe'", (b"changed",)
        )
    call(command, "submit", error="input_changed", **request)
    with storage.connect(command.database) as db, db:
        db.execute("DELETE FROM uploads WHERE role='recipe'")
    call(command, "submit", error="denied", **request)
    assert not call(command, "runs")["runs"]


def test_recover_without_qualification(command, bundle, monkeypatch):
    """Retire confirmed stops before a failed probe, never claim new work."""
    (first,) = call(command, "submit", **stage(command, bundle))["runs"]
    (other,) = call(command, "submit", "two", **stage(command, bundle, "two"))[
        "runs"
    ]
    with storage.connect(command.database) as db:
        row = _queue.claim(db, scheduler._POOL)
    call(command, "cancel", **_ref(first))

    def unavailable():
        raise ComputeError("unavailable", "Probe failed")

    def forbidden(*args):
        pytest.fail("Admission after a failed probe")

    monkeypatch.setattr(isolation, "qualify", unavailable)
    monkeypatch.setattr(_queue, "claim", forbidden)
    for vacant, expected in ((False, "unknown"), (True, "cancelled")):
        seen = []
        with monkeypatch.context() as patch:
            patch.setattr(
                isolation,
                "vacant",
                lambda t, log=seen, empty=vacant: log.append(t) or empty,
            )
            with pytest.raises(ComputeError, match="Probe failed"):
                scheduler.drain(command)
        assert seen == [row["supervisor"]]
        status = call(command, "status", **_ref(first))
        assert status["state"] == expected and status["cancel_requested"]
        assert (
            call(command, "status", "two", **_ref(other))["state"] == "queued"
        )


@pytest.mark.parametrize("kind", ["simulation", "sweep"])
def test_local_water_preflight(client, recipe, kind):
    """Exercise scientific preflight with the installed shared-local profile."""
    from particula.remote.tests.admission_client_test import (
        test_water_preflight,
    )

    test_water_preflight(client, recipe, kind, target="shared-local")


@pytest.mark.parametrize("step", ["sync", "commit"])
def test_publication_failure(command, bundle, monkeypatch, step):
    """A failed file sync or rolled-back metadata write cannot expose products."""
    from particula.remote._admission import products

    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    publish = products.publish

    def fail(*args):
        if step == "commit":
            publish(*args)
        raise OSError("Publication interrupted")

    monkeypatch.setattr(
        products, "_sync" if step == "sync" else "publish", fail
    )
    assert scheduler.drain(command) == {"processed": 1, "uncertain": 0}
    ref = _ref(run)
    status = call(command, "status", **ref)
    assert status["state"] == "failed" and "receipt" not in status
    call(command, "outputs", error="unavailable", **ref)
    with storage.connect(command.database) as db:
        assert not db.execute("SELECT 1 FROM products").fetchone()
        assert not db.execute("SELECT 1 FROM frames").fetchone()


def test_water_receipt(command, bundle, tmp_path):
    """Require the bound operation's inventory proof on decode and reopen."""
    from particula.remote._admission import products

    job, data = bundle
    aerosol = tmp_path / "water"
    raw.save_aerosol(raw.water_box(), aerosol)
    data.update(recipe=raw.WATER, aerosol=aerosol.read_bytes())
    job["recipe"] = declaration(raw.WATER, "simulation")
    job["inputs"]["aerosol"] = declaration(data["aerosol"], "aerosol")
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    assert scheduler.drain(command)["processed"] == 1
    fresh = RestrictedCommand(
        command.database, "lab", command.principals, isolated=True
    )
    ref = _ref(run)
    status = call(fresh, "status", **ref)
    assert status["case"]["operation"] == "condensation.isothermal"
    proof = status["receipt"]
    assert proof["checks"]["water_inventory"] is True
    files = call(fresh, "outputs", **ref)["files"]
    content = {
        item["name"]: base64.b64encode(
            _download(fresh, ref, item, "one")
        ).decode()
        for item in files
    }
    reply = {"receipt": proof, "products": content}
    assert products.decode(run, encode(reply))[1] == proof
    for incorrect in (False, None):
        if incorrect is None:
            del proof["checks"]["water_inventory"]
        else:
            proof["checks"]["water_inventory"] = incorrect
        with pytest.raises(ComputeError, match="Invalid runner evidence"):
            products.decode(run, encode(reply))
        with storage.connect(command.database) as db, db:
            db.execute(
                "UPDATE runs SET record=? WHERE attempt=?",
                (encode(status), run["attempt"]),
            )
        call(fresh, "outputs", error="input_changed", **ref)
        call(
            fresh,
            "fetch",
            error="input_changed",
            **ref,
            artifact_id=files[1]["artifact_id"],
            sha256=files[1]["sha256"],
            offset=0,
        )


def test_preflight_writer(command, bundle, monkeypatch):
    """Permit writers during parsing and refuse a changed final binding."""
    import sqlite3
    from contextlib import closing

    from particula.remote._admission import service

    inspect = storage.inspect_bytes
    estimate = service.estimate

    def inspect_free(*args):
        with closing(sqlite3.connect(command.database, timeout=0)) as db, db:
            db.execute("BEGIN IMMEDIATE")
        return inspect(*args)

    def changed(*args, **kwargs):
        cases = estimate(*args, **kwargs)
        with closing(sqlite3.connect(command.database, timeout=0)) as db, db:
            db.execute("UPDATE uploads SET data=x'00' WHERE role='recipe'")
        return cases

    monkeypatch.setattr(storage, "inspect_bytes", inspect_free)
    monkeypatch.setattr(service, "estimate", changed)
    call(command, "submit", error="input_changed", **stage(command, bundle))
    assert not call(command, "runs")["runs"]
    with storage.connect(command.database) as db:
        assert not db.execute("SELECT 1 FROM jobs").fetchone()


@pytest.mark.parametrize("broken", [False, True])
def test_late_cancel(command, bundle, monkeypatch, broken):
    """Cancellation during file sync preserves success or a separate failure."""
    from particula.remote._admission import products

    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    ref = _ref(run)
    sync = products._sync

    def late(folder):
        if folder.name == run["attempt"]:
            status = call(command, "cancel", **ref)
            assert status["state"] == "running" and status["cancel_requested"]
            if broken:
                raise OSError("unpublished fixture")
        sync(folder)

    monkeypatch.setattr(products, "_sync", late)
    assert scheduler.drain(command) == {"processed": 1, "uncertain": 0}
    status = call(command, "status", **ref)
    assert status["cancel_requested"] and status["exit_status"] == 0
    if broken:
        assert (
            status["state"] == "failed" and status["failure"] == "unavailable"
        )
        call(command, "outputs", error="unavailable", **ref)
    else:
        assert status["state"] == "succeeded" and status["failure"] is None
        assert status["receipt"]["exit_status"] == 0
        assert len(call(command, "outputs", **ref)["files"]) == 2


@pytest.mark.parametrize("released", [False, True])
def test_prior_boot(command, bundle, monkeypatch, released):
    """A prior boot retires intent or interrupts execution before reprobe."""
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    ref = _ref(run)
    with storage.connect(command.database) as db, db:
        _queue.claim(db, scheduler._POOL)
        db.execute("UPDATE jobs SET boot=?", (str(uuid4()),))
        if released:
            db.execute("UPDATE jobs SET state='running', device='cpu'")
    call(command, "cancel", **ref)

    def forbidden(*args):
        pytest.fail("Prior boot needs no live scope check or new claim")

    def unavailable():
        raise ComputeError("unavailable", "Probe failed")

    monkeypatch.setattr(isolation, "qualify", unavailable)
    monkeypatch.setattr(isolation, "vacant", forbidden)
    monkeypatch.setattr(_queue, "claim", forbidden)
    with pytest.raises(ComputeError, match="Probe failed"):
        scheduler.drain(command)
    status = call(command, "status", **ref)
    assert status["cancel_requested"]
    assert status["state"] == ("failed" if released else "cancelled")
    assert status["failure"] == ("interrupted" if released else "never_started")
    assert status["exit_status"] is None


def test_stale_runtime(command, bundle, monkeypatch):
    """A changed approved profile is distinct from a corrupted binding."""
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    profile = isolation.qualify()
    monkeypatch.setattr(
        isolation, "qualify", lambda: dict(profile, kernel="other")
    )
    assert scheduler.drain(command)["processed"] == 1
    status = call(command, "status", **_ref(run))
    assert status["failure"] == "stale_plan" and status["device"] is None


def test_publication_busy(command, bundle, monkeypatch):
    """A blocked commit cannot publish a partial success or replay execution."""
    import sqlite3
    from contextlib import closing

    from particula.remote._admission import products

    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    ref = _ref(run)
    persist = products.persist
    with closing(sqlite3.connect(command.database)) as writer:

        def block(*args):
            prepared = persist(*args)
            writer.execute("BEGIN IMMEDIATE")
            return prepared

        monkeypatch.setattr(products, "persist", block)
        with pytest.raises(sqlite3.OperationalError) as caught:
            scheduler.drain(command)
        assert storage.busy(caught.value)
        writer.rollback()
    assert call(command, "status", **ref)["state"] == "running"
    call(command, "outputs", error="unavailable", **ref)
    assert scheduler.drain(command) == {"processed": 0, "uncertain": 0}
    status = call(command, "status", **ref)
    assert status["state"] == "failed" and status["failure"] == "interrupted"
    assert "receipt" not in status


@pytest.mark.parametrize(
    ("reason", "exit_code"), [("runner_exit", 23), ("timeout", -9)]
)
def test_runner_diagnostics(command, bundle, monkeypatch, reason, exit_code):
    """Record fixed failure categories and only the observed numeric code."""
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    invoke = isolation.invoke

    def outcome(token, mode, *args, **kwargs):
        if mode == "probe":
            return invoke(token, mode, *args, **kwargs)
        kwargs["release"](lambda: None)
        raise isolation.RunnerError(reason, exit_code)

    monkeypatch.setattr(isolation, "invoke", outcome)
    assert scheduler.drain(command)["processed"] == 1
    ref = _ref(run)
    status = call(command, "status", **ref)
    assert status["state"] == "failed" and status["failure"] == reason
    assert status["exit_status"] == exit_code
    assert call(command, "logs", **ref, limit=128)["text"] == (
        f"CPU attempt failed. Exit {exit_code}. {reason}"
    )


def test_release_rechecks_before_commit(command, bundle, monkeypatch):
    """Late expiry or launcher exit must roll back the real running transition."""
    from types import SimpleNamespace

    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    profile = isolation.qualify()
    with storage.connect(command.database) as db:
        row = _queue.claim(db, scheduler._POOL)
        snapshot = scheduler._prepare(db, command, row, profile)
        for code, error in ((None, "timeout"), (23, "unavailable")):
            child = SimpleNamespace(poll=lambda status=code: status)

            def check(launcher=child):
                assert db.in_transaction
                assert (
                    db.execute("SELECT state FROM jobs").fetchone()[0]
                    == "running"
                )
                isolation._check_grant(launcher, 10)

            with monkeypatch.context() as patch:
                patch.setattr(
                    isolation, "time", SimpleNamespace(monotonic=lambda: 10.1)
                )
                with pytest.raises(ComputeError) as caught:
                    scheduler._release(
                        db, command, row, profile, snapshot, check
                    )
            assert caught.value.code == error
            status = call(command, "status", **_ref(run))
            assert status["state"] == "claimed" and status["device"] is None
