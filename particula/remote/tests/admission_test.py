"""Drive the restricted SSH command directly, without ComputeClient."""

import base64
import hashlib
import io
import json
import sqlite3
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy

import pytest

from particula.recipes import expand_sweep, resolve_simulation, save_aerosol
from particula.recipes.tests.brownian_test import RECIPE, _initial
from particula.recipes.tests.isothermal_test import WATER, water_box
from particula.recipes.tests.sweep_test import MATRIX, brownian
from particula.remote._admission import service, storage
from particula.remote._admission.service import RestrictedCommand, Scope

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux parser")
COMMAND = "particula-admission-v1"


def encode(value):
    """Encode the documented canonical request independently of the client."""
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    """Hash the exact wire bytes."""
    return hashlib.sha256(data).hexdigest()


def declaration(data, kind):
    """Describe a single typed source."""
    return {"type": kind, "sha256": sha(data), "bytes": len(data)}


@pytest.fixture
def bundle(tmp_path):
    """Build file-free metadata for the tutorial aerosol."""
    path = tmp_path / "input"
    save_aerosol(_initial(0.25), path)
    data = {"recipe": RECIPE, "aerosol": path.read_bytes()}
    return {
        "kind": "recipe",
        "schema_version": "1",
        "submission_id": "first",
        "resources": {
            "cpus": 1,
            "walltime_s": 60,
            "memory_mib": 1024,
            "backend": "numpy",
        },
        "outputs": ["history.analysis", "summary.json"],
        "inputs": {"aerosol": declaration(data["aerosol"], "aerosol")},
        "recipe": declaration(RECIPE, "simulation"),
    }, data


@pytest.fixture
def command(tmp_path, monkeypatch):
    """Give synthetic channels separate identities and disable real providers."""
    monkeypatch.setenv("PATH", "")
    real = subprocess.run

    def limited(argv, **kwargs):
        assert argv[:4] == [sys.executable, "-I", "-B", "-c"]
        assert "RLIMIT_CPU" in argv[4] and "RLIMIT_AS" in argv[4]
        assert "import _parse" in argv[4] and "runner" not in argv[4]
        assert kwargs["timeout"] == 15 and "PATH" not in kwargs["env"]
        return real(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", limited)

    def forbidden(*args, **kwargs):
        pytest.fail("Cannot execute a study or access a scheduler")

    for target in (
        "particula.recipes.run_simulation",
        "particula.recipes.run_analysis",
        "particula.remote._local._launch",
        "particula.remote._worker.dispatch",
        "particula.remote._slurm.dispatch",
        "particula.remote._ssh.dispatch",
    ):
        monkeypatch.setattr(target, forbidden)
    return RestrictedCommand(
        tmp_path / "server.sqlite",
        "lab",
        {
            "one": Scope("alice"),
            "two": Scope("bob"),
            "reader": Scope("alice", frozenset({"capabilities", "status"})),
        },
    )


def wire(command, frame, user="one", original=COMMAND):
    """Exchange one frame over binary streams."""
    output = io.BytesIO()
    command.serve(user, original, io.BytesIO(frame), output)
    assert len(output.getvalue()) <= 65536
    return json.loads(output.getvalue())


def call(command, op, user="one", error=None, **args):
    """Require the fixed envelope and sanitized failures."""
    frame = (
        encode({"schema_version": "1", "operation": op, "args": args}) + b"\n"
    )
    response = wire(command, frame, user)
    assert response["ok"] == (error is None), response
    if error:
        assert response["error"] == {
            "code": error,
            "message": "Command refused",
        }
        return None
    return response["result"]


def approval(command, job, user="one"):
    """Use the authenticated preflight digest as the test approval."""
    proposal = call(command, "validate", user, job=job)
    return {"job": job, "plan_sha256": proposal["plan_sha256"]}


def send(command, approved, role, data, user="one", error=None):
    """Stage a single input with the wire operations."""
    start = call(command, "begin", user, **approved, role=role)
    uid = start["upload_id"]
    for offset in range(start["offset"], len(data), 16384):
        chunk = base64.b64encode(data[offset : offset + 16384]).decode()
        call(command, "chunk", user, upload_id=uid, offset=offset, data=chunk)
    result = call(command, "finish", user, upload_id=uid, error=error)
    if result:
        assert result["sha256"] == sha(data)
        return result["artifact_id"]


def bound(approved, bindings):
    """Compute the binding digest without the client."""
    return {
        **approved,
        "bindings": bindings,
        "request_sha256": sha(encode([approved["plan_sha256"], bindings])),
    }


def stage(command, bundle, user="one"):
    """Return a submission request with all inputs staged."""
    job, data = bundle
    approved = approval(command, job, user)
    return bound(
        approved,
        {
            role: send(command, approved, role, value, user)
            for role, value in data.items()
        },
    )


def test_channel_and_wire(command, bundle):
    """Reject unscoped operations, forged metadata and malformed framing."""
    job, _ = bundle
    for frame in (
        b"{}\n",
        b"0" * 65536 + b"\n",
        b'{"args":{},"args":{}}\n',
        b"{}\n{}\n",
        b"\xff\n",
        b"[]",
        b"[NaN]\n",
    ):
        assert not wire(command, frame)["ok"]
    assert not wire(command, b"{}\n", original=COMMAND + " --help")["ok"]
    call(command, "capabilities", "unmapped", "denied")
    call(command, "submit", "reader", "denied")
    assert call(command, "capabilities", "reader")["supported"] == [
        "capabilities",
        "status",
    ]
    for op in ("serve", "retry", "execute", "ssh", "custom"):
        call(command, op, error="unsupported")
    for extra in (
        {"owner": "bob"},
        {"options": "--secret"},
        {"kind": "script"},
        {"arguments": []},
        {"path": "../files"},
        {"package": "wheel"},
        {"outputs": ["/absolute/output"]},
        {"schema_version": 2},
        {"inputs": {"other": job["recipe"]}},
    ):
        call(command, "validate", job={**job, **extra}, error="invalid")
    for extra in (
        {"cpus": True},
        {"backend": "cuda"},
        {"walltime_s": 301},
        {"memory_mib": 1025},
        {"backend": "python"},
    ):
        call(
            command,
            "validate",
            job={**job, "resources": {**job["resources"], **extra}},
            error="invalid",
        )
    for extra in (
        {"bytes": 65537},
        {"sha256": "g" * 64},
        {"type": "pickle"},
        {"file": "abc"},
    ):
        call(
            command,
            "validate",
            job={**job, "recipe": {**job["recipe"], **extra}},
            error="invalid",
        )
    with closing(sqlite3.connect(command.database)) as db:
        events = db.execute("SELECT * FROM audit").fetchall()
        assert any(row[1:] == ("alice", "submit", "denied") for row in events)
        assert "secret" not in str(events)
        assert not db.execute("SELECT * FROM uploads").fetchall()


def test_unavailable_store(command):
    """Return one sanitized refusal even when the audit store cannot open."""
    command.database = command.database / "absent" / "private.sqlite"
    frame = b'{"schema_version":"1","operation":"capabilities","args":{}}\n'
    assert wire(command, frame) == {
        "schema_version": "1",
        "operation": "capabilities",
        "ok": False,
        "error": {"code": "unavailable", "message": "Command refused"},
    }


def test_refusal_audit_failure(command):
    """Keep the original denial when a connected store rejects audit writes."""
    call(command, "capabilities")
    with closing(sqlite3.connect(command.database)) as db, db:
        db.execute("""CREATE TRIGGER refuse BEFORE INSERT ON audit
                      BEGIN SELECT RAISE(ABORT, 'private diagnostic'); END""")
    frame = b'{"schema_version":"1","operation":"runs","args":{}}\n'
    assert wire(command, frame, "reader") == {
        "schema_version": "1",
        "operation": "runs",
        "ok": False,
        "error": {"code": "denied", "message": "Command refused"},
    }


def test_failed_audit_rolls_back(command, bundle, monkeypatch):
    """A failed success audit rolls back even if refusal logging fails too."""
    approved = approval(command, bundle[0])

    def unavailable(*args):
        raise sqlite3.OperationalError("private diagnostic")

    monkeypatch.setattr(service, "_audit", unavailable)
    call(command, "begin", role="recipe", **approved, error="unavailable")
    with closing(sqlite3.connect(command.database)) as db:
        assert not db.execute("SELECT * FROM uploads").fetchall()
        assert db.execute("SELECT operation,outcome FROM audit").fetchall() == [
            ("validate", "ok")
        ]


def test_failed_initialization_closes_connection(command, monkeypatch):
    """Close every open handle when schema initialization fails."""
    opened = []
    connect = sqlite3.connect

    class BrokenSchema(sqlite3.Connection):
        def executescript(self, *args):
            opened.append(self)
            raise sqlite3.OperationalError("private schema diagnostic")

    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *a, **kw: connect(*a, **kw, factory=BrokenSchema),
    )
    call(command, "capabilities", error="unavailable")
    assert opened
    for db in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            db.execute("SELECT 1")


def test_partial_transfer(command, bundle, monkeypatch):
    """Resume from acknowledged offsets and expire abandoned partial bytes."""
    job, data = bundle
    approved = approval(command, job)
    call(
        command,
        "begin",
        job=job,
        role="recipe",
        plan_sha256="0" * 64,
        error="stale_plan",
    )
    start = call(command, "begin", **approved, role="recipe")
    uid = start["upload_id"]
    call(command, "chunk", upload_id=uid, offset=0, data="!!!", error="invalid")
    call(
        command,
        "chunk",
        upload_id=uid,
        offset=0,
        data=base64.b64encode(b"x" * 16385).decode(),
        error="invalid",
    )
    call(
        command,
        "chunk",
        upload_id=uid,
        offset=0,
        data=base64.b64encode(RECIPE[:3]).decode(),
    )
    assert call(command, "begin", **approved, role="recipe") == {
        **start,
        "offset": 3,
    }
    call(command, "finish", upload_id=uid, error="input_changed")
    call(command, "finish", "two", "expired", upload_id=uid)
    assert call(command, "artifacts") == {"artifacts": []}
    future = service.time.time() + 601
    monkeypatch.setattr(service.time, "time", lambda: future)
    call(command, "finish", upload_id=uid, error="expired")
    new = call(command, "begin", **approved, role="recipe")
    assert new["upload_id"] != uid and new["offset"] == 0
    artifact = send(command, approved, "recipe", data["recipe"])
    assert send(command, approved, "recipe", RECIPE) == artifact
    call(
        command,
        "chunk",
        upload_id=new["upload_id"],
        offset=0,
        data="QQ==",
        error="invalid",
    )
    send(
        command,
        approved,
        "aerosol",
        b"x" * len(data["aerosol"]),
        error="input_changed",
    )
    assert len(call(command, "artifacts")["artifacts"]) == 1


def test_retained_plan_blocks_begin(command, bundle):
    """Resume a partial transfer, then reject conflicting plans before quota."""
    job, data = bundle
    approved = approval(command, job)
    start = call(command, "begin", **approved, role="recipe")
    call(
        command,
        "chunk",
        upload_id=start["upload_id"],
        offset=0,
        data=base64.b64encode(RECIPE[:3]).decode(),
    )
    request = stage(command, bundle)
    changed = deepcopy(job)
    changed["resources"]["walltime_s"] += 1
    alternate = approval(command, changed)
    pending = call(command, "begin", **alternate, role="aerosol")
    ready = call(command, "begin", **alternate, role="recipe")
    call(
        command,
        "chunk",
        upload_id=ready["upload_id"],
        offset=0,
        data=base64.b64encode(RECIPE).decode(),
    )
    other = approval(command, changed, "two")
    foreign = call(command, "begin", "two", **other, role="recipe")
    call(command, "submit", **request)
    call(
        command,
        "chunk",
        upload_id=pending["upload_id"],
        offset=0,
        data=base64.b64encode(data["aerosol"][:3]).decode(),
        error="expired",
    )
    call(command, "finish", upload_id=ready["upload_id"], error="expired")
    assert call(command, "begin", "two", **other, role="recipe") == foreign
    assert send(command, other, "recipe", RECIPE, "two")
    for role in data:
        call(command, "begin", **alternate, role=role, error="conflict")
        assert (
            send(command, approved, role, data[role])
            == request["bindings"][role]
        )
    with closing(sqlite3.connect(command.database)) as db:
        assert db.execute(
            "SELECT count(*),sum(size) FROM uploads WHERE owner='alice'"
        ).fetchone() == (2, sum(map(len, data.values())))


def test_atomic_handoff_and_grants(command, bundle, monkeypatch):
    """Serialize concurrent replays and exercise per-operation ACLs."""
    request = stage(command, bundle)
    count = []
    record = storage.record_double

    def observe(*args):
        count.append(1)
        record(*args)

    monkeypatch.setattr(storage, "record_double", observe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: call(command, "submit", **request), range(2))
        )
    assert (
        results[0]
        == results[1]
        == call(command, "lookup", submission_id="first")
    )
    assert count == [1]
    (run,) = results[0]["runs"]
    assert run["state"] == "admitted" and run["execution"] is False
    assert run["case"]["pair_steps"] == 2250000
    assert run["case"]["rows"] == 11
    ref = {k: run[k] for k in ("run_id", "attempt")}
    assert call(command, "status", "reader", **ref) == run
    assert call(command, "runs", "two") == {"runs": []}
    assert call(command, "artifacts", "two") == {"artifacts": []}
    call(command, "lookup", "two", "not_found", submission_id="first")
    call(command, "logs", **ref, limit=4097, error="invalid")
    assert len(call(command, "logs", **ref, limit=3)["text"]) == 3
    file = call(command, "outputs", **ref)["files"][0]
    fetch = {
        **ref,
        "artifact_id": file["artifact_id"],
        "sha256": file["sha256"],
        "offset": 0,
    }
    call(
        command, "fetch", **{**fetch, "artifact_id": "0" * 32}, error="invalid"
    )
    for op, args in (
        ("status", ref),
        ("outputs", ref),
        ("logs", {**ref, "limit": 32}),
        ("fetch", fetch),
        ("cancel", ref),
    ):
        call(command, op, "two", "denied", **args)
    call(
        command, "fetch", **{**fetch, "sha256": "0" * 64}, error="input_changed"
    )
    command.principals["two"] = Scope(
        "bob", grants=frozenset({("status", run["run_id"])})
    )
    assert call(command, "status", "two", **ref) == run
    call(command, "cancel", "two", "denied", **ref)
    call(command, "outputs", "two", "denied", **ref)
    changed = bound(
        approval(command, bundle[0]),
        {**request["bindings"], "recipe": "0" * 32},
    )
    call(command, "submit", **changed, error="conflict")
    assert call(command, "cancel", **ref)["state"] == "cancelled"
    assert call(command, "submit", **request)["runs"][0]["state"] == "cancelled"
    assert count == [1]


def test_foreign_binding_and_recheck(command, bundle, monkeypatch):
    """Recheck ownership, grants and stored bytes before handoff."""
    request = stage(command, bundle)
    job, _ = bundle
    approved = approval(command, job, "two")
    other = bound(approved, request["bindings"])
    call(command, "submit", "two", "denied", **other)
    grant = Scope(
        "bob",
        grants=frozenset(("bind", k) for k in request["bindings"].values()),
    )
    command.principals["two"] = grant
    resolve = service.estimate

    def revoke(*args):
        result = resolve(*args)
        command.principals["two"] = Scope("bob")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(service, "estimate", revoke)
        call(command, "submit", "two", "input_changed", **other)
    assert not call(command, "runs", "two")["runs"]
    command.principals["two"] = grant
    # A previously published local artifact must survive admission using
    # a granted ID, but cannot replace that ID on a retry.
    published = send(command, approved, "recipe", RECIPE, "two")
    handle = call(command, "begin", "two", **approved, role="recipe")
    assert call(command, "submit", "two", **other)["runs"][0]["owner"] == "bob"
    call(command, "begin", "two", "conflict", **approved, role="recipe")
    assert (
        call(command, "finish", "two", upload_id=handle["upload_id"])[
            "artifact_id"
        ]
        == published
    )
    with closing(sqlite3.connect(command.database)) as db, db:
        db.execute(
            "UPDATE uploads SET data=? WHERE role='recipe' AND owner='alice'",
            (b"x" * len(RECIPE),),
        )
    call(command, "submit", **request, error="input_changed")
    assert not call(command, "runs")["runs"]


def test_quota(command, bundle):
    """Reserve declared space before accepting even the first byte."""
    job, _ = bundle
    job["inputs"]["aerosol"]["bytes"] = 1024**2
    for i in range(4):
        job["submission_id"] = f"input-{i}"
        # Reserving an entire last MiB leaves no space for the recipe.
        if i == 3:
            job["inputs"]["aerosol"]["bytes"] -= len(RECIPE)
        call(command, "begin", **approval(command, job), role="aerosol")
    job["submission_id"] = "extra"
    call(command, "validate", job=job, error="quota")
    assert approval(command, job, "two")


@pytest.mark.parametrize(
    "invalid",
    [
        "operation",
        "parameter",
        "mode",
        "steps",
        "rows",
        "duplicate",
        "unbounded",
        "units",
        "script",
    ],
)
def test_reject_nested_documents(command, bundle, invalid):
    """Validate the entire matrix including the base and each nested slot."""
    job, _ = bundle
    matrix = brownian()
    base = matrix["base"]
    if invalid == "operation":
        base["processes"][0]["operation"] = "custom.factory"
    if invalid == "parameter":
        base["processes"][0]["parameters"]["plugin"] = "unsupported"
    if invalid == "mode":
        base["execution_mode"] = "warp_prepared"
    if invalid == "steps":
        matrix["rows"][0]["steps"] = 10001
    if invalid == "rows":
        base["observations"]["every_steps"] = 1
        matrix["rows"][0]["steps"] = 4096
    if invalid == "duplicate":
        matrix["rows"] *= 2
    if invalid == "unbounded":
        matrix["rows"] = [
            {**matrix["rows"][0], "steps": i + 1} for i in range(9)
        ]
    if invalid == "units":
        matrix["rows"][0]["time_step_units"] = "h"
    if invalid == "script":
        matrix["rows"][0]["script"] = "run.py"
    source = encode(matrix)
    job.update(kind="sweep", recipe=declaration(source, "sweep"))
    send(command, approval(command, job), "recipe", source, error="invalid")
    assert not call(command, "artifacts")["artifacts"]


@pytest.mark.parametrize(
    "bad", ["extra", "expanded", "shape", "dtype", "pickle"]
)
def test_archive_limits(command, bundle, bad):
    """Refuse unsafe encodings, array layouts and expansion before publication."""
    job, data = bundle
    buffer = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data["aerosol"])) as source,
        zipfile.ZipFile(
            buffer, "w", compression=zipfile.ZIP_DEFLATED
        ) as target,
    ):
        for filename in source.namelist():
            raw = source.read(filename)
            if filename == "manifest.json" and bad in ("shape", "dtype"):
                manifest = json.loads(raw)
                manifest["arrays"]["population"][bad] = (
                    [1, 2] if bad == "shape" else "|O"
                )
                raw = encode(manifest)
            if filename == "arrays/1.npy" and bad == "expanded":
                raw = b"0" * 1048577
            target.writestr(filename, raw)
        if bad == "extra":
            target.writestr("../extra", b"data")
    archive = b"\x80\x04" if bad == "pickle" else buffer.getvalue()
    job["inputs"]["aerosol"] = declaration(archive, "aerosol")
    send(command, approval(command, job), "aerosol", archive, error="invalid")
    assert not call(command, "artifacts")["artifacts"]


@pytest.mark.parametrize("kind", ["simulation", "sweep"])
def test_isothermal_gas_labels(command, bundle, kind):
    """Apply public-label policy at finish even without the aerosol bytes."""
    job, _ = bundle
    document = json.loads(WATER if kind == "simulation" else MATRIX)
    base = document["base"] if kind == "sweep" else document
    base["processes"][0]["parameters"]["gas_names"][0] = "token_carrier"
    data = encode(document)
    job["recipe"] = declaration(data, kind)
    if kind == "sweep":
        job["kind"] = "sweep"
    send(command, approval(command, job), "recipe", data, error="invalid")
    assert not call(command, "artifacts")["artifacts"]


def test_pair_memory(command, bundle, tmp_path):
    """Exceed memory with dense matrices while staying under the work cap."""
    job, data = bundle
    save_aerosol(_initial(0.25, 800), tmp_path / "large")
    data["aerosol"] = (tmp_path / "large").read_bytes()
    job["inputs"]["aerosol"] = declaration(data["aerosol"], "aerosol")
    job["resources"]["memory_mib"] = 64
    assert 800**2 * 128 > 64 * 1024**2 and 800**2 * 100 < 100000000
    call(command, "submit", **stage(command, bundle), error="quota")
    assert not call(command, "runs")["runs"]


def test_history_memory(command, bundle, tmp_path):
    """Charge concurrent history buffers for 901 rows and 1,024 water bins."""
    job, data = bundle
    water = water_box()
    water.particles = _initial(0.25, 1024).particles
    path = tmp_path / "water"
    save_aerosol(water, path)
    config = json.loads(WATER)
    config["integration"]["steps"] = 900
    config["observations"]["every_steps"] = 1
    data.update(recipe=encode(config), aerosol=path.read_bytes())
    job["inputs"]["aerosol"] = declaration(data["aerosol"], "aerosol")
    job["recipe"] = declaration(data["recipe"], "simulation")
    resolved = resolve_simulation(data["recipe"], aerosol=path)
    expected = 8 * resolved.state_bytes + 5 * resolved.output_bytes
    assert 70 * 1024**2 < expected <= 71 * 1024**2
    job["resources"]["memory_mib"] = 64
    request = stage(command, bundle)
    call(command, "submit", **request, error="quota")
    job["resources"]["memory_mib"] = 71
    accepted = bound(approval(command, job), request["bindings"])
    (run,) = call(command, "submit", **accepted)["runs"]
    assert run["case"]["memory_bytes"] == expected


def test_replaced_sweep_schedule(command, bundle, tmp_path):
    """Validate the base structurally and charge only the actual schedules."""
    job, data = bundle
    matrix = brownian()
    matrix["base"]["integration"]["steps"] = 20000
    matrix["base"]["observations"]["every_steps"] = 1
    matrix["rows"].append({**matrix["rows"][0], "steps": 50})
    data["recipe"] = encode(matrix)
    job.update(kind="sweep", recipe=declaration(data["recipe"], "sweep"))
    expanded = expand_sweep(data["recipe"], aerosol=tmp_path / "input")
    runs = call(command, "submit", **stage(command, bundle))["runs"]
    assert [r["case"]["case_id"] for r in runs] == [
        case.case_id for case in expanded.cases
    ]
    assert [r["case"]["substeps"] for r in runs] == [100, 50]
    assert [r["case"]["rows"] for r in runs] == [101, 51]


def test_aggregate_and_valid_water_sweep(command, bundle, tmp_path):
    """Reserve each case once and reject excessive combined work atomically."""
    job, data = bundle
    save_aerosol(water_box(), tmp_path / "water")
    data.update(recipe=MATRIX, aerosol=(tmp_path / "water").read_bytes())
    job["inputs"]["aerosol"] = declaration(data["aerosol"], "aerosol")
    job.update(kind="sweep", recipe=declaration(MATRIX, "sweep"))
    request = stage(command, bundle)
    runs = call(command, "submit", **request)["runs"]
    assert len({run["case"]["case_id"] for run in runs}) == 2
    assert len({run["run_id"] for run in runs}) == 2
    assert all(run["case"]["pair_steps"] == 0 for run in runs)
    matrix = json.loads(MATRIX)
    for row in matrix["rows"]:
        row["steps"] = 6000
    data["recipe"] = encode(matrix)
    job.update(
        submission_id="total", recipe=declaration(data["recipe"], "sweep")
    )
    call(command, "submit", **stage(command, bundle), error="quota")
    assert len(call(command, "runs")["runs"]) == 2


def test_parent_binding(command, bundle):
    """Require the same accessible simulation, attempt, digest and time row."""
    job, _ = bundle
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    ref = {k: run[k] for k in ("run_id", "attempt")}
    history = call(command, "outputs", **ref)["files"][0]
    child = {
        **job,
        "kind": "analysis",
        "submission_id": "child",
        "inputs": {},
        "parent": {**ref, "sha256": history["sha256"]},
        "outputs": ["histogram.json"],
    }
    recipe = {
        "schema_version": "1",
        "kind": "analysis",
        "operation": "size.histogram",
        "version": "1",
        "radius_edges": [0, 1e-6],
        "radius_units": "m",
        "time_row": 10,
        "parent_sha256": history["sha256"],
    }
    content = encode(recipe)
    child["recipe"] = declaration(content, "analysis")
    call(command, "validate", "two", "denied", job=child)
    wrong = deepcopy(child)
    wrong["parent"]["attempt"] = "0" * 32
    call(command, "validate", job=wrong, error="denied")
    wrong = deepcopy(child)
    wrong["parent"]["sha256"] = "0" * 64
    call(command, "validate", job=wrong, error="input_changed")
    for change in ({"parent_sha256": "0" * 64}, {"time_row": 11}):
        bad = encode({**recipe, **change})
        request = stage(
            command,
            (
                {**child, "recipe": declaration(bad, "analysis")},
                {"recipe": bad},
            ),
        )
        call(command, "analyze", **request, error="invalid")
    command.principals["two"] = Scope(
        "bob", grants=frozenset({("parent", run["run_id"])})
    )
    child["resources"]["memory_mib"] = 336
    request = stage(command, (deepcopy(child), {"recipe": content}), "two")
    call(command, "analyze", "two", "quota", **request)
    changed = approval(command, request["job"], "two")
    child["resources"]["memory_mib"] = 337
    approved = approval(command, child, "two")
    request = stage(command, (child, {"recipe": content}), "two")
    command.principals["two"] = Scope("bob")
    call(command, "analyze", "two", "denied", **request)
    command.principals["two"] = Scope(
        "bob", grants=frozenset({("parent", run["run_id"])})
    )
    admitted = call(command, "analyze", "two", **request)
    assert admitted["runs"][0]["synthetic"]
    assert admitted["runs"][0]["case"]["memory_bytes"] == 337 * 1024**2
    fresh = approval(command, {**child, "submission_id": "fresh"}, "two")
    call(command, "cancel", **ref)
    artifacts = call(command, "artifacts", "two")
    assert (
        send(command, approved, "recipe", content, "two")
        == request["bindings"]["recipe"]
    )
    call(command, "begin", "two", "conflict", **changed, role="recipe")
    call(command, "begin", "two", "input_changed", **fresh, role="recipe")
    assert call(command, "artifacts", "two") == artifacts
    assert call(command, "analyze", "two", **request) == admitted
    assert call(command, "lookup", "two", submission_id="child") == admitted
    call(
        command,
        "analyze",
        "two",
        "input_changed",
        **bound(fresh, request["bindings"]),
    )
    call(
        command,
        "analyze",
        "two",
        "conflict",
        **{**request, "request_sha256": "0" * 64},
    )
    command.principals["two"] = Scope("bob")
    call(command, "begin", "two", "denied", **approved, role="recipe")
    call(command, "analyze", "two", "denied", **request)
    assert len(call(command, "runs", "two")["runs"]) == 1


def test_bypass_preflight_and_change_policy(command, bundle, monkeypatch):
    """Apply installed rules to raw submit even with valid staged IDs."""
    from particula.remote._admission import contract

    request = stage(command, bundle)
    for change in (
        {"kind": "script"},
        {"owner": "bob"},
        {"trust_script": True},
        {"inputs": {}},
        {"template": "batch.sh"},
    ):
        forged = {**request, "job": {**request["job"], **change}}
        call(command, "submit", error="invalid", **forged)
    changed = {
        **request["job"],
        "resources": {**request["job"]["resources"], "cpus": 2},
    }
    call(command, "submit", error="invalid", **{**request, "job": changed})
    monkeypatch.setattr(contract, "_code_identity", lambda: "f" * 64)
    call(command, "submit", error="stale_plan", **request)
    assert not call(command, "runs")["runs"]


def test_run_quota_is_atomic(command, bundle):
    """Reject a whole matrix when only a single reservation remains."""
    job, data = bundle
    matrix = brownian()
    matrix["rows"] = [{**matrix["rows"][0], "steps": i + 1} for i in range(8)]
    job["kind"] = "sweep"
    for n in (8, 7, 2):
        data["recipe"] = encode({**matrix, "rows": matrix["rows"][:n]})
        job.update(
            recipe=declaration(data["recipe"], "sweep"),
            submission_id=f"batch-{n}",
        )
        request = stage(command, bundle)
        call(command, "submit", **request, error="quota" if n == 2 else None)
    assert len(call(command, "runs")["runs"]) == 15
    assert not call(command, "runs", "two")["runs"]


def test_refuse_unregistered_analysis(command, bundle):
    """Exercise the analysis parser independently of simulation schemas."""
    job, _ = bundle
    (run,) = call(command, "submit", **stage(command, bundle))["runs"]
    ref = {key: run[key] for key in ("run_id", "attempt")}
    history = call(command, "outputs", **ref)["files"][0]
    data = encode(
        {
            "kind": "analysis",
            "schema_version": "1",
            "version": "1",
            "operation": "custom.histogram",
            "parent_sha256": history["sha256"],
            "radius_units": "m",
            "time_row": 0,
            "radius_edges": [0, 1e-6],
        }
    )
    job.update(
        kind="analysis",
        inputs={},
        outputs=["histogram.json"],
        recipe=declaration(data, "analysis"),
        submission_id="bad-child",
        parent={**ref, "sha256": history["sha256"]},
    )
    send(command, approval(command, job), "recipe", data, error="invalid")
    assert len(call(command, "runs")["runs"]) == 1


@pytest.mark.parametrize("kind", ["simulation", "sweep"])
def test_incomplete_water(command, bundle, kind):
    """Refuse incomplete water observations at finish before binding any case."""
    job, _ = bundle
    doc = json.loads(WATER if kind == "simulation" else MATRIX)
    doc.get("base", doc)["observations"]["fields"] = ["number_density"]
    data = encode(doc)
    job["recipe"] = declaration(data, kind)
    if kind == "sweep":
        job["kind"] = "sweep"
    send(command, approval(command, job), "recipe", data, error="invalid")
    assert not call(command, "artifacts")["artifacts"]
    assert not call(command, "runs")["runs"]
