"""Installed CPU entry point. Validate the enclosure before reading any job."""

import base64
import errno
import json
import os
import socket
import sys
from dataclasses import asdict
from pathlib import Path

from particula.execution.archive import _json_bytes
from particula.recipes import expand_sweep, run_analysis, run_simulation
from particula.remote._admission.contract import LIMITS, MIB, sha, sources
from particula.remote._admission.isolation import ENV, SCRATCH, TASKS
from particula.remote._admission.products import manifest, receipt
from particula.remote._evidence import summary
from particula.remote._plan import environment
from particula.remote._records import require

INPUT = Path("/input")


def _check(memory):
    limits = {
        "cpu.max": "100000 100000",
        "memory.max": str(memory * MIB),
        "memory.swap.max": "0",
        "pids.max": str(TASKS),
    }
    for key, value in limits.items():
        require((Path("/limits") / key).read_text().strip() == value, key)
    for mount in ("/", "/python", "/packages/particula", "/usr/lib", INPUT):
        require(os.statvfs(mount).f_flag & os.ST_RDONLY, "Writable mount")
    status = Path("/proc/self/status").read_text()
    space = os.statvfs("/work")
    require(
        os.geteuid() != 0
        and "CapEff:\t0000000000000000" in status
        and "NoNewPrivs:\t1" in status
        and dict(os.environ) == ENV
        and socket.if_nameindex() == [(1, "lo")]
        and set(os.listdir("/dev")) == {"null", "urandom"}
        and space.f_frsize * space.f_blocks == SCRATCH
        and Path.cwd() == Path("/work")
        and not os.listdir("/work"),
        "Unexpected enclosure",
    )
    Path("cache").mkdir(mode=0o700)
    Path("cache/marker").touch(exist_ok=False)


def _probe():
    with Path("capacity").open("wb") as stream:
        try:
            os.posix_fallocate(stream.fileno(), 0, SCRATCH + 1)
        except OSError as exc:
            require(exc.errno == errno.ENOSPC, "Expected disk bound")
        else:
            raise ValueError("Missing disk bound")
    return _json_bytes(
        [(INPUT / "control").read_text(), environment()["code_sha256"]]
    )


def _simulation(run, job, recipe):
    aerosol = INPUT / "aerosol"
    if job["kind"] == "sweep":
        sweep = expand_sweep(
            recipe,
            aerosol=aerosol,
            max_cases=LIMITS["cases"],
            max_output_bytes=LIMITS["output_bytes"],
        )
        (recipe,) = (
            item.recipe_json
            for item in sweep.cases
            if item.case_id == run["case"]["case_id"]
        )
    scientific = run["case"]["scientific_sha256"]
    output = Path("history.analysis")
    run_simulation(
        recipe,
        aerosol=aerosol,
        output=output,
        expected_sha256=scientific,
    )
    # Reconstruct the expected metadata from the approved inputs.
    from particula.recipes import resolve_simulation

    resolved = resolve_simulation(recipe, aerosol=aerosol)
    evidence = {
        "job": {
            "kind": "recipe",
            "inputs": {
                "aerosol": {
                    **job["inputs"]["aerosol"],
                    "file": "aerosol",
                }
            },
        },
        "backend": "cpu_native",
        "resolved": json.loads(resolved.canonical_json),
        "environment": {"versions": run["versions"]},
        "scientific_sha256": scientific,
        "estimates": run["case"],
    }
    require(
        evidence["resolved"]["processes"][0]["operation"]
        == run["case"]["operation"],
        "Operation changed",
    )
    report = summary(evidence, Path.cwd(), inputs=INPUT)
    require(report["observations"] == run["case"]["rows"], "Missing rows")
    history = output.read_bytes()
    output.unlink()
    return {
        "summary.json": _json_bytes(report),
        "history.analysis": history,
    }


def _execute():
    control = json.loads((INPUT / "control").read_bytes())
    run, job = control["run"], control["job"]
    runtime = environment()
    require(
        runtime["versions"] == run["versions"]
        and runtime["code_sha256"] == control["code_sha256"],
        "Stale runtime",
    )
    for key, spec in sources(job).items():
        require(
            sha((INPUT / key).read_bytes()) == spec["sha256"], "Changed bytes"
        )
    recipe = (INPUT / "recipe").read_bytes()
    if job["kind"] == "analysis":
        result = run_analysis(recipe.decode(), parent=INPUT / "parent")
        require(
            result.sha256 == run["case"]["scientific_sha256"]
            and result.parent_sha256 == job["parent"]["sha256"],
            "Wrong parent",
        )
        products = {
            "histogram.json": _json_bytes(
                {"schema_version": "1", **asdict(result)}
            )
        }
    else:
        require(job["kind"] in ("recipe", "sweep"), "Unknown kind")
        products = _simulation(run, job, recipe)
    return _json_bytes(
        {
            "receipt": receipt(run, manifest(run, products)),
            "products": {
                k: base64.b64encode(v).decode() for k, v in products.items()
            },
        }
    )


def main():
    """Return proof or declared products through the bounded pipe."""
    _check(int(sys.argv[2]))
    sys.stdout.buffer.write(b"R")
    sys.stdout.buffer.flush()
    require(sys.stdin.buffer.read(1) == b"G", "Dispatcher gone")
    if sys.argv[1] == "probe":
        data = _probe()
    else:
        require(sys.argv[1] == "execute", "Unknown mode")
        data = _execute()
    sys.stdout.buffer.write(data)
