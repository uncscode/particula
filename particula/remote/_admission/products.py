"""Bind actual CPU products to a single approved case and successful exit."""

import base64

from particula.execution.archive import _json_load
from particula.remote._admission.contract import sha
from particula.remote._evidence import identifiers
from particula.remote._records import digest, exact, require

TYPES = {
    "history.analysis": "particula-analysis/v2",
    "summary.json": "compute-summary/v1",
    "histogram.json": "size.histogram/v1",
}


def manifest(run, products):
    """Derive opaque locators and lengths only from declared closed files."""
    exact(products, *run["outputs"])
    return [
        {
            "name": key,
            "artifact_id": digest([run["attempt"], key])[:32],
            "type": TYPES[key],
            "bytes": len(products[key]),
            "sha256": sha(products[key]),
        }
        for key in run["outputs"]
    ]


def receipt(run, files):
    """Reconstruct the complete mandatory receipt independently of the pipe."""
    checks = {"declared_outputs": True}
    if "parent" in run:
        checks["pinned_histogram"] = True
    else:
        checks.update(provenance=True, observations=True)
    return {
        **identifiers(run),
        "schema_version": "1",
        "owner": run["owner"],
        "endpoint": run["endpoint"],
        "scientific_sha256": run["case"]["scientific_sha256"],
        "versions": run["versions"],
        "backend": "cpu_native",
        "device": "cpu",
        "exit_status": 0,
        "checks": checks,
        "manifest_sha256": digest(files),
    }


def decode(run, response):
    """Verify the runner reply before committing success or exposing bytes."""
    result = _json_load(response)
    exact(result, "products", "receipt")
    exact(result["products"], *run["outputs"])
    products = {
        key: base64.b64decode(value, validate=True)
        for key, value in result["products"].items()
    }
    expected = receipt(run, manifest(run, products))
    require(
        all(products.values())
        and digest(result["receipt"]) == digest(expected),
        "Invalid runner evidence",
        "integrity",
    )
    return products, expected


def verified(db, run):
    """Verify all retained bytes and identity on every subsequent use."""
    require(run["state"] == "succeeded", "Incomplete attempt", "unavailable")
    products = dict(
        db.execute(
            "SELECT name,data FROM products WHERE attempt=?", (run["attempt"],)
        )
    )
    require(
        products.keys() == set(run["outputs"]),
        "Missing output",
        "input_changed",
    )
    files = manifest(run, products)
    expected = receipt(run, files)
    job = db.execute(
        "SELECT receipt_sha256 FROM jobs WHERE attempt=? AND state='succeeded'",
        (run["attempt"],),
    ).fetchone()
    require(
        job is not None and job[0] == digest(expected),
        "Missing or changed ledger evidence",
        "input_changed",
    )
    require(
        digest(run["receipt"]) == digest(expected)
        and run["manifest_sha256"] == expected["manifest_sha256"],
        "Changed output",
        "input_changed",
    )
    return files, products
