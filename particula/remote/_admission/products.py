"""Bind actual CPU products to a single approved case and successful exit."""

import base64
import json
import os
import stat

from particula.execution.archive import _json_load
from particula.recipes.registry import ISOTHERMAL
from particula.remote._admission.contract import (
    LIMITS,
    PROCESSES,
    identifier,
    integer,
    sha,
)
from particula.remote._evidence import identifiers
from particula.remote._records import (
    ComputeError,
    digest,
    directory,
    exact,
    require,
)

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
        operation = run["case"].get("operation")
        require(operation in PROCESSES, "Missing bound operation", "integrity")
        checks.update(provenance=True, observations=True)
        if operation == ISOTHERMAL:
            checks["water_inventory"] = True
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


def _stamp(path, size):
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ComputeError("input_changed", "Missing product") from exc
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.geteuid()
        and info.st_nlink == 1
        and info.st_mode & 0o777 == 0o400
        and info.st_size == size,
        "Invalid product",
        "input_changed",
    )
    return digest(
        [info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, size]
    )


def _sync(folder):
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _path(root, run, item):
    identifier(run["attempt"])
    require(item["name"] in TYPES, "Unexpected product")
    folder = directory(root / run["attempt"], code="input_changed")
    return folder / item["name"]


def persist(root, run, files, proof):
    """Close, reread and sync private files before acquiring the writer."""
    step = LIMITS["chunk_bytes"]
    identifier(run["attempt"])
    folder = root / run["attempt"]
    folder.mkdir(mode=0o700)
    records = []
    frames = []
    descriptors = manifest(run, files)
    require(proof == receipt(run, descriptors), "Receipt changed", "integrity")
    for item in descriptors:
        key = item["name"]
        path = _path(root, run, item)
        with path.open("xb") as stream:
            stream.write(files[key])
            stream.flush()
            os.fchmod(stream.fileno(), 0o400)
            os.fsync(stream.fileno())
        stamp = _stamp(path, item["bytes"])
        data = path.read_bytes()
        require(sha(data) == item["sha256"], "Publication failed", "integrity")
        records.append((run["attempt"], key, json.dumps(item), stamp))
        frames.extend(
            (run["attempt"], key, start, sha(data[start : start + step]))
            for start in range(0, len(data), step)
        )
    _sync(folder)
    _sync(root)
    return records, frames


def publish(db, root, run, prepared):
    """Publish only metadata for a complete immutable attempt in one commit."""
    records, frames = prepared
    for _, _, encoded, stamp in records:
        item = json.loads(encoded)
        require(
            _stamp(_path(root, run, item), item["bytes"]) == stamp,
            "Product changed before publication",
            "input_changed",
        )
    db.executemany("INSERT INTO products VALUES (?,?,?,?)", records)
    db.executemany("INSERT INTO frames VALUES (?,?,?,?)", frames)


def verified(db, root, run):
    """Check the ledger and file identities without reading products."""
    require(run["state"] == "succeeded", "Incomplete attempt", "unavailable")
    records = {
        name: (json.loads(spec), stamp)
        for name, spec, stamp in db.execute(
            "SELECT name,spec,stamp FROM products WHERE attempt=?",
            (run["attempt"],),
        )
    }
    require(
        records.keys() == set(run["outputs"]), "Missing output", "input_changed"
    )
    files = []
    for key in run["outputs"]:
        item, stamp = records[key]
        require(
            item["name"] == key
            and _stamp(_path(root, run, item), item["bytes"]) == stamp,
            "Changed product",
            "input_changed",
        )
        files.append(item)
    expected = receipt(run, files)
    job = db.execute(
        "SELECT receipt_sha256 FROM jobs WHERE attempt=? AND state='succeeded'",
        (run["attempt"],),
    ).fetchone()
    require(
        job is not None
        and job[0] == digest(expected)
        and digest(run["receipt"]) == digest(expected)
        and run["manifest_sha256"] == expected["manifest_sha256"],
        "Missing or changed ledger evidence",
        "input_changed",
    )
    return files


def parent_bytes(root, run, item):
    """Verify the full parent snapshot outside a writer transaction."""
    data = _path(root, run, item).read_bytes()
    require(sha(data) == item["sha256"], "Parent changed", "input_changed")
    return data


def frame(db, root, run, item, offset):
    """Read one pinned chunk even when resuming partway through the chunk."""
    integer(offset, item["bytes"] - 1, 0)
    step = LIMITS["chunk_bytes"]
    start = offset - offset % step
    saved = db.execute(
        "SELECT hash FROM frames WHERE attempt=? AND name=? AND start=?",
        (run["attempt"], item["name"], start),
    ).fetchone()
    fd = os.open(_path(root, run, item), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        data = os.pread(fd, min(step, item["bytes"] - start), start)
    finally:
        os.close(fd)
    require(saved and saved[0] == sha(data), "Corrupt frame", "input_changed")
    return data[offset - start :]
