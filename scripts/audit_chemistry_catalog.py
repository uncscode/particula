"""Replay the committed chemistry catalog 1.0.0 offline, one channel at a time.

From the repository root with the development environment active, run
python -m scripts.audit_chemistry_catalog --output .artifacts/catalog-audit
using a new directory. Repeat with another destination and compare both files
byte for byte. summary.json pins the manifest, selection locks and records.jsonl
digest. Records are ordered by configuration and release ID. Counts include
overlap across configurations.

Each record reports the default and explicit oxygen attempts for both the
preserved source fields and the preconverted release. Errors include the
respective IDs. Only a default rejection triggers a retry. A pass means
singleton construction only. Original source import, binding, integration and
physical validation are untested. Any mismatch aborts before writing the report.
"""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from particula.dynamics.chemistry.catalog import (
    ChemistryCatalog,
    bundle,
    sources,
    store,
)
from particula.dynamics.chemistry.catalog.native import native_mechanism
from particula.dynamics.chemistry.catalog.readers import Entry
from scripts import build_chemistry_catalog as builder

VERSION = "1.0.0"
MANIFEST_SHA256 = (
    "58bce746275c344ae43075fa5dbe3355ba9d3a16fe5730ac618555d9f9af2b5a"
)
OXYGEN = "requires explicit closed-box O2 (--close-oxygen)"
DIAGNOSTICS = {
    "source equation requires an external material budget": 8946,
    "requires source rate expression or forcing": 3727,
    "requires a source photolysis frequency": 3086,
    "other": 1585,
}
TOTALS = {
    "records": 19655,
    "default": 2304,
    "oxygen_only": 7,
    "rejected": 17344,
}


def _install(catalog, work):
    """Exercise the release checksum and ZIP reader using only local assets."""
    if (builder.DATA / "VERSION").read_text().strip() != VERSION:
        raise ValueError("expected chemistry catalog 1.0.0")
    manifest = (builder.DATA / "snapshots.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("snapshot manifest digest mismatch")
    tag = bundle.catalog_tag(VERSION)
    assets = {
        f"{bundle.DOWNLOAD_URL}/{tag}/{name}": work / name
        for name in (bundle.ASSET, bundle.ASSET + ".sha256")
    }

    def local_asset(url, timeout):
        return assets[url].open("rb")

    with (
        patch.object(bundle, "urlopen", local_asset),
        patch.object(sources, "urlopen", side_effect=RuntimeError("offline")),
    ):
        builder.build(work, builder.DATA)
        release = catalog.fetch(catalog_version=VERSION)
    snapshots = release["snapshots"]
    if (
        snapshots != json.loads(manifest)
        or len({s["id"] for s in snapshots.values()}) != 10
        or len({s["source_snapshot"] for s in snapshots.values()}) != 10
    ):
        raise ValueError("unexpected or duplicate snapshots")
    return snapshots


def _selection(catalog, snapshot, work):
    """Verify a whole snapshot through search and lock replay in an empty DB."""
    sid = snapshot["id"]
    provenance = {k: v for k, v in snapshot.items() if k != "id"}
    inputs = {
        k: snapshot[k]
        for k in (
            "source",
            "release",
            "mechanism",
            "aerosol",
            "files",
            "importer_version",
        )
    }
    source_id = (
        f"{inputs['source']}:{inputs['mechanism']}@{store._fingerprint(inputs)}"
    )
    selection = catalog.selection([sid])
    if (
        catalog.show(sid) != snapshot
        or snapshot["source_snapshot"] != source_id
        or selection["snapshots"] != {sid: provenance}
        or selection["format"] != store.NATIVE_LOCK_FORMAT
        or selection["close_oxygen"] is not False
    ):
        raise ValueError(f"snapshot provenance mismatch for {sid}")
    lock = work / "selection.json"
    canonical = store._json(selection)
    lock.write_text(canonical, encoding="utf-8")
    replay = work / "replay.json"
    ChemistryCatalog(work / "empty.db").export(
        [], replay, target="lock", lock_path=lock
    )
    # Python equates 1 and 1.0, but their lock fingerprints differ.
    if store._json(json.loads(replay.read_bytes())) != canonical:
        raise ValueError(f"lock round trip failed for {sid}")
    records = selection["reactions"]
    columns = ("id", "label", "equation", "source", "revision")
    if catalog.search(snapshot=sid) != [
        {k: record[k] for k in columns} for record in records
    ]:
        raise ValueError(f"search mismatch for {sid}")
    return selection


def _check_records(snapshot, records):
    """Check identities and the exact JSONL represented by the lock."""
    sid = snapshot["id"]
    if len(records) != snapshot["count"]:
        raise ValueError(f"missing or extra records for {sid}")
    seen = set()
    digest = hashlib.sha256()
    for record in records:
        label = record["label"]
        if label in seen:
            raise ValueError(f"duplicate identity {sid}/{label}")
        seen.add(label)
        if (
            record["id"] != f"{sid}/{label}"
            or record["snapshot"] != sid
            or record["source"] != snapshot["source"]
            or record["source_id"] != f"{snapshot['source_snapshot']}/{label}"
        ):
            raise ValueError(f"record identity mismatch for {sid}/{label}")
        # Undo only the fields added by bundle._install_snapshot.
        data = {
            k: v
            for k, v in record.items()
            if k not in {"id", "snapshot", "source"}
        }
        digest.update((store._json(data) + "\n").encode())
    if digest.hexdigest() != snapshot["sha256"]:
        raise ValueError(f"selected records digest mismatch for {sid}")


def _source_record(record, snapshot):
    """Restore the source selection shape without reading upstream files."""
    entry = Entry(**{f.name: record[f.name] for f in fields(Entry)})
    data = entry.record()
    revision = store._revision(entry, data, snapshot["files"], snapshot)
    if revision != record["revision"]:
        raise ValueError(f"revision mismatch for {record['id']}")
    return dict(
        data,
        id=record["source_id"],
        snapshot=snapshot["source_snapshot"],
        source=record["source"],
        revision=revision,
    )


def _attempt(record, **policy):
    try:
        mechanism = native_mechanism([record], **policy)
    except ValueError as exc:
        prefix = record["id"] + ": "
        reason = str(exc).removeprefix(prefix)
        if not reason.strip() or not str(exc).startswith(prefix):
            raise ValueError(f"unclassified rejection: {exc}") from exc
        return {"status": "rejected", "error": str(exc)}, reason, None
    return {"status": "passed", "error": None}, "", mechanism.to_dict()


def _probe(record):
    default, reason, mechanism = _attempt(record)
    oxygen = {"status": "untested", "error": None}
    outcome = "default"
    if reason:
        oxygen, retry, mechanism = _attempt(record, close_oxygen=True)
        if retry:
            if reason != retry:
                raise ValueError(f"diagnostic changed on retry: {record['id']}")
            outcome = "rejected"
        elif reason == OXYGEN:
            outcome = "oxygen_only"
        else:
            raise ValueError(f"unexpected oxygen success: {record['id']}")
    return (
        {"default": default, "close_oxygen": oxygen},
        outcome,
        reason,
        mechanism,
    )


def _row(key, record, snapshot):
    source, outcome, reason, mechanism = _probe(
        _source_record(record, snapshot)
    )
    released, observed, diagnostic, native = _probe(record)
    if (observed, diagnostic, native) != (outcome, reason, mechanism):
        raise ValueError(f"source and release disagree for {record['id']}")
    if (
        record["requires_closed_oxygen"] is not (outcome == "oxygen_only")
        or record["native_issue"] != (reason if outcome == "rejected" else "")
        or (record["mechanism"] is None) != (outcome == "rejected")
    ):
        raise ValueError(f"stored conversion mismatch for {record['id']}")
    return {
        "configuration": key,
        "snapshot": snapshot["id"],
        "id": record["id"],
        "source_id": record["source_id"],
        "revision": record["revision"],
        "search": "passed",
        "lock_round_trip": "passed",
        "source_import": "untested",
        "source_fields": source,
        "preconverted": released,
        "outcome": outcome,
        "first_diagnostic": reason or None,
        "binding": "untested",
        "integration": "untested",
        "physical_validation": "untested",
    }


def _inventory(catalog, work, output):
    snapshots = _install(catalog, work)
    configs = {}
    totals: Counter[str] = Counter()
    diagnostics: Counter[str] = Counter()
    digest = hashlib.sha256()
    with (output / "records.jsonl").open("wb") as stream:
        for key, snapshot in sorted(snapshots.items()):
            selection = _selection(catalog, snapshot, work)
            records = selection["reactions"]
            _check_records(snapshot, records)
            counts = Counter(dict.fromkeys(TOTALS, 0))
            for record in records:
                row = _row(key, record, snapshot)
                counts["records"] += 1
                counts[row["outcome"]] += 1
                if row["outcome"] == "rejected":
                    reason = row["first_diagnostic"]
                    # Each reason already matches its pinned native_issue.
                    diagnostics[
                        reason if reason in DIAGNOSTICS else "other"
                    ] += 1
                line = (store._json(row) + "\n").encode()
                stream.write(line)
                digest.update(line)
            if (
                counts["records"] != snapshot["source_count"]
                or counts["default"] + counts["oxygen_only"]
                != snapshot["native_count"]
                or counts["oxygen_only"] != snapshot["requires_closed_oxygen"]
            ):
                raise ValueError(f"conversion counts disagree for {key}")
            configs[key] = dict(
                counts, snapshot=snapshot["id"], lock_sha256=selection["sha256"]
            )
            totals.update(counts)
    if totals != TOTALS or diagnostics != DIAGNOSTICS:
        raise ValueError(f"inventory drift: {totals}, {diagnostics}")
    summary = dict(
        version=VERSION,
        manifest_sha256=MANIFEST_SHA256,
        records_sha256=digest.hexdigest(),
        configurations=configs,
        totals=totals,
        persistent_first_diagnostics=diagnostics,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def audit(output: Path) -> None:
    """Write a complete offline inventory into a new directory."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory() as scratch,
        TemporaryDirectory(dir=output.parent) as staging,
    ):
        work = Path(scratch)
        catalog = ChemistryCatalog(work / "isolated.db")
        _inventory(catalog, work, Path(staging))
        Path(staging).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args().output)
