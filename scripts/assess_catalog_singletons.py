"""Exercise every released chemistry channel on CPU or verify its denial.

Supply the unmodified records.jsonl from the offline 1.0.0 conversion audit.
See the gas chemistry validation study for reproduction and interpretation.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.dynamics.chemistry.catalog import ChemistryCatalog, soap
from particula.dynamics.chemistry.catalog.camx import NO2_PHOTOLYSIS_LOCK
from particula.dynamics.chemistry.catalog.closed_box import (
    IncompatibleBoxInputError,
    bind_closed_box,
)
from particula.dynamics.chemistry.catalog.e3sm import HO2NO2_LOCK
from scripts import assess_catalog_inputs as discovery
from scripts import audit_chemistry_catalog as audit
from scripts import catalog_box_checks as boxes
from scripts import catalog_rate_families as families
from scripts import catalog_singleton_checks as checks

BASELINE = "9b44ed5cca90ce95cce0d298c775aa89d86143e1b039f1e8372e2e204bc3e2c0"
ISOLATED = {NO2_PHOTOLYSIS_LOCK: "supplied J", HO2NO2_LOCK: "falloff"}


def _baseline(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BASELINE:
            raise ValueError("expected original 1.0.0 conversion inventory")
        stream.seek(0)
        return {row["id"]: row for row in map(json.loads, stream)}


def _compare(before, after):
    """Detect swaps even when aggregate conversion counts do not change."""
    shared = before.keys() & after.keys()
    changes = {
        "added": sorted(after.keys() - shared),
        "removed": sorted(before.keys() - shared),
    }
    for field in ("outcome", "first_diagnostic", "revision", "source_id"):
        changes[field] = sorted(
            rid for rid in shared if before[rid][field] != after[rid][field]
        )
    classified = set().union(*changes.values())
    changes["other"] = sorted(
        rid
        for rid in shared
        if before[rid] != after[rid] and rid not in classified
    )
    if any(changes.values()):
        raise ValueError(f"conversion or stage drift: {changes}")
    return changes


def _soap_links(number):
    """CB05 rate inputs and parallel gas debits in the two SOAP schemes."""
    if number in soap.FLUXES:
        return {"organic_yield": "CB05 branching flux"}
    if number in soap._GAS_ROWS:
        return {
            "organic_yield": f"parallel SOAP{soap._GAS_ROWS.index(number) + 1}"
        }
    if number in {158, 174, 179}:
        return {"organic_yield": "CB05 aging coefficient"}
    return {}


def _dependencies(key, row, tags):
    """Map review questions independently of the first export diagnostic."""
    gaps = {}
    photo = row["dependencies"]["photolysis"]
    if photo in {
        "host adjustment",
        "source diagnostic",
        "conflicting evidence",
    }:
        gaps["light"] = photo
    if "host_condition" in row["blockers"]:
        gaps["light"] = "daylight switch"
    if "pool" in tags:
        gaps["peroxy"] = "inclusive pool and unresolved partner transfers"
    if "bins" in tags:
        gaps["organic_yield"] = (
            "scheme, gas and oxidant debits, oxygen and sinks"
        )
        gaps["particle_exchange"] = "downstream bin masses and phase ownership"
    if key == "pmcamx":
        gaps.update(_soap_links(int(row["label"])))
    if "heterogeneous" in tags:
        gaps["particle_exchange"] = "verify host uptake and particle state"
    if "light" in gaps or "particle_exchange" in gaps:
        gaps["feedback"] = "conditional on a particle-to-light coupling"
    return gaps


def _denial(lock, rid, row):
    """Require the selection error before any scenario fields are read."""
    try:
        bind_closed_box(lock_path=lock, inputs={})
    except IncompatibleBoxInputError as exc:
        if (
            not row["blockers"]
            or rid not in str(exc)
            or str(row["blockers"]) not in str(exc)
            or row["export_issue"] not in str(exc)
        ):
            raise
        return str(exc)
    raise ValueError(f"unexpected successful binding: {rid}")


def _attempt(catalog, reader, work, key, record, close):
    result, report, _ = boxes.check_export(catalog, reader, work, record, close)
    rid = record["id"]
    row = report["channels"][rid]
    if (
        row["revision"] != record["revision"]
        or row["source_id"] != record["source_id"]
    ):
        raise ValueError("requirements identity mismatch")
    external = [
        item
        for item in report["inputs"]
        if item["provider"] in {"host", "measurement"}
        or item["quantity"] == "RO2 pool"
    ]
    evidence = families._row(rid, row, external)
    result.update(
        blockers=row["blockers"],
        dependencies=row["dependencies"],
        host_routine=row["host_routine"],
        rate_review=row["rate_review"],
        tags=evidence["tags"],
        review=evidence["review"],
        external=external,
        source_atom_delta=row["source_atom_delta"],
        unknown=row["unknown"],
        signals=row["signals"],
        gaps=_dependencies(key, row, evidence["tags"]),
    )
    if "forward_id" in evidence:
        result["forward_id"] = evidence["forward_id"]
    lock = work / "single.lock.json"
    digest = result["lock_sha256"]
    isolated = ISOLATED.get(digest)
    if not isolated and (
        row["blockers"]
        or any(item["status"] == "required" for item in external)
    ):
        result.update(
            binding="rejected",
            integration="not attempted",
            binding_error=_denial(lock, rid, row),
        )
    else:
        if (result["export"] == "rejected") != bool(isolated):
            raise ValueError("unexplained eligibility")
        comparison = checks.exercise(record, lock, digest)
        result.update(
            binding="passed",
            integration="passed",
            route=isolated or ("oxygen_only" if close else "default"),
            comparison=comparison,
        )
    return result


def _singleton(catalog, reader, work, key, record, audit_row):
    attempts = [_attempt(catalog, reader, work, key, record, False)]
    if audit_row["outcome"] == "oxygen_only":
        attempts.append(_attempt(catalog, reader, work, key, record, True))
    result = attempts[-1]
    _, owner, action = discovery._route(audit_row, result["signals"])
    return dict(
        id=record["id"],
        configuration=key,
        source_id=record["source_id"],
        revision=record["revision"],
        line=record["line"],
        label=record["label"],
        owner=owner if result["binding"] == "rejected" else "box owner",
        action=action
        if result["binding"] == "rejected"
        else "validate study inputs and host assumptions",
        search=audit_row["search"],
        snapshot_lock=audit_row["lock_round_trip"],
        report="passed",
        conversion=audit_row["outcome"],
        first_diagnostic=audit_row["first_diagnostic"],
        attempts=attempts,
        binding=result["binding"],
        integration=result["integration"],
        basis=result["comparison"]["reference"]["basis"]
        if "comparison" in result
        else "verified rejection",
        physical_validation="untested",
    )


def _count(counts, row):
    for stage in (
        "search",
        "snapshot_lock",
        "report",
        "conversion",
        "binding",
        "integration",
        "basis",
        "physical_validation",
    ):
        counts[stage][row[stage]] += 1
    for attempt in row["attempts"]:
        policy = "oxygen" if attempt["close_oxygen"] else "default"
        counts[f"{policy}_export"][attempt["export"]] += 1
        counts[f"{policy}_binding"][attempt["binding"]] += 1
    result = row["attempts"][-1]
    counts["gaps"].update(result["gaps"].keys())
    counts["blockers"].update(result["blockers"].keys())
    counts["route"][result.get("route", "blocked")] += 1


def _verify_rows(path, before):
    """Check written rows, including denials, against each original ID."""
    remaining = set(before)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            rid = row["id"]
            if rid not in remaining:
                raise ValueError(f"duplicate or unexpected result: {rid}")
            remaining.remove(rid)
            if (
                row["revision"] != before[rid]["revision"]
                or row["source_id"] != before[rid]["source_id"]
                or row["conversion"] != before[rid]["outcome"]
                or row["first_diagnostic"] != before[rid]["first_diagnostic"]
            ):
                raise ValueError(f"mismatched result: {rid}")
    if remaining:
        raise ValueError(f"missing results: {sorted(remaining)}")
    return digest.hexdigest()


def _sweep(work, output, before):
    catalog = ChemistryCatalog(work / "db")
    reader = ChemistryCatalog(work / "empty")
    snapshots = audit._install(catalog, work / "assets")
    current = {}
    configurations = {}
    totals: defaultdict[str, Counter] = defaultdict(Counter)
    path = output / "singletons.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for key, snapshot in sorted(snapshots.items()):
            selection = audit._selection(catalog, snapshot, work)
            records = selection["reactions"]
            audit._check_records(snapshot, records)
            counts: defaultdict[str, Counter] = defaultdict(Counter)
            for record in records:
                rid = record["id"]
                if rid in current:
                    raise ValueError(f"duplicate channel: {rid}")
                current[rid] = audit._row(key, record, snapshot)
                try:
                    row = _singleton(
                        catalog, reader, work, key, record, current[rid]
                    )
                except Exception as exc:
                    exc.add_note(f"singleton: {rid}")
                    raise
                _count(counts, row)
                _count(totals, row)
                stream.write(audit.store._json(row) + "\n")
            configurations[key] = dict(
                snapshot=snapshot["id"],
                lock_sha256=selection["sha256"],
                counts=counts,
            )
    changes = _compare(before, current)
    expected = {
        "default": 2304,
        "oxygen_only": 7,
        "blocked": 17342,
        "falloff": 1,
        "supplied J": 1,
    }
    if (
        totals["route"] != expected
        or totals["integration"] != {"passed": 2313, "not attempted": 17342}
        or len(current) != audit.TOTALS["records"]
    ):
        raise ValueError(f"unexpected singleton coverage: {totals}")
    summary = dict(
        version=audit.VERSION,
        manifest_sha256=audit.MANIFEST_SHA256,
        baseline_sha256=BASELINE,
        changes=changes,
        records_sha256=_verify_rows(path, before),
        totals=totals,
        configurations=configurations,
        component_rtol=boxes.COMPONENT_RTOL,
        budget_rtol=boxes.BUDGET_RTOL,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def assess(output: Path, baseline: Path) -> None:
    """Publish a complete offline assessment, never a partial success."""
    if output.exists():
        raise FileExistsError(output)
    before = _baseline(baseline)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory() as scratch,
        TemporaryDirectory(dir=output.parent) as staging,
    ):
        _sweep(Path(scratch), Path(staging), before)
        Path(staging).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    assess(args.output, args.baseline)
