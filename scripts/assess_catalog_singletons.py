"""Exercise every released chemistry channel on CPU or verify its denial.

Supply the unmodified records.jsonl from the offline 1.0.0 conversion audit.
See the gas chemistry validation study for reproduction and interpretation.
"""

import argparse
import hashlib
import json
import re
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
from particula.dynamics.chemistry.catalog.reservoir import (
    MATERIAL_ISSUE,
    reviewed_term,
)
from scripts import assess_catalog_inputs as discovery
from scripts import audit_chemistry_catalog as audit
from scripts import catalog_box_checks as boxes
from scripts import catalog_rate_families as families
from scripts import catalog_singleton_checks as checks

BASELINE = "9b44ed5cca90ce95cce0d298c775aa89d86143e1b039f1e8372e2e204bc3e2c0"
# Independently reviewed 1.0.0 evidence by full ID and oxygen policy.
# Reconcile changes against the source before revising any digest.
REQUIRED_INPUTS = (
    "a5840a7fe87c56fc2dd2ebf27cd2a75411c5fa7f69d46b776dde8ebfd152e44c"
)
ATOM_LEDGERS = (
    "15f85c9c4b4b7dfa14e9eaddb2d010524418eb25c9dd60cb6ecf9c9f39362134"
)
BLOCKER_KEYS = (
    "9a08ca4c26337b816cbe448349238f190408d20075f0cf8d761619dfe273212d"
)
GAP_KEYS = "f1e783435e0a1f1adc3ba23390d4f379e62b6a8b20a9c23a2cbf72573678f24b"
ISOLATED = {NO2_PHOTOLYSIS_LOCK: "supplied J", HO2NO2_LOCK: "falloff"}

# Reviewed header assignments missing from 1.0.0 channel metadata. The
# secondary tuples give the primary channel, dimensionless scale and line.
_DECKS = {
    "camx": (
        "CAMx7.2.chemparam.CB6r5_CF2E_NH3Rscale0",
        "8d267b966a4cf3d9be236f4bbed5fdd52bd3cfe3e463f97c454aa7a9807bfe25",
        10,
        {
            1,
            8,
            9,
            21,
            27,
            28,
            38,
            43,
            47,
            50,
            56,
            88,
            92,
            97,
            98,
            106,
            109,
            111,
            114,
            116,
            125,
            126,
            154,
        },
        {
            64: (56, 1.0, 12),
            90: (88, 1.0, 13),
            156: (1, 0.07, 14),
            188: (1, 0.015, 15),
            189: (1, 0.08, 16),
            193: (1, 0.08, 17),
            209: (27, 0.922, 18),
            210: (1, 10.1, 19),
            212: (1, 18.7, 20),
            217: (27, 0.908, 21),
            223: (98, 463.0, 22),
        },
    ),
    "pmcamx": (
        "CAMx4.chemparam.7.CB5",
        "d0a18f9beff7538e20238220e7f57dbc3a49e7ceb134001db6d49b6b4cd1fec9",
        8,
        {
            1,
            8,
            9,
            14,
            15,
            25,
            36,
            51,
            52,
            53,
            62,
            65,
            75,
            76,
            87,
            91,
            102,
            143,
            152,
        },
        {
            72: (65, 1.0, 10),
            97: (65, 0.0, 11),
            106: (91, 1.0, 12),
            138: (75, 9.0, 13),
        },
    ),
}


def _deck_evidence(key, snapshot, record):
    """Qualify a light flag by the pinned deck, without providing forcing."""
    name, digest, line, primaries, links = _DECKS[key]
    label = record["label"]
    if (
        record["id"] != f"{snapshot['id']}/{label}"
        or record["source_id"] != f"{snapshot['source_snapshot']}/{label}"
        or not any(
            f["name"] == name and f["sha256"] == digest
            for f in snapshot["files"]
        )
    ):
        raise ValueError("photolysis deck provenance mismatch")
    number = int(label)
    evidence = dict(file=name, sha256=digest, primary_line=line)
    if number in primaries:
        return dict(evidence, role="primary", primary_id=record["id"])
    primary, scale, link_line = links[number]
    if primary not in primaries:
        raise ValueError("missing deck primary")
    return dict(
        evidence,
        role="secondary",
        primary_id=f"{snapshot['id']}/{primary}",
        scale=scale,
        link_line=link_line,
    )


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


def _uptake_basis(key, label, row):
    """Keep source operators, provisional routines and label clues distinct."""
    evidence = row["dependencies"].get("heterogeneous")
    if key == "cmaq" and evidence == "source operator, verify host law":
        return "source operator"
    if key == "waccm":
        if evidence == "provisional routine name":
            if "heterogeneous_uptake" not in row["blockers"]:
                raise ValueError(
                    f"missing heterogeneous_uptake for WACCM {label}"
                )
            return "provisional routine name with uptake blocker"
        if re.fullmatch(r"het(?:[1-9]|1[0-7])", label):
            return "label only"
    return None


def _particle_review(key, record, row):
    """Identify specific unresolved source terms, without assuming uptake."""
    label = record["label"]
    basis = _uptake_basis(key, label, row)
    if basis:
        return f"{basis}, verify host uptake and particle state"
    if key in {"e3sm", "waccm"} and label.startswith("j"):
        mode = label.removeprefix("j")
        if (
            re.fullmatch(
                r"soa_a[123]" if key == "e3sm" else r"soa[1-5]_a[12]", mode
            )
            and record["reactants"] == {mode: 1, "hv": 1}
            and record["metadata"].get("source_tag") == f"j{mode}->,.0004*jno2"
        ):
            return f"verify modal {mode} loss and products under .0004*jno2"
    if key == "cmaq":
        names = record["reactants"].keys() | record["products"].keys()
        terms = names & {"ASOATJ", "ATRPNJ", "AHONITJ", "AHOMJ"}
        if terms:
            return "verify phase and inventory for " + ", ".join(sorted(terms))
    if key == "wrf-chem":
        routine = {
            "T031": "usr16",
            "T032": "usr17",
            "T033": "usr17a",
            "T217": "usr26",
        }.get(label)
        if (
            routine
            and "".join(record["expression"].split()) == f"{routine}(rh,temp)"
        ):
            return (
                f"check {routine}(rh,temp) for host uptake and phase ownership"
            )
    return None


def _dependencies(key, row, tags, record):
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
    review = _particle_review(key, record, row)
    if review:
        gaps["particle_exchange"] = review
    if "light" in gaps or "particle_exchange" in gaps:
        gaps["feedback"] = "conditional on a particle-to-light coupling"
    return gaps


def _denial(lock, rid, row, network_issue, external):
    """Reconstruct the singleton failure from the pre-binding report."""
    issues = []
    if network_issue:
        issues.append(("selection", network_issue))
    if row["blockers"]:
        issues.append((rid, str(row["blockers"])))
    delta = row["source_atom_delta"]
    if delta and "external material budget" in row["export_issue"]:
        issues.append(
            (
                rid,
                f"listed products minus reactants (atoms): {delta}. "
                "Identify the missing species and stoichiometry first.",
            )
        )
    for item in external:
        if item["status"] == "required":
            issues.append(
                (
                    item["quantity"],
                    f"requires external input for {item['channels']}",
                )
            )
    if not issues:
        raise ValueError(f"no expected selection failure: {rid}")
    if len(issues) == 1:
        field, reason = issues[0]
    else:
        field = "selection"
        reason = "\n".join(
            text if key == field else f"{key}: {text}" for key, text in issues
        )
    try:
        bind_closed_box(lock_path=lock, inputs={})
    except IncompatibleBoxInputError as exc:
        if exc.field != field or str(exc) != f"{field}: {reason}":
            raise ValueError(f"incorrect selection denial: {rid}") from exc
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
    # Export and binding both use the requirements report. Check these
    # source obligations even if both paths lose the same diagnostic.
    if (
        key in {"mcm", "mcm-full"}
        and re.search(r"\bRO2\b", record["expression"])
        and not any(
            i["quantity"] == "RO2 pool"
            and i["status"] == "required"
            and i["channels"] == [rid]
            for i in external
        )
    ):
        raise ValueError(f"missing required RO2 pool input for {rid}")
    if "external material budget" in (
        record.get("native_issue") or ""
    ) and not row.get("source_atom_delta"):
        raise ValueError(f"missing source atom ledger for {rid}")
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
        gaps=_dependencies(key, row, evidence["tags"], record),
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
            binding_error=_denial(
                lock, rid, row, report["network_issue"], external
            ),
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
    if key in _DECKS and "light" in result["gaps"]:
        deck = _deck_evidence(key, catalog.show(audit_row["snapshot"]), record)
        result["deck_photolysis"] = deck
        if deck["role"] == "secondary":
            action = (
                "verify zero deck scale and host switches before assigning J"
                if deck["scale"] == 0
                else "verify primary J, deck scale and host mapping"
            )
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
    if "deck_photolysis" in result:
        counts["deck_photolysis"][result["deck_photolysis"]["role"]] += 1
    counts["blockers"].update(result["blockers"].keys())
    counts["route"][result.get("route", "blocked")] += 1


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _check_evidence(inputs, atoms, blockers, gaps):
    """Check semantic fields only, independently of diagnostic wording."""
    for data, expected, name in (
        (inputs, REQUIRED_INPUTS, "required external inputs"),
        (atoms, ATOM_LEDGERS, "source atom ledgers"),
        (blockers, BLOCKER_KEYS, "blocker keys"),
        (gaps, GAP_KEYS, "review flags"),
    ):
        if hashlib.sha256(_canonical(data).encode()).hexdigest() != expected:
            raise ValueError(
                f"changed {name}: compare each ID and oxygen policy with the "
                "reviewed 1.0.0 requirements and source equations"
            )


def _ordered_attempts(row, outcome):
    """Check count, order and exact booleans before indexing by policy."""
    expected = [False, True] if outcome == "oxygen_only" else [False]
    attempts = row.get("attempts")
    if (
        not isinstance(attempts, list)
        or len(attempts) != len(expected)
        or any(
            not isinstance(attempt, dict)
            or attempt.get("close_oxygen") is not close
            for attempt, close in zip(attempts, expected, strict=True)
        )
    ):
        raise ValueError(f"expected oxygen policies {expected} for {row['id']}")
    return attempts


def _verify_rows(path, before):
    """Check written rows, including denials, against each original ID."""
    remaining = set(before)
    inputs: dict[str, dict[str, list[dict]]] = {}
    atoms: dict[str, dict[str, dict | None]] = {}
    blockers: dict[str, dict[str, list[str]]] = {}
    gaps: dict[str, dict[str, list[str]]] = {}
    fields = ("quantity", "provider", "species", "units", "role", "channels")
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
            inputs[rid], atoms[rid] = {}, {}
            blockers[rid], gaps[rid] = {}, {}
            for attempt in _ordered_attempts(row, before[rid]["outcome"]):
                policy = "oxygen" if attempt["close_oxygen"] else "default"
                inputs[rid][policy] = sorted(
                    (
                        {k: i[k] for k in fields}
                        for i in attempt["external"]
                        if i["status"] == "required"
                    ),
                    key=_canonical,
                )
                atoms[rid][policy] = attempt["source_atom_delta"]
                blockers[rid][policy] = sorted(attempt["blockers"])
                gaps[rid][policy] = sorted(attempt["gaps"])
    if remaining:
        raise ValueError(f"missing results: {sorted(remaining)}")
    _check_evidence(inputs, atoms, blockers, gaps)
    return digest.hexdigest()


def _oxygen_record(catalog, record, manifest, row):
    """Index first material failures separately from reviewed opt-in locks."""
    attempt = row["attempts"][0]
    delta = attempt["source_atom_delta"]
    term = reviewed_term(record, manifest)
    if (
        row["first_diagnostic"] != MATERIAL_ISSUE
        or attempt["gaps"]
        or not delta
        or delta.keys() != {"O"}
    ):
        if term is not None:
            raise ValueError(
                f"unexpected reservoir outside inventory: {row['id']}"
            )
        return None
    result = dict(
        id=row["id"],
        configuration=row["configuration"],
        source_atom_delta=delta,
        default_blockers=attempt["blockers"],
        reservoir=None,
    )
    if term is not None:
        lock = catalog.selection([row["id"]], reservoir="O2")
        result.update(reservoir=lock["reservoir"], lock_sha256=lock["sha256"])
    return result


def _sweep(work, output, before):
    catalog = ChemistryCatalog(work / "db")
    reader = ChemistryCatalog(work / "empty")
    snapshots = audit._install(catalog, work / "assets")
    current = {}
    configurations = {}
    totals: defaultdict[str, Counter] = defaultdict(Counter)
    path = output / "singletons.jsonl"
    oxygen = Counter()
    with (
        path.open("w", encoding="utf-8") as stream,
        (output / "oxygen.jsonl").open("w", encoding="utf-8") as ledger,
    ):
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
                entry = _oxygen_record(
                    catalog, record, selection["snapshots"][snapshot["id"]], row
                )
                if entry:
                    oxygen[
                        entry["source_atom_delta"]["O"] > 0,
                        entry["reservoir"] is not None,
                    ] += 1
                    ledger.write(audit.store._json(entry) + "\n")
            configurations[key] = dict(
                snapshot=snapshot["id"],
                lock_sha256=selection["sha256"],
                counts=counts,
            )
    changes = _compare(before, current)
    # (positive listed oxygen difference, reviewed option available).
    if oxygen != {
        (True, False): 134,
        (True, True): 1451,
        (False, False): 72,
        (False, True): 2348,
    }:
        raise ValueError(f"unexpected oxygen inventory: {oxygen}")
    expected = {
        "default": 2304,
        "oxygen_only": 7,
        "blocked": 17342,
        "falloff": 1,
        "supplied J": 1,
    }
    if (
        totals["route"] != expected
        or totals["deck_photolysis"] != {"primary": 42, "secondary": 15}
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
