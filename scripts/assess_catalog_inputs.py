"""Trace catalog 1.0.0 from snapshot listing to selected CPU box checks.

Run python -m scripts.assess_catalog_inputs --output .artifacts/catalog-inputs
from the checkout. Uses only pinned files and disposable SQLite databases.
See the gas chemistry qualification for the interpretation of each stage.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.evidence import (
    E3SM_SNAPSHOT as E3SM_SNAPSHOT,
)
from particula.dynamics.chemistry.catalog.evidence import (
    FAMILY_INPUTS,
    ROUTES,
    _screen,
)
from particula.dynamics.chemistry.catalog.evidence import (
    _paired_collider as _paired_collider,
)
from scripts import audit_chemistry_catalog as audit
from scripts import catalog_box_checks as boxes

CASES = {
    ("waccm", "CH2O_OH"),
    ("camx", "1"),
    ("camx", "12"),
    ("e3sm", "HO2NO2f"),
    ("mcm-full", "1000"),
    ("mcm", "101"),
    ("pmcamx", "157"),
    ("pmcamx-soap", "SOAP1"),
    ("pmcamx-soap-alt", "SOAP1"),
    *((key, channel[0]) for key, channel in boxes.CHANNELS.items()),
}


def _route(row, signals):
    if row["outcome"] == "oxygen_only":
        return (
            "oxygen_only",
            "box owner",
            "justify evolving O2 and supply its column",
        )
    if row["outcome"] == "default":
        return row["outcome"], "box owner", "choose inventory and reference"
    issue = row["first_diagnostic"]
    if "photolysis_conflict" in signals:
        return (
            ROUTES[issue][0],
            "importer and host maintainers",
            "resolve embedded hv diagnostic, numeric rate and atom budget",
        )
    if issue == "unmapped molecular identity M" and "paired_fixed_M" in signals:
        return (
            "identity",
            "host kineticist",
            "check source collider law, atom budget and remaining unknowns",
        )
    if issue.startswith("unmapped molecular identity "):
        issue = "unmapped molecular identity"
    return ROUTES[issue]


def _terms(record, index):
    """Independently union original, bin and native names by role."""
    for role in ("reactant", "product"):
        side = role + "s"
        names = set(record[side])
        if role == "product":
            names.update(record["metadata"].get("product_bins", []))
        if record["mechanism"]:
            for reaction in record["mechanism"]["reactions"]:
                names.update(n.removeprefix("gas:") for n in reaction[side])
        for name in names:
            index[name, role].add(record["id"])


def _search(catalog, sid, index):
    """Compare every stored term, then a bounded set of public queries."""
    expected = {
        (rid, name, role) for (name, role), ids in index.items() for rid in ids
    }
    with catalog._db() as db:
        actual = Counter(
            db.execute(
                "SELECT t.id,species,role FROM terms t JOIN reactions r "
                "ON t.id=r.id WHERE r.snapshot=?",
                (sid,),
            )
        )
    if actual != Counter(expected):
        raise ValueError(f"term index mismatch: {sid}")
    samples = []
    matched: set[str] = set()
    for role in ("reactant", "product"):
        sizes = [(len(ids), n) for (n, r), ids in index.items() if r == role]
        for name in sorted(
            {"NO", "O3", "OH", "CAS3", min(sizes)[1], max(sizes)[1]}
        ):
            rows = catalog.search(snapshot=sid, species=name, role=role)
            if sorted(r["id"] for r in rows) != sorted(
                index.get((name, role), ())
            ):
                raise ValueError(f"public filter mismatch: {sid} {name} {role}")
            matched.update(r["id"] for r in rows)
            samples.append(dict(role=role, species=name, hits=len(rows)))
    return dict(
        terms=len(expected),
        indexed_ids=len({t[0] for t in expected}),
        public_filters=samples,
    ), matched


def _assess_snapshot(catalog, reader, work, key, sid, rows, stream, probes):
    index: defaultdict[tuple, set] = defaultdict(set)
    raw = audit.builder.DATA / f"{key}.jsonl"
    with raw.open("rb") as source:
        for line in source:
            record = json.loads(line)
            record["id"] = f"{sid}/{record['label']}"
            _terms(record, index)
    search, matched = _search(catalog, sid, index)
    indexed = {rid for ids in index.values() for rid in ids}
    routes: Counter[str] = Counter()
    signals: Counter[str] = Counter()
    missing = []
    with raw.open("rb") as source:
        for line in source:
            record = json.loads(line)
            row = json.loads(next(rows))
            label = record["label"]
            ident = f"{sid}/{label}"
            if row["id"] != ident or row["revision"] != record["revision"]:
                raise ValueError(f"inventory join failed for {ident}")
            record.update(id=ident, snapshot=sid, source=sid.split(":")[0])
            screen = _screen(record)
            family, owner, action = _route(row, screen["signals"])
            if "host_adjustment" in screen["rate_review"]:
                action += " and verify rate adjustments and units in host code"
            signals.update(screen["signals"])
            routes[family] += 1
            path = dict(
                id=ident,
                configuration=key,
                label=label,
                line=record["line"],
                conversion=row["outcome"],
                first_diagnostic=row["first_diagnostic"],
                family=family,
                owner=owner,
                action=action,
                confidence={
                    "stages": "observed where tested",
                    "budget": "unresolved"
                    if screen["source_atom_delta"] is None
                    else "listed equation only",
                    "action": "provisional",
                },
                product_bins=record["metadata"].get("product_bins", []),
                source_species=sorted(
                    record["reactants"].keys() | record["products"].keys()
                ),
                native_columns=sorted(
                    (record["mechanism"] or {}).get("species", {})
                ),
                term_index="verified"
                if ident in indexed
                else "verified absent",
                filter_hit="passed" if ident in matched else "untested",
                listing="passed",
                snapshot_lock="passed",
                show="untested",
                singleton_attempts=[],
                physical_validation="untested",
                **screen,
            )
            if family == "listing":
                missing.append(ident)
            if (
                (key, label) in CASES
                or routes[family] == 1
                or family == "listing"
            ):
                shown = catalog.show(ident)
                if audit.store._json(
                    {k: shown[k] for k in record}
                ) != audit.store._json(record):
                    raise ValueError(f"show mismatch: {ident}")
                path["show"] = "passed"
                probes[f"{key}/{label}"] = dict(
                    id=ident,
                    equation=record["equation"],
                    expression=record["expression"],
                    metadata=record["metadata"],
                )
                path["singleton_attempts"] = [
                    boxes.attempt(catalog, reader, work, key, record, close)
                    for close in (False, True)
                ]
            stream.write(audit.store._json(path) + "\n")
    return dict(
        routes=routes,
        signals=signals,
        missing_stoichiometry=missing,
        **search,
    )


def _assess(work, output):
    catalog = ChemistryCatalog(work / "isolated.db")
    audit._inventory(catalog, work, output)
    inventory = json.loads((output / "summary.json").read_bytes())
    reader = ChemistryCatalog(work / "fresh.db")
    results = {}
    probes: dict[str, dict] = {}
    paths = output / "pathways.jsonl"
    with (
        (output / "records.jsonl").open("rb") as rows,
        paths.open("w", encoding="utf-8") as stream,
    ):
        for key, config in sorted(inventory["configurations"].items()):
            results[key] = _assess_snapshot(
                catalog,
                reader,
                work,
                key,
                config["snapshot"],
                rows,
                stream,
                probes,
            )
        if rows.read(1) or any(
            f"{k}/{label}" not in probes for k, label in CASES
        ):
            raise ValueError("incomplete inventory or case coverage")
    with catalog._db() as db:
        count = db.execute("SELECT count(*) FROM terms").fetchone()[0]
    if count != sum(s["terms"] for s in results.values()):
        raise ValueError("orphan index terms")
    with paths.open("rb") as data:
        report = dict(
            titration=dict(
                initial_umol_m3={"NO": 1, "O3": 1, "NO2": 0, "O2": 0},
                molar_mass_kg_mol=boxes.MASSES,
                temperature_K=298,
                elapsed_s=60,
                method="rk23",
                solver_rtol=1e-8,
                solver_atol_mol_m3=1e-16,
                comparison_atol=0,
            ),
            binding_only_kg_mol=boxes.FORMALDEHYDE,
            configurations=results,
            rate_guidance=(
                "Parsed tuples and units are importer interpretations. "
                "Verify effective rates, adjustments and units in host code "
                "even without a rate_review warning. Row unit_evidence "
                "lists field locations or unknown status. Nested "
                "input_metadata.unit_evidence records provenance."
            ),
            family_inputs=FAMILY_INPUTS,
            probes=probes,
            inventory=inventory,
            component_rtol=boxes.COMPONENT_RTOL,
            budget_rtol=boxes.BUDGET_RTOL,
            paths_sha256=hashlib.file_digest(data, "sha256").hexdigest(),
        )
    (output / "assessment.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def assess(output: Path) -> None:
    """Publish only complete reports into a new directory."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory() as scratch,
        TemporaryDirectory(dir=output.parent) as staging,
    ):
        _assess(Path(scratch), Path(staging))
        Path(staging).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    assess(parser.parse_args().output)
