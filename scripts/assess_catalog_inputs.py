"""Trace catalog 1.0.0 from snapshot listing to selected CPU box checks.

Run python -m scripts.assess_catalog_inputs --output .artifacts/catalog-inputs
from the checkout. Uses only pinned files and disposable SQLite databases.
See the gas chemistry qualification for the interpretation of each stage.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.dynamics.chemistry.catalog import ChemistryCatalog
from particula.dynamics.chemistry.catalog.native import FORMULAS, _elements
from scripts import audit_chemistry_catalog as audit
from scripts import catalog_box_checks as boxes

# The first diagnostic suggests an owner. Independent source
# screens below can identify simultaneous obstacles even on a different path.
ROUTES = {
    "source equation requires an external material budget": (
        "budget",
        "host scientist",
        "trace omitted pools and signed exchanges",
    ),
    "requires source rate expression or forcing": (
        "expression",
        "kineticist",
        "resolve operators, pools and forcing",
    ),
    "requires a source photolysis frequency": (
        "photolysis",
        "radiation scientist",
        "map branch J and verify budgets",
    ),
    "unmapped molecular identity": (
        "identity",
        "curator",
        "verify species or define lumped pool",
    ),
    "requires CAMx compound or host-defined rate": (
        "CAMx rate",
        "host developer",
        "match deck type to rate routine",
    ),
    "requires host kinetic orders or fixed reservoirs": (
        "orders",
        "host scientist",
        "reconcile orders and fixed inventory",
    ),
    "requires a different reaction order or an open budget": (
        "open",
        "host scientist",
        "recover missing side or document boundary",
    ),
    "requires CMAQ special rate operator": (
        "CMAQ rate",
        "host developer",
        "recover operator and dependencies",
    ),
    "requires a prescribed reservoir": (
        "reservoir",
        "box owner",
        "supply reservoir history and exchange",
    ),
    "requires fractional or diagnostic stoichiometry": (
        "yield",
        "host scientist",
        "establish yield basis and conservation",
    ),
    "requires source falloff or compound rate law": (
        "falloff",
        "kineticist",
        "recover host law and collider dependencies",
    ),
    "requires a host-defined rate routine": (
        "routine",
        "host developer",
        "trace source routine and input units",
    ),
    "requires matching CAMx stoichiometry listing": (
        "listing",
        "curator",
        "obtain matching numbered stoichiometry",
    ),
    "requires SOAP bin inventory and prescribed OH exposure": (
        "aging",
        "aerosol scientist",
        "resolve bins, host rate and OH history",
    ),
    "requires prescribed oxidants and NOx-dependent SOAP yields": (
        "SOAP",
        "aerosol scientist",
        "supply oxidants, yields and density map",
    ),
    "requires review of implicit species in KPP annotation": (
        "annotation",
        "curator",
        "resolve implicit species against host",
    ),
}
EXCHANGE = (
    "Convert signed molecular tendencies from verified host units to "
    "mol/m³/s using density and the dry or moist air basis as needed. "
    "Preserve explicit lumped bases. Native gas columns use kg/m³."
)
FAMILY_INPUTS = {
    "default": (
        "Box owner supplies gas kg/m³, masses kg/mol and measured or "
        "prescribed T (K)."
    ),
    "oxygen_only": (
        "Box owner justifies closure and supplies evolving O2 (kg/m³) "
        "with the other gas columns."
    ),
    "budget": "Host scientist traces source and boundary terms. " + EXCHANGE,
    "open": "Curator recovers missing sides from host equations. " + EXCHANGE,
    "expression": (
        "Kineticist checks companion definitions and pool concentrations "
        "in the source rate basis."
    ),
    "photolysis": (
        "Check for a diagnostic conflict first. For confirmed branches "
        "obtain J (1/s) from a measurement or radiation model."
    ),
    "identity": (
        "Curator checks species, kg/mol or host pool basis. For paired M "
        "verify collider concentration and kinetics with the host."
    ),
    "CAMx rate": (
        "Match deck type and concentration/time units to the host rate "
        "routine. Check each parameter there."
    ),
    "orders": (
        "Host scientist maps kinetic orders to the rate deck and supplies "
        "fixed concentrations in its units."
    ),
    "CMAQ rate": (
        "Recover operator, referenced rates and dimensions from the CMAQ "
        "mechanism and driver."
    ),
    "reservoir": (
        "Box owner supplies measured or modeled fixed concentrations in "
        "verified host units and tracks replenishment or removal. "
    )
    + EXCHANGE,
    "yield": (
        "Host scientist checks product coefficients against source "
        "molecular, carbon or mass yields."
    ),
    "falloff": (
        "Recover the host pressure law, efficiencies and collider number "
        "density [M] in source units. "
        "Derive density from measured T (K) and pressure (Pa) where "
        "justified."
    ),
    "routine": (
        "Host developer verifies arguments, output units and reference "
        "tendencies against the source routine."
    ),
    "listing": (
        "Curator matches numbered stoichiometry and switches to the deck. "
        "Deck units cannot identify species."
    ),
    "aging": (
        "Host supplies bin inventory, OH (ppm), exposure (h) and aging "
        "coefficient (1/ppm/h). Check yield basis."
    ),
    "SOAP": (
        "Host supplies precursor and oxidant profiles, NOx interpolation "
        "and density scaling for raw ppm/ppm yields."
    ),
    "annotation": (
        "Curator verifies KPP comments against active equations, fixed "
        "fields and host concentration units."
    ),
}

# Curated comments apply only to this catalog snapshot. The assessment
# neither downloads the mechanism nor evaluates the adjustments.
E3SM_SNAPSHOT = (
    "e3sm:chemUCI-Linoz-v3@"
    "79287857e06646c5359ef65103296085845bd1c1e44a291627508dbee24e2b23"
    ":catalog@22157d9d64456a6f279f4bcd39f4680724fa2a9436ffa3839d3bafd32f04e018"
)
E3SM_MECHANISM = {
    "url": (
        "https://raw.githubusercontent.com/E3SM-Project/E3SM/v3.0.0/"
        "components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in"
    ),
    "sha256": (
        "88b6ede893374e17da718e56d1cc8f2a0b20e1dec1e6c0a611d184bab6e37514"
    ),
}
QUENCHING = "J(jo1d) scaling and quenching by N2, O2 and H2O"
DIVISION = "forward rate divided by the listed quantity"
E3SM_COMMENTS = {
    "uci1": ("174, 177-182", QUENCHING + " with conflicting temperature signs"),
    "uci2": ("177-182", QUENCHING),
    "uci3": ("177-182", QUENCHING),
    "uci4": ("199", "water enhancement"),
    "uci5": ("201", "water enhancement"),
    "uci6": ("213-215", "custom coefficients in llnl_O1D_to_2OH_adj.F90"),
    "uci7": ("221", DIVISION),
    "uci8": ("223", DIVISION),
    "uci9": ("225", DIVISION),
}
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


def _paired_collider(record):
    """Only cancel an identical bare fixed M in the listed atom ledger."""
    meta = record["metadata"]
    return (
        "M" in meta.get("fixed_species", [])
        and "M" not in meta.get("elements", {})
        and not meta.get("annotated_equation")
        and "{" not in record["equation"]
        and record["reactants"].get("M", 0) > 0
        and record["reactants"]["M"] == record["products"].get("M")
    )


def _material(record, paired):
    """Signed atoms per source extent, excluding photons, before closure."""
    meta = record["metadata"]
    declared = meta.get("elements", {})
    unknown = set()
    delta: defaultdict[str, Decimal] = defaultdict(Decimal)
    sides = record["reactants"], record["products"]
    for sign, side in zip((-1, 1), sides, strict=True):
        for name, n in side.items():
            if name == "hv" or (name == "M" and paired):
                continue
            atoms = declared.get(name)
            if atoms is None and name in FORMULAS:
                atoms = _elements(name)
            if not atoms:
                unknown.add(name)
                continue
            for atom, count in atoms.items():
                delta[atom] += sign * Decimal(str(n)) * count
    # Bin yields do not describe a closed molecular product side.
    if unknown or not all(sides) or "yield_basis" in meta:
        return sorted(unknown), None
    return [], {k: float(v) for k, v in delta.items() if v}


def _input_evidence(record):
    """Retain deck and SOAP inputs even without a simple rate model."""
    meta = record["metadata"]
    sources = []
    if record.get("rate_model"):
        sources.append("raw_rate_model")
    inputs = {}
    if "source_rate_units" in meta or "yield_unit" in meta:
        inputs = meta
        sources.append("input_metadata")
    return dict(
        input_metadata=inputs,
        unit_evidence=sources or ["unknown, verify with host"],
    )


def _rate_review(record, text):
    """Flag ambiguous source evidence without changing the pinned denial."""
    if (
        record["source"] == "e3sm"
        and record.get("snapshot") == E3SM_SNAPSHOT
        and record["label"] in E3SM_COMMENTS
    ):
        lines, note = E3SM_COMMENTS[record["label"]]
        return {
            "host_adjustment": dict(
                **E3SM_MECHANISM, comment_lines=lines, comment=note
            )
        }
    kinetics = record["kinetics"]
    if not kinetics:
        return {}
    photo = record["native_issue"] == "requires a source photolysis frequency"
    if record["source"] in {"camx", "pmcamx"} and kinetics[0] == 0:
        return {
            "zero_deck_prefactor": (
                "photolysis placeholder" if photo else "unresolved host meaning"
            )
        }
    # The KPP reader also matches hv embedded in a species name (HVMK).
    equation = record["equation"]
    if (
        photo
        and record["source"] == "mcm"
        and "hv" in equation.lower()
        and not re.search(r"\bhv\b", equation, re.I)
        and not re.search(r"\bJ\s*\(", text, re.I)
        and kinetics[0] > 0
    ):
        return {
            "photolysis_conflict": "unresolved numeric rate without hv or J"
        }
    return {}


def _screen(record):
    """Scan explicit dependencies without evaluating or repairing a rate."""
    meta = record["metadata"]
    lhs, rhs = record["reactants"], record["products"]
    orders = meta.get("orders")
    paired = _paired_collider(record)
    unknown, delta = _material(record, paired)
    definitions = meta.get("rate_definitions", {})
    text = " ".join([record["expression"], *definitions.values()])
    tokens = set(re.findall(r"\b[A-Za-z_]\w*\b", text))
    declared = set(meta.get("fixed_species", []))
    fixed = declared & (lhs.keys() | rhs.keys() | tokens)
    annotations = re.findall(r"\{[^{}]*\}", record["equation"])
    candidates = declared & set(re.findall(r"\b\w+\b", " ".join(annotations)))
    references = {name for name in declared if f"C_{name}" in tokens}
    review = _rate_review(record, text)
    flags = {
        "missing_side": not lhs or (not rhs and not meta.get("product_bins")),
        "unmapped": bool(unknown),
        "atom_residual": bool(delta),
        "fractional_or_signed": any(
            n <= 0 or not float(n).is_integer()
            for side in (lhs, rhs)
            for n in side.values()
        ),
        "annotation": bool(annotations),
        "host_orders": orders is not None and orders != lhs,
        "RO2": "RO2" in tokens,
        "fixed": bool(fixed),
        "paired_fixed_M": paired,
        "bin_yield": "yield_basis" in meta,
        "rate_definitions": bool(definitions),
        "no_simple_rate": record["kinetics"] is None,
    }
    return dict(
        signals=sorted({k for k, v in flags.items() if v} | review.keys()),
        raw_rate_model=record.get("rate_model"),
        rate_review=review,
        raw_expression=record["expression"],
        annotations=annotations,
        provisional_fixed=sorted(candidates | references),
        concentration_references=sorted(f"C_{name}" for name in references),
        unknown=unknown,
        source_atom_delta=delta,
        fixed=sorted(fixed),
        orders=orders,
        rate_definitions=sorted(definitions),
        **_input_evidence(record),
    )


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
