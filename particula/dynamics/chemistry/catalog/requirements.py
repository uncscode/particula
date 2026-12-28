"""Build a detached, read-only requirements report for a catalog selection."""

import re
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from math import isfinite
from sys import float_info

from particula.dynamics.chemistry.catalog import corrections
from particula.dynamics.chemistry.catalog.camx import NO2_PHOTOLYSIS_LOCK
from particula.dynamics.chemistry.catalog.e3sm import (
    HO2_SELF_LOCKS,
    HO2NO2_LOCK,
)
from particula.dynamics.chemistry.catalog.evidence import (
    E3SM_MECHANISM,
    FAMILY_INPUTS,
    ROUTES,
    _screen,
)
from particula.dynamics.chemistry.catalog.inputs import (
    Input,
    channel_inputs,
    falloff_inputs,
    ho2_self_inputs,
    photolysis_inputs,
)
from particula.dynamics.chemistry.catalog.native import (
    ALIASES,
    FORMULAS,
    _elements,
    _falloff_mechanism,
    _ho2_self_mechanism,
    _is_titration,
    _local_identity_conflicts,
    _native_rate,
    _photolysis_mechanism,
    _valid_elements,
    channel_diagnostic,
    locked_mechanism,
)
from particula.dynamics.chemistry.catalog.operators import pinned_operator
from particula.dynamics.chemistry.catalog.readers import (
    _corroborated_rate_model,
    _finite_number,
    _valid_kinetics,
    _valid_rate_metadata,
    _valid_rate_model,
    _valid_rate_units,
)
from particula.dynamics.chemistry.catalog.reservoir import (
    RESERVOIR_LOCK_FORMAT,
    discovery,
    oxygen_uptake,
)
from particula.dynamics.chemistry.catalog.ro2 import describe_pools
from particula.dynamics.chemistry.catalog.store import NATIVE_LOCK_FORMAT
from particula.dynamics.chemistry.mechanism import ReactionMechanism

FORMAT = "particula.chemical-requirements/1"

# The offline assessment describes a pinned release. A selection can also
# include unverified local tables with the same labels and different units.
GUIDANCE = {
    **FAMILY_INPUTS,
    "proposed_correction": (
        "Unconfirmed Particula hypothesis. Supply the effective native "
        "species and review the species assignment and any O2 term."
    ),
    "reviewed_reservoir": (
        "Supply the declared gas column. Choose evolving, constant prescribed "
        "or time-series ownership in GasChemistry."
    ),
    "SOAP": (
        "Map precursors and oxidants to the declared yield bins. Check "
        "each table's unit evidence, NOx endpoints and density scaling."
    ),
    "aging": (
        "Map source and target gas bins. Verify OH exposure and the "
        "aging coefficient against each host's unit evidence."
    ),
}


def _check_photolysis_link(record, manifest, selected):
    """Check the header link even when the primary row was not selected."""
    meta = record["metadata"]
    link = meta["photolysis_link"]
    if (
        record["source"] not in {"camx", "pmcamx"}
        or meta.get("deck_photolysis") != "secondary"
        or not isinstance(link, dict)
        or link.keys() != {"primary", "scale"}
    ):
        raise ValueError("invalid secondary photolysis link")
    if not _finite_number(link["scale"]):
        raise ValueError(f"{record['id']}: invalid secondary photolysis scale")
    primary = link["primary"]
    count = manifest.get("count")
    if (
        type(count) is not int
        or primary == record["label"]
        or any(
            not isinstance(label, str)
            or not re.fullmatch(r"[1-9][0-9]*", label)
            or int(label) > count
            for label in (primary, record["label"])
        )
    ):
        raise ValueError("invalid primary or secondary photolysis ID")
    parent = selected.get(f"{record['snapshot']}/{primary}")
    if parent and parent["metadata"].get("deck_photolysis") != "primary":
        raise ValueError("photolysis link does not reference a primary row")


def _check_source_rate(record):
    """Validate rate fields when conversion relies on the source."""
    if record["kinetics"] is not None and not _valid_kinetics(
        record["kinetics"]
    ):
        raise ValueError(
            f"{record['id']}: source kinetics must contain four finite numbers"
        )
    model = record.get("rate_model")
    if model is not None and not _valid_rate_model(model):
        raise ValueError(f"{record['id']}: invalid source rate_model")
    if not _valid_rate_metadata(record["metadata"]):
        raise ValueError(f"{record['id']}: invalid source_rate_units")


def _check_source(record):
    """Validate the source fields used to construct and inspect a channel."""
    meta = record["metadata"]
    if "kinetic_order" in meta and not _finite_number(meta["kinetic_order"]):
        raise ValueError(f"{record['id']}: invalid kinetic_order")
    if "mechanism" not in record:
        _check_source_rate(record)
    if not isinstance(meta.get("elements", {}), dict):
        raise ValueError(f"{record['id']}: metadata.elements must be a mapping")
    for side in ("reactants", "products"):
        if not isinstance(record[side], dict):
            raise ValueError(f"invalid {side} in {record['id']}")
        for name, value in record[side].items():
            if not _finite_number(value):
                raise ValueError(
                    f"invalid coefficient for {name} in {record['id']} {side}"
                )


def _check_record(record, snapshots, selected):
    sid = record["snapshot"]
    manifest = snapshots[sid]
    if (
        record["id"] != f"{sid}/{record['label']}"
        or record["source"] != manifest["source"]
        or not manifest["files"]
        or not record["revision"]
        or not isinstance(record["metadata"], dict)
    ):
        raise ValueError("invalid selection record")
    _check_source(record)
    if "photolysis_link" in record["metadata"]:
        _check_photolysis_link(record, manifest, selected)
    if "mechanism" in record:
        try:
            _check_native(record, manifest)
        except OverflowError as exc:
            raise ValueError(
                f"{record['id']}: invalid native number outside float range"
            ) from exc
        except ValueError as exc:
            raise ValueError(f"{record['id']}: {exc}") from exc


def _check_native(record, manifest):
    """Keep the source reaction ID in the native parser's diagnostic."""
    if type(record["requires_closed_oxygen"]) is not bool:
        raise ValueError("invalid record oxygen policy")
    if record["mechanism"] is None:
        if not record["native_issue"]:
            raise ValueError("missing conversion diagnostic")
        return
    mechanism = ReactionMechanism.from_dict(record["mechanism"])
    if (
        len(mechanism.reactions) != 1
        or mechanism.version != 1
        or mechanism.reactions[0].law in ("photolysis", "e3sm_ho2no2")
        or mechanism.reactions[0].name != record["source_id"]
        or record["native_issue"]
    ):
        raise ValueError(
            "expected one catalog gas reaction, special laws require "
            "the original isolated lock"
        )
    if (
        record["source_id"]
        != f"{manifest['source_snapshot']}/{record['label']}"
    ):
        raise ValueError("inconsistent source identity")


def _check_selection(lock):
    records = lock["reactions"]
    if (
        type(lock["close_oxygen"]) is not bool
        or not isinstance(records, list)
        or not records
        or (
            lock["format"] != corrections.FORMAT
            and (lock["format"] in (NATIVE_LOCK_FORMAT, RESERVOIR_LOCK_FORMAT))
            != any("mechanism" in r for r in records)
        )
        or {r["snapshot"] for r in records} != set(lock["snapshots"])
    ):
        raise ValueError("invalid catalog selection")
    selected = {r["id"]: r for r in records}
    if [r["id"] for r in records] != sorted(selected):
        raise ValueError("invalid catalog selection")
    for record in records:
        _check_record(record, lock["snapshots"], selected)


def _bin_blockers(meta):
    """Distinguish precursor tables from aging transfers and molecular sides."""
    aging = meta.get("kind") == "aging"
    blockers = {
        "bin_mapping": "map source and target gas bins"
        if aging
        else "map precursor and declared yield bins to host inventory",
        "oxidant_exposure": "supply OH history and elapsed time"
        if aging
        else "supply oxidant history and elapsed time",
        "rate_law": "implement the host aging law"
        if aging
        else "implement host precursor loss and production",
        "yield_basis": "verify the gas-bin transfer factor"
        if aging
        else "verify the precursor yield basis before scaling",
    }
    if not meta.get("unit_evidence"):
        blockers["rate_units"] = "verify rate, time and yield units with host"
    if not aging:
        if meta["low_nox_yields"] != meta["high_nox_yields"]:
            blockers["nox_interpolation"] = (
                "resolve NOx regime and interpolation"
            )
        if meta["product_bins"]:
            blockers["density_scaling"] = "obtain host density scaling per bin"
    return blockers


def _operator_blockers(row):
    blockers = {}
    if row["metadata"].get("deck_photolysis") == "secondary":
        if "photolysis_link" not in row["metadata"]:
            blockers["photolysis_link"] = "recover missing primary ID and scale"
        elif row["metadata"]["photolysis_link"]["scale"] < 0:
            blockers["photolysis_scale"] = (
                "negative scale conflicts with nonnegative J for positive "
                "primary forcing, resolve host convention before use"
            )
    operator = row["dependencies"].get("operator")
    if operator:
        if operator["density"]:
            blockers["air_density"] = "resolve host number density and basis"
        if operator["references"]:
            blockers["rate_reference"] = (
                "verify referenced host rates and units"
            )
        if "condition" in operator:
            blockers["host_condition"] = "resolve daylight and marine coverage"
    return blockers


def _blockers(row):
    """Keep unresolved work distinct from raw flags and the first denial."""
    blockers = {}
    if row["export_issue"]:
        blockers["native_conversion"] = row["export_issue"]
    if "heterogeneous" in row["dependencies"]:
        blockers["heterogeneous_uptake"] = (
            "verify whether the native gas rate represents host uptake"
            if row["native_reaction"]
            else "resolve particle uptake or document an external host rate"
        )
    if row["native_reaction"]:
        return blockers
    signals = row["signals"]
    if "bin_yield" in signals:
        return blockers | _bin_blockers(row["metadata"])
    blockers.update(_operator_blockers(row))
    checks = {
        "missing_side": "recover source stoichiometry or boundary",
        "atom_residual": "reconcile listed material budget",
        "unmapped": "resolve unknown identities, phases or pools",
        "fractional_or_signed": "verify diagnostic or yield basis",
        "annotation": "resolve annotations against host equations",
        "host_orders": "establish orders separately from stoichiometry",
        "paired_fixed_M": "obtain collider dependence and efficiencies",
        "RO2": "resolve member concentrations and pool definition",
        "host_adjustment": "verify host corrections before using coefficients",
        "zero_deck_prefactor": "recover deck switches or host replacement",
        "photolysis_conflict": "resolve embedded hv and numeric rate",
    }
    blockers.update(
        {key: action for key, action in checks.items() if key in signals}
    )
    if set(row["fixed"]) - {"M"}:
        blockers["reservoir"] = "resolve prescribed inventory and exchange"
    if row["dependencies"]["photolysis"] == "source diagnostic":
        blockers["photolysis"] = (
            "obtain primary J and verify scaled secondary forcing"
            if "photolysis_link" in row["metadata"]
            else "obtain branch J and implement forcing"
        )
    if row["dependencies"]["photolysis"] == "conflicting evidence":
        blockers.setdefault(
            "photolysis_conflict", "verify the source diagnostic"
        )
    units = row["metadata"].get("source_rate_units")
    if "source_rate_units" in row["metadata"] and (
        not _valid_rate_units(units) or not units["concentration_unit"]
    ):
        blockers["rate_units"] = "verify source concentration and time units"
    if "no_simple_rate" in signals:
        blockers["rate_law"] = "recover and implement host kinetics"
    return blockers


def _host_routine(record, digest):
    """Cite conditional chemUCI dependencies separately from the source deck."""
    if record["source"] != "e3sm" or digest != E3SM_MECHANISM["sha256"]:
        return None
    label = record["label"]
    if label in {"uci1", "uci2", "uci3"}:
        lines = "139-164"
        condition = f"jo1dU and {label} indices positive"
        caution = (
            "N2 and O2 quenching coefficients are interchanged relative "
            "to the mechanism comments. Check the uci1 temperature sign."
        )
    elif label in {"uci4", "uci5"}:
        lines = "139-141, 166-173"
        condition = "uci4 and H2O indices positive for both adjustments"
        caution = "verify the water enhancement and invariant mapping"
    elif label == "uci6":
        lines = "139-141, 175-181"
        condition = "uci6 index positive"
        caution = (
            "Mechanism lines 210-215 suggest complementary lhno3 and uci6 "
            "terms. The uci6 tuple is a placeholder. "
            "The routine uses m once in the low-pressure term. "
            "The mechanism comment appears to include M twice."
        )
    elif label in {"uci7", "uci8", "uci9"}:
        lines = "183-200"
        condition = f"{label} and corresponding forward indices positive"
        caution = "verify forward and divisor units and collider handling"
    else:
        return None
    return dict(
        url=(
            "https://raw.githubusercontent.com/E3SM-Project/E3SM/v3.0.0/"
            "components/eam/src/chemistry/mozart/llnl_O1D_to_2OH_adj.F90"
        ),
        sha256="a0e6c14909126b80969e8fa25392f1f48a8c7d00868fb82fdae0ac1ca047c24b",
        lines=f"49-61, 93-96, {lines}",
        condition=condition,
        caution=caution,
        forward_rate={"uci7": "HO2NO2f", "uci8": "N2O5f", "uci9": "PANf"}.get(
            label
        ),
    )


def _photolysis(record, issue, routine, native):
    meta = record["metadata"]
    expressions = [
        record["expression"],
        *meta.get("rate_definitions", {}).values(),
    ]
    if routine and record["label"] in {"uci1", "uci2", "uci3"}:
        return "host adjustment"
    if (
        meta.get("deck_photolysis") in {"primary", "secondary"}
        or any(n.lower() == "hv" for n in record["reactants"])
        or any(re.search(r"\bJ\s*\(", expr, re.I) for expr in expressions)
        or "/<" in record["expression"]
    ):
        return "source diagnostic"
    if "photolysis" in issue:
        # KPP's historical substring match also finds HVMK and NOTJ(...).
        if record["source"] in {"mcm", "wrf-chem", "cmaq"}:
            return "conflicting evidence"
        return "source diagnostic"
    if native:
        return "absent from native law"
    return "unknown"


def _source_dependencies(row, manifest):
    """Interpret deck, heterogeneous and bin evidence on the detached row."""
    meta = row["metadata"]
    operator = pinned_operator(row, manifest["files"][0]["sha256"])
    if operator:
        row["dependencies"]["operator"] = operator
    if "photolysis_link" in meta:
        row["dependencies"]["primary_photolysis"] = dict(
            **meta["photolysis_link"], snapshot=row["snapshot"]
        )
    if "rate_type" in meta:
        row["dependencies"]["deck_photolysis"] = meta.get(
            "deck_photolysis",
            "unknown, header lists absent or incomplete"
            if manifest.get("importer_version") == 7
            else "unknown, header designation not retained",
        )
    if row["source"] in {"waccm", "e3sm"} and re.fullmatch(
        r"usr_\w+_aer", row["label"], re.I
    ):
        row["dependencies"]["heterogeneous"] = "provisional routine name"
    if row["source"] == "cmaq" and re.search(
        r"\bHETERO_\w+", row["raw_expression"], re.I
    ):
        row["dependencies"]["heterogeneous"] = (
            "source operator, verify host law"
        )
    if "yield_bins" in meta:
        if meta["product_bins"]:
            row["dependencies"]["yield_table"] = "low and high NOx endpoints"
        else:
            # The raw discovery screen sees an empty right side. The full
            # table establishes zero yields for every declared bin.
            row["dependencies"]["yield_table"] = "all declared bin yields zero"
            row["signals"] = [
                signal for signal in row["signals"] if signal != "missing_side"
            ]


def _channel(record, manifest, close_oxygen):
    """Inspect the source before considering any reviewed gas term."""
    native, issue = channel_diagnostic(record, close_oxygen=close_oxygen)
    oxygen = "unchanged"
    if "--close-oxygen" in issue:
        oxygen = "explicit choice required"
    elif (
        native
        and close_oxygen
        and "--close-oxygen" in channel_diagnostic(record)[1]
    ):
        oxygen = "explicit evolving O2"

    digest = manifest["files"][0]["sha256"]
    screen = _screen(dict(record, native_issue=issue), digest=digest)
    routine = _host_routine(record, digest)
    key = (
        "unmapped molecular identity"
        if issue.startswith("unmapped molecular identity ")
        else issue
    )
    family = ROUTES.get(key, ("other" if issue else "default",))[0]
    if oxygen != "unchanged":
        family = "oxygen_only"
    row = dict(
        source=record["source"],
        snapshot=record["snapshot"],
        label=record["label"],
        revision=record["revision"],
        line=record["line"],
        equation=record["equation"],
        reactants=record["reactants"],
        products=record["products"],
        metadata=record["metadata"],
        raw_kinetics=record["kinetics"],
        host_routine=routine,
        dependencies={
            "gas_inventory": "native"
            if native
            else "unknown"
            if not record["reactants"] and not record["products"]
            else "host bins"
            if "bin_yield" in screen["signals"]
            else "provisional",
            "photolysis": _photolysis(record, issue, routine, native),
        },
        aliases={
            name: ALIASES[name]
            for name in sorted(
                ALIASES.keys()
                & (record["reactants"].keys() | record["products"].keys())
            )
        },
        source_id=record.get("source_id", record["id"]),
        export_issue=issue,
        native_reaction=native,
        oxygen=oxygen,
        family=family,
        **screen,
    )
    _source_dependencies(row, manifest)
    row["blockers"] = _blockers(row)
    delta = row["source_atom_delta"]
    if delta and not all(map(isfinite, delta.values())):
        row["source_atom_delta"] = None
        row["blockers"]["atom_residual"] = "listed atom difference overflowed"
    return row


def _requires_external_input(quantity, provider, status):
    """Identify inputs that a standalone native gas law cannot supply."""
    return status == "required" and (
        provider in {"host", "measurement"} or quantity == "RO2 pool"
    )


def _material_only(record, manifest):
    """Require a usable source law independent of the missing gas term."""
    row = _channel(record, manifest, False)
    # _native_rate converts molecular number densities and seconds only.
    if (
        set(row["blockers"]) != {"native_conversion", "atom_residual"}
        or "raw_rate_model" not in row["unit_evidence"]
        or row["raw_rate_model"]["concentration_unit"] != "molecule/cm^3"
        or row["raw_rate_model"]["time_unit"] != "s"
        or row["host_routine"]
        or "operator" in row["dependencies"]
        or row["dependencies"]["photolysis"] != "unknown"
    ):
        return False
    # The checked molecular law replaces the provisional rate placeholder.
    # Inspect the original inputs before a native rate hides host variables.
    return not any(
        item.quantity != "effective rate law"
        and _requires_external_input(item.quantity, item.provider, item.status)
        for item in channel_inputs(row, set())
    )


def _signature(row):
    """Screen matching sides, including unsupported and aliased pathways."""
    native = row["native_reaction"]
    sides = []
    for key in ("reactants", "products"):
        terms: Counter[str] = Counter()
        for name, count in (native or row)[key].items():
            name = name.removeprefix("gas:")
            terms[ALIASES.get(name, name)] += count
        sides.append(tuple(sorted(terms.items())))
    meta = row["metadata"]
    if meta.get("kind") == "aging":
        # Compare the same source-to-target bin transfer across variants,
        # even when its yield changes. Other targets are separate branches.
        return (
            "aging",
            sides[0],
            tuple(sorted(row["products"])),
            meta["oxidant"],
            meta["host_rate"],
        )
    # Track potential double counting even before the oxygen decision.
    # This key never changes the source, inputs or native conversion.
    if _is_titration(row["reactants"], row["products"]):
        return ("ozone titration",)
    if sides[0] and sides[1]:
        return tuple(sides)
    return None


def _signatures(row):
    """Index declared slots and active products separately for SOAP."""
    meta = row["metadata"]
    if "yield_bins" in meta:
        # The reader preserves precursor then oxidant in the equation.
        # Labels are positional. Either endpoint can cross zero and unused
        # slots can change without changing the active products.
        roles = row["equation"].split(" ->")[0]
        yield "declared", roles, tuple(sorted(meta["yield_bins"]))
        if meta["product_bins"]:
            yield "active", roles, tuple(sorted(meta["product_bins"]))
    else:
        key = _signature(row)
        if key:
            yield key


def _variants(channels, inputs):
    """Index candidates once. Preserve all owners even after a rejection."""
    pathways = defaultdict(list)
    variants: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for rid, row in channels.items():
        for key in _signatures(row):
            pathways[key].append(rid)
        declared = row["metadata"].get("elements", {})
        for name in row["reactants"].keys() | row["products"].keys():
            column = ALIASES.get(name, name)
            variants["alias"][column][name].add(rid)
            if _valid_elements(declared.get(name)):
                variants["composition"][column][
                    tuple(sorted(declared[name].items()))
                ].add(rid)
            if name in FORMULAS:
                variants["composition"][column][
                    tuple(sorted(_elements(name).items()))
                ].add(rid)
    for item, ids in inputs.items():
        if item.species and item.role in {"evolving", "product", "prescribed"}:
            column = ALIASES.get(item.species, item.species)
            owner = "prescribed" if item.role == "prescribed" else "inventory"
            variants["ownership"][column][owner].update(ids)
    return pathways, variants


def _binary_parts(value):
    """Split a positive integer or float into odd part times 2**exponent."""
    numerator, denominator = value.as_integer_ratio()
    scale = numerator & -numerator
    return numerator // scale, scale.bit_length() - denominator.bit_length()


def _prefactor_key(a, b, reference):
    """Compare A / T_ref**b exactly for a common exponent b = p/q."""
    p, q = b.as_integer_ratio()
    x, i = _binary_parts(a)
    y, j = _binary_parts(reference)
    # Raising to q gives (x**q / y**p) * 2**(i*q - j*p). Keep powers
    # of two separate, even for subnormal inputs or enormous exponents.
    scale = i * q - j * p
    # Since p and q are coprime, differing odd parts could compensate
    # only if the reduced A ratio is a |p|-th power and the reference
    # ratio a q-th power. Neither can have a nontrivial component that
    # big: even integer fields must fit in the finite float range.
    if max(abs(p), q) >= float_info.max_exp:
        return scale, x, y
    return scale, Fraction(x**q) / Fraction(y) ** p


def _solver_rate(rate):
    """Represent each validated native field at Reaction.parse precision."""
    # JSON integers can differ even when they become the same native float.
    # Keep the originals in the lock and in the inspection report.
    return {
        key: float(value) if type(value) is int else value
        for key, value in rate.items()
    }


def _rate_key(rate):
    """Compare solver laws, allowing equivalent parameterizations."""
    if rate["type"] == "constant":
        return "arrhenius", rate["units"], 0, 0, rate["k"]
    if rate["type"] != "arrhenius":
        return tuple(sorted(rate.items()))
    a, b = rate["A"], rate["b"]
    if a == 0:
        return "arrhenius", rate["units"], 0, 0, 0
    key = _prefactor_key(a, b, rate["T_ref_K"]) if b else a
    return "arrhenius", rate["units"], b, rate["Ea_J_per_mol"], key


def _branch_rates(row, order):
    """Compare native laws and corroborated molecular laws independently."""
    rate = _solver_rate(row["native_reaction"]["rate"])
    yield "native", _rate_key(rate)
    # Scaling A for bimolecular rates can round two equivalent source
    # prefactors differently. Verify the source tuple against both the
    # recorded convention and the actual conversion before using it.
    raw = row["raw_kinetics"]
    model = row["raw_rate_model"]
    if (
        order != 2
        or not _corroborated_rate_model(
            model, raw, row["reactants"], row["metadata"]
        )
        or model["order"] != order
        or model["concentration_unit"] != "molecule/cm^3"
        or model["time_unit"] != "s"
    ):
        return
    try:
        converted = _solver_rate(_native_rate(raw, order))
    except (ValueError, OverflowError):
        # Optional source evidence may be unusable even for a valid stored law.
        return
    # Corroboration requires every field, even parameters that are inert
    # for duplicate detection. Keep the source arithmetic below exact.
    if converted != rate:
        return
    a, c, b, reference = raw
    yield "source", (b, c, _prefactor_key(a, b, reference))


def _repeated_branches(channels):
    """Report a repeated group once even if both comparisons detect it."""
    branches = defaultdict(list)
    for rid, row in channels.items():
        reaction = row["native_reaction"]
        if reaction:
            orders = reaction["reactants"] | reaction.get("orders", {})
            key = (
                row["snapshot"],
                _signature(row),
                tuple(sorted(orders.items())),
            )
            for law in _branch_rates(row, sum(orders.values())):
                branches[key, law].append(rid)
    covered = {}
    for ids in sorted(branches.values(), key=len, reverse=True):
        if len(ids) > 1 and not covered.get(ids[0], set()).issuperset(ids):
            covered.update(dict.fromkeys(ids, set(ids)))
            yield dict(kind="repeated", channels=ids)


def _source_conflicts(channels, snapshots):
    """Group by specific source claims, never by formula or label alone."""
    yield from _repeated_branches(channels)
    revisions = defaultdict(list)
    pools = defaultdict(list)
    schemes = defaultdict(list)
    for rid, row in channels.items():
        sid = row["snapshot"]
        manifest = snapshots[sid]
        revisions[row["source"], manifest["mechanism"], row["label"]].append(
            rid
        )
        if "RO2" in row["signals"]:
            pools[sid].append(rid)
        meta = row["metadata"]
        if "yield_bins" in meta or meta.get("kind") == "aging":
            schemes[sid].append(rid)
    for ids in revisions.values():
        if len({channels[rid]["revision"] for rid in ids}) > 1:
            yield dict(kind="revision", channels=ids)
    yield from _local_identity_conflicts(channels.items())
    yield from _alternative_snapshots(pools, schemes)


def _alternative_snapshots(pools, schemes):
    for kind, groups in (("RO2", pools), ("SOAP", schemes)):
        if len(groups) > 1:
            yield dict(
                kind=kind,
                channels=sorted(rid for ids in groups.values() for rid in ids),
                alternatives=[
                    dict(value=sid, channels=ids)
                    for sid, ids in sorted(groups.items())
                ],
            )


def assembly_error(report, *, binding):
    """Retain the original error field for an isolated input failure."""
    issues = list(_assembly_issues(report, binding))
    if not issues:
        return None
    if binding and len(issues) == 1:
        return issues[0]
    messages = [
        reason if field == "selection" else f"{field}: {reason}"
        for field, reason in issues
    ]
    return "selection", "\n".join(messages)


def _assembly_issues(report, binding):
    """Explain joint denials while preserving single-law export for review."""
    if report["network_issue"]:
        yield "selection", report["network_issue"]
    actions = {
        "overlap": "choose one snapshot per pathway",
        "repeated": "choose one copy of the same parallel law",
        "revision": "choose a single revision of this source branch",
        "composition": "resolve the molecular identity",
        "ownership": "choose one inventory owner and account for exchange",
        "RO2": "use a single snapshot pool with explicit partners",
        "SOAP": "select one complete scheme for diagnosis only",
    }
    for conflict in (*report["conflicts"], *report["source_conflicts"]):
        kind = conflict["kind"]
        # Aliases have passed the molecular checks if convertible. Distinct
        # parallel laws retain their own rates, IDs and extents. Local
        # identity denials are already in the native network diagnostic.
        if kind in {"alias", "parallel", "identity"}:
            continue
        subject = f"{kind} {conflict.get('species', '')}".rstrip()
        yield "selection", f"{subject} {conflict['channels']}: {actions[kind]}"
    for rid, row in report["channels"].items():
        if not binding and (
            oxygen_uptake(row) or "species_change" in row.get("correction", {})
        ):
            yield rid, row["export_issue"]
        # Isolated numeric laws allow inspection of conditional uptake.
        # Required external inputs and atom deficits still apply below.
        if row["blockers"] and (
            binding or "reservoir" in row or len(report["channels"]) > 1
        ):
            yield rid, str(row["blockers"])
        if (
            row["source_atom_delta"]
            and "external material budget" in row["export_issue"]
        ):
            delta = row["source_atom_delta"]
            yield (
                rid,
                f"listed products minus reactants (atoms): {delta}. "
                "Identify the missing species and stoichiometry first.",
            )
    for item in report["inputs"]:
        if _requires_external_input(
            item["quantity"], item["provider"], item["status"]
        ):
            yield (
                item["quantity"],
                f"requires external input for {item['channels']}",
            )


def _conflicts(channels, inputs):
    pathways, variants = _variants(channels, inputs)
    seen = set()
    for ids in pathways.values():
        if len(ids) > 1 and tuple(ids) not in seen:
            seen.add(tuple(ids))
            owners = {channels[rid]["snapshot"] for rid in ids}
            conflict = dict(
                kind="overlap" if len(owners) > 1 else "parallel",
                channels=ids,
            )
            if channels[ids[0]]["metadata"].get("kind") == "aging":
                conflict["yields"] = {
                    rid: channels[rid]["products"] for rid in ids
                }
            yield conflict
    for kind, groups in sorted(variants.items()):
        for name, choices in sorted(groups.items()):
            if len(choices) > 1:
                yield dict(
                    kind=kind,
                    species=name,
                    channels=sorted(set.union(*choices.values())),
                    alternatives=[
                        dict(
                            value=dict(k) if kind == "composition" else k,
                            channels=sorted(v),
                        )
                        for k, v in sorted(choices.items())
                    ],
                )


def _network_issue(lock, channels):
    """Check assembly and describe only validated material corrections."""
    try:
        mechanism = locked_mechanism(lock)
    except ValueError as exc:
        if (
            lock["format"] in (RESERVOIR_LOCK_FORMAT, corrections.FORMAT)
            or "reservoir" in lock
            or "correction" in lock
        ):
            raise
        return str(exc)
    if "reservoir" in lock or "correction" in lock:
        (row,) = channels.values()
        (native,) = mechanism.to_dict()["reactions"]
        # Keep the listed atom residual, source sides and independent blockers.
        row.update(
            native_reaction=native,
            export_issue="",
            family="reviewed_reservoir",
        )
        row["dependencies"].update(
            gas_inventory="native",
            photolysis=_photolysis(
                lock["reactions"][0], "", row["host_routine"], native
            ),
        )
        if "correction" in lock:
            row.update(
                family="proposed_correction", correction=lock["correction"]
            )
        if "reservoir" in lock:
            row["reservoir"] = lock["reservoir"]
            if lock["reservoir"]["species"] == "O2":
                row["oxygen"] = (
                    "proposed O2 term"
                    if "correction" in lock
                    else "reviewed reservoir"
                )
        if oxygen_uptake(row):
            row["export_issue"] = (
                "excess O2 requires --target lock and bind_closed_box"
            )
        if "species_change" in lock.get("correction", {}):
            row["export_issue"] = (
                "species corrections require --target lock and bind_closed_box"
            )
        row["blockers"].pop("native_conversion")
        row["blockers"].pop("atom_residual")
    return ""


def report(lock):
    """Describe input needs without binding state or evaluating rates."""
    _check_selection(lock)
    snapshots = lock["snapshots"]
    oxygen = lock["close_oxygen"]
    channels = {}
    inputs: defaultdict[Input, list[str]] = defaultdict(list)
    for record in lock["reactions"]:
        manifest = snapshots[record["snapshot"]]
        row = _channel(record, manifest, oxygen)
        row.update(discovery(record, manifest))
        row.update(corrections.discovery(record, manifest))
        channels[record["id"]] = row
    issue = _network_issue(lock, channels)
    describe_pools(lock, channels)
    supplied = lock["sha256"] == NO2_PHOTOLYSIS_LOCK
    if supplied:
        (photo,) = channels.values()
        photo["dependencies"]["gas_inventory"] = "native with supplied J"
        photo["dependencies"]["deck_photolysis"] = "primary"
        photo["dependencies"]["deck_photolysis_evidence"] = (
            "verified in the pinned CB6r5 parameter deck, line 10. "
            "Catalog 1.0.0 did not retain this header designation."
        )
        photo["blockers"]["photolysis"] = (
            "supply branch J in inputs.photolysis to chem bind"
        )
        photo["blockers"]["zero_deck_prefactor"] = (
            "primary CAMx row 1 placeholder, never use as J"
        )
    falloff = lock["sha256"] == HO2NO2_LOCK
    if falloff:
        (row,) = channels.values()
        row["dependencies"].update(
            gas_inventory="NO2, HO2 and HO2NO2 with inputs.falloff=e3sm_ho2no2",
            collider="total air from T and P, already in effective coefficient",
            photolysis="absent from isolated forward law",
            effective_orders={"HO2": 1, "NO2": 1},
            product_elements={"HO2NO2": {"H": 1, "N": 1, "O": 4}},
        )
        row["unit_evidence"] = [
            "E3SM v3.0.0 EAM reaction 54, mo_setrxt, mo_jpl and mo_adjrxt"
        ]
        # Preserve the generic export denial and raw identity screen.
        row["blockers"] = {
            "native_conversion": row["export_issue"],
            "falloff": "set inputs.falloff=e3sm_ho2no2 for CPU binding",
        }
    # A product consumed elsewhere shares a single evolving gas column.
    consumed = {
        name.removeprefix("gas:")
        for row in channels.values()
        if row["native_reaction"]
        for name in row["native_reaction"]["reactants"]
    }
    for rid, row in channels.items():
        if falloff:
            quantities = falloff_inputs(_falloff_mechanism().reactions[0])
        elif supplied:
            quantities = photolysis_inputs(
                _photolysis_mechanism(lock).reactions[0]
            )
        else:
            quantities = channel_inputs(row, consumed)
        for item in dict.fromkeys(quantities):
            inputs[item].append(rid)
    result = dict(
        format=FORMAT,
        selection_sha256=lock["sha256"],
        close_oxygen=oxygen,
        scope=(
            "Metadata and construction only. "
            "No binding, integration or scientific validation."
        ),
        snapshots=dict(sorted(snapshots.items())),
        channels=channels,
        guidance={
            "falloff": "Use inputs.falloff=e3sm_ho2no2, total pressure "
            "in Pa and only the three specified gas columns."
        }
        if falloff
        else {
            key: GUIDANCE.get(key, "verify source and host implementation")
            for key in sorted({row["family"] for row in channels.values()})
        },
        inputs=[
            dict(**asdict(item), channels=ids) for item, ids in inputs.items()
        ],
        conflicts=list(_conflicts(channels, inputs)),
        source_conflicts=list(_source_conflicts(channels, snapshots)),
        network_issue=issue,
    )

    if labels := HO2_SELF_LOCKS.get(lock["sha256"]):
        result["guidance"]["ho2_self"] = (
            "CPU bind only. Set inputs.ho2_self.oxygen=evolving and "
            "inputs.ho2_self.water_molecules_cm3 explicitly. Use 220–320 K "
            "and total pressure 100–1e7 Pa. Only uci4 includes air density. "
            "Select both terms for the EAM sum."
        )
        # Keep the generic source requirements and denials intact.
        result["ho2_self_inputs"] = [
            dict(**asdict(item), channels=list(channels))
            for item in ho2_self_inputs(
                _ho2_self_mechanism(labels).reactions[0]
            )
        ]
    return result
