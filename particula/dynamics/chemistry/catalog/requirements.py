"""Build a detached, read-only requirements report for a catalog selection."""

from collections import Counter, defaultdict
from dataclasses import asdict

from particula.dynamics.chemistry.catalog.evidence import (
    FAMILY_INPUTS,
    ROUTES,
    _screen,
)
from particula.dynamics.chemistry.catalog.inputs import Input, channel_inputs
from particula.dynamics.chemistry.catalog.native import (
    ALIASES,
    FORMULAS,
    _elements,
    _is_titration,
    channel_diagnostic,
    native_mechanism,
)
from particula.dynamics.chemistry.catalog.store import NATIVE_LOCK_FORMAT
from particula.dynamics.chemistry.mechanism import ReactionMechanism

FORMAT = "particula.chemical-requirements/1"


def _check_record(record, snapshots):
    sid = record["snapshot"]
    manifest = snapshots[sid]
    if (
        record["id"] != f"{sid}/{record['label']}"
        or record["source"] != manifest["source"]
        or not manifest["files"]
        or not record["revision"]
        or not isinstance(record["metadata"], dict)
        or not isinstance(record["reactants"], dict)
        or not isinstance(record["products"], dict)
    ):
        raise ValueError("invalid selection record")
    if "mechanism" in record:
        if type(record["requires_closed_oxygen"]) is not bool:
            raise ValueError("invalid record oxygen policy")
        if record["mechanism"] is not None:
            mechanism = ReactionMechanism.from_dict(record["mechanism"])
            if (
                len(mechanism.reactions) != 1
                or mechanism.version != 1
                or mechanism.reactions[0].name != record["source_id"]
                or record["native_issue"]
            ):
                raise ValueError("expected one catalog gas reaction")
        elif not record["native_issue"]:
            raise ValueError("missing conversion diagnostic")


def _check_selection(lock):
    records = lock["reactions"]
    if (
        type(lock["close_oxygen"]) is not bool
        or not isinstance(records, list)
        or not records
        or (lock["format"] == NATIVE_LOCK_FORMAT)
        != any("mechanism" in r for r in records)
        or [r["id"] for r in records] != sorted({r["id"] for r in records})
        or {r["snapshot"] for r in records} != set(lock["snapshots"])
    ):
        raise ValueError("invalid catalog selection")
    for record in records:
        _check_record(record, lock["snapshots"])


def _blockers(row):
    """Keep unresolved work distinct from raw flags and the first denial."""
    blockers = {}
    if row["export_issue"]:
        blockers["native_conversion"] = row["export_issue"]
    if row["native_reaction"]:
        return blockers
    signals = row["signals"]
    if "bin_yield" in signals:
        blockers["yield_basis"] = "implement host bin yields and exposure"
        return blockers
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
        blockers["photolysis"] = "obtain branch J and implement forcing"
    units = row["metadata"].get("source_rate_units")
    if units and not units["concentration_unit"]:
        blockers["rate_units"] = "verify source concentration and time units"
    if "no_simple_rate" in signals:
        blockers["rate_law"] = "recover and implement host kinetics"
    return blockers


def _photolysis(issue, screen, native, label):
    if native:
        return "absent from native law"
    review = screen["rate_review"]
    if "photolysis_conflict" in review:
        return "conflicting evidence"
    if "host_adjustment" in review and label in {"uci1", "uci2", "uci3"}:
        return "host adjustment"
    if "photolysis" in issue:
        return "source diagnostic"
    return "unknown"


def _channel(record, manifest, close_oxygen):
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

    screen = _screen(
        dict(record, native_issue=issue),
        digest=manifest["files"][0]["sha256"],
    )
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
        dependencies={
            "gas_inventory": "native"
            if native
            else "unknown"
            if not record["reactants"] and not record["products"]
            else "host bins"
            if "bin_yield" in screen["signals"]
            else "provisional",
            "photolysis": _photolysis(issue, screen, native, record["label"]),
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
    row["blockers"] = _blockers(row)
    return row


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
    bins = tuple(sorted(row["metadata"].get("product_bins", ())))
    # Track potential double counting even before the oxygen decision.
    # This key never changes the source, inputs or native conversion.
    if _is_titration(row["reactants"], row["products"]):
        return ("ozone titration",)
    if sides[0] and (sides[1] or bins):
        return (*sides, bins)
    return None


def _variants(channels, inputs):
    """Index candidates once. Preserve all owners even after a rejection."""
    pathways = defaultdict(list)
    variants: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for rid, row in channels.items():
        key = _signature(row)
        if key:
            pathways[key].append(rid)
        declared = row["metadata"].get("elements", {})
        for name in row["reactants"].keys() | row["products"].keys():
            column = ALIASES.get(name, name)
            variants["alias"][column][name].add(rid)
            if name in declared:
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


def _conflicts(channels, inputs):
    pathways, variants = _variants(channels, inputs)
    for ids in pathways.values():
        if len(ids) > 1:
            owners = {channels[rid]["snapshot"] for rid in ids}
            yield dict(
                kind="overlap" if len(owners) > 1 else "parallel",
                channels=ids,
            )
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


def report(lock):
    """Describe input needs without binding state or evaluating rates."""
    _check_selection(lock)
    snapshots = lock["snapshots"]
    oxygen = lock["close_oxygen"]
    channels = {}
    inputs: defaultdict[Input, list[str]] = defaultdict(list)
    for record in lock["reactions"]:
        channels[record["id"]] = _channel(
            record, snapshots[record["snapshot"]], oxygen
        )
    # A product consumed elsewhere shares a single evolving gas column.
    consumed = {
        name.removeprefix("gas:")
        for row in channels.values()
        if row["native_reaction"]
        for name in row["native_reaction"]["reactants"]
    }
    for rid, row in channels.items():
        for item in dict.fromkeys(channel_inputs(row, consumed)):
            inputs[item].append(rid)
    try:
        native_mechanism(lock["reactions"], close_oxygen=oxygen)
        issue = ""
    except ValueError as exc:
        issue = str(exc)
    return dict(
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
            key: FAMILY_INPUTS.get(key, "verify source and host implementation")
            for key in sorted({row["family"] for row in channels.values()})
        },
        inputs=[
            dict(**asdict(item), channels=ids) for item, ids in inputs.items()
        ],
        conflicts=list(_conflicts(channels, inputs)),
        network_issue=issue,
    )
