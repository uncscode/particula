"""Screen the pinned release without constructing a catalog-wide mechanism."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import comb

from particula.dynamics.chemistry.catalog import requirements as req
from particula.dynamics.chemistry.catalog.inputs import channel_inputs
from particula.dynamics.chemistry.catalog.native import ALIASES, FORMULAS
from scripts import audit_chemistry_catalog as audit

THERMAL = {"default", "oxygen_only"}


def inventory(catalog, work, path):
    """Cross-check singleton identities and the portable disposition digest."""
    rows = {}
    digest = hashlib.sha256()
    sources = audit._install(catalog, work / "assets")
    with path.open("rb") as stream:
        for key, source in sorted(sources.items()):
            records = catalog.selection([source["id"]])["reactions"]
            audit._check_records(source, records)
            for record in records:
                result = json.loads(next(stream))
                rid = record["id"]
                attempt = result["attempts"][-1]
                route = attempt.get("route", "blocked")
                if (
                    rid in rows
                    or key != result["configuration"]
                    or any(
                        result[k] != record[k]
                        for k in ("id", "revision", "source_id")
                    )
                    or (route in THERMAL) != bool(record["mechanism"])
                    or (route == "oxygen_only")
                    != bool(record["requires_closed_oxygen"])
                ):
                    raise ValueError(f"singleton mismatch {rid}")
                payload = [
                    rid,
                    result["conversion"],
                    route,
                    result["binding"],
                    result["integration"],
                    result["basis"],
                    sorted(attempt["gaps"]),
                    sorted(attempt["blockers"]),
                ]
                digest.update(json.dumps(payload).encode() + b"\n")
                channel = req._channel(record, source, True)
                rows[rid] = dict(
                    channel,
                    configuration=key,
                    route=route,
                    basis=result["basis"],
                    gaps=sorted(attempt["gaps"]),
                    mechanism=source["mechanism"],
                )
        if stream.read(1):
            raise ValueError("unexpected extra singleton")
    if digest.hexdigest() != DISPOSITIONS:
        raise ValueError(f"changed dispositions {digest.hexdigest()}")
    return rows


DISPOSITIONS = (
    "a4c5d754a8acd3d9a00c3b2b0e6ac0ebf3d9f75dd9c0f13912851869c84f160b"
)


@dataclass
class Index:
    """Inverted postings. Each bit is one pinned ID, never a pair."""

    keys: list = field(default_factory=list)
    postings: dict = field(default_factory=lambda: defaultdict(int))

    def add(self, i, key):
        """Record membership and retain the lookup for this channel."""
        self.postings[key] |= 1 << i
        self.keys[i].append(key)

    def matches(self, i):
        """Return the union, counting multi-key hits once per category."""
        masks: dict[str, int] = defaultdict(int)
        for key in self.keys[i]:
            masks[key[0]] |= self.postings[key]
        return masks


def _index(rows):
    """Reuse assembly signatures, including SOAP slots and equivalent laws."""
    ids = {rid: i for i, rid in enumerate(rows)}
    index = Index([[] for _ in rows])
    inputs = defaultdict(list)
    for rid, row in rows.items():
        i = ids[rid]
        _add_channel(index, i, row)
        for item in channel_inputs(row, set()):
            if item.species:
                inputs[item].append(rid)
    pathways, variants = req._variants(rows, inputs)
    for key, members in pathways.items():
        if len(members) > 1:
            for rid in members:
                index.add(ids[rid], ("path", key))
    for group in req._repeated_branches(rows):
        for rid in group["channels"]:
            index.add(
                ids[rid],
                ("repeated", tuple(group["channels"])),
            )
    _add_variants(index, ids, variants)
    return index


def _add_channel(index, i, row):
    index.add(i, ("snapshot", row["snapshot"]))
    if row["route"] in THERMAL:
        index.add(i, ("thermal",))
    for side in ("reactants", "products"):
        for name in (row["native_reaction"] or row)[side]:
            name = name.removeprefix("gas:")
            index.add(i, (side, ALIASES.get(name, name)))
            if name not in FORMULAS and name in row["metadata"].get(
                "elements", {}
            ):
                index.add(i, ("local", name))
    if "RO2" in row["signals"]:
        index.add(i, ("RO2",))
    if (
        "yield_bins" in row["metadata"]
        or row["metadata"].get("kind") == "aging"
    ):
        index.add(i, ("SOAP",))
    branch = row["source"], row["mechanism"], row["label"]
    index.add(i, ("branch", branch))
    index.add(i, ("revision", branch, row["revision"]))


def _add_variants(index, ids, variants):
    for kind, columns in variants.items():
        for name, choices in columns.items():
            if len(choices) < 2:
                continue
            for value, members in choices.items():
                # Store the union of *other* variants, even if one channel
                # declares both spellings or two incompatible compositions.
                key = kind, name, value
                others = set().union(
                    *(v for k, v in choices.items() if k != value)
                )
                index.postings[key] = sum(1 << ids[rid] for rid in others)
                for rid in members:
                    index.keys[ids[rid]].append(key)


def _screen(index, i):
    """Classify all partners at once, preserving overlapping warnings."""
    masks = index.matches(i)
    same = masks["snapshot"]
    flags = dict(
        overlap=masks["path"] & ~same,
        parallel=masks["path"] & same & ~masks["repeated"],
        repeated=masks["repeated"],
        revision=masks["branch"] & ~masks["revision"],
        identity=masks["local"] & ~same,
        RO2=masks["RO2"] & ~same,
        SOAP=masks["SOAP"] & ~same,
        alias=masks["alias"],
        composition=masks["composition"],
        ownership=masks["ownership"],
    )
    conflict = 0
    for kind, mask in flags.items():
        if kind not in {"alias", "parallel"}:
            conflict |= mask
    return flags, masks["thermal"], same, conflict


def _topologies(index, i, available, parallel):
    """Partition by highest-priority shared dependency in the two channels."""
    left, right = 0, 0
    for kind, *rest in index.keys[i]:
        if kind in {"reactants", "products"}:
            other = "products" if kind == "reactants" else "reactants"
            if kind == "reactants":
                left |= index.postings[other, rest[0]]
            else:
                right |= index.postings[other, rest[0]]
    masks = index.matches(i)
    for name, mask in (
        ("parallel", parallel),
        ("cycle", left & right),
        ("chain", left | right),
        ("shared sink", masks["reactants"]),
        ("shared product", masks["products"]),
        ("disjoint", available),
    ):
        if group := available & mask:
            yield name, group
            available &= ~mask


def _first(mask):
    return (mask & -mask).bit_length() - 1


def screen(rows):
    """Count once above the diagonal and select a same-snapshot edge cover."""
    ids = list(rows)
    index = _index(rows)
    flags_total: Counter = Counter()
    counts: Counter = Counter()
    laws: dict[tuple, int] = defaultdict(int)
    for i, row in enumerate(rows.values()):
        if row["route"] in THERMAL:
            laws[row["basis"], row["route"]] |= 1 << i
    full = (1 << len(ids)) - 1
    matched = 0
    edges = []
    strata: Counter = Counter()
    representatives: dict[tuple, tuple] = {}
    nodes = {}
    for i, (rid, row) in enumerate(rows.items()):
        flags, thermal, same, conflict = _screen(index, i)
        later = full >> (i + 1) << (i + 1)
        flags_total.update(
            {k: (v & later).bit_count() for k, v in flags.items()}
        )
        counts["ineligible"] += (later & ~thermal).bit_count()
        counts["conflict"] += (later & thermal & conflict).bit_count()
        available = thermal & ~conflict & ~(1 << i)
        counts["cross_snapshot"] += (later & available & ~same).bit_count()
        available &= same
        counts["candidate"] += (later & available).bit_count()
        if row["route"] not in THERMAL:
            continue
        groups = dict(_topologies(index, i, available, flags["parallel"]))
        nodes[rid] = dict(
            degree=available.bit_count(),
            connected=(available & ~groups.get("disjoint", 0)).bit_count(),
            configuration=row["configuration"],
        )
        if available and not matched & (1 << i):
            connected = available & ~groups.get("disjoint", 0)
            preferred = connected or available
            j = _first((preferred & ~matched) or preferred)
            edges.append((rid, ids[j]))
            matched |= (1 << i) | (1 << j)
        for topology, group in groups.items():
            for (law, route), mask in laws.items():
                if partners := later & group & mask:
                    j = _first(partners)
                    key = (
                        row["configuration"],
                        tuple(sorted((row["basis"], law))),
                        topology,
                        "oxygen_only" in (row["route"], route),
                    )
                    strata[key] += partners.bit_count()
                    representatives.setdefault(key, (rid, ids[j]))
    if (
        sum(counts.values()) != comb(len(ids), 2)
        or sum(strata.values()) != counts["candidate"]
    ):
        raise ValueError("incomplete pair partition")
    return counts, flags_total, nodes, edges, strata, representatives
