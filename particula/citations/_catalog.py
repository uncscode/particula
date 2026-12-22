"""Load the internal citation catalog on demand from package resources."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from graphlib import TopologicalSorter
from importlib import resources
from importlib.resources.abc import Traversable
from typing import Any, NoReturn

from particula._version import release_key
from particula.citations import _records
from particula.citations._records import PARENT_KINDS, Record


@dataclass
class Catalog:
    """Validated records keyed independently of directory layout."""

    works: dict[str, Record]
    scopes: dict[str, Record]
    rules: list[Record]
    aliases: dict[str, Record]
    dois: dict[str, str]


def _unique_fields(pairs: list[tuple[str, Any]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_number(token: str) -> NoReturn:
    # Catalog numbers are integers only. Reject 1e999 as well as NaN.
    raise ValueError(f"Invalid JSON number: {token}")


def read_json(path: Traversable) -> Any:
    """Parse strict UTF-8 catalog JSON before any schema validation."""
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_fields,
            parse_constant=_reject_number,
            parse_float=_reject_number,
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _files(root: Traversable) -> Iterator[Traversable]:
    for path in root.iterdir():
        if path.is_dir():
            yield from _files(path)
        else:
            yield path


def documents(root: Traversable) -> Iterator[tuple[Traversable, Any]]:
    """Read only the two documented file formats, including nested topics."""
    for path in _files(root):
        try:
            if path.name.endswith(".csl.json"):
                yield path, _records.works(read_json(path))
            elif path.name == "methods.json":
                yield path, _records.methods(read_json(path))
            else:
                raise ValueError("Unexpected catalog file")
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{path}: {error}") from error


def _claim[T](index: dict[str, T], key: str, value: T) -> None:
    if key in index:
        raise ValueError(f"Duplicate catalog identity: {key}")
    index[key] = value


def _identities(
    works: dict[str, Record], aliases: list[Record]
) -> tuple[dict[str, Record], dict[str, str]]:
    keys: dict[str, Record] = {}
    dois: dict[str, str] = {}
    isbns: dict[str, str] = {}
    metadata: dict[str, str] = {}
    for key, work in works.items():
        if "DOI" in work:
            _claim(dois, _records.doi_key(work["DOI"]), key)
        if "ISBN" in work:
            _claim(isbns, _records.isbn_identity(work["ISBN"]), key)
        fields = {k: v for k, v in work.items() if k != "id"}
        _claim(metadata, json.dumps(fields, sort_keys=True), key)
    for alias in aliases:
        target = alias["work"]
        if target not in works:
            raise ValueError(f"Alias requires a canonical work: {target}")
        if "id" in alias:
            if alias["id"] in works:
                raise ValueError(f"Alias shadows a work: {alias['id']}")
            _claim(keys, alias["id"], alias)
        else:
            if "DOI" not in works[target]:
                raise ValueError(f"No canonical DOI for {target}")
            doi = _records.doi_key(alias["DOI"])
            _claim(dois, doi, target)
            keys[doi] = alias
    return keys, dois


def _parents(scopes: dict[str, Record]) -> None:
    graph = {key: scope["parents"] for key, scope in scopes.items()}
    TopologicalSorter(graph).prepare()
    if sum(s["kind"] == "project" for s in scopes.values()) != 1:
        raise ValueError("Expected one project scope")
    for key, parents in graph.items():
        for parent in parents:
            if parent not in scopes:
                raise ValueError(f"Unknown parent of {key}: {parent}")
            if scopes[parent]["kind"] not in PARENT_KINDS[scopes[key]["kind"]]:
                raise ValueError(f"Invalid parent kind for {key}: {parent}")


def _check_rules(catalog: Catalog) -> None:
    used: set[str] = set()
    # For each use, sorted half-open intervals must never overlap.
    ends: dict[tuple[str, str, str], tuple[int, ...] | None] = {}
    for rule in catalog.rules:
        scope, work = rule["scope"], rule["work"]
        if scope not in catalog.scopes:
            raise ValueError(f"Unknown scope: {scope}")
        if work in catalog.aliases:
            work = catalog.aliases[work]["work"]
        if work not in catalog.works:
            raise ValueError(f"Unknown work: {work}")
        used.add(scope)
        key = scope, work, rule["category"]
        start = release_key(rule.get("since", "0.0.0"))
        end = release_key(rule["until"]) if "until" in rule else None
        if end is not None and start >= end:
            raise ValueError(f"Empty version range: {key}")
        previous = ends.get(key)
        if key in ends and (previous is None or previous > start):
            raise ValueError(f"Overlapping citation rules: {key}")
        ends[key] = end
    for scope_id, scope_record in catalog.scopes.items():
        if ("pending" in scope_record) == (scope_id in used):
            raise ValueError(
                f"Expected either rules or a pending reason: {scope_id}"
            )


def load_catalog(root: Traversable | None = None) -> Catalog:
    """Validate all catalog files together, with no network or checkout."""
    if root is None:
        root = resources.files("particula.citations") / "catalog"
    works: dict[str, Record] = {}
    scopes: dict[str, Record] = {}
    rules: list[Record] = []
    aliases: list[Record] = []
    for path, data in documents(root):
        if path.name.endswith(".csl.json"):
            for work in data:
                _claim(works, work["id"], work)
        else:
            for scope in data["scopes"]:
                _claim(scopes, scope["id"], scope)
            rules.extend(data["rules"])
            aliases.extend(data.get("aliases", []))
    return assemble(works, scopes, rules, aliases)


def assemble(
    works: dict[str, Record],
    scopes: dict[str, Record],
    rules: list[Record],
    aliases: list[Record],
) -> Catalog:
    """Check catalog relationships, including embedded snapshot subsets."""
    folded: set[str] = set()
    for key in [*works, *(alias["id"] for alias in aliases if "id" in alias)]:
        if key.lower() in folded:
            raise ValueError(
                f"Duplicate catalog identity or alias shadows a work: {key}"
            )
        folded.add(key.lower())
    _parents(scopes)
    keys, dois = _identities(works, aliases)
    rules.sort(
        key=lambda r: (
            r["scope"],
            keys.get(r["work"], r)["work"],
            r["category"],
            release_key(r.get("since", "0.0.0")),
        )
    )
    catalog = Catalog(works, scopes, rules, keys, dois)
    _check_rules(catalog)
    return catalog
