"""Internal offline citation snapshots and selected-run reports."""

import dataclasses
import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

from particula._version import release_key, runtime_key
from particula.citations import _export, _records
from particula.citations._catalog import Catalog, assemble, read_json
from particula.citations._records import Record


def _json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _sorted(records: Iterable[Record]) -> list[Record]:
    return sorted(records, key=_json)


def _catalog_data(catalog: Catalog, scopes: set[str] | None = None) -> Record:
    if scopes is None:
        scopes = set(catalog.scopes)
        rules = catalog.rules
        keys = set(catalog.works)
    else:
        rules = [r for r in catalog.rules if r["scope"] in scopes]
        keys = {catalog.aliases.get(r["work"], r)["work"] for r in rules}
    return dict(
        scopes=_sorted(
            dict(
                catalog.scopes[k], parents=sorted(catalog.scopes[k]["parents"])
            )
            for k in scopes
        ),
        rules=_sorted(rules),
        works=_sorted(catalog.works[k] for k in keys),
        aliases=_sorted(
            a for a in catalog.aliases.values() if a["work"] in keys
        ),
    )


def _embedded(data: Record) -> Catalog:
    _records._record(
        data, "works scopes aliases rules", nested="works scopes aliases rules"
    )
    works = _records.works(data["works"]) if data["works"] != [] else []
    _records.methods(
        dict(
            schema_version=1,
            **{k: data[k] for k in ("rules", "scopes", "aliases")},
        )
    )

    def index(rows: list[Record]) -> dict[str, Record]:
        result = {r["id"]: r for r in rows}
        if len(rows) != len(result):
            raise ValueError("Repeated embedded identity")
        return result

    return assemble(
        index(works),
        index(data["scopes"]),
        list(data["rules"]),
        data["aliases"],
    )


def _ancestors(catalog: Catalog, leaf: str) -> set[str]:
    found: set[str] = set()
    stack = [leaf]
    while stack:
        key = stack.pop()
        if key not in found and key in catalog.scopes:
            found.add(key)
            stack.extend(catalog.scopes[key]["parents"])
    return found


@dataclass(frozen=True)
class Snapshot:
    """Canonical immutable payload. The display label is stored separately."""

    payload: str

    @property
    def id(self) -> str:
        return hashlib.sha256(self.payload.encode()).hexdigest()

    def data(self) -> Record:
        return json.loads(self.payload)


def _source_snapshots(inherited_from: dict[str, str] | None) -> dict[str, str]:
    if inherited_from is None:
        return {}
    if not isinstance(inherited_from, dict):
        raise ValueError("Expected inherited execution and snapshot identities")
    for execution, digest in inherited_from.items():
        if str(UUID(execution)) != execution or not _sha256(digest):
            raise ValueError("Invalid inherited snapshot identity")
    return inherited_from


def _check_binding_fields(recipe, artifact_digest, artifact_kind):
    if artifact_digest is not None and (
        recipe is None or not _sha256(artifact_digest)
    ):
        raise ValueError("Invalid artifact binding")
    if artifact_kind is not None and (
        artifact_kind != "simulation-recipe-v1"
        or not _sha256(recipe)
        or artifact_digest is None
    ):
        raise ValueError("Invalid recipe artifact binding")


def capture(
    catalog: Catalog,
    *,
    execution: str,
    boundary: str,
    backend: str,
    observed: Iterable[str],
    coverage: str,
    gaps: Iterable[str],
    version: str | None = None,
    revision: str | None = None,
    recipe: str | None = None,
    artifact_digest: str | None = None,
    artifact_kind: str | None = None,
    refresh_of: str | None = None,
    inherited_from: dict[str, str] | None = None,
) -> Snapshot:
    """Freeze recorded leaves, ancestry and catalog evidence at one boundary."""
    sources = _source_snapshots(inherited_from)
    if coverage not in {
        "complete",
        "partial",
        "legacy",
        "open",
        "since-resume",
    }:
        raise ValueError("Unknown coverage boundary")
    if isinstance(observed, str) or isinstance(gaps, str):
        raise ValueError("Expected sequences of observations and gaps")
    gaps = sorted({_records._text(g) for g in gaps})
    leaves = sorted({_records._identifier(k) for k in observed})
    project = next(
        s["id"] for s in catalog.scopes.values() if s["kind"] == "project"
    )
    scopes = {project}
    for leaf in leaves:
        scopes.update(_ancestors(catalog, leaf))
    if coverage == "legacy" and (leaves or not gaps):
        raise ValueError(
            "Legacy coverage requires a gap and no inferred observations"
        )
    if refresh_of is not None and not _sha256(refresh_of):
        raise ValueError("Invalid original snapshot identity")
    if coverage == "complete" and (
        gaps
        or (refresh_of is None and any(k not in catalog.scopes for k in leaves))
    ):
        raise ValueError(
            "Incomplete observations cannot claim complete coverage"
        )
    if version is not None:
        runtime_key(version)
    for field in [
        boundary,
        backend,
        coverage,
        *[v for v in (revision, recipe) if v is not None],
    ]:
        _records._text(field)
    _check_binding_fields(recipe, artifact_digest, artifact_kind)
    return Snapshot(
        _json(
            dict(
                execution=str(UUID(execution)),
                **({"artifact_kind": artifact_kind} if artifact_kind else {}),
                **({"inherited_from": sources} if sources else {}),
                boundary=boundary,
                refresh_of=refresh_of,
                backend=backend,
                observed=leaves,
                coverage=coverage,
                gaps=gaps,
                version=version,
                revision=revision,
                recipe=recipe,
                artifact_digest=artifact_digest,
                catalog_id=_digest(_catalog_data(catalog)),
                catalog=_catalog_data(catalog, scopes),
            )
        )
    )


def _pending(
    catalog: Catalog, project: str, ancestry: dict[str, set[str]]
) -> list[Record]:
    unresolved: list[Record] = []
    if "pending" in catalog.scopes[project] and not any(ancestry.values()):
        unresolved.append(
            dict(scope=project, reason=catalog.scopes[project]["pending"])
        )
    for leaf, scopes in ancestry.items():
        if not scopes:
            unresolved.append(
                dict(leaf=leaf, scope=leaf, reason="unknown scope")
            )
        for key in scopes:
            if "pending" in catalog.scopes[key]:
                unresolved.append(
                    dict(
                        leaf=leaf,
                        scope=key,
                        reason=catalog.scopes[key]["pending"],
                    )
                )
    return unresolved


def _match_rules(
    catalog: Catalog, leaves: Iterable[str], version: str | None, **source: str
) -> tuple[list[Record], list[Record]]:
    """Resolve the reviewed bibliography for a set of scope IDs."""
    project = next(
        s["id"] for s in catalog.scopes.values() if s["kind"] == "project"
    )
    ancestry = {k: _ancestors(catalog, k) for k in leaves}
    key = runtime_key(version) if version is not None else None
    matched: list[Record] = []
    unresolved = _pending(catalog, project, ancestry)
    for rule in catalog.rules:
        matched_leaves = sorted(
            k for k, scopes in ancestry.items() if rule["scope"] in scopes
        )
        if not matched_leaves and rule["scope"] != project:
            continue
        use = dict(
            rule,
            leaves=matched_leaves,
            **source,
            work=catalog.aliases.get(rule["work"], rule)["work"],
        )
        if "since" in rule or "until" in rule:
            if key is None:
                unresolved.append(use)
                continue
            if key < release_key(rule.get("since", "0.0.0")) or (
                "until" in rule and key >= release_key(rule["until"])
            ):
                continue
        matched.append(use)
    return _sorted(matched), _sorted(unresolved)


def _matches(data: Record) -> tuple[list[Record], list[Record]]:
    return _match_rules(
        _embedded(data["catalog"]),
        data["observed"],
        data["version"],
        execution=data["execution"],
    )


def _validate(snapshot: Snapshot) -> Record:
    data = snapshot.data()
    catalog = _embedded(data["catalog"])
    fields = dict(data)
    del fields["catalog"]
    identity = fields.pop("catalog_id")
    if not _sha256(identity):
        raise ValueError("Invalid catalog identity")
    rebuilt = capture(catalog, **fields).data()
    if _json(dict(rebuilt, catalog_id=identity)) != snapshot.payload:
        raise ValueError("Inconsistent snapshot")
    return data


@dataclass(frozen=True)
class Report:
    """A frozen configuration bibliography or selection of execution records."""

    payload: str
    # Verification describes this read of a particular file.
    binding: str = dataclasses.field(default="unverified", compare=False)

    def data(self) -> Record:
        return json.loads(self.payload)

    def __str__(self) -> str:
        return _export.render(self.data())

    def explain(self, key: str) -> str:
        """Explain one selected work by its stable report key."""
        return _export.explain(self.data(), key)

    def export(self, path: str | Path, *, format: str) -> tuple[str, ...]:
        """Export references and return any conversion losses.

        For a configuration preview in BibTeX or CSL JSON format, supply
        a new .zip path. It contains references.bib or references.json and
        the frozen provenance.json. Other exports write one plain file.
        """
        return _export.export(self.data(), Path(path), format)

    def refresh(self) -> tuple["Report", Record]:
        """Resolve recorded observations against the installed catalog.

        Returns:
            A new report and changes keyed by execution ID. The original
            snapshots and files remain unchanged.

        Raises:
            ValueError: If this report is a configuration preview.
        """
        from ._catalog import load_catalog

        return refresh(self, load_catalog())

    def save(self, path: str | Path) -> None:
        """Save this report atomically, retaining its labels and evidence."""
        save(Path(path), self)

    def snapshots(self) -> tuple[Snapshot, ...]:
        """Recover the selected snapshots for offline combination."""
        data = self.data()
        if data.get("kind") == "configuration":
            raise ValueError(
                "Configuration previews cannot supply observed runs"
            )
        return tuple(
            Snapshot(_json(snap)) for snap in data["snapshots"].values()
        )


def _identities(records: Iterable[Record]) -> dict[str, str]:
    """Collect reviewed key changes and persistent identifiers."""
    aliases: dict[str, set[str]] = {}
    ids: dict[tuple[str, str], set[str]] = {}
    spellings: dict[str, str] = {}
    for data in records:
        catalog = data["catalog"]
        for alias in catalog["aliases"]:
            if "id" in alias:
                key = alias["id"]
                aliases.setdefault(key, set()).add(alias["work"])
            else:
                ids.setdefault(
                    ("DOI", _records.doi_key(alias["DOI"])), set()
                ).add(alias["work"])
        for work in catalog["works"]:
            for field, normalize in (
                ("DOI", _records.doi_key),
                ("ISBN", _records.isbn_identity),
            ):
                if field in work:
                    ids.setdefault((field, normalize(work[field])), set()).add(
                        work["id"]
                    )
        for key in [*(w["id"] for w in catalog["works"]), *aliases]:
            if spellings.setdefault(key.lower(), key) != key:
                raise ValueError("Case collision in selected identities")
    return _merged_keys(aliases, ids)


def _merged_keys(
    aliases: dict[str, set[str]], ids: dict[tuple[str, str], set[str]]
) -> dict[str, str]:
    """Resolve directed aliases before joining shared identifiers."""
    order = list(TopologicalSorter(aliases).static_order())
    roots: dict[str, str] = {}

    def root(key: str) -> str:
        while key != roots.setdefault(key, key):
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key

    def join(keys: set[str]) -> None:
        representatives = {root(k) for k in keys}
        # Prefer a canonical work over a former key; lexical order breaks ties.
        chosen = min(representatives, key=lambda k: (k in aliases, k))
        for key in representatives:
            roots[key] = chosen

    for keys in ids.values():
        join(keys)
    for key, targets in aliases.items():
        if len(targets) == 1:
            join({key, *targets})
    for key in order:
        targets = aliases.get(key, set())
        if len({root(target) for target in targets}) > 1:
            raise ValueError("Conflicting reviewed alias")
        join({key, *targets})
    return {key: root(key) for key in roots}


def _comparison(work: Record, doi_aliases: dict[str, str]) -> Record:
    """Compare bibliographic payloads using reviewed identifier equivalences."""
    result = dict(work)
    if "DOI" in work:
        doi = _records.doi_key(work["DOI"])
        result["DOI"] = doi_aliases.get(doi, doi)
        if (
            "URL" in work
            and _records.doi_resolver_path(work["URL"]) is not None
        ):
            result["URL"] = result["DOI"]
    if "ISBN" in work:
        result["ISBN"] = _records.isbn_identity(work["ISBN"])
    return result


def _doi_aliases(records: list[Record]) -> dict[str, str]:
    equivalents: dict[tuple[str, str], set[str]] = {}
    for data in records:
        catalog = data["catalog"]
        works = {w["id"]: w for w in catalog["works"]}
        for alias in catalog["aliases"]:
            if "DOI" in alias:
                primary = _records.doi_key(works[alias["work"]]["DOI"])
                equivalents.setdefault(("DOI", primary), {primary}).add(
                    _records.doi_key(alias["DOI"])
                )
    return _merged_keys({}, equivalents)


def _aggregate(records: Iterable[Record]) -> tuple[Record, Record]:
    data_rows = sorted(records, key=lambda d: d["execution"])
    identities = _identities(data_rows)
    doi_aliases = _doi_aliases(data_rows)
    groups: Record = {}
    pending: Record = {}
    for data in data_rows:
        works = {w["id"]: w for w in data["catalog"]["works"]}
        matches, pending[data["execution"]] = _matches(data)
        for use in matches:
            original: str = use["work"]
            key = identities.get(original, original)
            work = dict(works[use["work"]], id=key)
            group = groups.setdefault(
                key, dict(work=work, priority="P3", uses=[])
            )
            if _comparison(group["work"], doi_aliases) != _comparison(
                work, doi_aliases
            ):
                raise ValueError(f"Conflicting frozen metadata: {key}")
            group["priority"] = min(group["priority"], use["priority"])
            group["uses"].append(use)
    return groups, pending


def combine(
    selected: Iterable[Snapshot], *, labels: dict[str, str] | None = None
) -> Report:
    """Combine the explicitly supplied snapshots once per execution."""
    runs: Record = {}
    snapshots: Record = {}
    for snap in selected:
        if snap.id in snapshots:
            continue
        data = _validate(snap)
        execution = data["execution"]
        if execution in runs:
            raise ValueError("Select one snapshot per execution")
        runs[execution] = snap.id
        snapshots[snap.id] = data
    provenance = {
        run: snapshots[digest].get("inherited_from", {})
        for run, digest in runs.items()
    }
    TopologicalSorter(provenance).prepare()
    if any(
        runs.get(source) != digest
        for sources in provenance.values()
        for source, digest in sources.items()
    ):
        raise ValueError("Missing exact inherited snapshot")
    groups, pending = _aggregate(snapshots.values())
    labels = {} if labels is None else labels
    if labels.keys() - runs.keys():
        raise ValueError("Display label requires a selected execution")
    for label in labels.values():
        _records._text(label)
    return Report(
        _json(
            dict(
                schema_version=(
                    2
                    if any("inherited_from" in s for s in snapshots.values())
                    else 1
                ),
                labels=labels,
                runs=runs,
                snapshots=snapshots,
                works=groups,
                unresolved=pending,
            )
        )
    )


_UseKey = tuple[str, str, str]


def _keyed_matches(data: Record) -> dict[_UseKey, Record]:
    works = {w["id"]: w for w in data["catalog"]["works"]}
    return {
        (u["scope"], u["work"], u["category"]): dict(
            use=u, work=works[u["work"]]
        )
        for u in _matches(data)[0]
    }


_Identifier = tuple[str, str]


def _refresh_evidence(data: Record) -> dict[str, dict[_Identifier, bool]]:
    """Record whether each reviewed identifier is primary in this snapshot."""
    evidence: dict[str, dict[_Identifier, bool]] = {}
    for work in data["catalog"]["works"]:
        key = work["id"]
        primary = {("id", key): True}
        if "DOI" in work:
            primary["DOI", _records.doi_key(work["DOI"])] = True
        if "ISBN" in work:
            primary["ISBN", _records.isbn_identity(work["ISBN"])] = True
        evidence[key] = primary
    for alias in data["catalog"]["aliases"]:
        identifier = (
            ("id", alias["id"])
            if "id" in alias
            else ("DOI", _records.doi_key(alias["DOI"]))
        )
        evidence[alias["work"]][identifier] = False
    return evidence


def _supports_rename(
    identifier: _Identifier,
    old_primary: bool,
    old_work: Record,
    new_work: Record,
) -> bool:
    """Assess a shared identifier in the direction of an explicit refresh."""
    field, value = identifier
    if old_primary:
        return True
    if field == "id" and value != new_work["id"]:
        return False
    # A restored key must preserve DOI identity. Only a reviewed alternate
    # DOI justifies normalizing two different DOI values for this comparison.
    aliases = (
        {_records.doi_key(work["DOI"]): value for work in (old_work, new_work)}
        if field == "DOI"
        else {}
    )
    return _comparison(
        dict(old_work, id=new_work["id"]), aliases
    ) == _comparison(new_work, aliases)


def _rename_pairs(
    before: dict[_UseKey, Record],
    after: dict[_UseKey, Record],
    original: Record,
    revised: Record,
) -> list[tuple[_UseKey, _UseKey]]:
    old_evidence = _refresh_evidence(original)
    new_evidence = _refresh_evidence(revised)
    index: dict[tuple[str, str, _Identifier], list[_UseKey]] = {}
    for key in after:
        scope, work, category = key
        for identifier in new_evidence[work]:
            index.setdefault((scope, category, identifier), []).append(key)
    forward: dict[_UseKey, set[_UseKey]] = {}
    reverse: dict[_UseKey, set[_UseKey]] = {}
    for key in before:
        scope, work, category = key
        for identifier, primary in old_evidence[work].items():
            for candidate in index.get((scope, category, identifier), []):
                if _supports_rename(
                    identifier,
                    primary,
                    before[key]["work"],
                    after[candidate]["work"],
                ):
                    forward.setdefault(key, set()).add(candidate)
                    reverse.setdefault(candidate, set()).add(key)
    return [
        (old, new)
        for old, candidates in forward.items()
        for new in candidates
        if len(candidates) == len(reverse[new]) == 1
    ]


def _changes(original: Record, revised: Record) -> Record:
    before, after = _keyed_matches(original), _keyed_matches(revised)
    pairs = [
        (before.pop(k), after.pop(k)) for k in before.keys() & after.keys()
    ]
    for old, new in _rename_pairs(before, after, original, revised):
        pairs.append((before.pop(old), after.pop(new)))
    return dict(
        added=_sorted(after.values()),
        removed=_sorted(before.values()),
        changed=_sorted(
            dict(before=old_use, after=new_use)
            for old_use, new_use in pairs
            if old_use != new_use
        ),
        unresolved=_matches(revised)[1],
    )


def refresh(report: Report, catalog: Catalog) -> tuple[Report, Record]:
    """Re-evaluate only historical observations and compare evidence per run."""
    updated = []
    changes: Record = {}
    _read_report(report.data())
    by_run = {s.data()["execution"]: s for s in report.snapshots()}
    sources = {
        run: s.data().get("inherited_from", {}) for run, s in by_run.items()
    }
    refreshed_ids: dict[str, str] = {}
    for run in TopologicalSorter(sources).static_order():
        snapshot = by_run[run]
        original = snapshot.data()
        fields = dict(original)
        del fields["catalog"], fields["catalog_id"]
        fields["refresh_of"] = snapshot.id
        if sources[run]:
            fields["inherited_from"] = {
                source: refreshed_ids[source] for source in sources[run]
            }
        snap = capture(catalog, **fields)
        refreshed_ids[run] = snap.id
        updated.append(snap)

        changes[original["execution"]] = _changes(original, snap.data())
    return combine(updated, labels=report.data()["labels"]), changes


def save(path: Path, report: Report) -> None:
    """Publish a complete report atomically, without replacing another file."""
    report = _read_report(report.data())
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_bytes((report.payload + "\n").encode("utf-8"))
        try:
            os.link(staged, path)
        except FileExistsError:
            if load(path) != report:
                raise ValueError("Existing report differs") from None
    finally:
        staged.unlink(missing_ok=True)


def load(path: Path, *, artifact: Path | None = None) -> Report:
    """Verify every embedded reference and derived field without a catalog."""
    report = _read_report(read_json(path))
    if artifact is not None:
        snapshots = report.snapshots()
        # A companion can include the frozen inputs of its result. Their
        # exact identities and the acyclic links were checked by combine().
        # Only the unique downstream result may vouch for this artifact.
        sources = {
            source
            for snap in snapshots
            for source in snap.data().get("inherited_from", {})
        }
        roots = [
            snap
            for snap in snapshots
            if snap.data()["execution"] not in sources
        ]
        if len(roots) != 1:
            raise ValueError("A bound artifact requires one selected result")
        return replace(
            report, binding=binding_status(roots[0], artifact=artifact)
        )
    return report


def _read_report(data: Record) -> Report:
    try:
        if data.get("kind") == "configuration":
            from particula.citations._preview import read_preview

            return read_preview(data)
        if type(data["schema_version"]) is not int or data[
            "schema_version"
        ] not in (1, 2):
            raise ValueError("Unsupported report schema")
        report = combine(
            (
                Snapshot(_json(data["snapshots"][key]))
                for key in data["runs"].values()
            ),
            labels=data["labels"],
        )
        if report.payload != _json(data):
            raise ValueError("Inconsistent frozen report")
    except (KeyError, TypeError, AttributeError, StopIteration) as exc:
        raise ValueError("Incomplete frozen report") from exc
    return report


def _recipe_source(metadata: Record) -> Record:
    """Recompute the local recipe ID from the reopened canonical settings."""
    from particula.execution.archive import _json_bytes

    source = metadata["source_identity"]
    digest = hashlib.sha256(_json_bytes(metadata["configuration"])).hexdigest()
    if source.get("simulation_sha256") != digest:
        raise ValueError("Artifact recipe identity mismatch")
    return source


def binding_status(snapshot: Snapshot, *, artifact: Path | None = None) -> str:
    """Read identity and optional digest from the same open analysis file."""
    if artifact is None:
        return "unverified"
    data = _validate(snapshot)
    from particula.execution.analysis_io import load_analysis

    with artifact.open("rb") as stream:
        metadata = load_analysis(stream).metadata
        source = metadata["source_identity"]
        # Before the producer marker, a native recipe recorded its backend
        # in both files and identified the bound aerosol. External writers
        # can use the same configuration with their own recipe encoding.
        if data.get("artifact_kind") == "simulation-recipe-v1" or (
            data["backend"] == "native CPU"
            and metadata["numerical_settings"].get("backend") == "cpu_native"
            and _sha256(source.get("aerosol_sha256"))
            and _sha256(data["recipe"])
        ):
            _recipe_source(metadata)
        execution = source.get("execution_id")
        expected = UUID(data["execution"])
        if (
            not isinstance(execution, str)
            or execution.lower() not in (str(expected), expected.hex)
            or data["recipe"] is None
            or source.get("simulation_sha256") != data["recipe"]
        ):
            raise ValueError("Artifact identity mismatch")
        if data["artifact_digest"] is None:
            return "unverified"
        stream.seek(0)
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != data["artifact_digest"]
        ):
            raise ValueError("Artifact digest mismatch")
    return "verified"
