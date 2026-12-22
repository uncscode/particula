"""Frozen configuration provenance, independent of observed run selection."""

from particula._version import runtime_key
from particula.citations import _records, _runs
from particula.citations._catalog import Catalog
from particula.citations._records import Record


def configuration(
    catalog: Catalog, components: list[Record], version: str
) -> _runs.Report:
    """Build a candidate bibliography using the same scope rules as a run."""
    runtime_key(version)
    paths = set()
    scopes: set[str] = set()
    for row in components:
        field = "scope" if "scope" in row else "gap"
        _records._record(row, f"path component basis {field}")
        if row["basis"] not in ("configured", "conditional"):
            raise ValueError("Unknown configuration basis")
        if row["path"] in paths:
            raise ValueError("Duplicate configuration path")
        paths.add(row["path"])
        if field == "scope":
            scopes.add(_records._identifier(row["scope"]))
        elif row["gap"] not in ("unindexed", "opaque"):
            raise ValueError("Unknown configuration gap")
    project = next(
        s["id"] for s in catalog.scopes.values() if s["kind"] == "project"
    )
    if not components or components[0] != dict(
        path="simulation",
        component="CPUSimulation",
        basis="configured",
        scope=project,
    ):
        raise ValueError("Missing configured CPU owner")
    matches, unresolved = _runs._match_rules(catalog, scopes, version)
    groups: Record = {}
    for use in matches:
        key = use["work"]
        group = groups.setdefault(
            key, dict(work=catalog.works[key], priority="P3", uses=[])
        )
        group["priority"] = min(group["priority"], use["priority"])
        for row in components:
            if row.get("scope") in use["leaves"]:
                group["uses"].append(
                    dict(
                        use,
                        leaves=[row["scope"]],
                        path=row["path"],
                        basis=row["basis"],
                        component=row["component"],
                    )
                )
    included = {key for s in scopes for key in _runs._ancestors(catalog, s)}
    return _runs.Report(
        _runs._json(
            dict(
                kind="configuration",
                schema_version=1,
                version=version,
                components=components,
                catalog=_runs._catalog_data(catalog, included),
                works=groups,
                unresolved=unresolved,
            )
        )
    )


def read_preview(data: Record) -> _runs.Report:
    """Verify a preview against its embedded catalog."""
    if not isinstance(data["components"], list):
        raise ValueError("Expected configuration components")
    report = configuration(
        _runs._embedded(data["catalog"]), data["components"], data["version"]
    )
    if report.payload != _runs._json(data):
        raise ValueError("Inconsistent configuration preview")
    return report
