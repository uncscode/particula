"""Independent selection and refresh oracles for synthetic citation records."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from uuid import UUID

import pytest

from particula.citations._catalog import load_catalog
from particula.citations._preview import configuration
from particula.citations._runs import (
    Snapshot,
    binding_status,
    capture,
    combine,
    load,
    refresh,
    save,
)
from particula.execution.analysis_io import save_analysis
from particula.execution.tests.analysis_io_test import recorded

A, B, C = [str(UUID(int=i)) for i in (1, 2, 3)]
COMPONENTS = [
    dict(
        path="simulation",
        component="CPUSimulation",
        basis="configured",
        scope="project",
    )
]
KEYS = [
    "Project",
    "Section",
    "Brownian",
    "Contributor",
    "Charged",
    "Transport",
    "Control",
]


def scope(key, kind, *parents):
    """Describe a synthetic scope."""
    return dict(id=key, kind=kind, parents=list(parents))


def rule(scope, work, category, priority, locator):
    """Describe one reviewed association."""
    return dict(
        scope=scope,
        work=work,
        category=category,
        priority=priority,
        locator=locator,
        evidence="Synthetic reason for " + locator,
    )


@pytest.fixture
def catalog_dir(tmp_path):
    """Write the independent three-method catalog."""
    root = tmp_path / "catalog"
    root.mkdir()
    scopes = [
        scope("project", "project"),
        scope("section", "section", "project"),
        dict(
            scope("family", "family", "project"),
            pending="Awaiting family paper",
        ),
        scope("brown", "method", "section", "family"),
        scope("charged", "method", "section", "family"),
        scope("variant", "implementation", "charged"),
        scope("control", "family", "project"),
    ]
    rules = [
        rule("project", "Project", "Software", "P1", "release"),
        rule("section", "Section", "Process", "P2", "chapter"),
        rule("brown", "Brownian", "Theory", "P2", "equation"),
        rule("brown", "Transport", "Definition", "P3", "page"),
        rule("brown", "Former", "Parameterization", "P3", "table"),
        rule("variant", "Contributor", "Implementation", "P1", "algorithm"),
        rule("charged", "Charged", "Theory", "P1", "derivation"),
        rule("charged", "Transport", "Validation", "P1", "figure"),
        rule("control", "Control", "Theory", "P1", "appendix"),
    ]
    methods = dict(
        schema_version=1,
        scopes=scopes,
        rules=rules,
        aliases=[dict(id="Former", work="Transport", evidence="Former key")],
    )
    (root / "methods.json").write_text(json.dumps(methods))
    (root / "works.csl.json").write_text(
        json.dumps(
            [
                dict(
                    id=k, title=k, type="book", author=[dict(literal="Fixture")]
                )
                for k in KEYS
            ]
        )
    )
    return root


def run(catalog, execution, *leaves, version="1.0.0", **kwargs):
    """Capture at a fixed synthetic boundary."""
    return capture(
        catalog,
        execution=execution,
        boundary="accepted step 4",
        observed=leaves,
        backend="numpy",
        coverage="partial",
        gaps=["unindexed helper"],
        version=version,
        **kwargs,
    )


@pytest.mark.parametrize(
    "version,expected",
    [
        ("0.5.0.dev20240229", set()),
        ("0.5.0", {"Project"}),
        ("0.5.99", {"Project"}),
        ("0.6.0.dev20261221", {"Project"}),
        ("0.6.0", {"Control"}),
        ("0.10.0.dev20270101", {"Control"}),
    ],
)
def test_release_intervals(catalog_dir, tmp_path, version, expected):
    """Resolve the same half-open intervals before and after serialization."""
    path = catalog_dir / "methods.json"
    methods = json.loads(path.read_bytes())
    first = methods["rules"][0]
    first.update(since="0.5.0", until="0.6.0")
    methods["rules"].append(
        dict(first, work="Control", since="0.6.0", until="1.0.0")
    )
    path.write_text(json.dumps(methods))
    catalog = load_catalog(catalog_dir)
    preview = configuration(catalog, COMPONENTS, version)
    observed = combine([run(catalog, A, "project", version=version)])
    assert preview.data()["version"] == version
    assert observed.snapshots()[0].data()["version"] == version
    for name, report in [("preview", preview), ("observed", observed)]:
        assert set(report.data()["works"]) == expected
        save(tmp_path / name, report)
        assert load(tmp_path / name) == report


@pytest.mark.parametrize(
    "version",
    [
        "0.6.0.dev20260229",
        "0.6.0.dev20260431",
        "0.6.0.dev20261301",
        "0.6.0.dev09991231",
        "0.6.0.dev2026122",
        "0.6.0.dev202612210",
        "0.6.0.dev2026122１",
        "0.6.0.dev20261221\n",
        "0.6.1.dev20261221",
        "1.0.0.dev20261221",
        "0.06.0.dev20261221",
        "0.6.0.dev20261221+local",
        "0.6.0.DEV20261221",
        "0.6.0rc1",
        "0.6.0.post1",
        "v0.6.0",
        "0.6",
        "00.6.0",
    ],
)
def test_invalid_runtime_version(catalog_dir, version):
    """Even unbounded rules must reject ambiguous build identities."""
    catalog = load_catalog(catalog_dir)
    with pytest.raises(ValueError):
        run(catalog, A, version=version)
    with pytest.raises(ValueError):
        configuration(catalog, COMPONENTS, version)


def test_selection_and_frozen_reload(catalog_dir, tmp_path):
    """Recover identical selected evidence after removing the original catalog."""
    cat = load_catalog(catalog_dir)
    a, b, c = (
        run(cat, A, "brown"),
        run(cat, B, "variant"),
        run(cat, C, "control"),
    )
    labels = {A: "experiment", B: "experiment"}
    report = combine([a, b], labels=labels)
    data = report.data()
    assert {k: v["priority"] for k, v in data["works"].items()} == {
        "Project": "P1",
        "Section": "P2",
        "Brownian": "P2",
        "Contributor": "P1",
        "Charged": "P1",
        "Transport": "P1",
    }
    assert set(data["runs"]) == {A, B}
    assert data["labels"] == labels
    transport = data["works"]["Transport"]
    assert transport["priority"] == "P1"
    assert {
        (u["execution"], u["priority"], u["category"], u["locator"])
        for u in transport["uses"]
    } == {
        (A, "P3", "Definition", "page"),
        (A, "P3", "Parameterization", "table"),
        (B, "P1", "Validation", "figure"),
    }
    assert len(transport["uses"]) == 3
    assert combine([a]).data()["works"]["Transport"]["priority"] == "P3"
    assert "Brownian" not in combine([b]).data()["works"]
    assert combine([]).data()["works"] == {}
    assert "Control" in combine([c]).data()["works"]
    assert combine([b, a, b], labels=labels) == report
    path = tmp_path / "report.json"
    save(path, report)
    save(path, report)
    with pytest.raises(ValueError, match="differs"):
        save(path, combine([c]))
    methods = catalog_dir / "methods.json"
    m = json.loads(methods.read_text())
    for k in ("rules", "scopes"):
        m[k].reverse()
    methods.write_text(json.dumps(m))
    assert run(load_catalog(catalog_dir), A, "brown") == a
    nested = catalog_dir / "relocated"
    nested.mkdir()
    methods = methods.rename(nested / methods.name)
    assert run(load_catalog(catalog_dir), A, "brown") == a
    methods.unlink()
    moved = path.rename(tmp_path / "moved.json")
    code = """import sys
sys.modules['jsonschema']=None
from pathlib import Path
from particula.citations import _catalog
_catalog.load_catalog=lambda *args: sys.exit(9)
from particula.citations._runs import load
print(load(Path(sys.argv[1])).payload)"""
    assert (
        subprocess.check_output(  # noqa: S603
            [sys.executable, "-c", code, str(moved)],
            text=True,
        ).strip()
        == report.payload
    )


def test_refresh(catalog_dir):
    """Limit new credit to observed ancestry and applicable releases."""
    cat = load_catalog(catalog_dir)
    unknown = str(UUID(int=4))
    baseline = combine(
        [
            run(cat, A, "variant"),
            run(cat, B, "variant", version="2.0.0"),
            run(cat, unknown, "variant", version=None),
            run(cat, C, "brown"),
        ]
    )
    methods = catalog_dir / "methods.json"
    data = json.loads(methods.read_text())
    del next(s for s in data["scopes"] if s["id"] == "family")["pending"]
    data["rules"].append(
        rule("family", "Control", "Definition", "P2", "new family")
    )
    works_file = catalog_dir / "works.csl.json"
    works = json.loads(works_file.read_text())
    works.append(
        dict(works[0], id="NewAlgorithm", title="Algorithm for release two")
    )
    works_file.write_text(json.dumps(works))
    for r in data["rules"]:
        if r["work"] == "Contributor":
            r.update(work="NewAlgorithm", since="2.0.0")
        if r["work"] == "Section":
            r["priority"] = "P3"
    methods.write_text(json.dumps(data))
    updated, changes = refresh(baseline, load_catalog(catalog_dir))
    assert updated != baseline
    for execution in (A, B, C, unknown):
        expected = (
            {"Control", "NewAlgorithm"} if execution == B else {"Control"}
        )
        assert {
            e["work"]["id"] for e in changes[execution]["added"]
        } == expected
        assert (
            updated.data()["snapshots"][updated.data()["runs"][execution]][
                "refresh_of"
            ]
            == baseline.data()["runs"][execution]
        )
        assert any(
            e["after"]["use"]["priority"] == "P3"
            for e in changes[execution]["changed"]
        )
    assert changes[unknown]["unresolved"][0]["work"] == "NewAlgorithm"
    assert changes[A]["removed"][0]["work"]["id"] == "Contributor"
    assert [
        u["execution"] for u in updated.data()["works"]["NewAlgorithm"]["uses"]
    ] == [B]


def test_conflicts_and_binding(catalog_dir, tmp_path):
    """Reject stale results and incompatible or incomplete selections."""
    cat = load_catalog(catalog_dir)
    artifact = tmp_path / "result"

    def write(execution, recipe, step):
        save_analysis(
            recorded(),
            artifact,
            configuration={},
            numerical_settings={"step": step},
            source_identity={
                **(
                    {"execution_id": execution} if execution is not None else {}
                ),
                "simulation_sha256": recipe,
            },
        )

    write(A, "recipe", 1)
    a = run(
        cat,
        A,
        "family",
        recipe="recipe",
        artifact_digest=hashlib.sha256(artifact.read_bytes()).hexdigest(),
    )
    assert binding_status(a) == "unverified"
    assert binding_status(a, artifact=artifact) == "verified"
    companion = tmp_path / "companion"
    save(companion, combine([a]))
    assert load(companion).binding == "unverified"
    verified = load(companion, artifact=artifact)
    assert verified.binding == "verified"
    assert verified.snapshots() == (a,)
    write(UUID(A).hex, "recipe", 1)
    compact = run(
        cat,
        A,
        "family",
        recipe="recipe",
        artifact_digest=hashlib.sha256(artifact.read_bytes()).hexdigest(),
    )
    assert binding_status(compact, artifact=artifact) == "verified"
    for execution, recipe in (
        (B, "recipe"),
        (None, "recipe"),
        ("invalid", "recipe"),
        (A, "other"),
    ):
        write(execution, recipe, 1)
        stale = run(
            cat,
            A,
            "family",
            recipe="recipe",
            artifact_digest=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        )
        with pytest.raises(ValueError, match="identity"):
            binding_status(stale, artifact=artifact)
    digestless = tmp_path / "digestless"
    save(digestless, combine([run(cat, A, "family", recipe="recipe")]))
    with pytest.raises(ValueError, match="identity"):
        load(digestless, artifact=artifact)
    for step in (1, 2):
        write(A, "recipe", step)
        assert load(digestless, artifact=artifact).binding == "unverified"

    with pytest.raises(ValueError, match="digest"):
        binding_status(a, artifact=artifact)
    with pytest.raises(ValueError, match="one snapshot"):
        combine([a, run(cat, A, "brown")])
    report = combine([a])
    assert report.data()["unresolved"][A] == [
        dict(leaf="family", scope="family", reason="Awaiting family paper")
    ]
    for bad in [
        dict(report.data(), schema_version=True),
        dict(report.data(), snapshots={}),
        dict(report.data(), works={}),
        dict(report.data(), runs={A: "missing"}),
    ]:
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load(path)
    with pytest.raises(ValueError, match="Legacy"):
        combine([Snapshot(json.dumps(dict(a.data(), coverage="legacy")))])


@pytest.mark.parametrize("collision", ["transport", "former", "Brownian"])
def test_case_collisions(catalog_dir, collision):
    """Reject key-to-key and key-to-alias collisions before export."""
    path = catalog_dir / "works.csl.json"
    data = json.loads(path.read_text())
    data.append(dict(data[0], id=collision, title="new"))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Duplicate catalog identity"):
        load_catalog(catalog_dir)


def test_reviewed_renaming_across_snapshots(catalog_dir):
    """Join old and new work keys while retaining both recorded associations."""
    original = run(load_catalog(catalog_dir), A, "brown")
    path = catalog_dir / "methods.json"
    data = json.loads(path.read_text())
    for r in data["rules"]:
        if r["work"] == "Transport":
            r["work"] = "Renamed"
            if r["category"] == "Definition":
                r["priority"] = "P1"
    data["aliases"][0]["work"] = "Renamed"
    data["aliases"].append(
        dict(id="Transport", work="Renamed", evidence="old name")
    )
    path.write_text(json.dumps(data))
    path = catalog_dir / "works.csl.json"
    data = json.loads(path.read_text())
    next(w for w in data if w["id"] == "Transport")["id"] = "Renamed"
    path.write_text(json.dumps(data))
    current = run(load_catalog(catalog_dir), B, "charged")
    works = combine([current, original]).data()["works"]
    assert "Transport" not in works
    assert [u["work"] for u in works["Renamed"]["uses"]] == [
        "Transport",
        "Transport",
        "Renamed",
    ]

    updated, changes = refresh(combine([original]), load_catalog(catalog_dir))
    assert updated.data()["works"]["Renamed"]["priority"] == "P1"
    diff = changes[A]
    assert diff["added"] == diff["removed"] == []
    pairs = [(entry["before"], entry["after"]) for entry in diff["changed"]]
    assert {
        (
            old["use"]["category"],
            new["use"]["category"],
            old["use"]["priority"],
            new["use"]["priority"],
        )
        for old, new in pairs
    } == {
        ("Definition", "Definition", "P3", "P1"),
        ("Parameterization", "Parameterization", "P3", "P3"),
    }
    assert len(pairs) == 2
    assert all(
        old["work"]["id"] == "Transport" and new["work"]["id"] == "Renamed"
        for old, new in pairs
    )


def test_doi_alias_across_selected_catalogs(catalog_dir):
    """Recognize a reviewed alternate DOI and reject divergent work metadata."""
    path = catalog_dir / "works.csl.json"
    works = json.loads(path.read_text())
    paper = next(w for w in works if w["id"] == "Transport")
    paper.update(DOI="10.0000/EARLY", URL="https://doi.org/10.0000/EARLY")
    path.write_text(json.dumps(works))
    old = run(load_catalog(catalog_dir), A, "brown")
    paper["URL"] = "https://dx.doi.org/10.0000/early"
    path.write_text(json.dumps(works))
    assert (
        len(
            combine([old, run(load_catalog(catalog_dir), B, "charged")]).data()[
                "works"
            ]["Transport"]["uses"]
        )
        == 3
    )
    paper.update(
        id="Source", DOI="10.0000/new", URL="https://doi.org/10.0000/new"
    )
    path.write_text(json.dumps(works))
    methods = catalog_dir / "methods.json"
    mappings = json.loads(
        methods.read_text().replace('"Transport"', '"Source"')
    )
    mappings["aliases"].append(
        dict(DOI="10.0000/early", work="Source", evidence="Reviewed equivalent")
    )
    methods.write_text(json.dumps(mappings))
    new = run(load_catalog(catalog_dir), B, "charged")
    groups = combine([old, new]).data()["works"]
    assert len(groups["Source"]["uses"]) == 3 and "Transport" not in groups
    paper["URL"] = "https://example.org/publication"
    path.write_text(json.dumps(works))
    with pytest.raises(ValueError, match="Conflicting frozen metadata"):
        combine([old, run(load_catalog(catalog_dir), B, "charged")])
    paper["URL"] = "https://doi.org/10.0000/new"
    paper["title"] = "Conflicting frozen title"
    path.write_text(json.dumps(works))
    with pytest.raises(ValueError, match="Conflicting frozen metadata"):
        combine([old, run(load_catalog(catalog_dir), B, "charged")])


@pytest.mark.parametrize("observed", [[], ["unknown"], ["brown"]])
def test_pending_project_replay(catalog_dir, tmp_path, observed):
    """Retain the implicit project reason even without known observations."""
    path = catalog_dir / "methods.json"
    data = json.loads(path.read_text())
    data["rules"] = [r for r in data["rules"] if r["scope"] != "project"]
    next(s for s in data["scopes"] if s["id"] == "project")["pending"] = (
        "Awaiting project reference"
    )
    path.write_text(json.dumps(data))
    snapshot = capture(
        load_catalog(catalog_dir),
        execution=A,
        boundary="archive",
        backend="numpy",
        coverage="partial" if observed else "legacy",
        gaps=["unknown history"],
        observed=observed,
    )
    out = tmp_path / "report"
    save(out, combine([snapshot]))
    replay = load(out)
    assert replay.snapshots()[0].data()["observed"] == observed
    project = [
        r for r in replay.data()["unresolved"][A] if r["scope"] == "project"
    ]
    expected = dict(scope="project", reason="Awaiting project reference")
    if observed == ["brown"]:
        expected["leaf"] = "brown"
    assert project == [expected]


@pytest.mark.parametrize("keep_exact", [True, False])
def test_refresh_consolidated_works(catalog_dir, keep_exact):
    """Prefer an exact association and preserve ambiguous unmatched evidence."""
    methods_path = catalog_dir / "methods.json"
    works_path = catalog_dir / "works.csl.json"
    methods = json.loads(methods_path.read_text())
    works = json.loads(works_path.read_text())
    historical_rule = rule(
        "brown", "Duplicate", "Definition", "P2", "old appendix"
    )
    methods["rules"].append(historical_rule)
    works.append(dict(works[0], id="Duplicate", title="Previously distinct"))
    methods_path.write_text(json.dumps(methods))
    works_path.write_text(json.dumps(works))
    recorded = combine([run(load_catalog(catalog_dir), A, "brown")])

    methods["rules"].remove(historical_rule)
    works.pop()
    target = "Transport" if keep_exact else "Revised"
    if not keep_exact:
        next(w for w in works if w["id"] == "Transport")["id"] = target
        for r in methods["rules"]:
            if r["work"] == "Transport":
                r["work"] = target
        methods["aliases"][0]["work"] = target
        methods["aliases"].append(
            dict(id="Transport", work=target, evidence="Reviewed rename")
        )
    methods["aliases"].append(
        dict(id="Duplicate", work=target, evidence="Reviewed consolidation")
    )
    methods_path.write_text(json.dumps(methods))
    works_path.write_text(json.dumps(works))
    updated, differences = refresh(recorded, load_catalog(catalog_dir))
    diff = differences[A]
    removed = [(e["work"]["id"], e["use"]["locator"]) for e in diff["removed"]]
    assert sorted(removed) == (
        [("Duplicate", "old appendix")]
        if keep_exact
        else [("Duplicate", "old appendix"), ("Transport", "page")]
    )
    assert [e["work"]["id"] for e in diff["added"]] == (
        [] if keep_exact else [target]
    )
    assert [e["before"]["use"]["category"] for e in diff["changed"]] == (
        [] if keep_exact else ["Parameterization"]
    )
    assert target in updated.data()["works"]
    methods["rules"].reverse()
    methods["aliases"].reverse()
    methods_path.write_text(json.dumps(methods))
    assert refresh(recorded, load_catalog(catalog_dir)) == (
        updated,
        differences,
    )


def test_frozen_v1_report_replay(tmp_path):
    """Read fixed historical bytes and reproduce them without a live catalog."""
    golden = Path(__file__).with_name("fixtures") / "report-v1.json"
    output = tmp_path / "saved.json"
    code = """
from pathlib import Path
import sys
from particula.citations import _catalog
def unavailable(*args, **kwargs):
    raise AssertionError("Replay requested the installed catalog")
_catalog.load_catalog = unavailable
from particula.citations._runs import load, save
save(Path(sys.argv[2]), load(Path(sys.argv[1])))
"""
    subprocess.run(  # noqa: S603 -- current interpreter and fixed test code
        [sys.executable, "-c", code, str(golden), str(output)], check=True
    )
    assert output.read_bytes() == golden.read_bytes()
    data = json.loads(output.read_bytes())
    execution = "00000000-0000-4000-8000-000000000001"
    assert data["schema_version"] == 1
    assert data["labels"] == {execution: "Fixture run"}
    snapshot = data["snapshots"][data["runs"][execution]]
    assert snapshot["observed"] == ["transport"]
    assert data["unresolved"] == {
        execution: [
            dict(
                leaf="transport",
                scope="transport",
                reason="Awaiting a reviewed transport reference",
            )
        ]
    }
    assert set(data["works"]) == {"FixtureSoftware"}
    work = data["works"]["FixtureSoftware"]
    assert work["priority"] == "P1"
    assert work["uses"] == [
        dict(
            scope="model",
            work="FixtureSoftware",
            category="Software",
            priority="P1",
            locator="Model description",
            evidence="The recorded run used this model.",
            execution=execution,
            leaves=["transport"],
        )
    ]


@pytest.mark.parametrize("correct_alias", [True, False])
def test_refresh_independent_catalog_identities(catalog_dir, correct_alias):
    """Retargeted aliases and case-only changes leave unmatched evidence."""
    catalog = load_catalog(catalog_dir)
    original = run(catalog, A, "brown")
    methods_path = catalog_dir / "methods.json"
    works_path = catalog_dir / "works.csl.json"
    methods = json.loads(methods_path.read_text())
    works = json.loads(works_path.read_text())
    next(w for w in works if w["id"] == "Brownian")["id"] = "RevisedTheory"
    next(r for r in methods["rules"] if r["work"] == "Brownian")["work"] = (
        "RevisedTheory"
    )
    methods["aliases"].append(
        dict(id="Brownian", work="RevisedTheory", evidence="Reviewed rename")
    )
    if correct_alias:
        works.append(
            dict(works[0], id="NewWork", title="Correct parameter source")
        )
        target = "NewWork"
        categories = {"Parameterization"}
    else:
        target = "transport"
        next(w for w in works if w["id"] == "Transport")["id"] = target
        for r in methods["rules"]:
            if r["work"] == "Transport":
                r["work"] = target
        categories = {"Definition", "Parameterization"}
    methods["aliases"][0]["work"] = target
    methods_path.write_text(json.dumps(methods))
    works_path.write_text(json.dumps(works))
    revised = load_catalog(catalog_dir)
    with pytest.raises(
        ValueError, match="Conflicting reviewed alias|Case collision"
    ):
        combine([original, run(revised, B, "brown")])
    frozen = combine([original])
    updated, changes = refresh(frozen, revised)
    diff = changes[A]
    assert {
        (r["work"]["id"], r["use"]["category"]) for r in diff["removed"]
    } == {("Transport", c) for c in categories}
    assert {(r["work"]["id"], r["use"]["category"]) for r in diff["added"]} == {
        (target, c) for c in categories
    }
    assert [
        (r["before"]["work"]["id"], r["after"]["work"]["id"])
        for r in diff["changed"]
    ] == [("Brownian", "RevisedTheory")]
    assert "Brownian" in frozen.data()["works"]
    if correct_alias:
        assert [
            u["category"] for u in updated.data()["works"]["Transport"]["uses"]
        ] == ["Definition"]


@pytest.mark.parametrize(
    "scenario",
    ["reused_key", "shared_doi", "conflicting_title", "historical_doi"],
)
def test_refresh_reviewed_identity_evidence(catalog_dir, scenario):
    """Distinguish a reused historical key from a corroborated alternate DOI."""
    works_path = catalog_dir / "works.csl.json"
    methods_path = catalog_dir / "methods.json"
    works = json.loads(works_path.read_text())
    methods = json.loads(methods_path.read_text())
    old_work = next(w for w in works if w["id"] == "Transport")
    old_work["DOI"] = "10.0000/original"
    if scenario == "reused_key":
        alias = dict(id="NewWork", work="Transport", evidence="Former spelling")
    else:
        alias = dict(
            DOI="10.0000/shared",
            work="Transport",
            evidence="Reviewed alternate DOI",
        )
    methods["aliases"].append(alias)
    methods_path.write_text(json.dumps(methods))
    works_path.write_text(json.dumps(works))
    original = combine([run(load_catalog(catalog_dir), A, "brown")])

    methods["aliases"].remove(alias)
    replacement = dict(old_work, id="NewWork", DOI="10.0000/current")
    methods["aliases"][0]["work"] = "NewWork"
    if scenario == "historical_doi":
        replacement["DOI"] = alias["DOI"]
    if scenario in {"reused_key", "historical_doi"}:
        replacement["title"] = "Independent source for parameters"
    else:
        works.remove(old_work)
        methods["aliases"].append(dict(alias, work="NewWork"))
        for rule_record in methods["rules"]:
            if rule_record["work"] == "Transport":
                rule_record["work"] = "NewWork"
        if scenario == "conflicting_title":
            replacement["title"] = "Different source"
    works.append(replacement)
    works_path.write_text(json.dumps(works))
    methods_path.write_text(json.dumps(methods))
    updated, changes = refresh(original, load_catalog(catalog_dir))
    diff = changes[A]
    if scenario == "shared_doi":
        assert diff["added"] == diff["removed"] == []
        assert [
            (r["before"]["work"]["DOI"], r["after"]["work"]["DOI"])
            for r in diff["changed"]
        ] == [("10.0000/original", "10.0000/current")] * 2
    else:
        categories = (
            {"Parameterization"}
            if scenario in {"reused_key", "historical_doi"}
            else {"Definition", "Parameterization"}
        )
        assert diff["changed"] == []
        assert {
            (r["work"]["id"], r["use"]["category"]) for r in diff["removed"]
        } == {("Transport", c) for c in categories}
        assert {
            (r["work"]["id"], r["use"]["category"]) for r in diff["added"]
        } == {("NewWork", c) for c in categories}
    assert (
        updated.data()["works"]["NewWork"]["work"]["DOI"] == replacement["DOI"]
    )
    assert (
        original.data()["works"]["Transport"]["work"]["DOI"]
        == "10.0000/original"
    )


def test_refresh_restored_reviewed_key(catalog_dir):
    """Pair a restored historical alias when the bibliographic facts agree."""
    works_path = catalog_dir / "works.csl.json"
    methods_path = catalog_dir / "methods.json"
    original_works = works_path.read_text()
    original_methods = methods_path.read_text()
    works = json.loads(original_works)
    next(w for w in works if w["id"] == "Transport")["id"] = "Renamed"
    methods = json.loads(original_methods.replace('"Transport"', '"Renamed"'))
    methods["aliases"].append(
        dict(id="Transport", work="Renamed", evidence="Reviewed original key")
    )
    works_path.write_text(json.dumps(works))
    methods_path.write_text(json.dumps(methods))
    frozen = combine([run(load_catalog(catalog_dir), A, "brown")])
    works_path.write_text(original_works)
    methods_path.write_text(original_methods)
    updated, changes = refresh(frozen, load_catalog(catalog_dir))
    diff = changes[A]
    assert diff["added"] == diff["removed"] == []
    assert [
        (
            c["before"]["work"]["id"],
            c["after"]["work"]["id"],
            c["after"]["use"]["category"],
        )
        for c in diff["changed"]
    ] == [
        ("Renamed", "Transport", "Definition"),
        ("Renamed", "Transport", "Parameterization"),
    ]
    assert updated.data()["works"]["Transport"]["priority"] == "P3"
