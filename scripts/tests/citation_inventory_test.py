"""Offline contributor checks and independent synthetic attribution oracles."""

import json
import runpy
import shutil
import socket
from pathlib import Path

import pytest
from particula import citations
from particula.citations import _collection, _runs
from particula.citations._catalog import load_catalog
from scripts import citation_inventory as inventory

FIXTURE = Path("scripts/tests/fixtures/citation-coverage")
RECORD = inventory.RECORDS / "demo.json"


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def checkout(tmp_path):
    """Copy just the enrolled fixture and record for destructive mutations."""
    shutil.copytree(inventory.ROOT / FIXTURE, tmp_path / FIXTURE)
    # Preserve the repository-relative paths inside the review.
    shutil.copy(RECORD, tmp_path / "review.json")
    return tmp_path


def test_enrolled_paths(capsys, monkeypatch):
    """The existing scripts CI shard checks every explicitly enrolled record."""

    def offline(*args):
        pytest.fail("Offline inventory attempted network access")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    inventory.main(["--check"])
    reviews = json.loads(capsys.readouterr().out)
    demo = next(
        r for r in reviews if r["review"]["module"] == str(FIXTURE / "model.py")
    )
    assert [
        (d["symbol"], d["call"]) for d in demo["unindexed_dependencies"]
    ] == [("_magnitude", "math.fabs")]
    assert demo["candidates"]["symbols"]["evaluate"]["reference_hint"]
    assert not demo["candidates"]["symbols"]["_magnitude"]["reference_hint"]
    assert "DemoContributor" not in load_catalog().works


def test_discovery_does_not_execute_or_scan_other_modules(checkout, capsys):
    """List nested private helpers, methods and docstring-free definitions."""
    path = checkout / "outside.py"
    path.write_text(
        'raise RuntimeError("executed")\n'
        "class Query:\n"
        "    @wrap\n"
        "    @configured(option)\n"
        "    async def apply(self, value=make_default()):\n"
        "        def _helper():\n"
        "            return external()\n"
        "        return _helper()\n"
    )
    inventory.main([str(path)])
    symbols = json.loads(capsys.readouterr().out)["symbols"]
    assert set(symbols) == {
        "<module>",
        "Query",
        "Query.apply",
        "Query.apply._helper",
    }
    assert symbols["Query.apply"]["calls"] == [
        "_helper",
        "configured",
        "make_default",
    ]
    assert symbols["Query.apply._helper"]["calls"] == ["external"]
    # An unenrolled sibling may even be unparsable.
    path.write_text("def broken(")
    inventory.check_records([checkout / "review.json"], checkout)


def test_enrolled_topic_boundary(checkout):
    """Allow a disputed claim on a mapped branch and unenrolled topic IDs."""
    review = checkout / "review.json"
    record = json.loads(review.read_text())
    record["symbols"]["evaluate"]["decisions"].append(
        {
            "branch": "doubled is true",
            "status": "unresolved",
            "reason": "Independent origin of a secondary claim remains disputed.",
        }
    )
    _write(review, record)
    other = checkout / FIXTURE / "catalog/another-topic"
    other.mkdir()
    _write(
        other / "methods.json",
        {
            "schema_version": 1,
            "scopes": [
                {
                    "id": "other",
                    "kind": "method",
                    "parents": ["demo.scaling"],
                    "pending": "No enrolled source in this topic.",
                }
            ],
            "rules": [],
        },
    )
    inventory.check_records([review], checkout)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("missing-method", "unknown method scope demo.double"),
        ("new-helper", "unclassified .*_alternate"),
        ("renamed", "stale .*_magnitude"),
        ("removed-decision", "dead scopes .*demo.identity"),
        ("orphan", "dead scopes .*demo.unused"),
        ("missing-locator", "Missing fields .*locator"),
        ("hidden-dependency", "unclassified .*math.fabs"),
        ("false-pending", "pending status differs"),
    ],
)
def test_review_drift(checkout, mutation, error):
    """Each fault starts from a fresh independently passing review."""
    review = checkout / "review.json"
    inventory.check_records([review], checkout)
    root = checkout / FIXTURE
    module = root / "model.py"
    path = root / "catalog/demo/methods.json"
    methods = json.loads(path.read_text())
    data = json.loads(review.read_text())
    if mutation == "missing-method":
        methods["scopes"] = [
            s for s in methods["scopes"] if s["id"] != "demo.double"
        ]
        methods["rules"] = [
            r for r in methods["rules"] if r["scope"] != "demo.double"
        ]
    elif mutation == "new-helper":
        module.write_text(
            module.read_text() + "\ndef _alternate(x): return x\n"
        )
    elif mutation == "renamed":
        module.write_text(module.read_text().replace("_magnitude", "_absolute"))
    elif mutation == "removed-decision":
        data["symbols"]["evaluate"]["decisions"].pop()
    elif mutation == "orphan":
        methods["scopes"].append(
            dict(
                id="demo.unused",
                kind="method",
                parents=["demo.scaling"],
                pending="Unreviewed",
            )
        )
    elif mutation == "missing-locator":
        del methods["rules"][-1]["locator"]
    elif mutation == "hidden-dependency":
        del data["symbols"]["_magnitude"]["calls"]["math.fabs"]
    elif mutation == "false-pending":
        data["symbols"]["evaluate"]["decisions"][1]["status"] = "mapped"
    _write(review, data)
    _write(path, methods)
    with pytest.raises(ValueError, match=error):
        inventory.check_records([review], checkout)


def _exercise(root, monkeypatch):
    """Run the actual synthetic branches against the checkout-local catalog."""
    evaluate = runpy.run_path(str(root / "model.py"))["evaluate"]
    catalog = load_catalog(root / "catalog")
    monkeypatch.setattr(_collection, "load_catalog", lambda: catalog)
    with citations.collect(label="doubled") as doubled:
        assert evaluate(-3.0, doubled=True) == 6.0
    with citations.collect(label="unchanged") as control:
        assert evaluate(-3.0, doubled=False) == 3.0
    return doubled.cite(), control.cite()


def _uses(report):
    return {
        (work, use["scope"], use["category"], use["priority"], use["locator"])
        for work, entry in report.data()["works"].items()
        for use in entry["uses"]
    }


PROJECT = ("DemoSoftware", "demo", "Software", "P1", "Fixture release")
DOUBLED = {
    PROJECT,
    ("DemoTheory", "demo.double", "Theory", "P2", "Equation 1"),
    ("DemoContributor", "demo.double", "Implementation", "P3", "Algorithm 2"),
}


def _check_pair(review_path, doubled, control):
    decisions = json.loads(review_path.read_text())["symbols"]["evaluate"][
        "decisions"
    ]
    cases = (
        (doubled, "doubled is true", "demo.double", "mapped"),
        (control, "doubled is false", "demo.identity", "pending"),
    )
    assert sorted(row["branch"] for row in decisions) == sorted(
        branch for _, branch, _, _ in cases
    ), "reviewed branches"
    for report, branch, scope, status in cases:
        assert [s.data()["observed"] for s in report.snapshots()] == [
            [scope]
        ], f"missing marker for {branch}"
        decision = next(row for row in decisions if row["branch"] == branch)
        assert (decision["scope"], decision["status"]) == (scope, status), (
            f"reviewed branch {branch}"
        )
    assert _uses(control) == {PROJECT}, "control works"
    assert _uses(doubled) == DOUBLED, "doubled works"


def test_contributor_and_later_family_paper(checkout, monkeypatch):
    """A direct topic edit can credit an already observed family member."""
    import particula

    monkeypatch.setattr(particula, "__version__", "0.5.0")
    root = checkout / FIXTURE
    doubled, control = _exercise(root, monkeypatch)
    _check_pair(checkout / "review.json", doubled, control)
    saved = checkout / "original.json"
    doubled.save(saved)

    topic = root / "catalog/demo"
    works = json.loads((topic / "works.csl.json").read_text())
    works.append(
        dict(
            id="DemoFamily",
            type="article-journal",
            title="Synthetic scaling family",
            author=[{"literal": "Demo Family Group"}],
        )
    )
    _write(topic / "works.csl.json", works)
    methods = json.loads((topic / "methods.json").read_text())
    family = next(s for s in methods["scopes"] if s["id"] == "demo.scaling")
    del family["pending"]
    methods["rules"].append(
        dict(
            scope="demo.scaling",
            work="DemoFamily",
            category="Process",
            priority="P2",
            locator="Section 3",
            evidence="Covers the scaling family in the reviewed release",
            since="0.5.0",
            until="0.6.0",
        )
    )
    _write(topic / "methods.json", methods)
    inventory.check_records([checkout / "review.json"], checkout)
    catalog = load_catalog(root / "catalog")
    revised, changes = _runs.refresh(citations.load(saved), catalog)
    assert _uses(revised) == DOUBLED | {
        ("DemoFamily", "demo.scaling", "Process", "P2", "Section 3")
    }
    (delta,) = changes.values()
    assert [entry["work"]["id"] for entry in delta["added"]] == ["DemoFamily"]
    assert not delta["changed"] and not delta["removed"]
    assert _uses(_runs.refresh(control, catalog)[0]) == {PROJECT}
    assert citations.load(saved) == doubled
    monkeypatch.setattr(particula, "__version__", "0.6.0")
    outside, control = _exercise(root, monkeypatch)
    _check_pair(checkout / "review.json", outside, control)


@pytest.mark.parametrize(
    ("mutation", "assertion"),
    [
        ("wrong-branch", "control works"),
        ("priority", "doubled works"),
        ("omitted-contributor", "doubled works"),
        ("missing-tag", "missing marker for doubled is true"),
        ("swapped-review-branches", "reviewed branch"),
    ],
)
def test_attribution_oracle_rejects_valid_but_wrong_edits(
    checkout, monkeypatch, mutation, assertion
):
    """Catalog syntax and inventory parity alone cannot detect false credit."""
    root = checkout / FIXTURE
    path = root / "catalog/demo/methods.json"
    methods = json.loads(path.read_text())
    rule = next(r for r in methods["rules"] if r["work"] == "DemoContributor")
    if mutation == "wrong-branch":
        rule["scope"] = "demo"
    elif mutation == "priority":
        rule["priority"] = "P1"
    elif mutation == "omitted-contributor":
        methods["rules"].remove(rule)
    elif mutation == "swapped-review-branches":
        review_path = checkout / "review.json"
        review = json.loads(review_path.read_text())
        first, second = review["symbols"]["evaluate"]["decisions"]
        first["branch"], second["branch"] = second["branch"], first["branch"]
        _write(review_path, review)
    else:
        module = root / "model.py"
        module.write_text(
            module.read_text().replace('        mark("demo.double")\n', "")
        )
    _write(path, methods)
    inventory.check_records([checkout / "review.json"], checkout)
    with pytest.raises(AssertionError, match=assertion):
        _check_pair(checkout / "review.json", *_exercise(root, monkeypatch))


def test_particle_knudsen_review_matches_exercised_paths():
    """Keep the physical branches tied to their method and pending implementation."""
    reviews = inventory.check_records(sorted(inventory.RECORDS.glob("*.json")))
    (record,) = (
        item["review"]
        for item in reviews
        if item["review"]["module"]
        == "particula/particles/properties/knudsen_number_module.py"
    )
    decisions = record["symbols"]["get_knudsen_number"]["decisions"]
    assert {
        entry["branch"]: (entry["status"], entry.get("scope"))
        for entry in decisions
    } == {
        "scalar gas path with scalar or array radii": (
            "mapped",
            "particle.transport.knudsen",
        ),
        "array gas paths with a scalar radius": (
            "mapped",
            "particle.transport.knudsen",
        ),
        "array paths and radii of equal size or with a singleton": (
            "mapped",
            "particle.transport.knudsen",
        ),
        "array paths and radii of unequal nonsingleton sizes": (
            "mapped",
            "particle.transport.knudsen",
        ),
        "invalid inputs, incompatible broadcasting or failed division": (
            "no-independent-claim",
            None,
        ),
        "historical origin": ("unresolved", None),
    }
    checks = record["symbols"]["_record_native_result"]["decisions"]
    assert {row["scope"] for row in checks if row["status"] == "pending"} == {
        "particle.transport.knudsen.numpy"
    }


def test_particle_slip_review_covers_only_the_davies_fit():
    """A record for another transport method cannot stand in for this fit."""
    reviews = inventory.check_records(sorted(inventory.RECORDS.glob("*.json")))
    (record,) = (
        item["review"]
        for item in reviews
        if item["review"]["module"]
        == "particula/particles/properties/slip_correction_module.py"
    )
    decisions = record["symbols"]["get_cunningham_slip_correction"]["decisions"]
    assert {d["branch"]: (d["status"], d.get("scope")) for d in decisions} == {
        "positive supplied Kn": ("mapped", "particle.transport.slip"),
        "zero and signed zero": ("mapped", "particle.transport.slip"),
        "alternative fits and upstream transport": ("outside-scope", None),
    }
    checks = record["symbols"]["_record_slip"]["decisions"]
    assert {d["scope"] for d in checks if d["status"] == "pending"} == {
        "particle.transport.slip.numpy"
    }
