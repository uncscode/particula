"""Offline contributor checks for the catalog, both schemas and examples."""

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator, ValidationError
from particula.citations import _records
from particula.citations._catalog import documents, load_catalog, read_json

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "particula/citations"
FIXTURES = ROOT / "scripts/tests/fixtures/citations"


def _schema(name):
    schema = read_json(PACKAGE / f"schemas/{name}-v1.schema.json")
    assert schema["$id"] == f"urn:particula:citations:{name}:v1"
    Draft202012Validator.check_schema(schema)
    return schema


@pytest.mark.parametrize("root", [PACKAGE / "catalog", FIXTURES])
def test_catalog(root):
    """Parse strictly, check global semantics, then validate each document."""
    load_catalog(root)
    validators = {
        name: Draft202012Validator(_schema(name))
        for name in ("works", "methods")
    }
    seen = set()
    for path, data in documents(root):
        name = "methods" if path.name == "methods.json" else "works"
        validators[name].validate(data)
        seen.add(name)
    assert seen == validators.keys()


def test_project_metadata():
    """Compare all project fields with the checkout's collective software credit."""
    if (ROOT / "PKG-INFO").is_file() and not (ROOT / ".git").exists():
        pytest.skip("The root citation belongs to the checkout only")
    source = yaml.safe_load((ROOT / "citation").read_text(encoding="utf-8"))
    assert source["authors"] == [
        {"given-names": "Particula", "family-names": "Developers"}
    ]
    catalog = load_catalog(PACKAGE / "catalog")
    assert catalog.works["Particula"] == {
        "id": "Particula",
        "title": source["title"],
        "type": source["type"],
        "author": [{"literal": "Particula Developers"}],
        "DOI": source["doi"],
        "URL": source["url"],
        "source": source["repository-code"],
        "note": f"License: {source['license']}",
    }
    assert "version" not in source and "date-released" not in source


@pytest.fixture
def examples():
    """Read independent, hand-authored examples without altering them."""
    return read_json(FIXTURES / "examples.csl.json"), read_json(
        FIXTURES / "methods.json"
    )


def _fields(records):
    return set().union(*(item.keys() for item in records))


def test_schema_coverage(examples):
    """Fail if the schemas grow beyond the supported examples or enums."""
    works, methods = examples
    work_schema = _schema("works")
    rule_schema = _schema("methods")
    props = work_schema["items"]["properties"]
    assert _fields(works) == props.keys()
    assert (
        set(_records.WORK_TYPES)
        == {w["type"] for w in works}
        == set(props["type"]["enum"])
    )
    authors = [author for work in works for author in work["author"]]
    for form in work_schema["$defs"]["name"]["oneOf"]:
        assert any(
            author.keys() == form["properties"].keys() for author in authors
        )
    assert (
        _fields(w["issued"] for w in works if "issued" in w)
        == work_schema["$defs"]["date"]["properties"].keys()
    )
    assert (
        _records.SCHEMA_VERSION
        == rule_schema["properties"]["schema_version"]["const"]
        == 1
    )
    assert methods.keys() == rule_schema["properties"].keys()
    for singular, plural in (
        ("rule", "rules"),
        ("scope", "scopes"),
        ("alias", "aliases"),
    ):
        assert (
            _fields(methods[plural])
            == rule_schema["$defs"][singular]["properties"].keys()
        )
    scopes = rule_schema["$defs"]["scope"]["properties"]
    rules = rule_schema["$defs"]["rule"]["properties"]
    assert (
        _records.PARENT_KINDS.keys()
        == {s["kind"] for s in methods["scopes"]}
        == set(scopes["kind"]["enum"])
    )
    assert (
        set(_records.CATEGORIES)
        == {r["category"] for r in methods["rules"]}
        == set(rules["category"]["enum"])
    )
    assert (
        {"P1", "P2", "P3"}
        == {r["priority"] for r in methods["rules"]}
        == set(rules["priority"]["enum"])
    )


def _write(root, works, methods):
    (root / "test.csl.json").write_text(json.dumps(works))
    (root / "methods.json").write_text(json.dumps(methods))


def test_reorganize(tmp_path, examples):
    """Move, reorder and split files across topics without changing identity."""
    original = load_catalog(FIXTURES)
    assert original.scopes["new"]["pending"] == "Source and authors unverified"
    assert not any(r["scope"] == "new" for r in original.rules)
    assert original.scopes["model"]["parents"] == ["group", "shared"]
    assert original.aliases["OldKey"]["work"] == "ExampleArticle"
    assert (
        original.dois["10.0000/example"] == original.dois["10.0000/alternate"]
    )
    assert "issued" not in original.works["ExampleGuide"]
    works, methods = examples
    nested = tmp_path / "new/deeper/topic"
    nested.mkdir(parents=True)
    _write(nested, works[1:], dict(methods, rules=methods["rules"][::-1]))
    other = tmp_path / "shared"
    other.mkdir()
    _write(other, works[:1], {"schema_version": 1, "rules": [], "scopes": []})
    assert load_catalog(tmp_path) == original
    (nested / "copy.csl.json").write_text(json.dumps(works[:1]))
    with pytest.raises(ValueError, match="Duplicate catalog identity"):
        load_catalog(tmp_path)


@pytest.mark.parametrize(
    "token",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        "1.0",
        "null",
        "true",
        "[]",
        "{}",
    ],
)
@pytest.mark.parametrize("filename", ["bad.csl.json", "methods.json"])
def test_bad_scalar(tmp_path, filename, token):
    """Reject non-integer date parts and schema versions before jsonschema."""
    source = FIXTURES / (
        "examples.csl.json" if filename != "methods.json" else filename
    )
    value = source.read_text(encoding="utf-8")
    before = "2024" if filename != "methods.json" else '"schema_version": 1'
    after = (
        token if filename != "methods.json" else f'"schema_version": {token}'
    )
    (tmp_path / filename).write_text(
        value.replace(before, after), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        list(documents(tmp_path))


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("bad.csl.json", r'[{"author":[{"family":"a","fam\u0069ly":"b"}]}]'),
        ("methods.json", '{"rules":[{"work":"A","work":"B"}]}'),
    ],
)
def test_duplicate_fields(tmp_path, name, content):
    """Never accept last-value-wins parsing, even inside nested arrays."""
    (tmp_path / name).write_text(content)
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        list(documents(tmp_path))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("works", 0, "type"), "article"),
        (("works", 0, "other"), "extra"),
        (("works", 0, "author"), []),
        (("works", 0, "author", 0), "unstructured name"),
        (("works", 0, "URL"), "ftp://example.org"),
        (("works", 0, "URL"), "https://example.org/\x00test"),
        (("works", 0, "URL"), "https://example.org/test\n"),
        (("works", 0, "URL"), r"https://doi.org\10.0000/different"),
        (("works", 0, "URL"), r"https://doi.org\@example.org/test"),
        (("works", 0, "URL"), "https://doi.org/10.0000/bad%2"),
        (("works", 0, "id"), "Article\n"),
        (("works", 0, "author", 0, "literal"), "mixed"),
        (("works", 0, "author", 0, "family"), " "),
        (("works", 0, "issued", "date-parts"), [[2024, 13]]),
        (("works", 0, "issued", "date-parts"), [[2024], [2025]]),
        (("works", 0, "issued", "date-parts"), [[True]]),
        (("works", 0, "issued", "literal"), "later"),
        (("works", 0, "DOI"), "https://doi.org/10.0000/example"),
        (("works", 0, "DOI"), "10.0000/example\n"),
        (("works", 3, "DOI"), "10.0000/da\x00ta"),
        (("works", 3, "DOI"), "10.0000/da\x7fta"),
        (("works", 1, "ISBN"), 123456789),
        (("works", 1, "ISBN"), "0123456789\n"),
        (("methods", "schema_version"), 2),
        (("methods", "unrecognized"), []),
        (("methods", "rules", 0, "priority"), True),
        (("methods", "rules", 0, "priority"), "P4"),
        (("methods", "rules", 0, "category"), "Other"),
        (("methods", "rules", 0, "locator"), ""),
        (("methods", "rules", 0, "since"), "v2"),
        (("methods", "rules", 0, "since"), "0.6.0.dev20261221"),
        (("methods", "rules", 0, "until"), "0.6.0.dev20261221"),
        (("methods", "rules", 0, "since"), "2.0.0\n"),
        (("methods", "rules", 0, "until"), "2.0.0\n"),
        (("methods", "rules", 0, "weight"), 5),
        (("methods", "aliases", 0, "DOI"), "10.0000/another"),
        (("methods", "aliases", 0, "extra"), 1),
        (("methods", "aliases", 1, "DOI"), "10.0000/a\x00b"),
        (("methods", "aliases", 1, "DOI"), "10.0000/a\x9fb"),
        (("methods", "aliases", 1, "DOI"), "10.0000/alternate\n"),
        (("methods", "scopes", 0, "id"), "bad id"),
        (("methods", "scopes", 0, "id"), "demo\n"),
        (("methods", "scopes", 0, "kind"), "topic"),
        (("methods", "scopes", 0, "extra"), "other"),
        (("methods", "scopes", 1, "parents"), ["demo", "demo"]),
        (("methods", "scopes", 0, "parents"), ["group"]),
        (("methods", "scopes", 1, "parents"), []),
        (("methods", "scopes", 2, "parents"), []),
        (("methods", "scopes", 3, "parents"), []),
        (("methods", "scopes", 4, "parents"), []),
    ],
)
def test_closed_profiles(tmp_path, examples, path, value):
    """Both the offline reader and the corresponding schema must reject drift."""
    works, methods = examples
    name, *indices, key = path
    document = works if name == "works" else methods
    target = document
    for index in indices:
        target = target[index]
    target[key] = value
    _write(tmp_path, works, methods)
    with pytest.raises(ValueError):
        load_catalog(tmp_path)
    with pytest.raises(ValidationError):
        Draft202012Validator(_schema(name)).validate(document)


@pytest.mark.parametrize(
    ("name", "path", "key"),
    [
        (name, path, key)
        for name, path, required in [
            ("works", (0,), "id type title author"),
            ("works", (0, "author", 0), "family"),
            ("works", (0, "author", 1), "literal"),
            ("works", (0, "issued"), "date-parts"),
            ("methods", (), "schema_version scopes rules"),
            ("methods", ("scopes", 0), "id kind parents"),
            (
                "methods",
                ("rules", 0),
                "scope work category priority locator evidence",
            ),
            ("methods", ("aliases", 0), "id work evidence"),
            ("methods", ("aliases", 1), "DOI work evidence"),
        ]
        for key in required.split()
    ],
)
def test_required_fields(examples, name, path, key):
    """Check each omission against independent shape contracts before lookup."""
    works, methods = examples
    document = works if name == "works" else methods
    target = document
    for index in path:
        target = target[index]
    del target[key]
    check = _records.works if name == "works" else _records.methods
    with pytest.raises(ValueError):
        check(document)
    with pytest.raises(ValidationError):
        Draft202012Validator(_schema(name)).validate(document)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda w, m: w.append(dict(w[0], title="Conflict")),
        lambda w, m: w.append(
            dict(w[1], id="OtherEdition", edition="3", ISBN="9780123456786")
        ),
        lambda w, m: w.append(dict(w[4], id="Copy")),
        lambda w, m: w[0].update(issued={"date-parts": [[2023, 2, 29]]}),
        lambda w, m: w[0].update(URL="https://doi.org/10.0000/different"),
        lambda w, m: w[0].update(URL="https://doi.org./10.0000/different"),
        lambda w, m: w[0].update(URL="https://DX.DOI.ORG.:443/10.0000/other"),
        lambda w, m: w[0].update(URL="https://example.org:65536/test"),
        lambda w, m: w[0].update(URL="https://example.org:0/test"),
        lambda w, m: w[0].update(URL="https://doi%2Eorg/10.0000/other"),
        lambda w, m: w[0].update(URL="https://doi。org/10.0000/different"),
        lambda w, m: w[0].update(URL="https://ｄｏｉ.org/10.0000/different"),
        lambda w, m: w[0].update(URL="https://doi.org。/10.0000/different"),
        lambda w, m: w[0].update(URL="https://doi%E3%80%82org/10.0000/other"),
        lambda w, m: w[0].update(URL="https://doi%FF.org/10.0000/other"),
        lambda w, m: w[0].update(URL="https://doi.org%2Fother/test"),
        lambda w, m: w[0].update(URL="https://doi.org@example.org/test"),
        lambda w, m: w[0].update(URL="https://doi.org../test"),
        lambda w, m: w[0].update(URL="https://example.org:invalid/test"),
        lambda w, m: w[0].update(URL="https://example.org:/test"),
        lambda w, m: w[1].update(ISBN="0123456780"),
        lambda w, m: w[3].update(DOI="10.0000/EXAMPLE"),
        lambda w, m: m["aliases"][1].update(DOI="10.0000/DATA"),
        lambda w, m: m["aliases"][1].update(work="ExampleGuide"),
        lambda w, m: m["aliases"][0].update(id="ExampleGuide"),
        lambda w, m: m["aliases"].append(
            dict(m["aliases"][0], work="ExampleBook")
        ),
        lambda w, m: m["aliases"].extend(
            [
                {"id": "A", "work": "B", "evidence": "cycle"},
                {"id": "B", "work": "A", "evidence": "cycle"},
            ]
        ),
        lambda w, m: m["scopes"].append(m["scopes"][0]),
        lambda w, m: m["scopes"].append(
            dict(m["scopes"][0], id="second", pending="another project")
        ),
        lambda w, m: m["scopes"][1].update(parents=["missing"]),
        lambda w, m: m["scopes"][3].update(parents=["variant"]),
        lambda w, m: m["scopes"][4].update(parents=["group"]),
        lambda w, m: m["scopes"][5].pop("pending"),
        lambda w, m: m["scopes"][1].update(pending="conflict"),
        lambda w, m: m["rules"][0].update(scope="missing"),
        lambda w, m: m["rules"][0].update(work="missing"),
        lambda w, m: m["rules"][5].update(until="1.9.0"),
        lambda w, m: m["rules"].append(
            dict(m["rules"][5], work="OldKey", since="2.9.0", priority="P3")
        ),
    ],
)
def test_conflicts(tmp_path, examples, mutate):
    """Reject semantically invalid records even when their shapes are valid."""
    mutate(*examples)
    for name, data in zip(("works", "methods"), examples, strict=True):
        Draft202012Validator(_schema(name)).validate(data)
    _write(tmp_path, *examples)
    with pytest.raises(ValueError):
        load_catalog(tmp_path)


@pytest.mark.parametrize(
    "host", ["ᵈoi.org", "%E1%B5%88oi.org", "K.example", "%E2%84%AA.example"]
)
def test_non_ascii_host(examples, host):
    """Reject Unicode authorities before case mapping and after decoding."""
    works, _ = examples
    works[0]["URL"] = f"https://{host}/10.0000/different"
    with pytest.raises(ValueError):
        _records.works(works)


@pytest.mark.parametrize("host", ["xn--bcher-kva.example", "%44OI%2Eorg.:443"])
def test_ascii_host_with_unicode_path(tmp_path, examples, host):
    """ASCII host spellings preserve Unicode in paths and bibliographic data."""
    works, methods = examples
    works[0].update(
        title="Über Größen",
        DOI="10.0000/Straße",
        URL=f"https://{host}/10.0000/straße",
    )
    Draft202012Validator(_schema("works")).validate(works)
    _write(tmp_path, works, methods)
    assert load_catalog(tmp_path).works["ExampleArticle"] == works[0]


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize(
    ("first", "expected", "second"),
    [("Straße", "straße", "strasse"), ("é", "é", "e\u0301"), ("Å", "Å", "å")],
)
def test_distinct_dois(tmp_path, examples, first, expected, second, alias):
    """Canonical and alternate keys preserve non-ASCII spelling exactly."""
    works, methods = examples
    works[0].update(
        DOI=f"10.0000/{first}", URL=f"https://doi.org/10.0000/{first}"
    )
    target = methods["aliases"][1] if alias else works[3]
    target["DOI"] = f"10.0000/{second}"
    _write(tmp_path, works, methods)
    catalog = load_catalog(tmp_path)
    assert catalog.dois[f"10.0000/{expected}"] == "ExampleArticle"
    key = f"10.0000/{second}"
    assert catalog.dois[key] == ("ExampleArticle" if alias else "ExampleData")
    if alias:
        assert catalog.aliases[key]["DOI"] == key


@pytest.mark.parametrize(
    ("suffix", "path"),
    [
        ("Straße", "strasse"),
        ("é", "e%CC%81"),
        ("\ufffd", "%FF"),
        ("a/./b", "a/./b"),
        ("a/../b", "a/%2E./b"),
        ("a/..", "a/%2e%2e"),
        ("a/.", "a/%2e"),
    ],
)
def test_resolver_identity_conflicts(examples, suffix, path):
    """Reject DOI mismatches and ambiguous paths even if decoded strings agree."""
    works, _ = examples
    works[0].update(
        DOI=f"10.0000/{suffix}", URL=f"https://doi.org/10.0000/{path}"
    )
    Draft202012Validator(_schema("works")).validate(works)
    with pytest.raises(ValueError):
        _records.works(works)


@pytest.mark.parametrize(
    ("suffix", "path"),
    [
        ("Example", "example"),
        ("Straße", "STRA%C3%9Fe"),
        ("a/./b", "a/.%2Fb"),
        ("a/../b", "a%2F../b"),
        ("a#b%2F", "a%23b%252F"),
    ],
)
def test_matching_resolver(tmp_path, examples, suffix, path):
    """Decoded path data preserves encoded slashes and ASCII equivalence."""
    works, methods = examples
    works[0].update(
        DOI=f"10.0000/{suffix}", URL=f"https://DOI.ORG.:443/10.0000/{path}"
    )
    Draft202012Validator(_schema("works")).validate(works)
    _write(tmp_path, works, methods)
    assert load_catalog(tmp_path).works["ExampleArticle"] == works[0]


def test_adjacent_ranges(tmp_path, examples):
    """A reviewed change at an exact release boundary has no overlap."""
    works, methods = examples
    methods["rules"].append(
        dict(methods["rules"][5], work="OldKey", since="1.0.0", until="2.0.0")
    )
    _write(tmp_path, works, methods)
    assert len(load_catalog(tmp_path).rules) == 9


def test_unsupported_file(tmp_path, examples):
    """A typo in a filename cannot silently remove a topic's credits."""
    _write(tmp_path, *examples)
    (tmp_path / "method.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected catalog file"):
        load_catalog(tmp_path)
