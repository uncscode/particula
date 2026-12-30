"""Exercise offline reporting and independent bibliography readers."""

# Fixed contributor executables read synthetic fixtures.
# ruff: noqa: S603, S607

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from particula.citations._catalog import load_catalog
from particula.citations._runs import capture, combine, load, save
from scripts.import_citation_draft import import_draft

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "scripts/tests/fixtures/citations"


@pytest.fixture
def report():
    """Select a synthetic implementation and pending scope."""
    catalog = load_catalog(FIXTURE)
    catalog.works["ExampleArticle"]["title"] = "NASA & aerosol: 50% of A_B #1"
    article = catalog.works["ExampleArticle"]
    article["DOI"] = "10.0000/Example_a"
    article["URL"] = "https://example.org/a%20b?one=x&two=y"
    catalog.works["ExampleBook"]["author"] = [
        {"family": "Jones", "suffix": "Jr."},
        {"family": "García Márquez"},
        {"literal": "García Márquez"},
        {"family": "Alembert", "non-dropping-particle": "d'"},
        {"family": "Alembert-Smith", "non-dropping-particle": "d'"},
        {"family": "Évora-da-Silva"},
        {"family": "Khwarizmi", "non-dropping-particle": "al-"},
        {
            "family": "Hassan-Latif",
            "non-dropping-particle": "el-",
            "given": "Amin",
        },
        {"family": "Hassan", "non-dropping-particle": "abu-al-"},
        {"family": "Berg", "non-dropping-particle": "von der"},
    ]
    snapshot = capture(
        catalog,
        execution="00000000-0000-4000-8000-000000000001",
        boundary="step 1",
        backend="fixture",
        observed=["variant", "new"],
        coverage="partial",
        gaps=["Synthetic gap"],
        version="2.1.0",
    )
    return combine([snapshot])


def test_reports(report, tmp_path):
    """Check saved examples, complete use evidence and CSL fields."""
    for fmt, ext in [("text", "txt"), ("markdown", "md")]:
        out = tmp_path / ext
        assert not report.export(out, format=fmt)
        assert (
            out.read_bytes()
            == (
                FIXTURE.parent / "citation-reports" / f"selected.{ext}"
            ).read_bytes()
        )
    assert "priority=P2" in report.explain("ExampleArticle")
    assert "priority=P1" in report.explain("ExampleArticle")
    with pytest.raises(KeyError):
        report.explain("Unused")
    out = tmp_path / "works.json"
    report.export(out, format="csl-json")
    rows = json.loads(out.read_text())
    assert len(rows) == 5
    assert rows[1]["author"][-3:] == [
        {
            "family": "Hassan-Latif",
            "non-dropping-particle": "el-",
            "given": "Amin",
        },
        {"family": "Hassan", "non-dropping-particle": "abu-al-"},
        {"family": "Berg", "non-dropping-particle": "von der"},
    ]
    assert rows[0]["issue"] == "03"
    assert rows[0]["issued"]["date-parts"] == [[2024, 2, 29]]
    assert rows[1]["ISBN"] == "0123456789"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", "測定"),
        ("title", "NASA |"),
        ("title", "<3"),
        ("title", "one--two"),
        ("title", "one---two"),
        ("title", ">2"),
        ("title", "{P1}"),
        ("author", [{"literal": "A | B"}]),
        ("note", "<3"),
    ],
)
def test_unsupported_bibtex_preserves_destination(
    report, tmp_path, field, value
):
    """Reject unsupported script before writing a partial bibliography."""
    from particula.citations._export import export

    data = report.data()
    data["works"]["ExampleCode"]["work"][field] = value
    out = tmp_path / "out.bib"
    out.write_text("original")
    with pytest.raises(ValueError, match="Unsupported classic BibTeX"):
        export(data, out, "bibtex")
    assert out.read_text() == "original"


def test_case_colliding_bibtex_keys(report, tmp_path):
    """Reject an ambiguous bibliography before overwriting a destination."""
    from particula.citations._export import export

    data = report.data()
    row = data["works"]["ExampleArticle"]
    data["works"]["examplearticle"] = dict(
        row, work=dict(row["work"], id="examplearticle")
    )
    out = tmp_path / "refs.bib"
    out.write_text("original")
    with pytest.raises(ValueError, match="Ambiguous"):
        export(data, out, "bibtex")
    assert out.read_text() == "original"


@pytest.mark.skipif(os.name != "posix", reason="POSIX publication permissions")
@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_export_uses_publication_permissions(tmp_path, mask):
    """Compare published output to an ordinary file under the same policy."""
    fixture = ROOT / "particula/citations/tests/fixtures/report-v1.json"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys\n"
            "from pathlib import Path\n"
            "from particula.citations._runs import load\n"
            "os.umask(int(sys.argv[1]))\n"
            "dest = Path(sys.argv[2])\n"
            "(dest / 'ordinary').touch()\n"
            "load(Path(sys.argv[3])).export(dest / 'report', format='text')",
            str(mask),
            str(tmp_path),
            str(fixture),
        ],
        cwd=ROOT,
        check=True,
    )
    ordinary = stat.S_IMODE((tmp_path / "ordinary").stat().st_mode)
    assert stat.S_IMODE((tmp_path / "report").stat().st_mode) == ordinary
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ordinary", "report"]


@pytest.mark.parametrize("fmt", ["bibtex", "csl-json", "text", "markdown"])
def test_export_preserves_saved_run(report, tmp_path, fmt):
    """An export destination cannot replace a replayable run."""
    out = tmp_path / "saved.json"
    save(out, report)
    original = out.read_bytes()
    with pytest.raises(FileExistsError):
        report.export(out, format=fmt)
    assert out.read_bytes() == original
    assert load(out) == report


@pytest.mark.skipif(not shutil.which("pandoc"), reason="contributor Pandoc")
def test_single_accented_family(report, tmp_path):
    """A TeX accent group must remain a personal family name."""
    from particula.citations._export import export

    data = report.data()
    data["works"]["ExampleData"]["work"]["author"] = [{"family": "É"}]
    out = tmp_path / "refs.bib"
    losses = export(data, out, "bibtex")
    assert any(
        s.startswith("ExampleData: styles that abbreviate given names")
        for s in losses
    )
    rows = json.loads(
        subprocess.check_output(
            ["pandoc", "-f", "bibtex", "-t", "csljson", out]
        )
    )
    assert next(r for r in rows if r["id"] == "ExampleData")["author"] == [
        {"family": "É"}
    ]


@pytest.mark.skipif(
    not all(shutil.which(c) for c in ("pandoc", "bibtex")),
    reason="bibliography readers",
)
def test_multiletter_accented_families(report, tmp_path):
    """A leading accent leaves a multi-letter personal name unambiguous."""
    from particula.citations._export import export

    data = report.data()
    names = [
        {"family": family} for family in ("Élise", "Öztürk", "Éé", "Črnivec")
    ]
    data["works"]["ExampleData"]["work"]["author"] = names
    out = tmp_path / "refs.bib"
    losses = export(data, out, "bibtex")
    assert not any(s.startswith("ExampleData: styles") for s in losses)
    rows = json.loads(
        subprocess.check_output(
            ["pandoc", "-f", "bibtex", "-t", "csljson", out]
        )
    )
    assert next(r for r in rows if r["id"] == "ExampleData")["author"] == names
    (tmp_path / "demo.aux").write_text(
        "\\citation{ExampleData}\n\\bibdata{refs}\n\\bibstyle{abbrv}\n"
    )
    subprocess.run(
        ["bibtex", "demo"], cwd=tmp_path, check=True, capture_output=True
    )
    bbl = (tmp_path / "demo.bbl").read_text()
    assert ".~" not in bbl and "{}~" not in bbl
    assert "lise" in bbl and "zt" in bbl


@pytest.mark.skipif(not shutil.which("pandoc"), reason="contributor Pandoc")
def test_independent_reader(report, tmp_path):
    """Compare Pandoc output with independently specified CSL values."""
    out = tmp_path / "refs.bib"
    losses = report.export(out, format="bibtex")
    assert "ExampleCode: software exported as generic @misc" in losses
    rows = json.loads(
        subprocess.check_output(
            ["pandoc", "-f", "bibtex", "-t", "csljson", out]
        )
    )
    by_id = {r["id"]: r for r in rows}
    article = by_id["ExampleArticle"]
    assert article["author"] == [
        {
            "family": "Test",
            "given": "Zoë",
            "suffix": "Jr.",
            "dropping-particle": "de",
        },
        {"literal": "Example Group"},
    ]
    assert article["title"] == "NASA & aerosol: 50% of A_B #1"
    assert article["DOI"] == "10.0000/Example_a"
    assert article["URL"] == "https://example.org/a%20b?one=x&two=y"
    assert (article["volume"], article["issue"], article["page"]) == (
        "07",
        "03",
        "101-109",
    )
    assert by_id["ExampleBook"]["author"] == [
        {"family": "Jones", "suffix": "Jr."},
        {"family": "García Márquez"},
        {"literal": "García Márquez"},
        {"family": "Alembert", "non-dropping-particle": "d’"},
        {"family": "d’Alembert-Smith"},
        {"family": "Évora-da-Silva"},
        {"family": "Khwarizmi", "non-dropping-particle": "al-"},
        {"family": "el-Hassan-Latif", "given": "Amin"},
        {"family": "abu-al-Hassan"},
        {"family": "Berg", "dropping-particle": "von der"},
    ]
    assert by_id["ExampleBook"]["ISBN"] == "0123456789"
    assert by_id["ExampleCode"]["type"] != "software"


@pytest.mark.skipif(
    not all(shutil.which(c) for c in ("latex", "bibtex")),
    reason="classic TeX tools",
)
@pytest.mark.parametrize("style", ["plain", "abbrv"])
def test_classic_bibtex(report, tmp_path, style):
    """Compile all five references and check style-specific losses."""
    losses = report.export(tmp_path / "refs.bib", format="bibtex")
    (tmp_path / "demo.tex").write_text(
        r"\documentclass{article}\begin{document}\nocite{*}"
        rf"\bibliographystyle{{{style}}}"
        r"\bibliography{refs}\end{document}"
    )
    for cmd in (
        ["latex", "-halt-on-error", "demo.tex"],
        ["bibtex", "demo"],
        ["latex", "-halt-on-error", "demo.tex"],
    ):
        subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    bbl = (tmp_path / "demo.bbl").read_text()
    assert bbl.count(r"\bibitem") == 5
    assert r"{\'{E}}vora{-}da{-}Silva" in bbl
    assert "d'Alembert{-}Smith" in bbl
    assert "al{-}Khwarizmi" in bbl
    assert "el{-}Hassan{-}Latif" in bbl
    assert "abu{-}al{-}Hassan" in bbl
    assert "Jones" in bbl and "Jr." in bbl
    if style == "abbrv":
        assert ".~Jones" in bbl and ".~d'Alembert" not in bbl
        assert any("abbrv" in loss for loss in losses)
    assert "NASA" in bbl and "101--109" in bbl


@pytest.mark.skipif(not shutil.which("pandoc"), reason="contributor Pandoc")
def test_new_review_draft(tmp_path):
    """Reject malformed or repeated input and protect existing files."""
    source = tmp_path / "refs.bib"
    dest = tmp_path / "refs.draft.json"
    valid = "@misc{Fixture, author={{Example Group}}, title={Example}}"
    for invalid in (
        "not an entry",
        "@article{Broken,",
        valid + "\n" + valid,
        valid[:-1] + ", TITLE={Conflict}}",
        valid.replace("title={Example}", "title=undefined"),
    ):
        source.write_text(invalid)
        with pytest.raises(ValueError):
            import_draft(source, dest)
        assert not dest.exists()
    for field in (
        r"title={left \{ brace}",
        r"title={right \} brace}",
        r"title={Before \\\{NASA}}",
        "month=jan",
        "title={Example}, editor={New Editor}",
    ):
        source.write_text(valid.replace("title={Example}", field))
        with pytest.raises(ValueError, match="Fixture:"):
            import_draft(source, dest)
        assert not dest.exists()
    source.write_text(
        valid.replace("title={Example}", r"title={Before \\{NASA}}")
    )
    import_draft(source, dest)
    row = json.loads(dest.read_text())[0]
    assert row["type"] == "document"
    assert row["title"] == "Before\nNASA"
    with pytest.raises(FileExistsError):
        import_draft(source, dest)
