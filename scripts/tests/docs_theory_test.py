"""Regression tests for the numbered Theory article contract."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import docs_theory as theory  # noqa: E402

HTML = """
<div class="theory-section">
<p><a id="theory-4.2"></a><a id="theory-4.2-fig1"></a>
<img src="/images/demo/toc.webp" alt="Opening comparison"></p>
<p><a id="theory-4.2-p1"></a>Compare diameters D.</p>
<h2 id="knowledge-graph">Knowledge graph</h2>
<p><a id="theory-4.2-fig2"></a><img src="/images/m.svg" alt="Map"></p>
<p><a id="theory-4.2-p2"></a>Read the axes.</p>
<a id="theory-4.2.1"></a><h2>4.2.1 Example</h2>
<p><a id="theory-4.2.1-p1"></a>Claim <a href="#work" title="Paper · p. 1">[1]</a>.</p>
<p><a id="theory-4.2.1-eq1"></a>
<a href="#theory-4.2.1-eq1">Equation 4.2.1.1</a></p>
<mjx-container display="true"><g data-mml-node="mi">
<use data-c="1D437"></use></g></mjx-container>
<details class="theory-proof"><summary>Show full derivation</summary>
<p><a id="theory-4.2.1-eq2"></a>
<a href="#theory-4.2.1-eq2">Equation 4.2.1.2</a></p>
<mjx-container display="true"></mjx-container></details>
<p><a id="theory-4.2.1-fig1"></a><img src="/images/z.png" alt="Plot"></p>
<p>Figure 4.2.1.1. Compare the two areas.</p>
<h2 id="sources">Sources</h2>
<p><a id="work"></a>[1] Paper. <a href="#theory-4.2.1-p1">Return</a></p>
</div>
"""
DATA = {"theorySymbols": {"D": "diameter@theory-4.2-p1"}}
MEANINGS = {"D": "diameter"}


def check(text, data=DATA):
    """Check one rendered fragment without requiring a prior build."""
    article = BeautifulSoup(text, "html.parser").div
    return theory.check_article(article, "4.2", data, MEANINGS)


def test_complete_article():
    """The example has both reading depths and accessible figures."""
    assert not check(HTML)


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ('id="theory-4.2-p2"', 'id="theory-4.2-p1"', "Duplicate ID"),
        ("4.2.1-eq2", "4.2.1-eq1", "Duplicate ID"),
        ("4.2.1-fig1", "4.2-fig1", "Duplicate ID"),
        ("4.2.1-eq1", "4.3.1-eq1", "Invalid Theory address"),
        ("Equation 4.2.1.2", "Equation 4.2.1.3", "self-link"),
        ('alt="Map"', 'alt=""', "alt text"),
        ("toc.webp", "other.png", "toc image"),
        ("knowledge-graph", "graph", "Knowledge graph"),
        ("Figure 4.2.1.1", "Figure 4.1.1.1", "caption"),
        ("theory-proof", "other", "expandable derivation"),
        ("Show full derivation", "", "summary"),
        ('title="Paper · p. 1"', "", "locator"),
        ('href="#work"', 'href="#other"', "target"),
        ('href="#theory-4.2.1-p1"', 'href="#theory-4.2-p1"', "return"),
        ("[1] Paper.", "[2] Paper.", "both directions"),
        ("1D437", "1D465", "Missing definition for x"),
    ],
)
def test_broken_article(before, after, message):
    """Each mutation must give an actionable diagnostic."""
    assert any(message in e for e in check(HTML.replace(before, after)))


def test_notation_scope():
    """Catch silent changes of meaning and missing definition targets."""
    assert check(HTML, {"theorySymbols": {"D": "radius@theory-4.2-p1"}})
    assert check(HTML, {"theorySymbols": {"D": "diameter@theory-4.2-p7"}})
    assert not check(HTML, {"theorySymbols": {"D": "local-drag@theory-4.2-p1"}})


def test_private_markers(tmp_path):
    """Test comments, encoded paths and referenced assets."""
    article = BeautifulSoup(HTML, "html.parser").div
    for text in (
        "<!-- private draft -->",
        ".artifacts%2Fbooks",
        "file:///data",
    ):
        assert theory.has_private_material(text, HTML, article, tmp_path)
    (tmp_path / "images").mkdir()
    (tmp_path / "images/m.svg").write_text(
        "<svg><!-- /home/author/raw --></svg>"
    )
    assert theory.has_private_material("", HTML, article, tmp_path)


def test_missing_flag_and_stale_download(tmp_path):
    """A numbered page cannot bypass verification by dropping its flag."""
    docs = tmp_path / "docs"
    (docs / "contribute/templates").mkdir(parents=True)
    (docs / theory.TEMPLATE).write_text("template")
    (docs / "contribute/theory-style.md").write_text(
        (
            Path(__file__).parents[2] / "docs/contribute/theory-style.md"
        ).read_text()
    )
    (docs / "theory").mkdir()
    (docs / "theory/demo.md").write_text("# 4.2 Demo")
    (docs / "theory/old.md").write_text("# Unnumbered page")
    routes = {"theory/demo.md": "theory/demo", "theory/old.md": "theory/old"}
    _, errors = theory.verify(tmp_path, tmp_path / "dist", routes)
    assert len(errors) == 2
    assert "theorySection" in errors[0]
    assert "download" in errors[1]


def test_parallel_verification_preserves_section_errors(tmp_path):
    """Keep cross-page numbering checks and report failures in source order."""
    docs = tmp_path / "docs"
    dist = tmp_path / "dist"
    (docs / "contribute/templates").mkdir(parents=True)
    (docs / theory.TEMPLATE).write_text("template")
    (docs / "contribute/theory-style.md").write_text("| `D` | `diameter` |")
    (dist / "downloads").mkdir(parents=True)
    (dist / "downloads/theory-section.md").write_text("template")
    (docs / "theory").mkdir()
    routes = {"theory/a.md": "theory/a", "theory/b.md": "theory/b"}
    for path in routes:
        (docs / path).write_text("---\ntheorySection: true\n---\n# 4.2 Title")
    (dist / "theory/b").mkdir(parents=True)
    (dist / "theory/b/index.html").write_text("<article></article>")
    expected = (
        {"4.2": "/theory/b/"},
        [
            "theory/a.md: Missing rendered article",
            "theory/b.md: duplicate or reserved number 4.2",
            "theory/b.md: Missing shared Theory component",
        ],
    )
    assert theory.verify(tmp_path, dist, routes) == expected
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = theory.verify(tmp_path, dist, routes, map_pages=pool.map)
    assert result == expected


def test_edition_labels_and_permanent_targets():
    """Readers see the current locator while links use the source key."""
    page = "theory/clouds/kohler-activation.md"
    title = "6.1 Köhler theory and cloud activation"
    assert theory.display_title(page, title, {"theorySection": True}) == (
        "II.1.1 Köhler theory and cloud activation"
    )
    assert theory.display_title(page, title, {}) == title
    assert (
        theory.display_title(theory.TEMPLATE, title, {"theorySection": True})
        == title
    )
    text = HTML.replace(">4.2.", ">I.4.2.").replace(" 4.2.", " I.4.2.")
    article = BeautifulSoup(text, "html.parser").div
    assert not theory.check_article(
        article, "4.2", DATA, MEANINGS, display="I.4.2"
    )
    assert check(text)
