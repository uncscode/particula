"""Regression checks for the offline publication boundary."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from build import (
    article,
    leaves,
    link,
    media,
    outline,
    reader_images,
    render_diagrams,
    valid_edition,
    validate_links,
)
from front import FRONT, TITLE, edition_label, front_pages
from lxml import html
from print_book import print_section


class EditionTests(unittest.TestCase):
    """Check public inputs, reader navigation and failure cases."""

    def test_web_covers(self):
        """Keep the outline link and subtitle when removing web artwork."""
        with TemporaryDirectory() as folder, patch("build.SITE", Path(folder)):
            page = Path(folder) / "theory"
            page.mkdir()
            (page / "index.html").write_text(
                '<main><h1>Handbook</h1><div class="sl-markdown-content">'
                '<aside id="downloads"><img src="cover.webp"></aside>'
                '<p><a href="/theory/parts/part-i/">'
                '<img data-handbook-cover="outline" src="part-1.webp">'
                "The Life of a Particle</a></p></div></main>"
            )
            root = article(
                "theory", {"theory/parts/part-i": "s001"}, {}, Counter()
            )
        self.assertFalse(root.xpath(".//img"))
        self.assertEqual(root.find(".//a").text, "The Life of a Particle")
        self.assertEqual(root.find(".//a").get("href"), "s001.xhtml")

    def test_reader_images(self):
        """Support viewBox-only graphs and both equation layouts offline."""
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -700 2000 900" '
            'aria-label="x_{19}=40"><circle r="50"/></svg>'
        )
        inline = f"<mjx-container>{svg}</mjx-container>"
        root = html.fromstring(
            f"<div><p>{inline} on day 2, {inline}.</p>"
            f'<mjx-container display="true">{svg}</mjx-container>'
            '<a href="#graph"><img src="graph.svg" alt="Trace"/></a></div>'
        )
        images = {"graph.svg": svg.encode()}
        assets = reader_images({"example": root}, images)
        self.assertEqual(set(assets), {"graph.png", "eq0.png", "eq1.png"})
        self.assertTrue(all(b.startswith(b"\x89PNG") for b in assets.values()))
        self.assertIn("graph.svg", images)
        self.assertEqual(root.find("a").get("href"), "#graph")
        self.assertEqual(root.find("a/img").get("alt"), "Trace")
        self.assertEqual(root.find("a/img").get("src"), "graph.png")
        self.assertEqual(root.find("p/span").tail, " on day 2, ")
        self.assertEqual(
            root.find("p/span/img").get("style"),
            "width:2em;vertical-align:-0.2em",
        )
        self.assertEqual(root.find("span").get("class"), "display-formula")
        self.assertEqual(len(root.findall(".//{*}msub")), 3)
        self.assertEqual(len(root.xpath('.//img[@aria-hidden="true"]')), 3)

    def test_offline_diagram(self):
        """Use a static image and retain its description for both readers."""
        root = html.fromstring(
            '<div><pre class="mermaid">flowchart LR\n'
            "accDescr: Start then finish.\nA[Start] --> B[Finish]</pre></div>"
        )
        images = {}
        render_diagrams({"example": root}, images)
        self.assertFalse(root.xpath(".//pre"))
        self.assertEqual(root[0].get("alt"), "Start then finish.")
        self.assertTrue(images[root[0].get("src")].startswith(b"\x89PNG"))

    def test_edition(self):
        """Keep the release tag separate from Python package versions."""
        for version in ("v0.1.0", "v1.0.0", "v12.11.10"):
            self.assertTrue(valid_edition(version))
        for version in ("v1", "v01.0.0", "1.0.0", "2027.01.1", "v0.1.0-rc1"):
            self.assertFalse(valid_edition(version))
        for edition in ("v0.1.0", "v0.1.1"):
            self.assertEqual(
                edition_label(edition), f"Preview edition {edition}"
            )
        for edition in ("v0.1.2", "v0.2.0", "v0.10.0", "v1.0.0"):
            self.assertEqual(edition_label(edition), f"Edition {edition}")

    def test_regular_front_matter(self):
        """The combined cover description, title and citation agree."""
        pages = front_pages("v0.2.0")
        label = "Edition v0.2.0"
        self.assertIn(label, pages["cover"].find("img").get("alt"))
        self.assertEqual(pages["titlepage"].findall("p")[1].text, label)
        self.assertEqual(pages["copyright"].text_content().count(label), 2)

    def test_front_matter(self):
        """Preserve attribution and the complete license in the preview."""
        pages = front_pages("v0.1.0")
        self.assertEqual(list(pages), list(FRONT))
        self.assertEqual(TITLE, "The Particula Handbook")
        self.assertEqual(pages["titlepage"].findtext("h1"), TITLE)
        self.assertEqual(pages["copyright"].findtext(".//em"), TITLE + ".")
        cover = html.parse(str(Path(__file__).with_name("cover.html")))
        self.assertEqual(cover.findtext(".//title"), TITLE)
        self.assertEqual(
            " ".join(cover.find(".//header").text_content().split()).lower(),
            TITLE.lower(),
        )
        self.assertIn(
            "Preview edition v0.1.0", pages["titlepage"].text_content()
        )
        self.assertIn(TITLE, pages["cover"].find("img").get("alt"))
        guidance = " ".join(pages["copyright"].text_content().split())
        self.assertIn("edition and the section number", guidance)
        self.assertIn(
            "For an unnumbered article, cite the edition and article title.",
            guidance,
        )
        self.assertIn(
            "individual sections and Sources and permissions at the back",
            guidance,
        )
        self.assertIn("Roman numerals", guidance)
        self.assertIn("cite the original research", guidance)
        notice = pages["copyright"].find('div[@class="license"]')
        self.assertEqual(
            "\n\n".join(p.text for p in notice),
            Path("license").read_text().strip(),
        )

    def test_project_links(self):
        """Keep the project URLs visible in print and the wordmark linked."""
        title = front_pages("v0.1.0")["titlepage"]
        logo = title.find(".//img")
        self.assertEqual(logo.get("src"), "particula.svg")
        self.assertEqual(logo.get("alt"), "Particula")
        self.assertEqual(
            logo.getparent().get("href"), "https://particula.science/"
        )
        links = {
            a.get("href"): a.text_content().strip()
            for a in title.iter("a")
            if a.text_content().strip()
        }
        self.assertEqual(
            links,
            {
                "https://particula.science/": "particula.science",
                "https://github.com/uncscode/particula": (
                    "github.com/uncscode/particula"
                ),
            },
        )

    def test_inventory(self):
        """Every published page gets exactly one spine entry."""
        nav, ids = outline()
        design = "theory/climate/numerical-error-uncertainty-design"
        self.assertEqual(len(ids), 188)
        self.assertEqual(len([route for route in ids if route != design]), 187)
        routes = list(ids)
        position = routes.index("theory/climate/inverse-problems")
        self.assertEqual(routes[position + 1], design)
        self.assertEqual(
            routes[position + 2],
            "theory/dynamics/cloud-droplet-coagulation/"
            "droplet-coagulation-kernel-ayala2008",
        )
        self.assertEqual(list(leaves(nav)), list(ids))
        self.assertEqual(sum(k.endswith("/subject-index") for k in ids), 8)
        self.assertEqual(len([i for i in nav["items"] if "items" in i]), 7)

    def test_links(self):
        """A local fragment cannot quietly become an online link."""
        ids = {"theory": "s000", "theory/preface": "s001"}
        self.assertEqual(link("theory", "preface/#why", ids), "s001.xhtml#why")
        self.assertEqual(link("theory", "#outline", ids), "s000.xhtml#outline")
        with self.assertRaises(ValueError):
            link("theory", "missing/", ids)
        with self.assertRaises(ValueError):
            link("theory", "file:///private", ids)
        with self.assertRaises(ValueError):
            validate_links(
                {
                    "s000": html.fromstring(
                        '<div><a href="s000.xhtml#missing">bad</a></div>'
                    )
                }
            )

    def test_print_links(self):
        """Keep identical local names distinct across sections."""
        root = html.fromstring(
            '<div><p id="x"><a href="s002.xhtml#x">there</a></p></div>'
        )
        result = print_section(root, "s001")
        self.assertIn('href="#s002-x"', result)
        self.assertIn('id="s001-x"', result)

    def test_external_assets(self):
        """Reject executable and remote figure content."""
        with TemporaryDirectory() as temp:
            asset = Path(temp) / "test.svg"
            for body in ("<script/>", '<image href="https://example.org/a"/>'):
                asset.write_text(f"<svg>{body}</svg>")
                with self.assertRaises(ValueError):
                    media(asset)

    def test_release_isolation(self):
        """The Python release planner must ignore Handbook tags."""
        workflow = Path(".github/workflows/pypi.yml").read_text()
        for job in ("source-tests", "release-plan", "validate"):
            condition = workflow.split(f"\n  {job}:\n")[1].split("runs-on:")[0]
            self.assertIn(
                "!startsWith(github.event.release.tag_name, 'handbook-')",
                condition,
            )
