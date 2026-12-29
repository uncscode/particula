"""Exercise local source selection and print and EPUB failure boundaries."""

import unittest
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

from build import outline, prepare_export, xhtml
from check_credits import check_epub, check_pdf, check_text
from credits import LICENSES, records
from lxml import etree, html
from print_book import print_section

CLOUDS = "theory/clouds/mixed-phase-clouds"
FOREST = "theory/dynamics/surface-contrasts"
ICE = "https://doi.org/10.5194/acp-19-877-2019"
FOG = "https://doi.org/10.1007/s10021-009-9232-x"


def sample(ids):
    """Use nonsequential IDs and numbers to exercise independent books."""
    sources = {
        CLOUDS: f"""<div><h1>Clouds</h1>
        <p>Figure 81.2. From Mignani et al., CC BY 4.0.</p>
        <p><a id="mignani"></a>[9] Mignani <a href="{ICE}">Paper</a></p>
        </div>""",
        FOREST: f"""<div><h1>Forests</h1>
        <p><a id="ewing"></a>[2] Ewing <a href="{FOG}">Paper</a>, CC BY-NC.</p>
        </div>""",
    }
    return {k: html.fromstring(sources[r]) for r, k in ids.items()}


class CreditTests(unittest.TestCase):
    """Test the shared export hook with and without third-party sources."""

    def test_inventory(self):
        """Do not lose a registered source when navigation changes."""
        rows = records(outline()[1])
        self.assertEqual(len(rows), 35)
        self.assertEqual(len({row[1] for row in rows}), len(rows))
        for _, _, label, _ in rows:
            if label:
                self.assertIn(label, LICENSES)

    def test_combined_and_standalone(self):
        """Both formats retain links and credit only the selected articles."""
        for ids in ({CLOUDS: "s19", FOREST: "s02"}, {FOREST: "s02"}, {}):
            with self.subTest(ids=ids):
                articles = sample(ids)
                nav = {"items": [{"slug": r} for r in ids]}
                prepare_export(nav, ids.copy(), articles)
                page = articles["credits"]
                self.assertEqual(nav["items"][-1]["slug"], "credits")
                text = page.text_content()
                self.assertIn("Tavmjong Bah", text)
                self.assertIn("Reserved Font Name Liberation", text)
                self.assertEqual(ICE in text, CLOUDS in ids)
                self.assertEqual("Figure 81.2" in text, CLOUDS in ids)
                self.assertEqual("Noncommercial" in text, FOREST in ids)
                self.assertEqual("creativecommons.org" in text, CLOUDS in ids)
                with ZipFile(BytesIO(), "w") as book:
                    for key, root in articles.items():
                        body = etree.tostring(root, encoding="unicode")
                        book.writestr(key + ".xhtml", xhtml(key, body))
                    check_epub(book, ids)
                if FOREST in ids:
                    self.assertIn(
                        'href="#s02-credit-ewing-0"',
                        print_section(page, "credits"),
                    )

    def test_missing_or_changed_source(self):
        """Reject a lost reference, changed label or unregistered credit."""
        ids = {FOREST: "s1"}
        for original, changed in (
            (FOG, "https://example.com/"),
            ("CC BY-NC", "CC BY 4.0"),
            ("</div>", "<p>CC0</p></div>"),
        ):
            articles = sample(ids)
            raw = html.tostring(articles["s1"], encoding="unicode")
            articles["s1"] = html.fromstring(raw.replace(original, changed))
            with self.assertRaises(ValueError):
                prepare_export(
                    {"items": [{"slug": r} for r in ids]}, ids.copy(), articles
                )

    def test_missing_reciprocal_link(self):
        """A source entry must link back to its local caption."""
        ids = {CLOUDS: "s1"}
        articles = sample(ids)
        prepare_export(
            {"items": [{"slug": r} for r in ids]}, ids.copy(), articles
        )
        caption = articles["s1"].find("p")
        caption.find("a").set("href", "credits.xhtml#wrong")
        with ZipFile(BytesIO(), "w") as book:
            for key, root in articles.items():
                body = etree.tostring(root, encoding="unicode")
                book.writestr(key + ".xhtml", xhtml(key, body))
            with self.assertRaisesRegex(ValueError, "Broken credit link"):
                check_epub(book, ids)

    def test_readable_terms(self):
        """An annotation alone cannot supply printed license text."""
        ids = {CLOUDS: "s1"}
        articles = sample(ids)
        prepare_export(
            {"items": [{"slug": r} for r in ids]}, ids.copy(), articles
        )
        page = articles["credits"]
        links = set(page.xpath(".//a/@href"))
        text = page.text_content()
        uri = LICENSES["CC BY 4.0"]
        check_text(text.replace("by/", "by/\n"), ids, links)
        for token in (uri, "Jessie M. Creamean", "Tavmjong Bah"):
            with self.assertRaises(ValueError):
                check_text(text.replace(token, ""), ids, links)
        with self.assertRaises(ValueError):
            check_text(text, ids, links - {uri})

    @patch("check_credits.subprocess.check_output")
    def test_unreviewed_font(self, listing):
        """Fail on a fallback that needs a separate review."""
        listing.return_value = "name\n----\nAAAAAA+NewFont yes yes yes 1 0"
        with self.assertRaisesRegex(ValueError, "NewFont"):
            check_pdf("proof.pdf", [], 0, {}, set())
