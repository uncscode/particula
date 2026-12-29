"""Exercise local source selection and print and EPUB failure boundaries."""

import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from build import outline, prepare_export, xhtml
from check_credits import check_epub, check_pdf, check_pdf_links, check_text
from credits import LICENSES, records
from lxml import etree, html
from print_book import print_section

CLOUDS = "theory/clouds/mixed-phase-clouds"
FOREST = "theory/dynamics/surface-contrasts"
ICE = "https://doi.org/10.5194/acp-19-877-2019"
FOG = "https://doi.org/10.1007/s10021-009-9232-x"
COPY = "https://escholarship.org/uc/item/8874s71j"


def sample(ids):
    """Use nonsequential IDs and numbers to exercise independent books."""
    sources = {
        CLOUDS: f"""<div><h1>Clouds</h1>
        <p>Figure 81.2. From Mignani et al., CC BY 4.0.</p>
        <p><a id="mignani"></a>[9] Mignani <a href="{ICE}">Paper</a></p>
        </div>""",
        FOREST: f"""<div><h1>Forests</h1>
        <p><a id="ewing"></a>[2] Ewing <a href="{FOG}">Paper</a>,
        CC BY-NC 2.0. <a href="{COPY}">Repository copy</a>.</p>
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

    def test_version_of_record(self):
        """Scope each article notice to its DOI and the CC0 copy to Zenodo."""
        sources = {
            a: (label, url) for _, a, label, url in records(outline()[1])
        }
        for key, doi in {
            "aubry": "10.1029/2022GL102633",
            "gabellini": "10.3389/feart.2020.575874",
            "diaz": "10.1038/s41598-022-05854-z",
            "francia": "10.1002/aic.14767",
        }.items():
            self.assertEqual(
                sources[key], ("CC BY 4.0", f"https://doi.org/{doi}")
            )
        self.assertNotIn("francia-thesis", sources)
        self.assertEqual(
            sources["oceano"], ("CC0", "https://zenodo.org/records/4992068")
        )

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
                self.assertEqual("creativecommons.org" in text, bool(ids))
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
            (COPY, "https://example.org/"),
            ("CC BY-NC 2.0", "CC BY 4.0"),
            ("CC BY-NC 2.0", "CC BY-NC"),
            ("</div>", "<p>CC0</p></div>"),
        ):
            articles = sample(ids)
            raw = html.tostring(articles["s1"], encoding="unicode")
            articles["s1"] = html.fromstring(raw.replace(original, changed))
            with self.assertRaises(ValueError):
                prepare_export(
                    {"items": [{"slug": r} for r in ids]}, ids.copy(), articles
                )

    def test_license_object(self):
        """A license on the article must not migrate to a repository copy."""
        ids = {FOREST: "s1"}
        articles = sample(ids)
        nav = {"items": [{"slug": FOREST}]}
        prepare_export(nav, ids.copy(), articles)
        page = articles["credits"]
        links = set(page.xpath(".//a/@href"))
        text = page.text_content()
        self.assertIn("https://creativecommons.org/licenses/by-nc/2.0/", text)
        self.assertIn(f"Publisher’s article · {FOG} · CC BY-NC 2.0", text)
        self.assertIn(f"Copy used for the readings · {COPY}", text)
        self.assertIn("Fig. 2A (rain) and 2B (fog)", text)
        with self.assertRaisesRegex(ValueError, "pairing"):
            check_text(text.replace(COPY, FOG), ids, links)
        wrong = sample(ids)
        article, copy = wrong["s1"].xpath(".//a[@href]")
        article.tail, copy.tail = copy.tail, article.tail
        with self.assertRaisesRegex(ValueError, "Misplaced license"):
            prepare_export({"items": [{"slug": FOREST}]}, ids.copy(), wrong)

    def test_pdf_wrapped_link(self):
        """Two pieces of one annotation cannot replace a caption link."""

        class Annotation(dict):
            def __init__(self, dest):
                super().__init__({"/Dest": dest})
                self.Dest = dest

        class Page(dict):
            def __init__(self, n, *links):
                super().__init__({"/Annots": [Annotation(x) for x in links]})
                self.objgen = (n, 0)

        ref = "/credits-mignani"
        caption = ref + "-caption"
        body = Page(1, ref, ref)
        back = Page(2, "/s1-credit-mignani-0", "/s1-credit-mignani-1")
        doc = SimpleNamespace(
            pages=[body, back], Root=SimpleNamespace(Dests={"/s1": [body]})
        )
        with self.assertRaisesRegex(ValueError, "mignani-caption"):
            check_pdf_links(doc, {CLOUDS: "s1"}, 1)
        body["/Annots"].append(Annotation(caption))
        check_pdf_links(doc, {CLOUDS: "s1"}, 1)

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
