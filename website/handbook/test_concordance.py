"""Protect historical citations while the handbook changes order."""

import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from concordance import (
    DOCS,
    Concordance,
    Entry,
    Section,
    _page_metadata,
    display_type,
    load,
    split_terms,
    term_metadata,
)


class ConcordanceTests(unittest.TestCase):
    """Exercise both namespaces and their shared destinations."""

    @classmethod
    def setUpClass(cls):
        """Validate the actual tracked tables and article sources."""
        cls.book = load()

    def test_december_compatibility(self):
        """Pin historical identities independently of titles and new order."""
        records = sorted(
            f"{s.key}|{s.chapter_key_december}|{s.december}|{s.route}"
            for s in self.book.sections
            if s.key != "9.8"
        )
        self.assertEqual(len(records), 145)
        self.assertEqual(
            hashlib.sha256("\n".join(records).encode()).hexdigest(),
            "d78ce22bbc5390ca4ece0ca04f9d771970351748f5f9e4b39eab5c8e9f9f11b5",
        )

        january = "\n".join(
            f"{s.key}|{s.january}" for s in self.book.sections if s.key != "9.8"
        )
        self.assertEqual(
            hashlib.sha256(january.encode()).hexdigest(),
            "78f38f29cf4cd341b32ba862200f0b1eed41c7d4fb26a42adaa8ccae4d6e4ae6",
        )

    def test_january_addition(self):
        """The new section and its eight passages have no December aliases."""
        section = Section(
            "9.8",
            "",
            "",
            "II.4.8",
            "Numerical error, uncertainty and experimental design",
            "theory/climate/numerical-error-uncertainty-design",
        )
        self.assertEqual(self.book.lookup("january", "II.4.8"), section)
        for label in ("", "I.9.8"):
            with self.assertRaises(ValueError):
                self.book.lookup("december", label)
        terms = (
            "Paired contrast",
            "Numerical error",
            "Calibration covariance",
            "Statistical power",
        )
        expected = [
            Entry(
                term,
                "Calibration drift" if i == 3 and kind == "main" else "",
                "",
                "9.8",
                f"theory-9.8.{i}{suffix}",
                kind,
                "",
            )
            for i, term in enumerate(terms, 1)
            for suffix, kind in (("", "main"), ("-p2", "worked example"))
        ]
        self.assertEqual(
            [e for e in self.book.entries if e.permanent_key == "9.8"], expected
        )
        self.assertEqual(
            [
                row["selected_number"]
                for row in self.book.index_rows("january")
                if row["permanent_key"] == "9.8"
            ],
            ["II.4.8"] * 8,
        )

    def test_numbers(self):
        """Reused numbers require explicit editions."""
        lookup = self.book.lookup
        self.assertEqual(lookup("december", "II.1.1").key, "10.1")
        self.assertEqual(lookup("january", "II.1.1").key, "6.1")
        with self.assertRaises(ValueError):
            lookup("number", "II.1.1")
        with self.assertRaises(ValueError):
            list(self.book.index_rows("latest"))
        old = {s.december: s.key for s in self.book.sections}
        self.assertEqual(
            sum(
                s.january in old and old[s.january] != s.key
                for s in self.book.sections
            ),
            60,
        )

    def test_moves(self):
        """Both printed labels and the route recover the same key."""
        sections = [s for s in self.book.sections if s.december]
        self.assertEqual(sum(s.december != s.january for s in sections), 120)
        for s in self.book.sections:
            for name in ("key", "december", "january", "route"):
                if name == "december" and s.key == "9.8":
                    continue
                self.assertEqual(self.book.lookup(name, getattr(s, name)), s)
        self.assertEqual(
            [s.key for s in sections if s.january.startswith("I.6.")],
            ["6.5", "6.7"],
        )
        self.assertEqual(
            [s.key for s in sections if s.january.startswith("II.1.")],
            ["6.1", "6.2", "6.3", "6.4", "6.6"],
        )

    def test_index(self):
        """Regroup every occurrence without moving its passage."""
        before = list(self.book.index_rows("december"))
        after = list(self.book.index_rows("january"))
        self.assertEqual(len(before), 587)
        self.assertEqual(len(after), 595)
        after = [row for row in after if row["permanent_key"] != "9.8"]
        for old, new in zip(before, after, strict=True):
            self.assertEqual(old["part"], old["selected_part"])
            self.assertEqual(new["january_part"], new["selected_part"])
            self.assertEqual(old["url"], new["url"])
            for edition, row in (("december", old), ("january", new)):
                self.assertEqual(
                    self.book.url(
                        edition, row["selected_number"], row["anchor"]
                    ),
                    row["url"],
                )

    def test_terms(self):
        """Keep both tracer spellings and split either list delimiter."""
        entries = {
            e.preferred_term: e
            for e in self.book.entries
            if e.entry_type.lower() == "main"
        }
        tracer = entries["Carbon dioxide tracer"]
        self.assertEqual(tracer.aliases, "CO₂ tracer|CO2 tracer")
        self.assertEqual(
            split_terms(tracer.aliases), ("CO₂ tracer", "CO2 tracer")
        )
        self.assertEqual(
            split_terms(entries["Lidar"].aliases),
            ("CALIOP", "Centroid, laser signal", "Laser profiles"),
        )
        self.assertEqual(
            split_terms(entries["Cleanrooms"].related_terms),
            ("Recirculation", "Witness wafer"),
        )
        self.assertEqual(split_terms(" A ; B | C ; "), ("A", "B", "C"))
        self.assertEqual(split_terms(""), ())

    def test_grouped_metadata(self):
        """Merge both main and example metadata without losing spellings."""
        rows = list(self.book.index_rows("december"))
        terms = term_metadata(rows)
        self.assertEqual(
            terms["Activated fraction"]["related_terms"],
            ("Cloud condensation nuclei", "Counted fraction"),
        )
        self.assertEqual(
            terms["Carbon dioxide tracer"]["aliases"],
            ("CO₂ tracer", "CO2 tracer"),
        )
        sample = [dict(rows[0], aliases=value) for value in ("A;B", "B|C")]
        self.assertEqual(
            term_metadata(sample)["Actinic flux"]["aliases"], ("A", "B", "C")
        )
        self.assertEqual(
            {display_type(row["entry_type"]) for row in rows},
            {"main", "worked example", "application"},
        )

    def test_volume_index(self):
        """Keep global aliases but only local locations in each volume."""
        volumes = {
            part: self.book.volume_index("january", part)
            for part in ("I", "II", "III", "IV", "V", "VI", "VII")
        }
        self.assertEqual(
            volumes["II"]["Activity, water"]["aliases"], ("Water activity",)
        )
        for name, aliases in {
            "Cloud probes": ("Hydrometeor imaging",),
            "Growth factor": ("Hygroscopic growth",),
            "Inlet efficiency": ("Sampling losses", "Line losses"),
            "Time alignment": ("Time lag",),
        }.items():
            self.assertEqual(volumes["IV"][name]["aliases"], aliases)
        self.assertEqual(
            volumes["IV"]["Growth factor"]["see_also"],
            {"Hygroscopicity": ("III",)},
        )
        self.assertEqual(
            volumes["II"]["Activity, water"]["see_also"],
            {"Köhler activation": ("II",)},
        )
        count = historical = 0
        for part, terms in volumes.items():
            for term in terms.values():
                for row in term["locations"]:
                    self.assertEqual(row["selected_part"], part)
                    count += 1
                    historical += row["permanent_key"] != "9.8"
                for name, targets in term["see_also"].items():
                    self.assertTrue(targets)
                    for target in targets:
                        self.assertIn(name, volumes[target])
        self.assertEqual(historical, 587)
        self.assertEqual(count, 595)

    def test_index_compatibility(self):
        """Pin historical destinations even when a neighbor also exists."""
        records = sorted(
            f"{e.preferred_term}|{e.permanent_key}|{e.anchor}|{e.entry_type}"
            for e in self.book.entries
            if e.permanent_key != "9.8"
        )
        self.assertEqual(
            hashlib.sha256("\n".join(records).encode()).hexdigest(),
            "5752a6f8b3bded63edbcb9a17838a584f5a4d3dca4f7020d3ac379e23562ce99",
        )

        for edition in ("december", "january"):
            entries = [
                e
                for e in self.book.entries
                if edition == "january" or e.permanent_key != "9.8"
            ]
            for row, entry in zip(
                self.book.index_rows(edition), entries, strict=True
            ):
                self.assertEqual(row["entry_type"], entry.entry_type)

    def test_markdown_heading_required(self):
        """Raw HTML cannot stand in for an active Markdown article title."""
        page = DOCS / "theory/chemistry/actinic-flux.md"
        original = Path.read_text
        source = page.read_text(encoding="utf-8")
        title = "2.2 Actinic flux and photolysis rates"
        heading = f"# {title}"
        raw = f"<h1>{title}</h1>"
        inert = f"<template>\n\n{heading}\n\n</template>"
        for replacement, error in (
            (raw, "H1"),
            (inert, "H1"),
            (f"{inert}\n\n{raw}", "H1"),
            (
                f"<template><iframe></template>{raw}</iframe></template>",
                "standalone raw HTML",
            ),
            (f"<iframe>\n{heading}\n</iframe>", "H1"),
        ):
            with self.subTest(replacement=replacement):
                changed = source.replace(heading, replacement, 1)

                def read(path, article=changed, **kwargs):
                    return article if path == page else original(path, **kwargs)

                with (
                    patch.object(Path, "read_text", read),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    load()

    def test_text_elements(self):
        """Only the container and markup outside its text can supply IDs."""
        for tag in (
            "iframe",
            "xmp",
            "noembed",
            "noframes",
            "noscript",
            "script",
            "style",
            "textarea",
            "title",
        ):
            with self.subTest(tag=tag):
                self.assertEqual(
                    _page_metadata(f"# Visible\n\n<{tag}>\n<h1></{tag}>")[0],
                    ["Visible"],
                )
                with self.assertRaisesRegex(ValueError, "standalone raw HTML"):
                    _page_metadata(f"Inline <{tag}>plain</{tag}> text")
                headings, ids = _page_metadata(
                    f'<{tag} id="container">\n# Hidden\n'
                    f'<a id="hidden"></a></{tag}>\n\n'
                    '# Visible\n\n<a id="active"></a>'
                )
                self.assertEqual(headings, ["Visible"])
                self.assertEqual(ids, {"container": 1, "active": 1})
        with self.assertRaisesRegex(ValueError, "Self-closing text"):
            _page_metadata("<iframe/>\n\n# Hidden")
        with self.assertRaisesRegex(ValueError, "plaintext"):
            _page_metadata("<plaintext>\n\n# Hidden")

    def test_text_element_block_boundaries(self):
        """Reject ambiguous Astro targets across parsed Markdown blocks."""
        source = (DOCS / "theory/chemistry/actinic-flux.md").read_text(
            encoding="utf-8"
        )
        anchor = '<a id="theory-2.2.2"></a>'
        for fallback in (
            "Fallback text.",
            "## Fallback heading",
            "# 2.2 Actinic flux and photolysis rates",
        ):
            with self.subTest(fallback=fallback):
                mixed = f"<iframe>\n\n{fallback}\n\n{anchor}</iframe>"
                with self.assertRaisesRegex(ValueError, "one Markdown block"):
                    _page_metadata(f"{source}\n\n{mixed}")
                contiguous = f"<iframe>\n{fallback}\n{anchor}</iframe>"
                self.assertEqual(
                    _page_metadata(f"{source}\n\n{contiguous}"),
                    _page_metadata(source),
                )
        with self.assertRaisesRegex(ValueError, "standalone raw HTML"):
            _page_metadata("Inline <iframe>fallback\n\nNext block</iframe>")

    def test_inline_iframe_targets(self):
        """Astro can expose duplicate targets after inline formatting."""
        source = (DOCS / "theory/chemistry/actinic-flux.md").read_text(
            encoding="utf-8"
        )
        for text in ("*emphasis*", "$x$", "https://example.org", "plain"):
            with self.subTest(text=text):
                iframe = (
                    f'<iframe>Inline {text} <a id="theory-2.2.2"></a></iframe>'
                )
                with self.assertRaisesRegex(ValueError, "standalone raw HTML"):
                    _page_metadata(f"{source}\n\nExample {iframe} paragraph.")
                self.assertEqual(
                    _page_metadata(f"{source}\n\n{iframe}"),
                    _page_metadata(source),
                )

    def test_template_headings(self):
        """Only active H1s establish article identity."""
        template = "<template>\n\n# Hidden\n\n</template>"
        self.assertEqual(_page_metadata(template)[0], [])
        self.assertEqual(
            _page_metadata(template + "\n\n# Visible")[0], ["Visible"]
        )
        with self.assertRaisesRegex(ValueError, "Self-closing template"):
            _page_metadata('<template/><a id="hidden"></a>')
        with self.assertRaisesRegex(ValueError, "Unclosed template"):
            _page_metadata("<template>")

    def test_actinic_flux(self):
        """Pin the main occurrence independently of the lookup table."""
        self.assertEqual(
            [
                row["url"]
                for row in self.book.index_rows("january")
                if row["preferred_term"] == "Actinic flux"
                and row["entry_type"] == "main"
            ],
            [
                "https://particula.science/theory/chemistry/"
                "actinic-flux/#theory-2.2.2"
            ],
        )

    def test_inactive_and_duplicate_ids(self):
        """Reject hidden targets and duplicates even on other elements."""
        page = DOCS / "theory/chemistry/actinic-flux.md"
        original = Path.read_text
        anchor = '<a id="theory-2.2.2"></a>'
        for markup in (
            f"<!-- {anchor} -->",
            f"<iframe>{anchor}</iframe>",
            f"<template>{anchor}</template>",
            f"<template><template></template>{anchor}</template>",
            f"`{anchor}`",
            f"```html\n{anchor}\n```",
            f"{anchor}<span id='theory-2.2.2'></span>",
        ):

            def read(path, replacement=markup, **kwargs):
                text = original(path, **kwargs)
                return (
                    text.replace(anchor, replacement) if path == page else text
                )

            with (
                self.subTest(markup=markup),
                patch.object(Path, "read_text", read),
                self.assertRaisesRegex(
                    ValueError, r"actinic-flux#theory-2\.2\.2"
                ),
            ):
                load()

    def test_page_local(self):
        """Use exact passage IDs and historical chapter provenance."""
        section = self.book.lookup("january", "IV.1.2")
        self.assertEqual(section.chapter_key_december, "10d")
        self.assertEqual(
            self.book.url("december", "II.4.2", "theory-10.24.1"),
            "https://particula.science/theory/measurements/"
            "filter-absorption/#theory-10.24.1",
        )
        self.assertEqual(
            self.book.url("key", "10.24", "theory-10.24.1-eq2"),
            "https://particula.science/theory/measurements/"
            "filter-absorption/#theory-10.24.1-eq2",
        )
        with self.assertRaises(ValueError):
            self.book.url("key", "10.24", "theory-6.1")

    def test_bad_sections(self):
        """Reject ambiguous identities and incomplete layouts."""
        first, second, *rest = self.book.sections
        for field in ("key", "route", "december", "january"):
            bad = replace(second, **{field: getattr(first, field)})
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, f"duplicate {field}"),
            ):
                Concordance([first, bad, *rest], self.book.entries)
        with self.assertRaisesRegex(ValueError, "H1 mismatch"):
            Concordance([replace(first, title="Incorrect title")], [])
        with self.assertRaisesRegex(ValueError, "Missing"):
            Concordance([replace(first, key="99.99")], [])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            Concordance(rest, self.book.entries)

    def test_bad_entries(self):
        """Fail closed on lost targets and damaged index rows."""
        first, *rest = self.book.entries
        for bad in (
            replace(first, permanent_key="unknown"),
            replace(first, anchor="removed"),
            replace(first, anchor=""),
            replace(first, part="VII"),
            rest[0],
        ):
            with self.subTest(entry=bad), self.assertRaises(ValueError):
                Concordance(self.book.sections, [bad, *rest])
        with self.assertRaisesRegex(ValueError, "587"):
            Concordance(self.book.sections, rest)

    def test_invalid_additions(self):
        """Reject fabricated history and incomplete or duplicate additions."""
        sections = list(self.book.sections)
        entries = list(self.book.entries)
        section = self.book.lookup("key", "9.8")
        position = sections.index(section)
        for bad in (
            replace(section, december="I.9.8"),
            replace(section, chapter_key_december="9"),
        ):
            sections[position] = bad
            with self.assertRaisesRegex(ValueError, "December history"):
                Concordance(sections, entries)
        sections.pop(position)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            Concordance(sections, entries)
        entry = next(e for e in entries if e.permanent_key == "9.8")
        entries.remove(entry)
        with self.assertRaisesRegex(ValueError, "595"):
            Concordance(self.book.sections, entries)
        with self.assertRaisesRegex(ValueError, "Duplicate index target"):
            Concordance(self.book.sections, [entry, entry, *entries])
        for bad in (
            replace(entry, part="I"),
            replace(entry, anchor="theory-9.7"),
        ):
            with self.subTest(entry=bad), self.assertRaises(ValueError):
                Concordance(self.book.sections, [bad, *entries])
