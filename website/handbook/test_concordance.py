"""Protect historical citations while the handbook changes order."""

import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from concordance import (
    DOCS,
    Concordance,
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
        )
        self.assertEqual(len(records), 145)
        self.assertEqual(
            hashlib.sha256("\n".join(records).encode()).hexdigest(),
            "d78ce22bbc5390ca4ece0ca04f9d771970351748f5f9e4b39eab5c8e9f9f11b5",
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
        sections = self.book.sections
        self.assertEqual(sum(s.december != s.january for s in sections), 120)
        for s in sections:
            for name in ("key", "december", "january", "route"):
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

    def test_index_compatibility(self):
        """Pin historical destinations even when a neighbor also exists."""
        records = sorted(
            f"{e.preferred_term}|{e.permanent_key}|{e.anchor}"
            for e in self.book.entries
        )
        self.assertEqual(
            hashlib.sha256("\n".join(records).encode()).hexdigest(),
            "c255f8d514985c9f271bcd7c8feebd71c676708742ee60f6c13241b508e565ee",
        )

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
