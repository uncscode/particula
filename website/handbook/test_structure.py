"""Compare the handbook navigation and indexes with the citation registry."""

import hashlib
import json
import re
import unittest
from dataclasses import asdict
from pathlib import Path

import concordance
from part_indexes import index_path, rendered_targets, updated_index


class StructureTests(unittest.TestCase):
    """A locator must still lead to its article after a change of edition."""

    @classmethod
    def setUpClass(cls):
        """Load the registry once for the consistency checks."""
        cls.book = concordance.load()

    def test_frozen_occurrences(self):
        """Pin all seven fields and order against the December index."""
        rows = [
            asdict(entry)
            for entry in self.book.entries
            if entry.permanent_key != "9.8"
        ]
        self.assertEqual(len(rows), 587)
        self.assertEqual(
            hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()
            ).hexdigest(),
            "5efbdbb700617566d3d052cc9dc39b6e5c59b10d644c33528bca10dfb213ff21",
        )
        articles = rendered_targets(self.book)["articles"]
        self.assertEqual(len(articles), 146)
        self.assertEqual(sum(len(a["ids"]) for a in articles.values()), 670)
        addition = articles.pop(
            "theory/climate/numerical-error-uncertainty-design"
        )
        self.assertEqual(addition["next"], "theory/measurements/inlet-sampling")
        self.assertEqual(len(addition["ids"]), 9)
        self.assertEqual(len(articles), 145)
        self.assertEqual(sum(len(a["ids"]) for a in articles.values()), 661)

    def test_design_topic(self):
        """Use the permanent title and atmosphere topic for the addition."""
        section = self.book.lookup("key", "9.8")
        source = f"docs/{section.route}.md"
        resources = json.loads(Path("website/topics.json").read_text())[
            "resources"
        ]
        self.assertEqual(
            [row for row in resources if row["source"] == source],
            [
                {
                    "source": source,
                    "title": f"9.8 {section.title}",
                    "topic": "atmosphere",
                    "also": [
                        "statistical-power",
                        "observation-uncertainty",
                        "numerics",
                    ],
                    "role": "Theory",
                    "start_here": False,
                }
            ],
        )

    def test_generated_indexes(self):
        """Local entries inherit aliases and name remote destinations."""
        for part in concordance.PARTS:
            self.assertEqual(
                index_path(part).read_text(), updated_index(self.book, part)
            )
        weather = index_path("II").read_text()
        self.assertIn(
            "Water activity · see [Activity, water](#activity-water)", weather
        )
        observations = index_path("IV").read_text()
        for alias, term in [
            ("Hydrometeor imaging", "Cloud probes"),
            ("Hygroscopic growth", "Growth factor"),
            ("Sampling losses", "Inlet efficiency"),
            ("Line losses", "Inlet efficiency"),
            ("Time lag", "Time alignment"),
        ]:
            self.assertIn(f"{alias} · see [{term}]", observations)
        self.assertIn(
            "[Hygroscopicity in Part III]"
            "(../part-ii/subject-index.md#hygroscopicity)",
            observations,
        )

    def test_split_bookmarks(self):
        """An old entry still reaches both its local and moved passages."""

        def entry(part, anchor):
            marker = f'<a id="{anchor}"></a>'
            rows = index_path(part).read_text().splitlines()
            matches = [row for row in rows if marker in row]
            self.assertEqual(len(matches), 1, (part, anchor))
            return matches[0]

        splits = {
            "activity-water": ("I", "II", "4.1.2", "6.1.1-p2"),
            "mixing-state": ("I", "II", "3.2.4", "9.1.2"),
            "cloud-probes": ("III", "IV", "10.22.1", "10.29.2-p43"),
            "growth-factor": ("III", "IV", "10.19.1-p2", "10.23.2-p3"),
            "inlet-efficiency": ("III", "IV", "10.1.1-p3", "10.33.1"),
            "time-alignment": ("III", "IV", "10.7.3", "10.33.1-p22"),
        }
        for anchor, (part, target, local, moved) in splits.items():
            with self.subTest(bookmark=anchor):
                source = entry(part, anchor)
                directory = index_path(target).parent.name
                self.assertIn(f"#theory-{local})", source)
                self.assertIn(
                    f"in Part {target}]"
                    f"(../{directory}/subject-index.md#{anchor})",
                    source,
                )
                self.assertIn(f"#theory-{moved})", entry(target, anchor))
        # The separate December measurement entry never split.
        self.assertNotIn("#mixing-state)", entry("III", "mixing-state"))

    def test_reading_order_and_indexes(self):
        """Check the ordered menu and every local and global index target."""
        book = self.book
        nav = json.loads(Path("website/navigation.json").read_text())
        menu = next(item for item in nav if item["label"] == "Handbook")
        chapters = []
        indexes = {}
        for part in menu["items"]:
            if "items" not in part:
                continue
            roman = part["label"].split()[1]
            _, *groups, index = part["items"]
            for group in groups:
                if group["label"] != "Related reading":
                    chapters.append(group)
            indexes[roman] = Path(f"docs/{index['slug']}.md").read_text()
        self.assertEqual(len(chapters), 30)
        self.assertEqual(
            [
                (item["label"], item["slug"])
                for chapter in chapters
                for item in chapter["items"]
            ],
            [(f"{s.january} {s.title}", s.route) for s in book.sections],
        )
        combined = Path("docs/theory/subject-index.md").read_text()
        for entry in book.index_rows("january"):
            section = book.lookup("key", entry["permanent_key"])
            target = (
                section.route.removeprefix("theory/") + ".md#" + entry["anchor"]
            )
            for text in (combined, indexes[entry["selected_part"]]):
                with self.subTest(target=target, number=section.january):
                    self.assertRegex(
                        text,
                        r"\[[^\]\n]*\b"
                        + re.escape(section.january)
                        + r"\b[^\]\n]*\]\((?:\.\./\.\./)?"
                        + re.escape(target)
                        + r"\)",
                    )
