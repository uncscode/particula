"""Selection, metadata and offline navigation of standalone editions."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import build
import front
from lxml import etree, html
from PIL import Image
from volumes import (
    COVERS,
    body_links,
    check_archive,
    check_index,
    cover_path,
    localize,
    select,
    volume_pages,
)


class VolumeTests(unittest.TestCase):
    """Exercise the standalone export boundary."""

    def test_published_drawer(self):
        """Use actual drawer titles, order and terminal index routes."""
        nav, _ = build.outline()
        parts = select(nav, list(COVERS))
        for part, directory in zip(
            parts,
            [
                "part-i",
                "weather-climate",
                "part-ii",
                "observations-remote-sensing",
                "part-iii",
                "part-iv",
                "part-v",
            ],
            strict=True,
        ):
            self.assertEqual(
                list(build.leaves(part))[-1],
                f"theory/parts/{directory}/subject-index",
            )

    def test_drawer(self):
        """Historical route names do not determine part numbers."""
        nav = {
            "items": [
                {"label": f"Part {n} · {title}", "items": [{"slug": slug}]}
                for (n, (title, _)), slug in zip(
                    COVERS.items(),
                    [
                        "part-i",
                        "weather-climate",
                        "part-ii",
                        "observations-remote-sensing",
                        "part-iii",
                        "part-iv",
                        "part-v",
                    ],
                    strict=True,
                )
            ]
        }
        self.assertEqual(
            [next(build.leaves(p)) for p in select(nav, ["VII", "II", "VI"])],
            ["part-v", "weather-climate", "part-iv"],
        )
        for invalid in ([], ["I", "I"], ["missing"]):
            with self.assertRaises(ValueError):
                select(nav, invalid)
        nav["items"][3]["label"] = "Part IV · Changed"
        with self.assertRaisesRegex(ValueError, "labels"):
            select(nav, ["IV"])

    def test_fronts(self):
        """Check each finished PNG, its alternative, citation and credit."""
        sums = (build.HERE / "covers/SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(sums), 7)
        for number, line in zip(COVERS, sums, strict=True):
            digest, name = line.split()
            path = cover_path(number)
            self.assertEqual(path, build.HERE / name)
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), digest)
            with Image.open(path) as image:
                self.assertEqual(image.size, (1120, 1400))
                image.verify()
            title, scene = COVERS[number]
            pages = volume_pages(number, "v0.2.0")
            label = f"Part {number} · {title}"
            self.assertEqual(pages["titlepage"].findtext("h1"), front.TITLE)
            self.assertEqual(pages["titlepage"].findtext("p"), label)
            self.assertIn("Edition v0.2.0", pages["titlepage"].text_content())
            self.assertIn("Edition v0.2.0", pages["cover"][0].get("alt"))
            self.assertEqual(
                pages["copyright"].text_content().count("Edition v0.2.0"), 2
            )
            self.assertIn(scene, pages["cover"][0].get("alt"))
            self.assertIn(scene, pages["copyright"].text_content())
            self.assertEqual(
                pages["copyright"].findtext(".//em"), f"{front.TITLE}. {label}."
            )
        self.assertIn(
            "Sea spray arcs", front.front_pages("v0.2.0")["cover"][0].get("alt")
        )

    def test_edition_metadata(self):
        """Reader titles show the edition while permanent IDs stay unchanged."""
        for part in (None, *COVERS):
            title = front.TITLE
            identifier = "https://particula.science/theory/editions/v0.2.0"
            if part:
                title += f" · Part {part} · {COVERS[part][0]}"
                identifier += f"/part-{part.lower()}"
            with patch("build.reader_images", return_value={}):
                file = BytesIO()
                build.epub(
                    file,
                    "v0.2.0",
                    {"items": []},
                    {},
                    {},
                    {},
                    title=title,
                    part=part,
                )
                with ZipFile(file) as archive:
                    opf = etree.fromstring(archive.read("book.opf"))
            self.assertEqual(
                opf.findtext(".//{*}title"), f"{title} · Edition v0.2.0"
            )
            self.assertEqual(opf.findtext(".//{*}identifier"), identifier)

    def test_link_scope(self):
        """Label omitted destinations and keep local anchors strict."""
        root = html.fromstring("""<div><a href="s002.xhtml#here">Local</a>
        <a href="s009.xhtml#χ">Other</a><a href="https://example.org/">Ref</a>
        <p id="here"></p></div>""")
        ids = {"theory/local": "s002", "theory/other": "s009"}
        links = localize({"s002": root}, ids)
        url = "https://particula.science/theory/other/#%CF%87"
        self.assertEqual(links, {url: 1})
        self.assertEqual(
            root.xpath(".//a/@href"),
            ["s002.xhtml#here", url, "https://example.org/"],
        )
        self.assertEqual(root[1].text_content(), "Other (web)")
        self.assertEqual(body_links(root), links)
        root[1].remove(root[1][0])
        with self.assertRaisesRegex(ValueError, "other"):
            body_links(root)
        root[0].set("href", "s002.xhtml#missing")
        with self.assertRaises(ValueError):
            localize({"s002": root}, ids)

    def test_split_entry(self):
        """A local passage must not hide a lost onward bookmark."""
        route = "theory/parts/part-i/subject-index"
        ids = {
            route: "s001",
            "theory/thermodynamics/water": "s002",
            "theory/parts/weather-climate/subject-index": "s003",
        }
        expected = {
            "activity-water": [
                "../../thermodynamics/water.md#theory-4.1.2",
                "../weather-climate/subject-index.md#activity-water",
            ]
        }
        root = html.fromstring("""<div><ul>
            <li><a id="activity-water"></a>
            <a href="s002.xhtml#theory-4.1.2">I.4.1</a>
            <a href="s003.xhtml#activity-water">Part II</a></li>
            <li>Other term</li>
            </ul></div>""")
        localize(
            {
                "s001": root,
                "s002": html.fromstring(
                    '<div><p id="theory-4.1.2">Activity</p></div>'
                ),
            },
            ids,
        )
        subset = {route: "s001", "theory/thermodynamics/water": "s002"}
        check_index(root, route, subset, expected)
        first, second = root.xpath(".//li")
        second.append(first[-1])
        with self.assertRaisesRegex(ValueError, "activity-water"):
            check_index(root, route, subset, expected)

    def test_archive_rejects_bad_fragment(self):
        """Recheck the packaged links after all conversions."""
        with TemporaryDirectory() as temp:
            file = Path(temp) / "sample.epub"
            with ZipFile(file, "w") as book:
                book.writestr(
                    "book.opf",
                    "<package><title>Title</title><identifier>id</identifier></package>",
                )
                book.writestr(
                    "index.xhtml",
                    '<div><a href="index.xhtml"/>'
                    '<a href="index.xhtml#missing"/></div>',
                )
            with self.assertRaisesRegex(ValueError, "missing"):
                check_archive(
                    file, {"theory/index": "index"}, "Title", "id", [], {}
                )

    def test_export_order(self):
        """Check appended documents and fail on missing navigation."""
        ids = {"theory/topic": "s001"}
        nav = {"items": [{"slug": route} for route in ids]}
        articles = {"s001": html.fromstring("<div><h1>Topic</h1></div>")}
        with self.assertRaisesRegex(ValueError, "spine"):
            build.prepare_export({"items": list(nav["items"])}, ids.copy(), {})
        with self.assertRaisesRegex(ValueError, "navigation"):
            build.prepare_export({"items": []}, ids.copy(), articles.copy())
        build.prepare_export(nav, ids, articles)
        self.assertEqual(list(articles), ["s001", "credits"])
        self.assertEqual(list(build.leaves(nav)), list(ids))
