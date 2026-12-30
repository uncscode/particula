"""Check numbered Theory articles and the live contributor template."""

import csv
import html
import re
import unicodedata
from collections import Counter
from functools import cache, partial
from pathlib import Path
from urllib.parse import unquote

import yaml
from bs4 import BeautifulSoup

TEMPLATE = "contribute/templates/theory-section.md"
PRIVATE = re.compile(
    r"\.artifacts[/\\]books|(?:file|t3-thread)://|/(?:home|Users)/[^/\s]+/"
    r"|[a-z]:\\Users\\|<!--\s*(?:private|reviewer-only)\b",
    re.I,
)


@cache
def handbook_numbers():
    """Resolve permanent section keys to the current edition's locators."""
    path = Path(__file__).resolve().parents[1] / "website/handbook/sections.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["key"]: row["january"] for row in csv.DictReader(stream)}


def display_title(page, title, metadata):
    """Keep the contributor example and supplementary readings unmodified."""
    if not page.startswith("theory/") or not metadata.get("theorySection"):
        return title
    permanent, name = title.split(" ", 1)
    return f"{handbook_numbers()[permanent]} {name}"


def registry(guide):
    """Read the symbol/key columns of the contributor guide."""
    rows = re.findall(r"^\| `([^`]+)` \| `([a-z][a-z0-9-]*)` \|", guide, re.M)
    if not rows or len(dict(rows)) != len(rows):
        raise ValueError("Missing or duplicate Theory notation registry")
    return dict(rows)


def check_symbols(article, symbols, meanings):
    """Check simple MathJax identifiers and the definition links."""
    if not isinstance(symbols, dict):
        return ["Declare theorySymbols with definition anchors"]
    used = set()
    for node in article.select(
        'mjx-container[display="true"] [data-mml-node="mi"]'
    ):
        # MathJax encodes mathematical italic characters as Unicode glyphs.
        name = "".join(
            chr(int(g["data-c"], 16)) for g in node.select("[data-c]")
        )
        letter = unicodedata.normalize("NFKC", name)
        if len(letter) == 1 and letter.isalpha() and letter not in "deΔ":
            used.add(letter)
    errors = []
    for key in sorted(used - set(symbols)):
        errors.append(f"Missing definition for {key} in theorySymbols")
    for name, value in symbols.items():
        meaning, _, target = str(value).partition("@")
        paragraph = article.find("a", id=target)
        if (
            not re.fullmatch(r"theory-\d+\.\d+(?:\.\d+)?-p\d+", target)
            or not paragraph
            or not paragraph.parent.get_text(strip=True)
        ):
            errors.append(f"Missing definition paragraph for {name}: {target}")
        if not re.fullmatch(r"local-[a-z][a-z0-9-]*", meaning) and (
            meanings.get(name) != meaning
        ):
            errors.append(f"Notation conflict for {name}: {meaning}")
    return errors


def check_sources(article):
    """Match numbered links to entries and returns to each citing passage."""
    errors = []
    works = {}
    for p in article.select("p"):
        match = re.match(r"^\[(\d+)\]\s+", p.get_text().strip())
        if not match:
            continue
        marker = p.find("a", id=True)
        number = match[1]
        preceding = p.find_previous("h2")
        if not marker or not preceding or preceding.get("id") != "sources":
            errors.append(f"Misplaced or unanchored source [{number}]")
            continue
        if number in works:
            errors.append(f"Duplicate source [{number}]")
        works[number] = (marker["id"], {a["href"] for a in p.select("a[href]")})
    cited = {}
    for link in article.select("a[href]"):
        match = re.fullmatch(r"\[(\d+)\]", link.get_text(strip=True))
        if not match:
            continue
        number = match[1]
        cited.setdefault(number, str(len(cited) + 1))
        destination, returns = works.get(number, ("", set()))
        if (
            not destination
            or link["href"] != "#" + destination
            or not link.get("title", "").strip()
            or cited[number] != number
        ):
            errors.append(f"Check number, target and locator for [{number}]")
        marker = link.parent.find("a", id=True)
        if not marker or "#" + marker["id"] not in returns:
            errors.append(f"Missing return from [{number}] to citing passage")
    if not works or set(cited) != set(works):
        errors.append(
            "Citations and source entries must match in both directions"
        )
    return errors


def check_addresses(article, section, display):
    """Check structure after Markdown, links and MathJax have rendered."""
    errors = []
    prefix = "theory-" + section
    ids = Counter(
        a["id"] for a in article.select("[id]") if not a.find_parent("svg")
    )
    if prefix not in ids:
        errors.append(f"Missing section anchor {prefix}")
    for key, count in ids.items():
        if count > 1:
            errors.append(f"Duplicate ID {key}")
        if key.startswith("theory-") and not re.fullmatch(
            re.escape(prefix) + r"(?:\.\d+)?(?:-(?:eq|fig|p)[1-9]\d*)?", key
        ):
            errors.append(f"Invalid Theory address {key}")
    headings = article.select("h2")
    if (
        len(headings) < 3
        or headings[0].get("id") != "knowledge-graph"
        or headings[-1].get("id") != "sources"
    ):
        errors.append(
            "Expected Knowledge graph, numbered subsections and Sources"
        )
    for heading in headings[1:-1]:
        number = heading.get_text(strip=True).split(" ", 1)[0]
        if (
            not re.fullmatch(re.escape(display) + r"\.\d+", number)
            or prefix + number.removeprefix(display) not in ids
        ):
            errors.append(f"Check subsection number and anchor {number}")
    return errors


def check_overview(image, src, index):
    """Check the paragraph introducing each overview illustration."""
    prose = image.parent.find_next_sibling()
    if not prose or prose.name != "p" or not prose.get_text(strip=True):
        return [f"Expected an explanatory paragraph after {src}"]
    if index == 0:
        if not re.search(r"/toc\.(svg|png|webp)$", src, re.I) or (
            image.parent.find_previous_sibling(
                "div", class_="sl-heading-wrapper"
            )
        ):
            return ["Start with a toc image and an abstract"]
    else:
        heading = image.find_previous("h2")
        if not heading or heading.get("id") != "knowledge-graph":
            return ["Place the map and its reading under Knowledge graph"]
    return []


def check_figures(article, section, display):
    """Check opening layout, alternative text and stable figure labels."""
    errors = []
    images = article.select("img")
    if len(images) < 3 or len({img.get("src") for img in images}) < 3:
        errors.append("Use distinct opening, map and quantitative figures")
    for i, image in enumerate(images):
        src = image.get("src", "")
        if not image.get("alt", "").strip() or not src.startswith("/images/"):
            errors.append(f"Expected local image with alt text: {src}")
        marker = image.parent.find("a", id=re.compile(r"-fig\d+$"))
        if not marker:
            errors.append(f"Missing figure address for {src}")
        if i < 2:
            errors.extend(check_overview(image, src, i))
        if i >= 2 and marker:
            label = display + marker["id"].removeprefix(
                "theory-" + section
            ).replace("-fig", ".")
            caption = image.parent.find_next_sibling()
            if not caption or not caption.get_text(strip=True).startswith(
                "Figure " + label
            ):
                errors.append(f"Missing caption for Figure {label}")

    return errors


def check_math(article, section, display):
    """Require numbered results and accessible intermediate steps."""
    errors = []
    displays = article.select('mjx-container[display="true"]')
    if not any(not eq.find_parent("details") for eq in displays):
        errors.append("Keep a governing equation visible")
    if article.select_one('[data-mml-node="merror"]'):
        errors.append("MathJax could not render a formula")
    for eq in displays:
        p = eq.find_previous_sibling()
        marker = p and p.find("a", id=re.compile(r"-eq\d+$"))
        if not marker:
            errors.append("Missing equation anchor before display")
            continue
        key = marker["id"]
        label = display + key.removeprefix("theory-" + section).replace(
            "-eq", "."
        )
        if not p.find("a", href="#" + key, string="Equation " + label):
            errors.append(f"Check self-link for Equation {label}")
    proofs = article.select("details.theory-proof")
    if not proofs:
        errors.append("Missing expandable derivation")
    for proof in proofs:
        summary = proof.find("summary", recursive=False)
        if (
            not summary
            or not summary.get_text(strip=True)
            or proof.has_attr("open")
            or not proof.select_one('mjx-container[display="true"]')
        ):
            errors.append(
                "A closed derivation needs a summary and numbered step"
            )
    return errors


def check_article(article, section, metadata, meanings, *, display=None):
    """Check the shared public template and sections against one contract."""
    display = display or section
    errors = check_addresses(article, section, display)
    errors.extend(check_figures(article, section, display))
    errors.extend(check_math(article, section, display))
    errors.extend(check_sources(article))
    errors.extend(
        check_symbols(article, metadata.get("theorySymbols"), meanings)
    )
    return errors


def has_private_material(text, rendered, article, dist):
    """Check author comments and referenced SVG text as well as visible HTML."""
    material = [text, rendered]
    for image in article.select("img[src]"):
        asset = (dist / unquote(image["src"]).lstrip("/")).resolve()
        if (
            asset.is_relative_to(dist.resolve())
            and asset.suffix.lower() == ".svg"
            and asset.is_file()
        ):
            material.append(asset.read_text())
    return any(
        PRIVATE.search(unquote(html.unescape(part))) for part in material
    )


def check_page(dist, route, text, number, data, meanings):
    """Inspect the rendered page and its linked graphics."""
    target = dist / route / "index.html"
    if not target.is_file():
        return ["Missing rendered article"]
    rendered = target.read_text()
    article = BeautifulSoup(rendered, "html.parser").select_one(
        ".theory-section"
    )
    if not article:
        return ["Missing shared Theory component"]
    errors = check_article(
        article, number, data, meanings, display=handbook_numbers().get(number)
    )
    if has_private_material(text, rendered, article, dist):
        errors.append("Private path or review marker in article or artwork")
    return errors


def _check_section(entry, *, docs, dist, meanings):
    """Check one source and its rendered article independently."""
    page, route = entry
    text = (docs / page).read_text()
    header = re.match(r"\A---\n(.*?)\n---\n", text, re.S)
    data = (yaml.safe_load(header[1]) or {}) if header else {}
    heading = re.search(r"^# (\d+\.\d+)\s+", text, re.M)
    if not heading and not data.get("theorySection") and page != TEMPLATE:
        return None, []
    if not heading or data.get("theorySection") is not True:
        return None, ["expected numbered title and theorySection: true"]
    return heading[1], check_page(dist, route, text, heading[1], data, meanings)


def verify(root, dist, routes, *, map_pages=map):
    """Check pages in input order, keeping section numbering site-wide."""
    docs = root / "docs"
    meanings = registry((docs / "contribute/theory-style.md").read_text())
    entries = [
        (page, route)
        for page, route in routes.items()
        if page.startswith("theory/") or page == TEMPLATE
    ]
    check = partial(_check_section, docs=docs, dist=dist, meanings=meanings)
    sections = {}
    errors = []
    for (page, route), (number, issues) in zip(
        entries, map_pages(check, entries), strict=True
    ):
        if number is None:
            errors.extend(f"{page}: {error}" for error in issues)
            continue
        if (number == "0.0") != (page == TEMPLATE) or number in sections:
            errors.append(f"{page}: duplicate or reserved number {number}")
        sections[number] = "/" + route.strip("/") + "/"
        errors.extend(f"{page}: {error}" for error in issues)
    download = dist / "downloads/theory-section.md"
    if (
        not download.is_file()
        or download.read_bytes() != (docs / TEMPLATE).read_bytes()
    ):
        errors.append("Theory download must match the showcase source")
    return sections, errors
