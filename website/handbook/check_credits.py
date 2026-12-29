"""Check the printed and offline notices against the selected source routes."""

import re
import shutil
import subprocess
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
from unicodedata import normalize

from credits import (
    CAPTIONS,
    DETAILS,
    LICENSES,
    RELATED,
    TITLE,
    notices,
    records,
)
from lxml import etree


def compact(text):
    """Permit line wrapping and typographic ligatures in extracted PDF text."""
    return "".join(normalize("NFKC", text).split())


def check_text(text, ids, links):
    """Require readable text as well as active source and license links."""
    body = compact(text)
    rows = records(ids)
    for label in {row[2] for row in rows if row[2]}:
        terms = LICENSES[label]
        if compact(label + " · " + terms) not in body:
            raise ValueError(f"Missing terms for {label}")
        if terms not in links:
            raise ValueError(f"Missing link to {terms}")
    for n, (_, anchor, label, url) in enumerate(rows, 1):
        entry = body.partition(f"Credit{n}·")[2].partition(f"Credit{n + 1}·")[0]
        if anchor in RELATED:
            other, related, licensed = RELATED[anchor]
            pair = f"{other} · {related}. {licensed} · {url} · {label}"
            if related not in links or compact(pair) not in entry:
                raise ValueError(f"Incorrect source pairing for {anchor}")
        if (
            url not in links
            or compact(url + (" · " + label if label else "")) not in entry
            or compact(DETAILS.get(anchor, "")) not in entry
        ):
            raise ValueError(f"Incomplete credit for {anchor}")
    for font, notice in notices():
        if compact(notice) not in body:
            raise ValueError(f"Incomplete notice for {font}")


def check_epub(book, ids):
    """Check the reciprocal local links with external resources unavailable."""
    if any(
        name.lower().endswith((".ttf", ".otf", ".woff", ".woff2"))
        for name in book.namelist()
    ):
        raise ValueError("Review bundled EPUB font licenses")
    page = etree.fromstring(book.read("credits.xhtml")).find("{*}body")
    check_text(
        "".join(page.itertext()),
        ids,
        {a.get("href") for a in page.iter("{*}a")},
    )
    for n, (key, anchor, _, _) in enumerate(records(ids), 1):
        entry = page.find(f".//{{*}}p[@id='{anchor}']")
        source = etree.fromstring(book.read(f"{key}.xhtml"))
        for i in range(1 + (anchor in CAPTIONS)):
            dest = f"credit-{anchor}-{i}"
            href = f"{key}.xhtml#{dest}"
            target = anchor + "-caption" if i else anchor
            marker = source.find(
                f".//{{*}}p[@id='{dest}']/{{*}}a[@href='credits.xhtml#{target}']"
            )
            if (
                entry is None
                or entry.find(f"{{*}}a[@href='{href}']") is None
                or marker is None
                or marker.text.strip() != f"[Credit {n}]"
            ):
                raise ValueError(f"Broken credit link for {anchor}")


def marker_pages(pages, first):
    """Record the pages occupied by each printed marker occurrence."""
    articles = pages[first:]
    ends = list(accumulate(map(len, articles)))
    spans = defaultdict(list)
    for match in re.finditer(r"\[Credit[0-9]+\]", "".join(articles)):
        left = first + bisect_right(ends, match.start())
        right = first + bisect_right(ends, match.end() - 1)
        spans[match[0]].append(set(range(left, right + 1)))
    return spans


def pdf_link_origins(doc):
    """A wrapped annotation can occupy multiple rectangles on one page."""
    origins = defaultdict(set)
    for i, page in enumerate(doc.pages):
        for annotation in page.get("/Annots", []):
            if "/Dest" in annotation:
                origins[str(annotation["/Dest"])].add(i)
    return origins


def check_pdf_links(doc, ids, start, pages):
    """Check each link from its own source page, ignoring line wraps."""
    boundaries = {page.objgen: i for i, page in enumerate(doc.pages)}

    def page_for(name):
        return boundaries[doc.Root.Dests[name][0].objgen]

    origins = pdf_link_origins(doc)
    # Remove the running footer before joining a marker across a page break.
    body = [
        compact("".join(p.rstrip().splitlines()[:-1])) for p in pages[:start]
    ]
    first = page_for("/" + next(iter(ids.values())))
    markers = marker_pages(body, first)
    for n, (key, anchor, _, _) in enumerate(records(ids), 1):
        spans = markers[f"[Credit{n}]"]
        if len(spans) != 1 + (anchor in CAPTIONS):
            raise ValueError(f"Missing printed credit marker for {anchor}")
        for i in range(1 + (anchor in CAPTIONS)):
            target = anchor + "-caption" if i else anchor
            forward = f"/credits-{target}"
            back = f"/{key}-credit-{anchor}-{i}"
            source, credit = page_for(back), page_for(forward)
            if not first <= source < start <= credit:
                raise ValueError(f"Misplaced PDF destination for {target}")
            actual = origins[forward]
            if actual not in spans or not actual <= {source, source + 1}:
                raise ValueError(
                    f"Missing PDF link to {target} from its marker"
                )
            # A caption and reference can share a number and start page.
            spans.remove(actual)
            if origins[back] != {credit}:
                raise ValueError(
                    f"Missing PDF return link to {anchor} on page {credit + 1}"
                )


def check_pdf(file, pages, start, ids, links):
    """Inspect actual fonts and the printed back matter without page footers."""
    fonts = subprocess.check_output(  # noqa: S603 - local PDF
        [shutil.which("pdffonts"), file], text=True
    ).splitlines()[2:]
    if not fonts:
        raise ValueError("No PDF fonts")
    for line in fonts:
        name, *fields = line.split()
        if not re.fullmatch(
            r"[A-Z]{6}\+(Liberation|DejaVu)(Sans|Serif|Mono|SansMono)(-[A-Za-z]+)?",
            name,
        ) or fields[-5:-3] != ["yes", "yes"]:
            raise ValueError(f"Review PDF font and embedding: {line}")
    credits = "\n".join(
        "\n".join(p.rstrip().splitlines()[:-1]) for p in pages[start:]
    )
    if not credits.lstrip().startswith(TITLE):
        raise ValueError("Missing PDF credits heading")
    check_text(credits, ids, links)


if __name__ == "__main__":
    # Run against the rendered drawer without starting Chromium or printing.
    from build import prepare, prepare_export

    nav, ids, _, articles = prepare()
    prepare_export(nav, ids, articles)
    page = articles["credits"]
    check_text(page.text_content(), ids, set(page.xpath(".//a/@href")))
    print(f"Verified {len(records(ids))} Handbook source credits")
