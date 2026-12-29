"""Check the printed and offline notices against the selected source routes."""

import re
import shutil
import subprocess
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


def check_pdf_links(doc, ids, start):
    """Require PDF destinations in both directions, separate from the TOC."""
    boundaries = {page.objgen: i for i, page in enumerate(doc.pages)}
    first = boundaries[doc.Root.Dests["/" + next(iter(ids.values()))][0].objgen]
    forward = {
        str(a.Dest)
        for page in doc.pages[first:start]
        for a in page.get("/Annots", [])
        if "/Dest" in a
    }
    back = {
        str(a.Dest)
        for page in doc.pages[start:]
        for a in page.get("/Annots", [])
        if "/Dest" in a
    }
    for key, anchor, _, _ in records(ids):
        for i in range(1 + (anchor in CAPTIONS)):
            target = anchor + "-caption" if i else anchor
            if f"/credits-{target}" not in forward:
                raise ValueError(f"Missing PDF link to {target}")
            if f"/{key}-credit-{anchor}-{i}" not in back:
                raise ValueError(f"Missing PDF return link to {anchor}")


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
    articles = compact("".join(pages[:start]))
    for n, (_, anchor, _, _) in enumerate(records(ids), 1):
        if articles.count(f"[Credit{n}]") != 1 + (anchor in CAPTIONS):
            raise ValueError(f"Missing printed credit marker for {anchor}")
