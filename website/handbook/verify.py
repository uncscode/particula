"""Exercise the generated editions without network access or publication."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pikepdf
from build import NAME, outline, require
from check_credits import check_epub, check_pdf, check_pdf_links, check_text
from front import FRONT, TITLE
from lxml import etree
from playwright.sync_api import sync_playwright

PROJECT_LINKS = {
    "https://particula.science/",
    "https://github.com/uncscode/particula",
}


def verify_pdf(file, ids=None):
    """Check the running footer and sequence on every physical page."""
    if ids is None:
        _, ids = outline()
    text = subprocess.check_output(  # noqa: S603 - local PDF, no shell
        [shutil.which("pdftotext"), "-layout", file, "-"], text=True
    )
    require(
        not re.search(r"(?m)^\s*flowchart\s+(TD|LR|TB|RL|BT)\b", text),
        "Unrendered PDF flowchart",
    )
    pages = text.rstrip("\f").split("\f")
    with pikepdf.open(file) as doc:
        for key in ids.values():
            require("/" + key in doc.Root.Dests, f"Missing PDF route {key}")
        links = {
            str(a.get("/A", {}).get("/URI", ""))
            for a in doc.pages[1].get("/Annots", [])
        }
        require(PROJECT_LINKS <= links, "Missing PDF project links")
        first = doc.Root.Dests["/credits"][0].objgen
        start = next(
            i for i, page in enumerate(doc.pages) if page.objgen == first
        )
        check_pdf_links(doc, ids, start, pages)
        credit_links = {
            str(a.get("/A", {}).get("/URI", ""))
            for page in doc.pages[start:]
            for a in page.get("/Annots", [])
        }
    check_pdf(file, pages, start, ids, credit_links)
    require(TITLE in " ".join(pages[1].split()), "Missing title page")
    notice = " ".join(Path("license").read_text().split())
    require(notice in " ".join(pages[2].split()), "Missing license text")
    require("Contents" in pages[3], "Missing contents")
    for number, page in enumerate(pages[1:], 2):
        lines = page.strip().splitlines()
        require(len(lines) > 1, f"Empty PDF page {number}")
        require(lines[-1].split()[-1] == str(number), f"Footer {number}")
    print(f"Checked {len(pages)} pages including the unnumbered cover")


def verify_epub(file, ids=None):
    """Render offline at phone width with SVG and visual MathML disabled."""
    if ids is None:
        _, ids = outline()
    with TemporaryDirectory() as temp, sync_playwright() as pw:
        folder = Path(temp)
        with ZipFile(file) as book:
            package = etree.fromstring(book.read("book.opf"))
            rights = package.findtext(".//{*}rights", "")
            require(
                "MIT License for Particula material" in rights
                and "Sources and permissions" in rights,
                "Incomplete EPUB rights metadata",
            )
            copyright_page = etree.fromstring(book.read("copyright.xhtml"))
            notice = " ".join(Path("license").read_text().split())
            require(
                notice in " ".join(" ".join(copyright_page.itertext()).split()),
                "Missing EPUB license text",
            )
            spine = [item.get("idref") for item in package.find("{*}spine")]
            require(
                spine == [*FRONT, "nav", *ids.values(), "credits"],
                "Unexpected EPUB reading order",
            )
            art = package.find(".//{*}item[@properties='cover-image']")
            require(
                art is not None and art.get("href") == "cover.png",
                "Missing catalog cover",
            )
            require(
                book.read("cover.png")
                == file.with_name("cover.png").read_bytes(),
                "Catalog cover differs from the embedded cover",
            )
            title = etree.fromstring(book.read("titlepage.xhtml"))
            links = {a.get("href") for a in title.iter("{*}a")}
            require(PROJECT_LINKS <= links, "Missing EPUB project links")
            require(
                title.find(".//{*}img").get("src") == "particula.png"
                and book.read("particula.png").startswith(b"\x89PNG"),
                "Missing Particula wordmark",
            )
            check_epub(book, ids)
            book.extractall(folder)
        with (folder / "book.css").open("a") as css:
            css.write("\nmath, svg { display: none !important; }")
        browser = pw.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_EXECUTABLE")
        )
        page = browser.new_page(
            viewport={"width": 390, "height": 820}, java_script_enabled=False
        )
        page.route(
            "**/*",
            lambda r: r.continue_()
            if r.request.url.startswith(folder.as_uri() + "/")
            and not r.request.url.endswith(".svg")
            else r.abort(),
        )
        page.goto((folder / "nav.xhtml").as_uri())
        routes = page.locator("nav a").evaluate_all(
            "links => [...new Set(links.map(link => link.href))]"
        )
        expected = [
            (folder / f"{key}.xhtml").as_uri()
            for key in [*FRONT, *ids.values(), "credits"]
        ]
        require(routes == expected, "Incomplete or reordered reader navigation")
        for url in routes:
            page.goto(url)
            if url == (folder / "credits.xhtml").as_uri():
                check_text(
                    page.locator("body").inner_text(),
                    ids,
                    set(
                        page.locator("a").evaluate_all(
                            "links => links.map(a => a.getAttribute('href'))"
                        )
                    ),
                )
            errors = page.evaluate("""async () => {
              await document.fonts.ready;
              const all = s => Array.from(document.querySelectorAll(s));
              return {
                badMarkup: all('parsererror,merror,script,details').length,
                diagrams: all('pre.mermaid').length,
                missing: all('img').filter(i=>!i.naturalWidth||!i.alt).length,
                missingMath: all('math').filter(m =>
                  !m.closest('.math-source')?.previousElementSibling
                    ?.matches('img.equation[aria-hidden="true"]')).length,
                unpaired: all('img.equation').filter(i =>
                  !i.nextElementSibling?.querySelector('math')).length,
                scaled: all('.display-formula img').filter(i => {
                  const box = i.parentElement;
                  const em = parseFloat(getComputedStyle(i).fontSize);
                  const width = parseFloat(i.style.width) * em;
                  return Math.abs(i.getBoundingClientRect().width - width) > 1
                    || (width > box.clientWidth + 1 &&
                        (box.scrollWidth < width - 1 ||
                         getComputedStyle(box).overflowX !== 'auto'));
                }).length,
                invisible: all('img').filter(i =>
                  !i.getBoundingClientRect().height).length,
                overflow: document.documentElement.scrollWidth-innerWidth
              };
            }""")
            require(not any(errors.values()), (url, errors))
        browser.close()
    print(f"Rendered {len(routes)} offline EPUB documents")


if __name__ == "__main__":
    output = Path(sys.argv[1])
    verify_pdf(output / (NAME + ".pdf"))
    verify_epub(output / (NAME + ".epub"))
