"""Print one document to retain cross-chapter links and tags."""

import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pikepdf
from lxml import html
from playwright.sync_api import sync_playwright


def print_section(root, key):
    """Namespace article and SVG targets before joining chapters."""
    root.tag = "article"
    root.set("id", key)
    for node in root.xpath(".//*[@id]"):
        node.set("id", key + "-" + node.get("id"))
    for node in root.xpath(".//use"):
        attr = "xlink:href"
        node.set(attr, "#" + key + "-" + node.get(attr)[1:])
    for node in root.xpath(".//a[@href]"):
        path, sep, fragment = node.get("href").partition("#")
        if path.endswith(".xhtml") and "/" not in path:
            node.set("href", "#" + path[:-6] + ("-" + fragment if sep else ""))
    return html.tostring(root, encoding="unicode", with_tail=False).replace(
        "viewbox=", "viewBox="
    )


def print_book(out, title, nav, articles, images):
    """Print with all network access blocked."""
    here = Path(__file__).parent
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for name, data in images.items():
            (folder / name).write_bytes(data)
        file = folder / "book.html"
        with file.open("w") as f:
            f.write(
                f'<!doctype html><html lang="en"><meta charset="utf-8">'
                f"<title>{title}</title><style>"
            )
            for css in ("book.css", "print.css"):
                f.write((here / css).read_text())
            f.write("</style><body>")
            for key, root in articles.items():
                f.write(print_section(deepcopy(root), key))
                if key == "copyright":
                    f.write(
                        print_section(
                            html.fragment_fromstring(
                                "<div><nav><h1>Contents</h1>"
                                + nav
                                + "</nav></div>"
                            ),
                            "contents",
                        )
                    )
            f.write("</body></html>")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=os.environ.get("CHROMIUM_EXECUTABLE")
            )
            page = browser.new_page(
                viewport={"width": 665, "height": 980},
                java_script_enabled=False,
            )
            page.set_default_timeout(240000)
            page.route(
                "**/*",
                lambda r: r.continue_()
                if r.request.url.startswith(folder.as_uri() + "/")
                else r.abort(),
            )
            page.emulate_media(media="print")
            page.goto(file.as_uri())
            metrics = page.evaluate("""async () => {
              await document.fonts.ready;
              const all = s => Array.from(document.querySelectorAll(s));
              return {
                missing: all('img').filter(i=>!i.naturalWidth).length,
                broken: all('a[href^="#"]').filter(
                  a=>!document.getElementById(a.hash.slice(1))).length,
                overflow: all('pre, table, p, mjx-container[display]')
                  .filter(e=>e.scrollWidth>e.clientWidth+2).length,
                width: document.body.scrollWidth
              }
            }""")
            print("Print layout", metrics, flush=True)
            if (
                any(metrics[k] for k in ("missing", "broken", "overflow"))
                or metrics["width"] > 666
            ):
                raise ValueError(metrics)
            page.pdf(
                path=out,
                prefer_css_page_size=True,
                print_background=True,
                tagged=True,
                outline=True,
            )
            browser.close()
    _check_pdf(out, articles)


def _check_pdf(out, articles):
    """Require tags, bookmarks and all cross-chapter destinations."""
    with pikepdf.open(out) as doc:
        dests = doc.Root.Dests
        if (
            not doc.Root.MarkInfo.Marked
            or not doc.Root.StructTreeRoot
            or not doc.Root.Outlines
        ):
            raise ValueError("Missing PDF tags or outline")
        if any("/" + key not in dests for key in articles):
            raise ValueError("Incomplete PDF destinations")
        links = 0
        for page in doc.pages:
            if not page.get("/Contents"):
                raise ValueError("Blank page")
            for annotation in page.get("/Annots", []):
                if "/Dest" in annotation:
                    if str(annotation.Dest) not in dests:
                        raise ValueError(annotation.Dest)
                    links += 1
                elif str(annotation.get("/A", {}).get("/URI", "")).startswith(
                    "file:"
                ):
                    raise ValueError("Local link")
        print(len(doc.pages), "pages,", links, "internal PDF links")
