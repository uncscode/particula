"""Make offline editions from the verified public site. Run at repo root."""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from credits import add_credits
from front import FRONT, TITLE, edition_title, front_pages, render_cover
from lxml import etree, html
from PIL import Image
from playwright.sync_api import sync_playwright
from print_book import print_book

HERE = Path(__file__).resolve().parent
SITE = Path("website/dist")
BASE = "https://particula.science/"
NAME = "particula-handbook"


def require(value, reason):
    """Reject invalid input even when assertions are disabled."""
    if not value:
        raise ValueError(reason)


def leaves(group):
    """Yield page slugs in the order used by the site drawer."""
    if "slug" in group:
        yield group["slug"]
    else:
        for child in group["items"]:
            yield from leaves(child)


def outline():
    """Check complete coverage before assigning spine identifiers."""
    nav = json.loads(Path("website/navigation.json").read_text())
    book = next(item for item in nav if item["label"] == "Handbook")
    routes = list(leaves(book))
    sources = {
        str(p.relative_to("docs")).removesuffix(".md").removesuffix("/index")
        for p in Path("docs/theory").rglob("*.md")
    }
    require(
        len(routes) == len(sources) and set(routes) == sources,
        "Handbook navigation drift",
    )
    return book, {route: f"s{i:03}" for i, route in enumerate(routes)}


def link(route, href, ids):
    """Resolve book destinations offline and keep external references online."""
    url = urlsplit(urljoin(BASE + route + "/", href))
    require(url.scheme in ("http", "https", "mailto"), href)
    if url.hostname == "particula.science" and url.path.startswith("/theory/"):
        target = unquote(url.path.strip("/"))
        require(target in ids, (route, href))
        return (
            ids[target]
            + ".xhtml"
            + ("#" + unquote(url.fragment) if url.fragment else "")
        )
    return url.geturl()


def replace(old, new):
    """Preserve prose immediately following the replaced inline element."""
    new.tail = old.tail
    old.getparent().replace(old, new)


def _images(root, route, assets):
    """Require local, described assets and assign archive names."""
    for img in root.iter("img"):
        src = unquote(img.get("src"))
        path = Path("docs" + src)
        require(
            src.startswith("/images/")
            and ".." not in path.parts
            and path.suffix in (".svg", ".png"),
            src,
        )
        require(img.get("alt", "").strip(), (route, src))
        require(
            path.resolve().is_relative_to(Path("docs/images").resolve()), src
        )
        img.set(
            "src", assets.setdefault(path, f"image{len(assets)}{path.suffix}")
        )


def _tables(root):
    """Translate legacy cell alignment and expose column headers."""
    for el in root.xpath(".//*[@markdown or @align]"):
        el.attrib.pop("markdown", None)
        align = el.attrib.pop("align", None)
        if align in ("left", "right", "center"):
            el.set("style", f"text-align: {align}")
    for row in root.iter("th"):
        row.set("scope", "col")


def article(route, ids, assets, counts):
    """Extract one article without site controls or executable content."""
    page = html.parse(
        str(SITE / route / "index.html"), html.HTMLParser(encoding="utf-8")
    )
    (root,) = page.xpath('//main//div[@class="sl-markdown-content"]')
    root.insert(0, page.xpath("//main//h1")[0])
    for node in root.xpath(
        './/script|.//link|.//style|.//a[@class="sl-anchor-link"]|.//*[@id="downloads"]'
        "|.//img[@data-handbook-cover]"
    ):
        node.drop_tree()
    for block in root.xpath('.//div[@class="expressive-code"]'):
        code = etree.Element("pre")
        lines = block.xpath('.//div[@class="ec-line"]')
        require(lines, route)
        code.text = "\n".join(line.text_content() for line in lines)
        replace(block, code)
    for detail in root.iter("details"):
        detail.tag = "div"
        summary = detail.find("summary")
        summary.tag = "p"
        summary.set("class", "summary")
        counts["expanded"] += 1
    for a in root.xpath(".//a[@href]"):
        a.set("href", link(route, a.get("href"), ids))
    _images(root, route, assets)
    _tables(root)
    for el in root.iter():
        if el.tag == "svg" and el.getparent().tag == "mjx-container":
            require(el.get("aria-label"), (route, el.attrib))
        if el.tag in ("mjx-container", "table", "img", "pre", "h1"):
            counts[el.tag] += 1
    require(
        not root.xpath(
            './/*[@data-mml-node="merror" or @class="mathjax-error"]'
        ),
        route,
    )
    return root


def render_diagrams(articles, images):
    """Rasterize local Mermaid diagrams once for both script-free editions."""
    blocks = [
        block
        for root in articles.values()
        for block in root.find_class("mermaid")
    ]
    if not blocks:
        return
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_EXECUTABLE")
        )
        page = browser.new_page(device_scale_factor=3, offline=True)
        page.add_script_tag(
            path="website/node_modules/mermaid/dist/mermaid.min.js"
        )
        page.evaluate("""mermaid.initialize({
          startOnLoad: false, theme: 'neutral', securityLevel: 'strict',
          flowchart: {useMaxWidth: false, nodeSpacing: 24, rankSpacing: 24,
                      padding: 6, wrappingWidth: 300}
        })""")
        for index, block in enumerate(blocks):
            # Stack long horizontal chains to fit portrait pages.
            source = re.sub(
                r"^flowchart LR\b", "flowchart TD", block.text_content()
            )
            page.evaluate(
                """async source => {
              document.body.replaceChildren();
              const {svg} = await mermaid.render('diagram', source);
              document.body.innerHTML = svg;
              await document.fonts.ready;
            }""",
                source,
            )
            svg = page.locator("body > svg")
            alt = svg.locator("desc").all_text_contents()
            require(alt and alt[0].strip(), "Mermaid diagram needs accDescr")
            name = f"diagram{index}.png"
            images[name] = svg.screenshot()
            replace(
                block,
                etree.Element(
                    "img",
                    {"class": "diagram", "src": name, "alt": alt[0].strip()},
                ),
            )
        browser.close()


def math_key(node):
    """Distinguish inline and display renderings of the same input."""
    return node.find("svg").get("aria-label"), node.get("display") == "true"


def compile_math(articles):
    """Compile each distinct formula once with the site’s MathJax version."""
    keys = list(
        dict.fromkeys(
            math_key(el)
            for root in articles.values()
            for el in root.iter("mjx-container")
        )
    )
    result = subprocess.run(  # noqa: S603 - fixed script, TeX via stdin
        [shutil.which("node"), "website/scripts/handbook-math.mjs"],
        input=json.dumps(keys),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return dict(
        zip(keys, map(json.loads, result.stdout.splitlines()), strict=True)
    )


def validate_links(articles):
    """Check every internal fragment, including cross-part references."""
    targets = set()
    links = set()
    for key, root in articles.items():
        name = key + ".xhtml"
        targets.add(name)
        for el in root.xpath(".//*[@id and not(ancestor::svg)]"):
            addr = name + "#" + el.get("id")
            require(addr not in targets, addr)
            targets.add(addr)
        links.update(
            a.get("href")
            for a in root.xpath(".//a[@href]")
            if not urlsplit(a.get("href")).scheme
        )
    require(not links - targets, sorted(links - targets)[:20])
    print(len(links), "distinct internal targets", flush=True)


def prepare_export(nav, all_ids, articles):
    """Check the final reading order and links after volume selection."""
    add_credits(nav, all_ids, articles)
    require(list(leaves(nav)) == list(all_ids), "Export navigation drift")
    require(list(all_ids.values()) == list(articles), "Export spine drift")
    validate_links(articles)


def prepare():
    """Collect articles and their referenced public figures."""
    nav, ids = outline()
    assets = {}
    counts = Counter()
    articles = {
        key: article(route, ids, assets, counts) for route, key in ids.items()
    }
    print(counts, flush=True)
    validate_links(articles)
    return nav, ids, assets, articles


def contents(group, ids):
    """Keep the nested part and chapter navigation in both editions."""
    items = []
    for item in group["items"]:
        dest = ids[next(leaves(item))]
        nested = contents(item, ids) if "items" in item else ""
        items.append(
            f'<li><a href="{dest}.xhtml">{escape(item["label"])}</a>'
            f"{nested}</li>"
        )
    return "<ol>" + "".join(items) + "</ol>"


def xhtml(title, body):
    """Wrap a chapter in a standalone English XHTML document."""
    return f"""<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml"
 xmlns:epub="http://www.idpf.org/2007/ops" lang="en" xml:lang="en">
<head><title>{escape(title)}</title>
<link rel="stylesheet" href="book.css" type="text/css"/></head>
<body>{body}</body></html>"""


def media(path):
    """Validate local assets and remove unused invalid SVG identifiers."""
    data = path.read_bytes()
    if path.suffix == ".svg":
        root = etree.fromstring(
            data, etree.XMLParser(resolve_entities=False, no_network=True)
        )
        # Matplotlib uses non-unique artist labels on some unreferenced groups.
        seen = set()
        for el in root.iter(etree.Element):
            label = el.get("id")
            if label and (
                label in seen or not re.match(r"^[a-zA-Z_][\w.-]*$", label)
            ):
                require(
                    ("#" + label + '"').encode() not in data
                    and ("#" + label + ")").encode() not in data,
                    path,
                )
                del el.attrib["id"]
            seen.add(label)
            require(
                etree.QName(el).localname not in ("script", "foreignObject"),
                path,
            )
            for attr, value in el.items():
                require(not attr.lower().startswith("on"), path)
                if etree.QName(attr).localname == "href":
                    require(
                        value.startswith(("#", "data:image/png;base64,")), path
                    )
        data = etree.tostring(root)
    return data


def reader_images(articles, images):
    """Prepare EPUB-only PNGs, retaining figure descriptions and MathML."""
    math = compile_math(articles)
    raster = (HERE / "raster.js").read_text()
    assets = {}
    rendered = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_EXECUTABLE")
        )
        page = browser.new_page(offline=True)

        def render(name, source, formula=False):
            data, width, depth = page.evaluate(
                raster, {"source": source, "formula": formula}
            )
            # Indexed PNGs keep thousands of antialiased glyphs portable.
            with Image.open(BytesIO(base64.b64decode(data))) as image:
                require(image.getbbox(), f"Empty rendering: {name}")
                indexed = image.quantize(
                    colors=32 if formula else 256,
                    method=Image.Quantize.FASTOCTREE,
                )
                buf = BytesIO()
                indexed.save(buf, format="PNG")
                assets[name] = buf.getvalue()
            return name, width, depth

        for name, data in images.items():
            if name.endswith(".svg"):
                render(name[:-4] + ".png", data.decode())
            else:
                assets[name] = data
        for root in articles.values():
            for img in root.iter("img"):
                src = img.get("src")
                if src.endswith(".svg"):
                    img.set("src", src[:-4] + ".png")
            for node in list(root.iter("mjx-container")):
                key = math_key(node)
                if key not in rendered:
                    # The HTML parser lowercases SVG attribute names.
                    source = etree.tostring(
                        node.find("svg"), encoding="unicode", with_tail=False
                    ).replace("viewbox=", "viewBox=")
                    rendered[key] = render(
                        f"eq{len(rendered)}.png", source, True
                    )
                replace(node, equation(key, math[key], rendered[key]))
        browser.close()
    return assets


def equation(key, xml, bitmap):
    """Align the bitmap to the baseline and expose one semantic copy."""
    tex, display = key
    name, width, depth = bitmap
    wrapper = etree.Element("span")
    wrapper.set("class", "display-formula" if display else "formula")
    style = f"width:{width:g}em"
    if not display:
        style += f";vertical-align:{-depth:g}em"
    etree.SubElement(
        wrapper,
        "img",
        {
            "src": name,
            "class": "equation",
            "alt": tex,
            "aria-hidden": "true",
            "style": style,
        },
    )
    formula = etree.fromstring(xml.encode())
    for el in formula.iter():
        for attr in list(el.attrib):
            if attr.startswith("data-"):
                del el.attrib[attr]
    source = etree.SubElement(wrapper, "span", {"class": "math-source"})
    source.append(formula)
    return wrapper


def epub(out, edition, nav, ids, articles, images, *, title=TITLE, part=None):
    """Write a reflowable EPUB 3 archive with semantic math."""
    identifier = edition if part is None else f"{edition}/part-{part.lower()}"
    images = reader_images(articles, images)
    manifest = []
    spine = []
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=ZIP_STORED)
        z.writestr(
            "META-INF/container.xml",
            """<container version="1.0"
 xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
<rootfiles><rootfile full-path="book.opf"
 media-type="application/oebps-package+xml"/></rootfiles></container>""",
        )

        def add(name, data, mime, prop=""):
            key = "art" if prop == "cover-image" else name.split(".")[0]
            attrs = f' properties="{prop}"' if prop else ""
            manifest.append(
                f'<item id="{key}" href="{name}" media-type="{mime}"{attrs}/>'
            )
            if name.endswith(".xhtml"):
                etree.fromstring(data.encode())
                spine.append(f'<itemref idref="{key}"/>')
            z.writestr(name, data)

        add(
            "book.css",
            (HERE / "book.css").read_bytes() + (HERE / "epub.css").read_bytes(),
            "text/css",
        )
        for name, data in images.items():
            add(
                name,
                data,
                "image/png",
                "cover-image" if name == "cover.png" else "",
            )
        toc = (
            f'<nav epub:type="toc"><h1>Contents</h1>{contents(nav, ids)}</nav>'
        )
        for key, root in articles.items():
            if key in FRONT:
                role = "copyright-page" if key == "copyright" else key
                root.set("{http://www.idpf.org/2007/ops}type", role)
            has_math = root.find(".//{*}math") is not None
            add(
                key + ".xhtml",
                xhtml(
                    FRONT.get(key, root[0].text_content()),
                    etree.tostring(root, encoding="unicode", with_tail=False),
                ),
                "application/xhtml+xml",
                "mathml" if has_math else "",
            )
            if key == "copyright":
                add(
                    "nav.xhtml",
                    xhtml(title, toc),
                    "application/xhtml+xml",
                    "nav",
                )
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        z.writestr(
            "book.opf",
            f"""<package xmlns="http://www.idpf.org/2007/opf" version="3.0"
 unique-identifier="uid">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="uid">{BASE}theory/editions/{identifier}</dc:identifier>
<dc:title>{escape(edition_title(title, edition))}</dc:title>
<dc:language>en</dc:language>
<dc:creator>Particula contributors</dc:creator>
<dc:rights>MIT License for Particula material. For third-party terms,
see Sources and permissions.</dc:rights>
<meta property="dcterms:modified">{stamp}</meta>
<meta property="schema:accessMode">textual</meta>
<meta property="schema:accessMode">visual</meta>
<meta property="schema:accessibilityFeature">MathML</meta>
<meta property="schema:accessibilityFeature">alternativeText</meta>
<meta property="schema:accessibilityFeature">tableOfContents</meta>
<meta property="schema:accessibilityHazard">none</meta>
<meta property="schema:accessibilitySummary">
Figures include text alternatives. Equations include images and MathML.
Wide tables may require landscape view.</meta>
</metadata><manifest>{"".join(manifest)}</manifest><spine>{"".join(spine)}</spine></package>""",
        )


def valid_edition(value):
    """Require vMAJOR.MINOR.PATCH with canonical decimal components."""
    return bool(re.fullmatch(r"v(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", value))


def main():
    """Build and validate the selected edition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require(valid_edition(args.edition), "Expected vMAJOR.MINOR.PATCH")
    args.output.mkdir(parents=True, exist_ok=True)
    nav, ids, assets, articles = prepare()
    tracked = set(
        subprocess.check_output(  # noqa: S603 - fixed Git arguments
            [shutil.which("git"), "ls-files", "docs/images"], text=True
        ).splitlines()
    )
    require(all(str(path) in tracked for path in assets), "Untracked image")
    images = {name: media(path) for path, name in assets.items()}
    render_diagrams(articles, images)
    cover = args.output / "cover.png"
    render_cover(args.edition, cover)
    images["cover.png"] = cover.read_bytes()
    images["particula.svg"] = media(Path("brand/logos/horizontal-light.svg"))
    articles = {**front_pages(args.edition), **articles}
    ids = {**{key: key for key in FRONT}, **ids}
    nav["items"][:0] = [
        {"label": label, "slug": key} for key, label in FRONT.items()
    ]
    prepare_export(nav, ids, articles)
    print_book(
        args.output / (NAME + ".pdf"),
        edition_title(TITLE, args.edition),
        contents(nav, ids),
        articles,
        images,
    )
    epub(
        args.output / (NAME + ".epub"), args.edition, nav, ids, articles, images
    )


if __name__ == "__main__":
    main()
