"""Build standalone PDF and EPUB editions from the Handbook drawer."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from html import escape
from pathlib import Path
from urllib.parse import quote, urljoin
from zipfile import ZipFile

import build
import concordance
import front
import part_indexes
import pikepdf
import verify
from build import require
from lxml import etree, html

# The lettering is part of each PNG. Reject title drift before rendering.
COVERS = {
    "I": (
        "Foundations of Aerosol Science",
        "A droplet floats beside a salt crystal and airborne mineral grains.",
    ),
    "II": (
        "Aerosols, Weather and Climate",
        "Sunlit clouds rise and rain falls over water.",
    ),
    "III": (
        "Aerosol Measurement and Characterization",
        "Light scatters inside an optical instrument.",
    ),
    "IV": (
        "Aerosol Observations and Remote Sensing",
        "A satellite orbits above haze and a faint mountain lidar beam.",
    ),
    "V": (
        "Aerosols in Natural Systems",
        "Sea spray rises beside a wooded headland.",
    ),
    "VI": (
        "Aerosols and Human Activity",
        "The scene shows industry, a city and a river at dusk.",
    ),
    "VII": (
        "Planetary Aerosols and Cosmic Dust",
        "A ringed giant hangs above a dusty, rocky moon.",
    ),
}


def select(nav, requested):
    """Match display labels independently of historical route names."""
    parts = [item for item in nav["items"] if item["label"].startswith("Part ")]
    expected = [f"Part {n} · {title}" for n, (title, _) in COVERS.items()]
    require(
        [p["label"] for p in parts] == expected,
        "Part labels or order differ from covers",
    )
    require(
        requested and len(set(requested)) == len(requested),
        "Select distinct parts",
    )
    require(set(requested) <= COVERS.keys(), "Unknown part")
    by_number = dict(zip(COVERS, parts, strict=True))
    return [by_number[n] for n in requested]


def cover_path(number):
    """Return the finished front for this display numeral."""
    return build.HERE / "covers" / f"cover-{list(COVERS).index(number) + 1}.png"


def localize(articles, ids):
    """Keep included anchors local and label validated cross-volume links."""
    routes = {value + ".xhtml": route for route, value in ids.items()}
    online = Counter()
    for root in articles.values():
        for anchor in root.xpath(".//a[@href]"):
            name, sep, fragment = anchor.get("href").partition("#")
            if name in routes and name[:-6] not in articles:
                target = build.BASE + routes[name] + "/" + sep + quote(fragment)
                anchor.set("href", target)
                anchor.append(html.fragment_fromstring("<small> (web)</small>"))
                online[target] += 1
    build.validate_links(articles)
    return online


def body_links(root):
    """Count only cross-volume article links and require a visible warning."""
    links = Counter()
    for a in root.iter("{*}a"):
        href = a.get("href", "")
        if href.startswith(build.BASE + "theory/"):
            require("".join(a.itertext()).endswith(" (web)"), href)
            links[href] += 1
    return links


def check_archive(file, ids, title, identifier, passages, online):
    """Verify final XHTML destinations, images and local index references."""
    targets = set()
    links = Counter()
    web = Counter()
    body = {key + ".xhtml" for key in ids.values()}
    with ZipFile(file) as book:
        package = etree.fromstring(book.read("book.opf"))
        require(
            package.findtext(".//{*}title") == title, "Incorrect EPUB title"
        )
        require(
            package.findtext(".//{*}identifier") == identifier,
            "Incorrect EPUB identifier",
        )
        index = next(reversed(ids.values())) + ".xhtml"
        files = set(book.namelist())
        for name in files:
            if not name.endswith(".xhtml"):
                continue
            root = etree.fromstring(book.read(name))
            if name in body:
                web.update(body_links(root))
            if name == index:
                actual = [
                    a.get("href")
                    for a in root.iter("{*}a")
                    if ".xhtml#theory-" in a.get("href", "")
                ]
                require(actual == passages, "EPUB index changed")
            targets.add(name)
            targets.update(
                name + "#" + el.get("id") for el in root.iter() if el.get("id")
            )
            for img in root.iter("{*}img"):
                require(img.get("src") in files, img.get("src"))
            for a in root.iter("{*}a"):
                href = a.get("href")
                if href and not href.startswith(("https:", "http:", "mailto:")):
                    links[href] += 1
    require(not links.keys() - targets, sorted(links.keys() - targets)[:10])
    require(web == online, "Changed EPUB cross-volume links")
    require(links[index], "Unlinked subject index")
    return links.total()


def check_index(root, route, subset, expected):
    """Keep each term's local passages, aliases and onward links together."""
    entries = {
        node.get("id"): node.xpath("ancestor::li[1]//a/@href")
        for node in root.xpath(".//li//*[@id]")
    }
    for anchor, links in expected.items():
        require(anchor in entries, f"Missing index entry {anchor}")
        for link in links:
            path, _, fragment = link.partition("#")
            target = urljoin(route, path.removesuffix(".md")) if path else route
            if target in subset:
                href = f"{subset[target]}.xhtml#{fragment}"
            else:
                href = f"{build.BASE}{target}/#{quote(fragment)}"
            require(href in entries[anchor], (route, anchor, href))


def volume_pages(number, edition):
    """Preserve the shared license, citation and project links."""
    title, scene = COVERS[number]
    label = f"Part {number} · {title}"
    pages = front.front_pages(edition, cover_scene=scene)
    cover = pages["cover"]
    cover.set("class", "cover volume")
    edition_text = front.edition_label(edition)
    cover.find("img").set(
        "alt", f"{front.TITLE}. {label}. {edition_text}. {scene}"
    )
    page = pages["titlepage"]
    subtitle = html.Element("p", {"class": "volume-label"})
    page.find("h1").addnext(subtitle)
    subtitle.text = label
    notice = page.find("p[@class='byline']").getnext()
    notice.text += " · Links marked (web) require internet access."
    rights = pages["copyright"]
    rights.find(".//em").text = f"{front.TITLE}. {label}."
    return pages


def check_pdf(file, title, ids, passages, online):
    """Confirm each index destination survived pagination in the PDF."""
    with pikepdf.open(file) as pdf:
        require(str(pdf.docinfo.Title) == title, "Incorrect PDF title")
        box = pdf.pages[0].mediabox
        require(
            abs(float(box[2]) / float(box[3]) - 0.8) < 0.002,
            "Incorrect cover ratio",
        )
        pages = {page.objgen: i for i, page in enumerate(pdf.pages)}
        dests = pdf.Root.Dests
        first = pages[dests["/" + next(iter(ids.values()))][0].objgen]
        start = pages[dests["/" + next(reversed(ids.values()))][0].objgen]
        end = pages[dests["/credits"][0].objgen]
        links = {
            str(a.Dest)
            for page in pdf.pages[start:end]
            for a in page.get("/Annots", [])
            if "/Dest" in a
        }
        urls = {
            str(a.get("/A", {}).get("/URI", ""))
            for page in pdf.pages[first:end]
            for a in page.get("/Annots", [])
            if "/Dest" not in a
        }
        web = {url for url in urls if url.startswith(build.BASE + "theory/")}
        require(web == online.keys(), sorted(web ^ online.keys())[:5])
        for href in set(passages):
            dest = "/" + href.replace(".xhtml#", "-")
            require(
                dest in links and pages[dests[dest][0].objgen] < start, dest
            )


def export(folder, part, ids, assets, source, number, edition, indexes):
    """Render and exercise one independent PDF and reader edition."""
    label = part["label"]
    print(label, flush=True)
    subset = {route: ids[route] for route in build.leaves(part)}
    route = next(reversed(subset))
    directory = part_indexes.DIRECTORIES[number]
    require(
        route == f"theory/parts/{directory}/subject-index",
        "Incorrect part index",
    )
    articles = {key: source.pop(key) for key in subset.values()}
    index = next(reversed(articles.values()))
    passages = [
        a.get("href")
        for a in index.xpath(".//a[@href]")
        if ".xhtml#theory-" in a.get("href")
    ]
    require(passages, "No local index passages")
    online = localize(articles, ids)
    check_index(index, route, subset, indexes[route])
    require(
        all(href.split(".xhtml#")[0] in articles for href in passages),
        "Index points outside part",
    )
    used = {
        img.get("src") for root in articles.values() for img in root.iter("img")
    }
    images = {
        name: build.media(path) for path, name in assets.items() if name in used
    }
    build.render_diagrams(articles, images)
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(cover_path(number), folder / "cover.png")
    images["cover.png"] = (folder / "cover.png").read_bytes()
    images["particula.svg"] = build.media(
        Path("brand/logos/horizontal-light.svg")
    )
    articles = {**volume_pages(number, edition), **articles}
    nav = {
        "items": [{"slug": k, "label": v} for k, v in front.FRONT.items()]
        + [part]
    }
    all_ids = {**{k: k for k in front.FRONT}, **subset}
    build.prepare_export(nav, all_ids, articles)
    title = front.TITLE + " · " + label
    full_title = front.edition_title(title, edition)
    pdf = folder / (build.NAME + ".pdf")
    epub = folder / (build.NAME + ".epub")
    build.print_book(
        pdf, escape(full_title), build.contents(nav, all_ids), articles, images
    )
    build.epub(
        epub, edition, nav, all_ids, articles, images, title=title, part=number
    )
    verify.verify_pdf(pdf, ids=subset)
    check_pdf(pdf, full_title, subset, passages, online)
    verify.verify_epub(epub, ids=subset)
    identifier = f"{build.BASE}theory/editions/{edition}/part-{number.lower()}"
    report = {
        "identifier": identifier,
        "title": full_title,
        "routes": subset,
        "index_passages": len(passages),
        "epub_internal_links": check_archive(
            epub, subset, full_title, identifier, passages, online
        ),
        "web_handbook_links": online.total(),
        "web_destinations": online,
    }
    (folder / "volume.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )


def main():
    """Validate the entire source graph before allowing any web fallbacks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition")
    parser.add_argument("--parts", nargs="+", default=list(COVERS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(build.valid_edition(args.edition), "Expected vMAJOR.MINOR.PATCH")
    indexes = part_indexes.rendered_targets(concordance.load())["indexes"]
    nav, ids, assets, articles = build.prepare()
    parts = select(nav, args.parts)
    tracked = set(
        subprocess.check_output(  # noqa: S603
            [shutil.which("git"), "ls-files", "docs/images"], text=True
        ).splitlines()
    )
    require(all(str(path) in tracked for path in assets), "Untracked image")
    for numeral, part in zip(args.parts, parts, strict=True):
        export(
            args.output / ("part-" + numeral.lower()),
            part,
            ids,
            assets,
            articles,
            numeral,
            args.edition,
            indexes,
        )


if __name__ == "__main__":
    main()
